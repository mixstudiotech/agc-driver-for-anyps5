//! What releasing memory waits for while a graphics batch waits in its IB (B118, run
//! 20261128-111711). The device thread released memory while a title's graphics batch waited for
//! a display slot, and stayed in that release for 1978 ms: the slot is let go only after the
//! device thread converts the frame, so graphics and the release waited for each other until the
//! OS stepped in. D134 saw the kernel wait for the device's submitted work when the driver freed
//! memory. Here graphics waits for a word the CPU writes after [`HOLD`], well inside the OS's two
//! seconds, while the test releases each kind of allocation the driver has; the backend times
//! each kernel call of the release.

use super::harness::{Gpu, Outcome, Readback, WaitRecovery};
use agcdrv::agc::target::{Op, Queue as Engine};
use agcdrv::amd::defs::cp_gfx11::pfp::WAIT_REG_MEM;
use agcdrv::backend::wddm::{Buffer, Device, ImportCache, MemoryKind, ReleaseTiming, VaReservation};
use agcdrv::residency::Queue;
use std::sync::atomic::Ordering::SeqCst;
use std::thread;
use std::time::{Duration, Instant};
#[path = "../support/mapped_section.rs"]
mod mapped_section;
use mapped_section::{Section, View};

/// How long graphics waits before the CPU writes its label.
const HOLD: Duration = Duration::from_millis(600);
/// A release that does not wait for graphics is over long before the CPU writes the label.
const PROMPT: Duration = Duration::from_millis(50);

/// An allocation of a kind the driver releases, held to be dropped: a CPU-mapped buffer at an
/// address of its own (Unlock2, FreeGpuVirtualAddress, DestroyAllocation2), a GPU-only one, or
/// host memory imported at a fixed address inside a reserved window, as guest memory is
/// (DestroyAllocation2 only). Fields drop in order: the allocation, its window, its memory.
struct Subject {
    _buffer: Buffer,
    _window: Option<VaReservation>,
    _memory: Option<View>,
}

impl Subject {
    const KINDS: [&'static str; 3] = ["a CPU-mapped buffer", "a device buffer", "a host import in a reserved window"];
    /// Past the runtime window's allocations, below the KMD's va_end, apart from wp5_mtype's.
    const IMPORT_BASE: u64 = 0x0780_0000_0000;
    const IMPORT_BYTES: u64 = 1 << 20;

    fn new(device: &mut Device, kind: usize, index: u64) -> Outcome<Self> {
        let own = |buffer| Self { _buffer: buffer, _window: None, _memory: None };
        Ok(match kind {
            0 => own(device.allocate_kind(64 << 10, MemoryKind::Readback)?),
            1 => own(device.allocate_kind(1 << 20, MemoryKind::Device)?),
            _ => {
                let memory = Section::new(Self::IMPORT_BYTES).map();
                let address = Self::IMPORT_BASE + index * (1 << 30);
                let window = device.reserve_va(address, Self::IMPORT_BYTES)?;
                // SAFETY: the memory outlives the import (field order).
                let import = unsafe { device.import_host_memory_with(memory.pointer(), Self::IMPORT_BYTES as usize, address, &window, ImportCache::Cached)? };
                device.settle_paging()?;
                Self { _buffer: import, _window: Some(window), _memory: Some(memory) }
            }
        })
    }
}

/// Graphics waits in its IB for a word the CPU writes after [`HOLD`]; meanwhile `release` runs.
/// What `release` measured, how long it took, and whether graphics still waited when it ended.
fn while_graphics_waits<T>(gpu: &mut Gpu, memory: &Readback, release: impl FnOnce(&mut Gpu) -> T) -> Outcome<(T, Duration, bool)> {
    const LABEL: usize = 0;
    const REACHED: usize = 4;
    const AFTER: usize = 8;
    for offset in [LABEL, REACHED, AFTER] {
        memory.word(offset).store(0, SeqCst);
    }
    let wait = Op::Wait {
        bits64: false,
        function: WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
        pfp: false,
        address: memory.address(LABEL),
        reference: 1,
        mask: u64::from(u32::MAX),
        poll: 10,
        abi_control: 0,
    };
    let graphics = gpu.encode(Engine::Graphics, &[memory.write(REACHED, &[1]), wait, memory.write(AFTER, &[1])])?;
    let label = memory.word(LABEL);
    let mut waiting = None;
    let outcome = thread::scope(|scope| {
        let deadline = Instant::now() + HOLD;
        let recovery = WaitRecovery::arm(scope, deadline, || label.store(1, SeqCst));
        let outcome = (|| -> Outcome<(T, Duration, bool)> {
            waiting = Some(gpu.submit(Queue::Graphics, &graphics, &[memory.buffer()])?);
            Readback::observe(memory.word(REACHED), 1, deadline)?;
            let started = Instant::now();
            let measured = release(gpu);
            let took = started.elapsed();
            let still_waiting = memory.word(AFTER).load(SeqCst) == 0;
            Ok((measured, took, still_waiting))
        })();
        label.store(1, SeqCst);
        recovery.finish(true);
        outcome
    });
    if let Some(batch) = waiting {
        gpu.wait(batch, Instant::now() + HOLD)?;
    }
    outcome
}

fn describe(timing: &ReleaseTiming, took: Duration, still_waiting: bool) -> String {
    format!(
        "{took:?} (Unlock2 {:?}, FreeGpuVirtualAddress {:?}, DestroyAllocation2 {:?}); graphics {} when it returned",
        timing.unlock,
        timing.free_va,
        timing.destroy,
        if still_waiting { "still waited" } else { "had gone on" }
    )
}

/// B118: which kernel call of a release waits while graphics waits in its IB, whether telling
/// DestroyAllocation2 that the allocation is not in use (AssumeNotInUse, as PAL's
/// `DestroyAllocationRequest` does) keeps it from waiting, and whether a release on another
/// device of the process waits too. Prints every case; asserts that the driver's way of releasing
/// (AssumeNotInUse) waits for none.
#[test]
#[ignore = "requires the mix GPU"]
fn what_a_release_waits_for_while_graphics_waits() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let memory = Readback::new(&mut gpu, 16)?;
    let warm_up = gpu.encode(Engine::Graphics, &[memory.write(12, &[1])])?;
    let batch = gpu.submit(Queue::Graphics, &warm_up, &[memory.buffer()])?;
    gpu.wait(batch, Instant::now() + HOLD)?;
    let mut index = 0;
    let mut late = Vec::new();
    for assume in [false, true] {
        gpu.device.destroy_assuming_idle(assume);
        for (kind, name) in Subject::KINDS.iter().enumerate() {
            let subject = Subject::new(&mut gpu.device, kind, index)?;
            index += 1;
            let (timing, took, still_waiting) = while_graphics_waits(&mut gpu, &memory, |gpu| {
                drop(subject);
                gpu.device.last_release()
            })?;
            let flags = if assume { "AssumeNotInUse" } else { "no flags" };
            println!("releasing {name} ({flags}) while graphics waited took {}", describe(&timing, took, still_waiting));
            if assume && took > PROMPT {
                late.push(format!("{name}: {took:?}"));
            }
        }
    }
    for assume in [false, true] {
        let mut other = Gpu::open()?;
        other.device.destroy_assuming_idle(assume);
        let subject = Subject::new(&mut other.device, 0, index)?;
        index += 1;
        let (timing, took, still_waiting) = while_graphics_waits(&mut gpu, &memory, |_| {
            drop(subject);
            other.device.last_release()
        })?;
        let flags = if assume { "AssumeNotInUse" } else { "no flags" };
        println!("releasing a CPU-mapped buffer of another device ({flags}) while graphics waited took {}", describe(&timing, took, still_waiting));
    }
    assert!(late.is_empty(), "releases with AssumeNotInUse waited for graphics: {late:?}");
    Ok(())
}
