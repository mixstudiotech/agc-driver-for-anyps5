//! Hardware-only probe of PAL's 26-bit DMA_DATA count against RADV's gfx11 chunk limit.

use super::harness::{Gpu, Outcome};
use agcdrv::agc::target::{DmaEnd, Op, Queue as Engine};
use agcdrv::amd::defs::cp_gfx11::pfp::DMA_DATA as D;
use agcdrv::backend::wddm::{MemoryKind, QueueKind};
use agcdrv::gpu::packets::{gcr, PacketStream};
use agcdrv::residency::{Queue, ResidencyDevice};
use std::io::Write;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// A count probe has no CPU-releasable wait. End its process before Windows' TDR if a
/// malformed hardware transfer stops progress, including a kernel call or cleanup.
pub(super) struct Watchdog {
    sender: Option<Sender<Option<String>>>,
    thread: Option<JoinHandle<()>>,
}

impl Watchdog {
    const LIMIT: Duration = Duration::from_millis(1000);

    pub(super) fn new() -> Self {
        let (sender, receiver) = mpsc::channel();
        Self { sender: Some(sender), thread: Some(thread::spawn(move || Self::run(receiver))) }
    }

    fn run(receiver: Receiver<Option<String>>) {
        while let Ok(stage) = receiver.recv() {
            let Some(stage) = stage else { continue };
            match receiver.recv_timeout(Self::LIMIT) {
                Ok(None) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                _ => {
                    eprintln!("DMA_PROBE_TIMEOUT {stage}; terminating the isolated probe process before TDR");
                    std::process::exit(124);
                }
            }
        }
    }

    pub(super) fn arm(&self, stage: String) {
        println!("DMA_PROBE_BEGIN {stage}");
        std::io::stdout().flush().expect("flush probe stage");
        self.sender.as_ref().expect("live watchdog").send(Some(stage)).expect("watchdog running");
    }

    pub(super) fn done(&self) {
        self.sender.as_ref().expect("live watchdog").send(None).expect("watchdog running");
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        drop(self.sender.take());
        if let Some(thread) = self.thread.take() { let _ = thread.join(); }
    }
}

#[test]
#[ignore = "requires an idle mix GPU; may terminate its isolated process on timeout"]
fn native_dma_data_count_copy_and_fill_limits() -> Outcome<()> {
    counts(false)
}

/// SDK documents repeated immediate data but no byte-count alignment requirement. This
/// diagnostic preserves gfx1151's odd-fill tail difference; PS5 equivalence is unverified.
#[test]
#[ignore = "diagnostic only: odd immediate-fill tail differs from repetition; PS5 behavior is unverified"]
fn native_dma_odd_fill_tail_observation() -> Outcome<()> {
    counts(true)
}

fn counts(odd_fills_only: bool) -> Outcome<()> {
    const SIZES: [u32; 8] = [0, 4, 32767, 32768, 65536, 1 << 20, 8 << 20, (8 << 20) + 3];
    const BYTES: usize = (8 << 20) + 128;
    const OFFSET: usize = 32;
    const GUARD: u8 = 0xa5;
    const PATTERN: u32 = 0x72a5_b96c;
    let watchdog = Watchdog::new();
    let mut gpu = Gpu::open()?;
    gpu.device.open_compute_queue()?;
    let mut source = gpu.device.allocate_kind(BYTES, MemoryKind::Readback)?;
    let mut output = gpu.device.allocate_kind(BYTES, MemoryKind::Readback)?;
    let pattern: Vec<u8> = (0..source.size()).map(|i| ((i * 37 + (i >> 7)) ^ 0x53) as u8).collect();
    source.write(0, &pattern)?;
    println!("DMA_PROBE_BUFFERS source={:#x}+{:#x} destination={:#x}+{:#x} requested={BYTES:#x}",
        source.address(), source.size(), output.address(), output.size());
    let mut failures = Vec::new();
    for (engine, queue, pfp) in [
        (Engine::Graphics, Queue::Graphics, false),
        (Engine::Graphics, Queue::Graphics, true),
        (Engine::Compute, Queue::Compute, false),
    ] {
        for size in SIZES {
            for fill in [false, true] {
                let odd_fill = fill && size % 4 != 0;
                if odd_fill != odd_fills_only { continue; }
                output.fill(GUARD)?;
                let stage = format!("queue={queue:?} pfp={pfp} fill={fill} bytes={size}");
                let mut words = gpu.encode(engine, &[Op::DmaData {
                    pfp,
                    source: if fill { DmaEnd::Data(PATTERN) } else { DmaEnd::Memory(source.address() + OFFSET as u64) },
                    destination: DmaEnd::Memory(output.address() + OFFSET as u64),
                    bytes: size,
                    wait_previous: true,
                    confirm: false,
                    abi_control: D::CP_SYNC.field.put(1),
                }])?;
                assert_eq!(words.len(), D::WORDS as usize);
                assert_eq!(D::BYTE_COUNT.get(&words), size);
                let mut after = if engine == Engine::Compute { PacketStream::new_compute() } else { PacketStream::new() };
                after.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
                words.extend_from_slice(after.words());
                watchdog.arm(stage.clone());
                let batch = gpu.submit(queue, &words, &[&source, &output])?;
                gpu.wait(batch, Instant::now() + Duration::from_millis(500))?;
                watchdog.done();
                // Include the entire untouched output, not just a sample of the copied range.
                let observed = output.read()?;
                let end = OFFSET + size as usize;
                let fill_bytes = PATTERN.to_le_bytes();
                let mismatch = observed.iter().enumerate().find_map(|(i, &value)| {
                    let expected = if (OFFSET..end).contains(&i) {
                        if fill { fill_bytes[(i - OFFSET) % 4] } else { pattern[i] }
                    } else { GUARD };
                    (value != expected).then_some((i, value, expected))
                });
                if let Some((at, actual, expected)) = mismatch {
                    let status = if odd_fills_only { "DMA_ODD_FILL_OBSERVED_MISMATCH" } else { "DMA_PROBE_FAIL" };
                    println!("{status} {stage} offset={at} actual={actual:#x} expected={expected:#x}");
                    let start = end.saturating_sub(16);
                    let stop = (end + 16).min(observed.len());
                    println!("DMA_PROBE_TAIL {stage} at={start} bytes={:02x?}", &observed[start..stop]);
                    failures.push(stage);
                } else {
                    println!("DMA_PROBE_PASS {stage} full_bytes={} guard_bytes={}", size, observed.len() - size as usize);
                }
                assert!(!gpu.device.is_lost(), "device lost after {queue:?} count {size}");
                assert!(gpu.device.completed_on(QueueKind::from(queue)) >= batch.serial);
            }
        }
    }
    let observed = source.read()?;
    if let Some((at, actual, expected)) = observed.iter().zip(&pattern).enumerate()
        .find_map(|(at, (&actual, &expected))| (actual != expected).then_some((at, actual, expected)))
    {
        return Err(format!("DMA_PROBE_SOURCE_CHANGED offset={at} actual={actual:#x} expected={expected:#x}").into());
    }
    if observed.len() != pattern.len() {
        return Err(format!("DMA_PROBE_SOURCE_LENGTH observed={} initialized={}", observed.len(), pattern.len()).into());
    }
    println!("DMA_PROBE_SOURCE_UNCHANGED full_bytes={}", observed.len());
    if failures.is_empty() { Ok(()) } else {
        let what = if odd_fills_only { "unresolved immediate-fill tail observations" } else { "hardware DMA count failures" };
        Err(format!("{} {what}: {failures:?}", failures.len()).into())
    }
}
