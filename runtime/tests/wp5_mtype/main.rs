#![cfg(all(windows, feature = "wddm"))]
//! E-mtype (WP5): guest memory imported GL2-cached, as the PS5 caches MTYPE_C memory in GL2 and
//! leaves coherence to the title's cache operations (SDK `sys/dmem.h`, `agc/commandbuffer.h`).
//!
//! Each case runs inside one submission, the CPU stepping in while the IB waits on a label, so no
//! cache operation the kernel puts between submissions hides what GL2 holds. A GL2-cached device
//! allocation (`MemoryKind::Data`) runs the same cases as a control: it shows what a cached line
//! looks like through these probes. Host imports with the KMD's other mtypes (non-coherent,
//! coherent, uncached) run them too, to find one that matches MTYPE_C_SHARED: cached, with CPU
//! writes invalidating clean GL2 lines. Only what the driver relies on asserts; the rest is
//! printed.
//!
//! E-ibfetch: the CP runs a title's command buffer from the import it lives in, entered by a
//! stub's CHAIN as `HostDevice` enters it, for each cache mode a guest import can have (D92 puts
//! C_SHARED command buffers in bypass imports).
//!
//! On the test machine: `wp5_mtype-<hash>.exe --ignored --nocapture --test-threads=1`.

use agcdrv as runtime;
use runtime::agc::cmd::packets::HostPackets;
use runtime::agc::cmd::{DeviceConstants, HostGeneration};
use runtime::agc::target::{Op, Queue as Engine};
use runtime::amd::defs::cp_gfx11::pfp::{COPY_DATA, WAIT_REG_MEM, WRITE_DATA};
use runtime::backend::{va, wddm::{Buffer, Device, ImportCache, MemoryKind, QueueKind, VaReservation}};
use runtime::gpu::agc::{device::HostDevice, queue::host::{BatchPolicy, HostQueue, Stub}, queue::warm::WarmQueues};
use runtime::residency::Queue;
use runtime::gpu::packets::{gcr, PacketStream};
use std::sync::atomic::{fence, AtomicU32, Ordering};
use std::time::{Duration, Instant};
#[path = "../support/mapped_section.rs"]
mod mapped_section;
use mapped_section::{Section, View};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

/// Far below the 2-second GPU timeout.
const TIMEOUT: Duration = Duration::from_millis(400);
const BYTES: u64 = va::GUEST_PAGE_BYTES * 4;

/// A section imported on its own, at a fixed address of its own reservation, with one mtype.
/// Fields drop in order: the import, then the reservation, then the section.
struct HostImport {
    buffer: Buffer,
    _reservation: VaReservation,
    section: View,
}

impl HostImport {
    /// Past the runtime window's allocations, below the KMD's va_end.
    const BASE: u64 = 0x0700_0000_0000;

    fn new(device: &mut Device, index: u64, cache: ImportCache) -> Outcome<Self> {
        let section = Section::new(BYTES).map();
        let address = Self::BASE + index * (1 << 30);
        let reservation = device.reserve_va(address, BYTES)?;
        // SAFETY: the section outlives the import (field order).
        let buffer = unsafe { device.import_host_memory_with(section.pointer(), BYTES as usize, address, &reservation, cache)? };
        Ok(Self { buffer, _reservation: reservation, section })
    }

    fn subject(&self, name: &'static str) -> Subject<'_> {
        Subject { name, gpu: self.buffer.address(), cpu: self.section.pointer(), held: vec![&self.buffer] }
    }
}

/// Memory a case runs on: its GPU address, its CPU mapping and what a submission holds for it.
struct Subject<'a> {
    name: &'static str,
    gpu: u64,
    cpu: *mut u8,
    held: Vec<&'a Buffer>,
}

impl Subject<'_> {
    fn word(&self, offset: u64) -> &AtomicU32 {
        // SAFETY: the cases stay inside the subject's first 4 KiB, which is mapped and aligned.
        unsafe { AtomicU32::from_ptr(self.cpu.add(offset as usize).cast()) }
    }

    /// A CPU write the GPU may read next: the fence drains write-combining buffers too.
    fn store(&self, offset: u64, value: u32) {
        self.word(offset).store(value, Ordering::Relaxed);
        fence(Ordering::SeqCst);
    }

    fn load(&self, offset: u64) -> u32 {
        fence(Ordering::SeqCst);
        self.word(offset).load(Ordering::Relaxed)
    }
}

/// GL2-bypassing memory: the CPU's signal to the IB, the IB's progress, and what the GPU read.
struct Mailbox {
    buffer: Buffer,
}

impl Mailbox {
    const SIGNAL: u64 = 0;
    const REACHED: u64 = 4;
    const OBSERVED: u64 = 64;

    fn new(device: &mut Device) -> Outcome<Self> {
        let mut buffer = device.allocate_kind(4096, MemoryKind::Readback)?;
        buffer.fill(0)?;
        Ok(Self { buffer })
    }

    fn word(&self, offset: u64) -> &AtomicU32 {
        let (cpu, _) = self.buffer.mapping().expect("readback memory is mapped");
        // SAFETY: inside the mapping, aligned, alive as long as `self`.
        unsafe { AtomicU32::from_ptr(cpu.add(offset as usize).cast()) }
    }

    fn address(&self, offset: u64) -> u64 {
        self.buffer.address() + offset
    }

    fn out(&self, index: u64) -> u64 {
        self.address(Self::OBSERVED + index * 4)
    }

    fn observed(&self, index: u64) -> u32 {
        self.word(Self::OBSERVED + index * 4).load(Ordering::Acquire)
    }

    fn observed64(&self, index: u64) -> u64 {
        u64::from(self.observed(index)) | u64::from(self.observed(index + 1)) << 32
    }

    fn reset(&self) {
        for offset in (0..128).step_by(4) {
            self.word(offset).store(0, Ordering::Relaxed);
        }
        fence(Ordering::SeqCst);
    }

    /// Lets the IB's wait go.
    fn signal(&self) {
        self.word(Self::SIGNAL).store(1, Ordering::Relaxed);
        fence(Ordering::SeqCst);
    }

    fn reached(&self, value: u32) -> Outcome<()> {
        if !self.reaches(value, TIMEOUT) {
            return Err(format!("the IB did not reach step {value}").into());
        }
        Ok(())
    }

    /// Whether the IB gets to step `value` within `within`.
    fn reaches(&self, value: u32, within: Duration) -> bool {
        let deadline = Instant::now() + within;
        while self.word(Self::REACHED).load(Ordering::Acquire) != value {
            if Instant::now() > deadline {
                return false;
            }
            std::hint::spin_loop();
        }
        true
    }
}

/// One submission's commands, encoded as the encoder encodes a title's.
struct Commands {
    consts: DeviceConstants,
    words: Vec<u32>,
}

impl Commands {
    fn new() -> Self {
        let consts = DeviceConstants {
            host: HostGeneration::Gfx115,
            shader_engines: 2,
            null_pixel_program: 0,
            graphics_tmpring_size: 0,
            gds: 0,
            restore_slot: 0,
            display_slots: 0,
            interrupts: 0,
            breadcrumbs: 0,
            context_ops: Default::default(),
            reset_registers: Box::default(),
        };
        Self { consts, words: Vec::new() }
    }

    fn op(&mut self, op: &Op<'_>) -> Outcome<&mut Self> {
        let packets = HostPackets::new(&self.consts);
        let start = self.words.len();
        self.words.resize(start + packets.size(op, Engine::Graphics)? as usize, 0);
        packets.write(op, Engine::Graphics, &mut self.words[start..])?;
        Ok(self)
    }

    /// The dword at `source` to `destination`, both through GL2.
    fn copy(&mut self, source: u64, destination: u64) -> Outcome<&mut Self> {
        self.copy_with(source, destination, true)
    }

    fn copy_with(&mut self, source: u64, destination: u64, confirm: bool) -> Outcome<&mut Self> {
        self.op(&Op::CopyData {
            src: COPY_DATA::enums::src_sel::TC_L2,
            dst: COPY_DATA::enums::dst_sel::TC_L2,
            pfp: false,
            source,
            destination,
            item64: false,
            confirm,
            abi_control: 0,
        })
    }

    /// The GPU clock counter (64 bits) to `destination`.
    fn clock(&mut self, destination: u64) -> Outcome<&mut Self> {
        self.op(&Op::CopyData {
            // The title's select for the GPU clock count (the ME's `src_sel` 9).
            src: 9,
            dst: COPY_DATA::enums::dst_sel::TC_L2,
            pfp: false,
            source: 0,
            destination,
            item64: true,
            confirm: true,
            abi_control: 0,
        })
    }

    /// `value` to `address` through GL2.
    fn write(&mut self, address: u64, value: u32) -> Outcome<&mut Self> {
        self.write_with_policy(address, value, 0)
    }

    fn write_with_policy(&mut self, address: u64, value: u32, cache_policy: u32) -> Outcome<&mut Self> {
        self.op(&Op::WriteData {
            dst: WRITE_DATA::enums::dst_sel::MEMORY,
            pfp: false,
            address,
            values: &[value],
            increment: true,
            confirm: true,
            abi_control: cache_policy << 25,
        })
    }

    /// Tells the CPU the IB got to `step`.
    fn reach(&mut self, mailbox: &Mailbox, step: u32) -> Outcome<&mut Self> {
        self.write(mailbox.address(Mailbox::REACHED), step)
    }

    /// Waits in the IB, on the PFP so nothing behind it starts, until the CPU signals.
    fn wait_for_cpu(&mut self, mailbox: &Mailbox) -> Outcome<&mut Self> {
        self.op(&Op::Wait {
            bits64: false,
            function: WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
            pfp: true,
            address: mailbox.address(Mailbox::SIGNAL),
            reference: 1,
            mask: u64::from(u32::MAX),
            poll: 10,
            abi_control: 0,
        })
    }

    /// A title's wait on the micro engine until the dword at `address` is `value`, as the encoder
    /// records it: its polls allocate no GL2 line (D103).
    fn wait_label(&mut self, address: u64, value: u32) -> Outcome<&mut Self> {
        self.op(&Op::Wait {
            bits64: false,
            function: WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
            pfp: false,
            address,
            reference: u64::from(value),
            mask: u64::from(u32::MAX),
            poll: 10,
            abi_control: 0,
        })
    }

    /// A global GL2 operation (ACQUIRE_MEM with these GCR bits).
    fn gl2(&mut self, gcr_cntl: u32) -> Outcome<&mut Self> {
        let mut stream = PacketStream::new();
        stream.acquire_mem_global(gcr_cntl)?;
        self.words.extend_from_slice(stream.words());
        Ok(self)
    }
}

/// The device and the mailbox the cases talk through.
struct Probe {
    device: Device,
    mailbox: Mailbox,
}

impl Probe {
    /// Submits `commands` holding `held`, runs `cpu` while the IB runs, then lets any wait go and
    /// waits for the submission.
    fn run<T>(&mut self, commands: &Commands, held: &[&Buffer], cpu: impl FnOnce(&Mailbox, &mut Device) -> Outcome<T>) -> Outcome<T> {
        self.mailbox.reset();
        let mut targets = held.to_vec();
        targets.push(&self.mailbox.buffer);
        let serial = match self.device.submit_host(&commands.words, &targets) {
            Ok(serial) => serial,
            Err(error) => {
                self.mailbox.signal();
                return Err(error.into());
            }
        };
        let result = cpu(&self.mailbox, &mut self.device);
        self.mailbox.signal();
        let deadline = Instant::now() + TIMEOUT;
        while self.device.poll() < serial {
            if Instant::now() > deadline {
                return Err("the submission did not finish".into());
            }
            std::thread::yield_now();
        }
        result
    }

    /// A: the GPU reads a dword (GL2 now holds its line clean), the CPU rewrites it, the GPU reads
    /// it again without and then with a GL2 invalidate. Returns the three reads.
    fn cpu_write_over_clean_line(&mut self, subject: &Subject<'_>, offset: u64) -> Outcome<[u32; 3]> {
        subject.store(offset, 1);
        let mut commands = Commands::new();
        let (address, mailbox) = (subject.gpu + offset, &self.mailbox);
        commands.copy(address, mailbox.out(0))?.reach(mailbox, 1)?.wait_for_cpu(mailbox)?;
        commands.copy(address, mailbox.out(1))?.gl2(gcr::GL2_INV)?.copy(address, mailbox.out(2))?;
        self.run(&commands, &subject.held, |mailbox, _| {
            mailbox.reached(1)?;
            subject.store(offset, 2);
            Ok(())
        })?;
        Ok([0, 1, 2].map(|index| self.mailbox.observed(index)))
    }

    /// B: the GPU writes a dword; the CPU reads it before and after a GL2 write-back.
    fn gpu_write_seen_by_cpu(&mut self, subject: &Subject<'_>, offset: u64) -> Outcome<[u32; 2]> {
        subject.store(offset, 7);
        let mut commands = Commands::new();
        let mailbox = &self.mailbox;
        commands.write(subject.gpu + offset, 3)?.reach(mailbox, 1)?.wait_for_cpu(mailbox)?;
        commands.gl2(gcr::GL2_WB)?.reach(mailbox, 2)?;
        self.run(&commands, &subject.held, |mailbox, _| {
            mailbox.reached(1)?;
            let before = subject.load(offset);
            mailbox.signal();
            mailbox.reached(2)?;
            Ok([before, subject.load(offset)])
        })
    }

    /// E: the GPU writes the first dword of a line, the CPU the second while GL2 holds the line
    /// dirty; after the write-back the CPU reads both. A whole-line write-back loses the CPU's.
    fn shared_line(&mut self, subject: &Subject<'_>, offset: u64) -> Outcome<[u32; 2]> {
        subject.store(offset, 0);
        subject.store(offset + 4, 0);
        let mut commands = Commands::new();
        let mailbox = &self.mailbox;
        commands.write(subject.gpu + offset, 0x11)?.reach(mailbox, 1)?.wait_for_cpu(mailbox)?;
        commands.gl2(gcr::GL2_WB)?;
        self.run(&commands, &subject.held, |mailbox, _| {
            mailbox.reached(1)?;
            subject.store(offset + 4, 0x22);
            Ok(())
        })?;
        Ok([subject.load(offset), subject.load(offset + 4)])
    }

    /// T: back-to-back CP reads of one dword, in GPU clock ticks per read. After the first, a
    /// cached mtype hits GL2 and an uncached one goes to memory every time.
    fn read_cost(&mut self, subject: &Subject<'_>, offset: u64) -> Outcome<f64> {
        const READS: u32 = 256;
        let mut commands = Commands::new();
        let mailbox = &self.mailbox;
        commands.copy(subject.gpu + offset, mailbox.out(40))?.clock(mailbox.out(32))?;
        for _ in 0..READS {
            commands.copy_with(subject.gpu + offset, mailbox.out(40), false)?;
        }
        commands.clock(mailbox.out(34))?;
        self.run(&commands, &subject.held, |_, _| Ok(()))?;
        let ticks = self.mailbox.observed64(34).wrapping_sub(self.mailbox.observed64(32));
        Ok(ticks as f64 / f64::from(READS))
    }

    fn report(&mut self, subject: &Subject<'_>) -> Outcome<Probed> {
        let a = self.cpu_write_over_clean_line(subject, 0)?;
        let b = self.gpu_write_seen_by_cpu(subject, 256)?;
        let e = self.shared_line(subject, 512)?;
        let ticks = self.read_cost(subject, 768)?;
        println!(
            "{}: A GPU read {}, CPU writes 2, read without invalidate {}, after GL2_INV {} | B GPU writes 3, CPU reads {} before GL2_WB, {} after | E GPU dword {:#x}, CPU dword {:#x} after the write-back | T {ticks:.1} ticks per read",
            subject.name, a[0], a[1], a[2], b[0], b[1], e[0], e[1]
        );
        Ok(Probed { a, b, e, ticks })
    }
}

/// What the cases saw on one subject.
struct Probed {
    a: [u32; 3],
    b: [u32; 2],
    e: [u32; 2],
    ticks: f64,
}

impl Probed {
    fn verdict(&self) -> String {
        let reads = if self.a[1] == 1 { "a CPU write leaves a clean GL2 line stale" } else { "the GPU reads a CPU write without an invalidate" };
        let writes = if self.b[0] == 7 { "GPU writes stay in GL2 until a write-back" } else { "the CPU reads GPU writes without a write-back" };
        let line = if self.e[1] == 0x22 { "a write-back keeps the CPU's dword of a shared line" } else { "a write-back overwrites the CPU's dword of a shared line" };
        format!("{reads}; {writes}; {line}; {:.1} ticks per read", self.ticks)
    }
}

#[test]
#[ignore = "requires the mix GPU"]
fn gl2_cached_guest_memory_follows_the_ps5_rules() -> Outcome<()> {
    let section = Section::new(BYTES).map();
    let mut device = Device::open()?;
    let guest = va::GUEST_WINDOW_BASE;
    let mut window = device.reserve_guest_window(guest, va::GUEST_END)?;
    window.reserve_mirror(&mut device)?;
    // SAFETY: `section` is declared first, so it outlives the window and its backing.
    unsafe { window.import_backing(&mut device, 1, guest, BYTES, section.pointer(), ImportCache::Cached)? };
    let data = device.allocate_kind(BYTES as usize, MemoryKind::Data)?;
    let noncoherent = HostImport::new(&mut device, 0, ImportCache::Noncoherent)?;
    let coherent = HostImport::new(&mut device, 1, ImportCache::Coherent)?;
    let bypass = HostImport::new(&mut device, 2, ImportCache::Bypass)?;
    let mailbox = Mailbox::new(&mut device)?;
    let mut probe = Probe { device, mailbox };

    let backing = window.backing(1).expect("imported above");
    let import = Subject { name: "guest import", gpu: guest, cpu: section.pointer(), held: vec![backing] };
    let control = Subject { name: "Data control", gpu: data.address(), cpu: data.mapping().expect("Data memory is mapped").0, held: vec![&data] };
    let others = [noncoherent.subject("noncoherent import"), coherent.subject("coherent import"), bypass.subject("bypass import")];
    let control_seen = probe.report(&control)?;
    let seen = probe.report(&import)?;
    let others_seen = others.iter().map(|subject| probe.report(subject)).collect::<Outcome<Vec<_>>>()?;
    let (a, b, e) = (seen.a, seen.b, seen.e);

    // C: one import, two windows. Writes through either are read through the other with no
    // cache operation between, then the write-back reaches the guest pages.
    let mirror = va::mirror(guest);
    let mut commands = Commands::new();
    let mailbox = &probe.mailbox;
    commands.write(guest + 1024, 4)?.copy(mirror + 1024, mailbox.out(3))?;
    commands.write(mirror + 1088, 5)?.copy(guest + 1088, mailbox.out(4))?;
    commands.gl2(gcr::GL2_WB)?;
    probe.run(&commands, &import.held, |_, _| Ok(()))?;
    let crossed = (probe.mailbox.observed(3), probe.mailbox.observed(4));
    let landed = (import.load(1024), import.load(1088));
    println!("guest import: C guest write read through the mirror {}, mirror write read through the guest window {}; the CPU then reads {landed:?}", crossed.0, crossed.1);

    println!("Data control: {}", control_seen.verdict());
    println!("guest import (default mtype): {}", seen.verdict());
    for (subject, seen) in others.iter().zip(&others_seen) {
        println!("{}: {}", subject.name, seen.verdict());
    }

    assert_eq!(a[0], 1, "the GPU reads the CPU's first value");
    assert_eq!(a[2], 2, "after a GL2 invalidate the GPU reads the CPU's write");
    assert_eq!(b[1], 3, "after a GL2 write-back the CPU reads the GPU's write");
    assert_eq!(crossed, (4, 5), "both windows of one import share GL2");
    assert_eq!(landed, (4, 5), "the write-back reaches the guest pages from either window");
    assert_eq!(e[0], 0x11, "the write-back reaches memory");
    drop(probe);
    drop(window);
    Ok(())
}

/// E-ibfetch: `HostQueue`'s stub IB CHAINs into a one-packet "title buffer" (a WRITE_DATA of the
/// case's number to the mailbox), on the graphics queue and a guest compute queue. The first run
/// (ibf-1121a) hung the MEC at case 2 with the chain as the stub's first packet; the stub now ends
/// with it. Driver command memory runs first as the control, then a cached and a bypass guest
/// import and the bypass pages bound again elsewhere, each at a granule-aligned start and at the
/// off-granule start TBDR's buffers have.
/// Stops at the first case whose packet does not run: the GPU then hangs on it.
#[test]
#[ignore = "requires the mix GPU"]
fn title_command_buffers_run_from_guest_imports() -> Outcome<()> {
    let cached = Section::new(BYTES).map();
    let bypass = Section::new(BYTES).map();
    let mut device = Device::open()?;
    device.open_guest_compute_queue(1)?;
    let guest = va::GUEST_WINDOW_BASE;
    let mut window = device.reserve_guest_window(guest, va::GUEST_END)?;
    window.reserve_mirror(&mut device)?;
    // SAFETY: both sections are declared before the window, so they outlive it and its backings.
    unsafe {
        window.import_backing(&mut device, 1, guest, BYTES, cached.pointer(), ImportCache::Cached)?;
        window.import_backing(&mut device, 2, guest + BYTES, BYTES, bypass.pointer(), ImportCache::Bypass)?;
    }
    // Residency maps a later binding of the same pages at another guest address as an alias of
    // the existing backing, from a page offset.
    const ALIAS_OFFSET: u64 = va::GUEST_PAGE_BYTES;
    window.bind_backing(&mut device, guest + 2 * BYTES, BYTES - ALIAS_OFFSET, 2, ALIAS_OFFSET)?;
    let driver = device.allocate_kind(BYTES as usize, MemoryKind::Commands)?;
    let mailbox = Mailbox::new(&mut device)?;
    let subjects = [
        Subject { name: "driver command memory", gpu: driver.address(), cpu: driver.mapping().expect("command memory is mapped").0, held: vec![&driver] },
        Subject { name: "cached guest import", gpu: guest, cpu: cached.pointer(), held: vec![window.backing(1).expect("imported above")] },
        Subject { name: "bypass guest import", gpu: guest + BYTES, cpu: bypass.pointer(), held: vec![window.backing(2).expect("imported above")] },
        Subject {
            name: "bypass guest import bound again from a page offset",
            gpu: guest + 2 * BYTES,
            // SAFETY: inside the section.
            cpu: unsafe { bypass.pointer().add(ALIAS_OFFSET as usize) },
            held: vec![window.backing(2).expect("imported above")],
        },
    ];
    let consts = Commands::new().consts;
    let packets = HostPackets::new(&consts);
    // A fresh compute queue may take a while to be scheduled; still well under the 2 s TDR.
    let patience = Duration::from_millis(1500);
    let mut case: u32 = 0;
    for subject in &subjects {
        for start in [0x800, 0x828] {
            for (queue, engine) in [(QueueKind::Graphics, Engine::Graphics), (QueueKind::ComputeQueue(1), Engine::Compute)] {
                case += 1;
                mailbox.reset();
                let write = Op::WriteData {
                    dst: WRITE_DATA::enums::dst_sel::MEMORY,
                    pfp: false,
                    address: mailbox.address(Mailbox::REACHED),
                    values: &[case],
                    increment: true,
                    confirm: true,
                    abi_control: 0,
                };
                let mut title = vec![0; packets.size(&write, engine)? as usize];
                packets.write(&write, engine, &mut title)?;
                for (index, word) in title.iter().enumerate() {
                    subject.store(start + index as u64 * 4, *word);
                }
                // The production stub IB, as HostDevice builds it.
                let mut host = HostQueue::new(if queue == QueueKind::Graphics { Queue::Graphics } else { Queue::ComputeQueue(1) }, BatchPolicy::STANDARD);
                host.submit(Stub { address: subject.gpu + start, dwords: title.len() as u32 }, Instant::now());
                let stubs = host.images(&packets)?;
                let mut held = subject.held.clone();
                held.push(&mailbox.buffer);
                let targets = device.share_targets(&held)?;
                let serial = device.queue_images(queue, &stubs, &targets)?;
                let deadline = Instant::now() + patience;
                let mut ran = false;
                let mut finished = false;
                while !(ran && finished) && Instant::now() < deadline {
                    device.poll();
                    ran = mailbox.word(Mailbox::REACHED).load(Ordering::Acquire) == case;
                    finished = device.completed_on(queue) >= serial;
                    std::thread::yield_now();
                }
                println!(
                    "E-ibfetch {case}: {} at +0x{start:x}, {queue:?}: the title buffer's packet {}, the submission {}",
                    subject.name,
                    if ran { "ran" } else { "did not run" },
                    if finished { "finished" } else { "did not finish" }
                );
                if !ran || !finished {
                    return Err(format!("E-ibfetch stopped at case {case}: the CP did not run a buffer in {}", subject.name).into());
                }
            }
        }
    }
    drop(subjects);
    drop(window);
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU"]
fn bypass_write_and_apr_rinse_on_cached_guest_memory() -> Outcome<()> {
    const SDK_BYPASS: u32 = 3;
    const LABEL: u64 = 0;
    const STREAMED: u64 = 256;
    let mut device = Device::open()?;
    let mut warm = WarmQueues::open(&mut device)?;
    let import = HostImport::new(&mut device, 0, ImportCache::Cached)?;
    let mailbox = Mailbox::new(&mut device)?;
    let mut probe = Probe { device, mailbox };
    let subject = import.subject("cached guest import");
    assert_eq!(probe.cpu_write_over_clean_line(&subject, 512)?, [1, 1, 2], "the import must hold a clean GL2 line");

    subject.store(LABEL, 7);
    let mut bypass = Commands::new();
    let (address, mailbox) = (subject.gpu + LABEL, &probe.mailbox);
    bypass.copy(address, mailbox.out(0))?
        .write_with_policy(address, 3, SDK_BYPASS)?
        .reach(mailbox, 1)?.wait_for_cpu(mailbox)?
        .copy(address, mailbox.out(1))?;
    let cpu_label = probe.run(&bypass, &subject.held, |mailbox, _| {
        mailbox.reached(1)?;
        Ok(subject.load(LABEL))
    })?;
    let before = probe.mailbox.observed(0);
    let after = probe.mailbox.observed(1);
    println!("WRITE_DATA kBypass: GPU read {before}, CPU read {cpu_label} during the IB, GPU then read {after}");
    assert_eq!((before, cpu_label, after), (7, 3, 3));

    warm.keep_alive(&mut probe.device, Instant::now())?;
    subject.store(STREAMED, 1);
    let mut graphics = Commands::new();
    let (address, mailbox) = (subject.gpu + STREAMED, &probe.mailbox);
    graphics.copy(address, mailbox.out(0))?.reach(mailbox, 1)?.wait_for_cpu(mailbox)?
        .copy(address, mailbox.out(1))?;
    // This executable has no AnyPS5 APR module. Run the production rinse submission on the
    // same warm Driver queue and hold the graphics wait until its fence retires.
    let rinse_time = probe.run(&graphics, &subject.held, |mailbox, device| {
        let deadline = Instant::now() + TIMEOUT;
        mailbox.reached(1)?;
        subject.store(STREAMED, 2);
        let started = Instant::now();
        let serial = HostDevice::queue_rinse(device)?;
        while device.completed_on(QueueKind::Driver) < serial {
            device.poll();
            if Instant::now() >= deadline {
                return Err("the Driver queue did not retire the cache rinse while graphics waited".into());
            }
            std::thread::yield_now();
        }
        Ok(started.elapsed())
    })?;
    let (before, after) = (probe.mailbox.observed(0), probe.mailbox.observed(1));
    println!("APR rinse: Driver queue retired in {rinse_time:?}, graphics read {before} then {after}");
    assert_eq!((before, after), (1, 2));
    Ok(())
}

/// What the IB does with the label's line before the wait under test.
enum Before {
    Nothing,
    NoallocWait,
    CachedRead,
}

/// D103: a title's wait polls with kNoalloc. On a GL2-cached guest import it sees a label the CPU
/// writes while it polls, and leaves no line behind; a clean line an earlier cached read left
/// keeps it on the old value until GL2 is invalidated. A wait that does not see the write is let
/// go by a cache rinse on the Driver queue, well before the GPU timeout.
#[test]
#[ignore = "requires the mix GPU"]
fn a_noalloc_wait_on_cached_guest_memory_sees_cpu_writes() -> Outcome<()> {
    const SEEN: Duration = Duration::from_millis(100);
    let mut device = Device::open()?;
    let mut warm = WarmQueues::open(&mut device)?;
    let import = HostImport::new(&mut device, 0, ImportCache::Cached)?;
    let mailbox = Mailbox::new(&mut device)?;
    let mut probe = Probe { device, mailbox };
    let subject = import.subject("cached guest import");
    let mut seen = Vec::new();
    for (case, label, before) in [
        ("GL2 holds no line of the label", 0, Before::Nothing),
        ("after a kNoalloc wait on it", 256, Before::NoallocWait),
        ("after a cached read of it", 512, Before::CachedRead),
    ] {
        warm.keep_alive(&mut probe.device, Instant::now())?;
        subject.store(label, 1);
        let mut commands = Commands::new();
        let (address, mailbox) = (subject.gpu + label, &probe.mailbox);
        match before {
            Before::Nothing => {}
            Before::NoallocWait => {
                commands.wait_label(address, 1)?;
            }
            Before::CachedRead => {
                commands.copy(address, mailbox.out(0))?;
            }
        }
        commands.reach(mailbox, 1)?.wait_label(address, 2)?.reach(mailbox, 2)?;
        let without_invalidate = probe.run(&commands, &subject.held, |mailbox, device| {
            mailbox.reached(1)?;
            subject.store(label, 2);
            let seen = mailbox.reaches(2, SEEN);
            if !seen {
                // After the invalidate the wait's next poll reads memory.
                let serial = HostDevice::queue_rinse(device)?;
                let deadline = Instant::now() + TIMEOUT;
                while device.completed_on(QueueKind::Driver) < serial {
                    device.poll();
                    if Instant::now() >= deadline {
                        return Err("the Driver queue did not retire the cache rinse while graphics waited".into());
                    }
                    std::thread::yield_now();
                }
                mailbox.reached(2)?;
            }
            Ok(seen)
        })?;
        println!("kNoalloc wait, {case}: the CPU's write is {} without an invalidate", if without_invalidate { "seen" } else { "not seen" });
        seen.push(without_invalidate);
    }
    assert!(seen[0], "a kNoalloc wait reads memory while GL2 holds no line of the label");
    assert!(seen[1], "a kNoalloc wait leaves no line behind");
    Ok(())
}
