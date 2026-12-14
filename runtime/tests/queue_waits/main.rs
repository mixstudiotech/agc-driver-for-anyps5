#![cfg(any(all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu")))]
//! A WAIT_REG_MEM in the middle of an IB, on a label that another queue or the CPU writes only
//! after the waiter got there: whether a waiting queue keeps the writer from running, whether
//! the register state set before the wait is still there after it, and whether a 64-bit wait
//! compares all 64 bits, for both the plain and preemptable wait forms.

use agcdrv as runtime;
use runtime::amd::defs::cp_gfx11::pfp::{COPY_DATA as Copy, WAIT_REG_MEM as Wait, WAIT_REG_MEM64 as Wait64, WRITE_DATA as Write};
use runtime::backend::platform::{Buffer, Device, MemoryKind, QueueKind, SubmitLayout};
use runtime::gpu::packets::PacketStream;
use runtime::ir::RegisterBank;
use std::time::{Duration, Instant};

#[cfg(all(windows, feature = "wddm"))]
mod first_use;

#[cfg(all(windows, feature = "wddm"))]
mod dispatch_first;

#[cfg(all(windows, feature = "wddm"))]
mod ib_capacity;

/// How long the waiters may take to reach their wait, and to finish once the label is written,
/// before the case counts as blocked and the CPU writes the label itself: together well under the
/// two-second TDR delay.
const REACH: Duration = Duration::from_millis(300);
const FINISH: Duration = Duration::from_millis(500);
/// Result words: 0 reached the wait, 1 passed it; registers read before the wait from `BEFORE`,
/// after it from `AFTER`.
const BEFORE: u64 = 0x100;
const AFTER: u64 = 0x200;

/// Registers a compute waiter sets before its wait and reads back on both sides of it.
const COMPUTE_REGISTERS: &[u32] = &[
    0x2E04, 0x2E07, 0x2E08, 0x2E09, 0x2E0C, 0x2E0D, 0x2E12, 0x2E13, 0x2E15, 0x2E18, 0x2E28, 0x2E40, 0x2E41, 0x2E42, 0x2E43,
    0x2E44, 0x2E45, 0x2E46, 0x2E47, 0x2E48, 0x2E49, 0x2E4A, 0x2E4B, 0x2E4C, 0x2E4D, 0x2E4E, 0x2E4F,
];
/// The same for a graphics waiter: SH (PS program and user data), context and uconfig registers.
/// VGT_PRIMITIVE_TYPE (0xC242) reads 0 through COPY_DATA, as VGT_INSTANCE_BASE_ID: no control.
const GRAPHICS_REGISTERS: &[u32] = &[0x2C08, 0x2C0C, 0x2C0D, 0x2C0E, 0x2C0F, 0xA00C, 0xA081, 0xA318, 0xC242];

#[derive(Clone, Copy, Debug)]
enum Writer {
    Cpu,
    Queue(QueueKind),
}

/// The wait under test and the label values around it.
#[derive(Clone, Copy, Debug)]
struct WaitKind {
    bits64: bool,
    preemptable: bool,
    /// PAL's compute form: `optimize_ace_offload_mode` (bit 31 of the poll dword) on the MEC. Only
    /// with the 32-bit wait: WAIT_REG_MEM64 with it faulted the device at 0x200_0000_0000 on the
    /// 8060S (run rust-qwait-1117b); PAL sets it in `BuildWaitRegMem64` but never calls that.
    offload: bool,
}

impl WaitKind {
    const PLAIN: Self = Self { bits64: false, preemptable: false, offload: false };
    const PREEMPTABLE: Self = Self { bits64: false, preemptable: true, offload: false };
    const PAL: Self = Self { bits64: false, preemptable: false, offload: true };
    const PLAIN64: Self = Self { bits64: true, preemptable: false, offload: false };
    const PREEMPTABLE64: Self = Self { bits64: true, preemptable: true, offload: false };

    /// The label before the write. For 64 bits its low dword alone already passes the comparison,
    /// so a wait that compares only the low dword does not wait.
    fn initial(self) -> u64 {
        if self.bits64 { 0xffff_ffff } else { 0 }
    }

    /// The label the writer writes.
    fn written(self) -> u64 {
        if self.bits64 { 1 << 32 } else { 1 }
    }

    fn name(self) -> String {
        format!("{}{}{}", if self.bits64 { "64-bit " } else { "" }, if self.preemptable { "WAIT_MEM_PREEMPTABLE" } else { "plain wait" },
            if self.offload { " + ACE offload (PAL)" } else { "" })
    }
}

/// Host PM4 for one queue.
struct Commands {
    stream: PacketStream,
}

impl Commands {
    fn new(queue: QueueKind) -> runtime::Result<Self> {
        if queue != QueueKind::Graphics {
            return Ok(Self { stream: PacketStream::new_compute() });
        }
        let mut stream = PacketStream::new();
        stream.context_control_no_shadowing()?;
        Ok(Self { stream })
    }

    fn registers(queue: QueueKind) -> &'static [u32] {
        if queue == QueueKind::Graphics { GRAPHICS_REGISTERS } else { COMPUTE_REGISTERS }
    }

    fn set(&mut self, register: u32, value: u32) -> runtime::Result<()> {
        let bank = match register {
            0x2C00..0x3000 => RegisterBank::Shader,
            0xA000..0xC000 => RegisterBank::Context,
            _ => RegisterBank::UserConfig,
        };
        self.stream.set_registers(bank, register - bank.base(), &[value])
    }

    fn write(&mut self, address: u64, values: &[u32]) -> runtime::Result<()> {
        let mut packet = vec![0; 4 + values.len()];
        Write::DST_SEL.set(&mut packet, Write::enums::dst_sel::MEMORY);
        Write::WR_CONFIRM.set(&mut packet, 1);
        packet[2] = address as u32;
        packet[3] = (address >> 32) as u32;
        packet[4..].copy_from_slice(values);
        self.stream.raw_packet(Write::OPCODE, 0, &packet[1..])
    }

    /// Waits until the label equals 1 (32 bits) or is at least 2^32 (64 bits). The ACE offload bit
    /// exists on the MEC only (PAL sets it there, never on the ME).
    fn wait(&mut self, address: u64, kind: WaitKind, compute: bool) -> runtime::Result<()> {
        let offload = if kind.offload && compute { 1 << 31 } else { 0 };
        if kind.bits64 {
            let mut packet = [0; Wait64::WORDS as usize];
            Wait64::FUNCTION.set(&mut packet, Wait64::enums::function::GREATER_THAN_OR_EQUAL_REFERENCE_VALUE);
            Wait64::MEM_SPACE.set(&mut packet, Wait64::enums::mem_space::MEMORY_SPACE);
            if kind.preemptable {
                Wait64::OPERATION.set(&mut packet, Wait64::enums::operation::WAIT_MEM_PREEMPTABLE);
            }
            let reference = kind.written();
            packet[2] = address as u32;
            packet[3] = (address >> 32) as u32;
            packet[4] = reference as u32;
            packet[5] = (reference >> 32) as u32;
            packet[6] = u32::MAX;
            packet[7] = u32::MAX;
            Wait64::POLL_INTERVAL.set(&mut packet, 10);
            packet[8] |= offload;
            return self.stream.raw_packet(Wait64::OPCODE, 0, &packet[1..]);
        }
        let mut packet = [0; Wait::WORDS as usize];
        Wait::FUNCTION.set(&mut packet, Wait::enums::function::EQUAL_TO_THE_REFERENCE_VALUE);
        Wait::MEM_SPACE.set(&mut packet, Wait::enums::mem_space::MEMORY_SPACE);
        if kind.preemptable {
            Wait::OPERATION.set(&mut packet, Wait::enums::operation::WAIT_MEM_PREEMPTABLE);
        }
        packet[2] = address as u32;
        packet[3] = (address >> 32) as u32;
        packet[4] = kind.written() as u32;
        packet[5] = u32::MAX;
        Wait::POLL_INTERVAL.set(&mut packet, 10);
        packet[6] |= offload;
        self.stream.raw_packet(Wait::OPCODE, 0, &packet[1..])
    }

    fn copy_register(&mut self, register: u32, address: u64) -> runtime::Result<()> {
        let mut packet = [0; Copy::WORDS as usize];
        Copy::SRC_SEL.set(&mut packet, Copy::enums::src_sel::MEM_MAPPED_REGISTER);
        Copy::DST_SEL.set(&mut packet, Copy::enums::dst_sel::TC_L2);
        Copy::WR_CONFIRM.set(&mut packet, 1);
        packet[2] = register;
        packet[4] = address as u32;
        packet[5] = (address >> 32) as u32;
        self.stream.raw_packet(Copy::OPCODE, 0, &packet[1..])
    }
}

/// The value waiter `waiter` sets in its `index`th register; a writer queue sets the complement.
fn value(waiter: usize, index: usize) -> u32 {
    0x5A00_0000 | (waiter as u32) << 16 | (index as u32) * 0x0101 + 1
}

fn word(buffer: &Buffer, offset: u64) -> runtime::Result<u32> {
    let (cpu, bytes) = buffer.mapping().ok_or_else(|| runtime::Error::invalid("unmapped readback"))?;
    let offset = offset as usize;
    assert!(offset % 4 == 0 && offset + 4 <= bytes);
    // SAFETY: the caller owns the live mapping and the dword is within it.
    Ok(unsafe { cpu.add(offset).cast::<u32>().read_volatile() })
}

fn finished(device: &mut Device, queues: &[(QueueKind, u64)], within: Duration) -> bool {
    let started = Instant::now();
    loop {
        device.poll();
        if queues.iter().all(|&(queue, serial)| device.completed_on(queue) >= serial) {
            return true;
        }
        if started.elapsed() > within {
            return false;
        }
        std::thread::yield_now();
    }
}

struct Verdict {
    blocked: bool,
    early: usize,
    lost: usize,
}

/// Queues on each of `waiters` an IB that sets registers, waits for the label, then reads the
/// registers back; once every waiter got to its wait, `writer` writes the label.
fn experiment(device: &mut Device, name: &str, waiters: &[QueueKind], writer: Writer, kind: WaitKind) -> Result<Verdict, Box<dyn std::error::Error>> {
    let mut label = device.allocate_kind(4096, MemoryKind::Readback)?;
    label.fill(0)?;
    label.write(0, &kind.initial().to_le_bytes())?;
    let mut slots = Vec::new();
    let (label_cpu, label_bytes) = label.mapping().ok_or("unmapped wait label")?;
    assert!(label_bytes >= 8);
    let release = || {
        // SAFETY: label owns the mapped allocation and the initial write precedes submission.
        unsafe {
            if kind.bits64 {
                label_cpu.cast::<u64>().write_volatile(kind.written());
            } else {
                label_cpu.cast::<u32>().write_volatile(kind.written() as u32);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    };
    // The label and result allocations outlive every submission that uses them.
    let mut submitted = Vec::new();
    for (index, &queue) in waiters.iter().enumerate() {
        let mut slot = device.allocate_kind(4096, MemoryKind::Readback)?;
        slot.fill(0)?;
        let registers = Commands::registers(queue);
        let mut commands = Commands::new(queue)?;
        for (k, &register) in registers.iter().enumerate() {
            commands.set(register, value(index, k))?;
        }
        for (k, &register) in registers.iter().enumerate() {
            commands.copy_register(register, slot.address() + BEFORE + 4 * k as u64)?;
        }
        commands.write(slot.address(), &[1])?;
        commands.wait(label.address(), kind, queue != QueueKind::Graphics)?;
        commands.write(slot.address() + 4, &[2])?;
        for (k, &register) in registers.iter().enumerate() {
            commands.copy_register(register, slot.address() + AFTER + 4 * k as u64)?;
        }
        submitted.push((queue, device.queue_host_on(queue, commands.stream.words(), &[], SubmitLayout::Single)?));
        slots.push(slot);
    }
    let started = Instant::now();
    let reached = loop {
        let count = slots.iter().map(|slot| word(slot, 0)).collect::<runtime::Result<Vec<_>>>()?.iter().filter(|&&w| w == 1).count();
        if count == slots.len() || started.elapsed() > REACH {
            break count;
        }
        std::thread::yield_now();
    };
    let reach_time = started.elapsed();
    std::thread::sleep(Duration::from_millis(20));
    // A waiter already past its wait did not wait for the label.
    let early = slots.iter().map(|slot| word(slot, 4)).collect::<runtime::Result<Vec<_>>>()?.iter().filter(|&&w| w == 2).count();
    let written = Instant::now();
    let value_words = [kind.written() as u32, (kind.written() >> 32) as u32];
    let value_words = if kind.bits64 { &value_words[..] } else { &value_words[..1] };
    match writer {
        Writer::Cpu => release(),
        Writer::Queue(queue) => {
            let mut commands = Commands::new(queue)?;
            for (k, &register) in Commands::registers(queue).iter().enumerate() {
                commands.set(register, !value(0, k))?;
            }
            commands.write(label.address(), value_words)?;
            submitted.push((queue, device.queue_host_on(queue, commands.stream.words(), &[], SubmitLayout::Single)?));
        }
    }
    let waiting: Vec<_> = submitted[..waiters.len()].to_vec();
    let done = finished(device, &waiting, FINISH);
    let finish_time = written.elapsed();
    if !done {
        release();
        if !finished(device, &submitted, FINISH) {
            // The GPU may still write these; never free them under it.
            std::mem::forget(label);
            std::mem::forget(slots);
            return Err(format!("{name}: the waiters did not finish even after the CPU wrote the label").into());
        }
    }
    if !finished(device, &submitted, FINISH) {
        std::mem::forget(label);
        std::mem::forget(slots);
        return Err(format!("{name}: the writer did not finish").into());
    }
    let mut lost = 0;
    let mut changes = Vec::new();
    for (index, (slot, &queue)) in slots.iter().zip(waiters).enumerate() {
        let bytes = slot.read()?;
        let at = |offset: u64| u32::from_le_bytes(bytes[offset as usize..][..4].try_into().unwrap());
        for (k, &register) in Commands::registers(queue).iter().enumerate() {
            let (before, after) = (at(BEFORE + 4 * k as u64), at(AFTER + 4 * k as u64));
            if before != after {
                lost += 1;
                changes.push(format!("w{index} 0x{register:x} {before:08x}->{after:08x}"));
            }
            if before == 0 && register != 0xC242 {
                changes.push(format!("w{index} 0x{register:x} read 0 before the wait"));
            }
        }
        if at(4) != 2 {
            changes.push(format!("w{index} did not mark the wait passed ({:x})", at(4)));
        }
    }
    let total: usize = waiters.iter().map(|&queue| Commands::registers(queue).len()).sum();
    println!(
        "{name} ({}): reached {reached}/{} in {reach_time:?}; {}{}; registers kept {}/{total}{}",
        kind.name(),
        waiters.len(),
        if early == 0 { String::new() } else { format!("{early} PASSED BEFORE THE WRITE; ") },
        if done { format!("finished {finish_time:?} after the write") } else { "BLOCKED, released by the CPU".to_string() },
        total - lost,
        if changes.is_empty() { String::new() } else { format!("; {}", changes.join(", ")) }
    );
    Ok(Verdict { blocked: !done, early, lost })
}

#[test]
#[ignore = "requires the dedicated AMD WDDM test machine and its GPU gate"]
fn a_wait_in_the_middle_of_an_ib_on_another_queue() -> Result<(), Box<dyn std::error::Error>> {
    let mut device = Device::open()?;
    device.open_compute_queue()?;
    device.open_driver_queue()?;
    for index in 1..=7 {
        device.open_guest_compute_queue(index)?;
    }
    #[cfg(target_os = "linux")]
    println!("the driver's queue has high priority: {}", device.driver_queue_is_high_priority());
    let one = [QueueKind::ComputeQueue(1)];
    let graphics = [QueueKind::Graphics];
    let many: Vec<QueueKind> = std::iter::once(QueueKind::Compute).chain((1..=7).map(QueueKind::ComputeQueue)).collect();
    let compute2 = Writer::Queue(QueueKind::ComputeQueue(2));
    let cases: [(&str, &[QueueKind], Writer, WaitKind); 21] = [
        ("compute waits, CPU writes", &one, Writer::Cpu, WaitKind::PLAIN),
        ("compute waits, CPU writes", &one, Writer::Cpu, WaitKind::PREEMPTABLE),
        ("compute waits, CPU writes", &one, Writer::Cpu, WaitKind::PAL),
        ("compute waits, compute writes", &one, compute2, WaitKind::PLAIN),
        ("compute waits, compute writes", &one, compute2, WaitKind::PREEMPTABLE),
        ("compute waits, compute writes", &one, compute2, WaitKind::PAL),
        ("compute waits, graphics writes", &one, Writer::Queue(QueueKind::Graphics), WaitKind::PAL),
        ("graphics waits, compute writes", &graphics, Writer::Queue(QueueKind::ComputeQueue(1)), WaitKind::PLAIN),
        ("graphics waits, CPU writes", &graphics, Writer::Cpu, WaitKind::PLAIN),
        ("8 compute queues wait, the driver's queue writes", &many, Writer::Queue(QueueKind::Driver), WaitKind::PLAIN),
        ("8 compute queues wait, the driver's queue writes", &many, Writer::Queue(QueueKind::Driver), WaitKind::PREEMPTABLE),
        ("8 compute queues wait, the driver's queue writes", &many, Writer::Queue(QueueKind::Driver), WaitKind::PAL),
        ("8 compute queues wait, graphics writes", &many, Writer::Queue(QueueKind::Graphics), WaitKind::PAL),
        ("compute waits, compute writes", &one, compute2, WaitKind::PLAIN64),
        ("compute waits, compute writes", &one, compute2, WaitKind::PREEMPTABLE64),
        ("compute waits, CPU writes", &one, Writer::Cpu, WaitKind::PLAIN64),
        ("compute waits, CPU writes", &one, Writer::Cpu, WaitKind::PREEMPTABLE64),
        ("graphics waits, compute writes", &graphics, Writer::Queue(QueueKind::ComputeQueue(1)), WaitKind::PLAIN64),
        ("graphics waits, CPU writes", &graphics, Writer::Cpu, WaitKind::PLAIN64),
        ("8 compute queues wait, the driver's queue writes", &many, Writer::Queue(QueueKind::Driver), WaitKind::PLAIN64),
        ("8 compute queues wait, graphics writes", &many, Writer::Queue(QueueKind::Graphics), WaitKind::PREEMPTABLE64),
    ];
    let mut failures = Vec::new();
    for (name, waiters, writer, kind) in cases {
        let verdict = experiment(&mut device, name, waiters, writer, kind)?;
        if verdict.blocked || verdict.early != 0 || verdict.lost != 0 {
            failures.push(format!("{name} ({}): blocked {}, passed before the write {}, registers changed {}", kind.name(), verdict.blocked, verdict.early, verdict.lost));
        }
    }
    println!("device state {:?}", device.device_state());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}
