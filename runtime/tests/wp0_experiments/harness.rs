//! What every experiment uses: the device, host PM4 built with the driver's own packet stream,
//! submissions with a CPU-side time limit, and the result memory.

use agcdrv as runtime;
use runtime::amd::defs::cp_gfx11::mec::INDIRECT_BUFFER as MecIb;
use runtime::amd::defs::cp_gfx11::pfp::{
    COPY_DATA as Copy, INDIRECT_BUFFER as Ib1, SET_PREDICATION as Predication, WRITE_DATA as Write,
};
use runtime::amd::defs::pkt3;
use runtime::backend::platform::{Buffer, Device, MemoryKind, QueueKind, SubmitLayout};
use runtime::gpu::agc::arena::Range;
use runtime::gpu::agc::shadow::RegisterShadow;
use runtime::gpu::agc::Generation;
use runtime::gpu::packets::PacketStream;
use runtime::ir::RegisterBank;
use std::error::Error;
use std::time::{Duration, Instant};

pub type Outcome<T> = Result<T, Box<dyn Error>>;

/// How long the CPU waits for one submission: a hang shows up long before the OS GPU timeout.
pub const LIMIT: Duration = Duration::from_millis(1500);

/// The CP timestamp clock of the gfx11.5 APU (`COPY_DATA` source 9 counts at 100 MHz).
pub const TICK_NS: f64 = 10.0;

/// A register by its dword offset in the whole register space (byte offset / 4).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Register(pub u32);

impl Register {
    pub fn bank(self) -> RegisterBank {
        match self.0 {
            0x2C00..0x3000 => RegisterBank::Shader,
            0xA000..0xC000 => RegisterBank::Context,
            _ => RegisterBank::UserConfig,
        }
    }

    /// The dword inside its bank, as SET_*_REG takes it.
    pub fn in_bank(self) -> u32 {
        self.0 - self.bank().base()
    }

    pub fn offset(self, by: u32) -> Self {
        Self(self.0 + by)
    }
}

/// PKT3_PREDICATE (header bit 0): the packet runs only while the SET_PREDICATION predicate passes.
pub const PREDICATED: u32 = 1;

/// Which CP engine of the graphics queue executes a WRITE_DATA.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Engine {
    Me,
    Pfp,
}

/// Host PM4 for one IB.
pub struct Ib {
    pub stream: PacketStream,
}

impl Ib {
    pub fn graphics() -> Self {
        Self { stream: PacketStream::new() }
    }

    /// For a compute queue (MEC).
    pub fn compute() -> Self {
        Self { stream: PacketStream::new_compute() }
    }

    pub fn on(queue: QueueKind) -> Self {
        if queue == QueueKind::Graphics { Self::graphics() } else { Self::compute() }
    }

    /// The graphics queue without register shadowing, as the runtime's own submissions start.
    pub fn graphics_unshadowed() -> Outcome<Self> {
        let mut ib = Self::graphics();
        ib.stream.context_control_no_shadowing()?;
        Ok(ib)
    }

    pub fn set(&mut self, first: Register, values: &[u32]) -> Outcome<()> {
        Ok(self.stream.set_registers(first.bank(), first.in_bank(), values)?)
    }

    /// SET_*_REG with the predicate bit.
    pub fn set_predicated(&mut self, first: Register, values: &[u32]) -> Outcome<()> {
        let mut body = vec![first.in_bank()];
        body.extend_from_slice(values);
        Ok(self.stream.raw_packet(first.bank().set_opcode(), PREDICATED, &body)?)
    }

    pub fn timestamp(&mut self, address: u64) -> Outcome<()> {
        Ok(self.stream.copy_timestamp(address)?)
    }

    /// COPY_DATA of one register to memory, confirmed before the next packet.
    pub fn copy_register(&mut self, register: Register, address: u64) -> Outcome<()> {
        let mut packet = [0; Copy::WORDS as usize];
        Copy::SRC_SEL.set(&mut packet, Copy::enums::src_sel::MEM_MAPPED_REGISTER);
        Copy::DST_SEL.set(&mut packet, Copy::enums::dst_sel::TC_L2);
        Copy::WR_CONFIRM.set(&mut packet, 1);
        packet[2] = register.0;
        packet[4] = address as u32;
        packet[5] = (address >> 32) as u32;
        Ok(self.stream.raw_packet(Copy::OPCODE, 0, &packet[1..])?)
    }

    /// COPY_DATA of 32 bits from memory to one register (no shadowing: the CP shadows SET packets).
    pub fn copy_to_register(&mut self, address: u64, register: Register) -> Outcome<()> {
        let mut packet = [0; Copy::WORDS as usize];
        Copy::SRC_SEL.set(&mut packet, Copy::enums::src_sel::TC_L2);
        Copy::DST_SEL.set(&mut packet, Copy::enums::dst_sel::MEM_MAPPED_REGISTER);
        Copy::WR_CONFIRM.set(&mut packet, 1);
        packet[2] = address as u32;
        packet[3] = (address >> 32) as u32;
        packet[4] = register.0;
        Ok(self.stream.raw_packet(Copy::OPCODE, 0, &packet[1..])?)
    }

    /// COPY_DATA of 64 bits from memory to memory through GL2, confirmed.
    pub fn copy_memory64(&mut self, source: u64, destination: u64) -> Outcome<()> {
        let mut packet = [0; Copy::WORDS as usize];
        Copy::SRC_SEL.set(&mut packet, Copy::enums::src_sel::TC_L2);
        Copy::DST_SEL.set(&mut packet, Copy::enums::dst_sel::TC_L2);
        Copy::COUNT_SEL.set(&mut packet, 1);
        Copy::WR_CONFIRM.set(&mut packet, 1);
        packet[2] = source as u32;
        packet[3] = (source >> 32) as u32;
        packet[4] = destination as u32;
        packet[5] = (destination >> 32) as u32;
        Ok(self.stream.raw_packet(Copy::OPCODE, 0, &packet[1..])?)
    }

    /// COPY_DATA of an immediate 32-bit value to memory, confirmed.
    pub fn copy_immediate(&mut self, value: u32, address: u64, flags: u32) -> Outcome<()> {
        let mut packet = [0; Copy::WORDS as usize];
        Copy::SRC_SEL.set(&mut packet, Copy::enums::src_sel::IMMEDIATE_DATA);
        Copy::DST_SEL.set(&mut packet, Copy::enums::dst_sel::TC_L2);
        Copy::WR_CONFIRM.set(&mut packet, 1);
        packet[2] = value;
        packet[4] = address as u32;
        packet[5] = (address >> 32) as u32;
        Ok(self.stream.raw_packet(Copy::OPCODE, flags, &packet[1..])?)
    }

    /// WRITE_DATA to memory, confirmed.
    pub fn write(&mut self, address: u64, values: &[u32]) -> Outcome<()> {
        self.write_by(Engine::Me, address, values, 0)
    }

    /// WRITE_DATA to memory by `engine` (graphics only for the PFP), confirmed, with header
    /// `flags` ([`PREDICATED`]).
    pub fn write_by(&mut self, engine: Engine, address: u64, values: &[u32], flags: u32) -> Outcome<()> {
        let mut packet = vec![0; 4 + values.len()];
        Write::DST_SEL.set(&mut packet, Write::enums::dst_sel::MEMORY);
        Write::WR_CONFIRM.set(&mut packet, 1);
        if engine == Engine::Pfp {
            Write::ENGINE_SEL.set(&mut packet, Write::enums::engine_sel::PREFETCH_PARSER);
        }
        packet[2] = address as u32;
        packet[3] = (address >> 32) as u32;
        packet[4..].copy_from_slice(values);
        Ok(self.stream.raw_packet(Write::OPCODE, flags, &packet[1..])?)
    }

    /// NOP of `dwords` dwords in all, its body starting with `payload`.
    pub fn nop(&mut self, dwords: u32, payload: &[u32]) -> Outcome<()> {
        let mut body = vec![0; dwords as usize - 1];
        body[..payload.len()].copy_from_slice(payload);
        Ok(self.stream.raw_packet(pkt3::NOP, 0, &body)?)
    }

    /// The prefetch parser waits until the micro engine has caught up (graphics only).
    pub fn pfp_sync_me(&mut self) -> Outcome<()> {
        Ok(self.stream.raw_packet(pkt3::PFP_SYNC_ME, 0, &[0])?)
    }

    /// INDIRECT_BUFFER to `dwords` dwords at `target`: a call (IB2, graphics only) or a chain.
    /// Chains and every MEC IB are VALID, as radv writes them (`radv_amdgpu_cs_chain`).
    pub fn indirect(&mut self, target: u64, dwords: u32, chain: bool) -> Outcome<()> {
        let mut packet = [0; 4];
        packet[1] = target as u32;
        packet[2] = (target >> 32) as u32;
        Ib1::IB_SIZE.set(&mut packet, dwords);
        Ib1::CHAIN.set(&mut packet, u32::from(chain));
        if chain || self.stream.is_compute() {
            MecIb::VALID.set(&mut packet, 1);
        }
        Ok(self.stream.raw_packet(Ib1::OPCODE, 0, &packet[1..])?)
    }

    /// SET_PREDICATION as radv's Vulkan conditional rendering on gfx11: from here, packets with
    /// the predicate bit run only while the 32-bit value at `address` (16-byte aligned) is nonzero.
    pub fn predicate_nonzero(&mut self, address: u64) -> Outcome<()> {
        let mut packet = [0; 4];
        Predication::PRED_OP.set(&mut packet, Predication::enums::pred_op::VULKAN);
        Predication::PRED_BOOL.set(&mut packet, Predication::enums::pred_bool::DRAW_IF_VISIBLE_OR_NO_OVERFLOW);
        packet[2] = address as u32;
        packet[3] = (address >> 32) as u32;
        Ok(self.stream.raw_packet(Predication::OPCODE, 0, &packet[1..])?)
    }

    /// SET_PREDICATION clearing the predicate: every packet runs again.
    pub fn predicate_off(&mut self) -> Outcome<()> {
        Ok(self.stream.raw_packet(Predication::OPCODE, 0, &[0, 0, 0])?)
    }

    pub fn dwords(&self) -> usize {
        self.stream.words().len()
    }

    /// The IB's words, padded to a multiple of 8 dwords as the kernel requires of submitted IBs.
    pub fn finish(mut self) -> Vec<u32> {
        self.stream.pad_to(8, 0);
        self.stream.into_words()
    }
}

/// The device and result memory the experiments share.
pub struct Gpu {
    pub device: Device,
    pub generation: &'static Generation,
}

impl Gpu {
    pub fn open() -> Outcome<Self> {
        // The experiments also run on a kernel driver not yet in the verified list: they are how a
        // new driver release gets checked (mix moved to 32.0.32029.2010 on 2026-11-20).
        // SAFETY: set before any thread of the test reads the environment.
        unsafe { std::env::set_var("APS5_WDDM_UNVERIFIED_DRIVER", "1") };
        let device = Device::open()?;
        let generation = Generation::of(shader::TargetIsa::Gfx115)?;
        Ok(Self { device, generation })
    }

    pub fn memory(&mut self, bytes: usize, kind: MemoryKind) -> Outcome<Buffer> {
        let mut buffer = self.device.allocate_kind(bytes, kind)?;
        buffer.fill(0)?;
        Ok(buffer)
    }

    /// A register shadow block in memory of `kind` and the runtime's sequences for it.
    pub fn shadow(&mut self, kind: MemoryKind) -> Outcome<(Buffer, RegisterShadow)> {
        let layout = RegisterShadow::layout(self.generation);
        let buffer = self.device.allocate_kind(layout.bytes as usize, kind)?;
        let (cpu, bytes) = buffer.mapping().ok_or("the shadow block has no CPU mapping")?;
        let shadow = RegisterShadow::new(self.generation, Range { cpu, gpu: buffer.address(), bytes })?;
        Ok((buffer, shadow))
    }

    /// Submits one IB on `queue` and waits for it; `Ok(false)` if it did not finish in time.
    pub fn run(&mut self, queue: QueueKind, words: &[u32], targets: &[&Buffer]) -> Outcome<bool> {
        let serial = self.submit(queue, words, targets)?;
        Ok(self.finished(queue, serial))
    }

    /// Submits one IB on `queue` without waiting: its serial, for [`Self::finished`].
    pub fn submit(&mut self, queue: QueueKind, words: &[u32], targets: &[&Buffer]) -> Outcome<u64> {
        Ok(self.device.queue_host_on(queue, words, targets, SubmitLayout::Single)?)
    }

    /// Opens `queue` if it is a compute queue; false (with the reason printed) if it cannot be.
    pub fn has(&mut self, queue: QueueKind) -> bool {
        match queue {
            QueueKind::Compute => match self.device.open_compute_queue() {
                Ok(_) => true,
                Err(error) => {
                    println!("the compute queue does not open: {error}");
                    false
                }
            },
            _ => true,
        }
    }

    /// Submits several IBs as ONE kernel submission, after `preamble`, and waits for it.
    pub fn run_images(&mut self, queue: QueueKind, preamble: &[u32], images: &[Vec<u32>], targets: &[&Buffer]) -> Outcome<bool> {
        let set = self.device.share_targets(targets)?;
        let serial = self.device.queue_images_after(queue, preamble, images, &set)?;
        Ok(self.finished(queue, serial))
    }

    pub fn finished(&mut self, queue: QueueKind, serial: u64) -> bool {
        let started = Instant::now();
        loop {
            self.device.poll();
            if self.device.completed_on(queue) >= serial {
                return true;
            }
            if started.elapsed() > LIMIT {
                return false;
            }
            std::thread::yield_now();
        }
    }
}

/// A buffer's persistent CPU mapping, read and written while a submission still uses the buffer.
/// `Buffer::read` and `Buffer::write` first wait until no submission holds the buffer, which never
/// happens while the GPU waits for the CPU: E-rewind's first run (2026-11-20) polled its results
/// that way, never released the REWIND, and the graphics queue was reset (TDR).
pub struct Mapped {
    at: *mut u8,
    bytes: usize,
}

impl Mapped {
    pub fn of(buffer: &Buffer) -> Outcome<Self> {
        let (at, bytes) = buffer.mapping().ok_or("the buffer has no CPU mapping")?;
        Ok(Self { at, bytes })
    }

    pub fn u32(&self, offset: usize) -> u32 {
        assert!(offset % 4 == 0 && offset + 4 <= self.bytes);
        // SAFETY: inside the mapping, which lives as long as the buffer the caller keeps.
        unsafe { self.at.add(offset).cast::<u32>().read_volatile() }
    }

    /// Writes `words` at `offset`, then fences so that the GPU sees them before later stores.
    pub fn write(&self, offset: usize, words: &[u32]) {
        assert!(offset % 4 == 0 && offset + 4 * words.len() <= self.bytes);
        for (index, &word) in words.iter().enumerate() {
            // SAFETY: as in `u32`.
            unsafe { self.at.add(offset + 4 * index).cast::<u32>().write_volatile(word) };
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }
}

/// Little-endian words of a buffer.
pub struct Words(pub Vec<u8>);

impl Words {
    pub fn of(buffer: &Buffer) -> Outcome<Self> {
        Ok(Self(buffer.read()?))
    }

    pub fn u32(&self, offset: u64) -> u32 {
        u32::from_le_bytes(self.0[offset as usize..][..4].try_into().unwrap())
    }

    pub fn u64(&self, offset: u64) -> u64 {
        u64::from_le_bytes(self.0[offset as usize..][..8].try_into().unwrap())
    }
}
