//! A graphics queue with the WP3 preamble and state, submitted through the real WDDM backend.

use agcdrv::agc::cmd::{packets::HostPackets, regs::RunWriter, DeviceConstants, HostGeneration};
use agcdrv::agc::defaults_data;
use agcdrv::agc::target::{Notice, Op, Queue};
use agcdrv::amd::defs::cp_gfx11::pfp::COPY_DATA as Copy;
use agcdrv::backend::wddm::{Buffer, Device, MemoryKind, QueueKind};
use agcdrv::gpu::agc::{
    arena::Range,
    queue::{restore::RestoreSlots, state::GraphicsStateBlock},
    shadow::ContextStateOp,
    Generation,
};
use agcdrv::gpu::packets::PacketStream;
use agcdrv::gpu::regs::HostRegister;
use agcdrv::gpu::state_block::{AttributeRing, StateBlockConfig};
use std::error::Error;
use std::time::{Duration, Instant};

pub type Outcome<T> = Result<T, Box<dyn Error>>;
pub const LIMIT: Duration = Duration::from_millis(1500);

pub struct Graphics {
    pub device: Device,
    pub state: GraphicsStateBlock,
    pub consts: DeviceConstants,
    shadow: Buffer,
    pub restore: Buffer,
    ring: Buffer,
}

impl Graphics {
    pub fn open() -> Outcome<Self> {
        let mut device = Device::open()?;
        let isa = agcdrv::gpu::target::host_target(device.identity());
        if isa != shader::TargetIsa::Gfx115 {
            return Err(format!("WP3 state tests require gfx11.5, found {isa:?}").into());
        }
        let generation = Generation::of(isa)?;
        let shadow = device.allocate_kind(
            GraphicsStateBlock::layout(generation).bytes as usize,
            MemoryKind::Device,
        )?;
        let restore = device.allocate_kind(RestoreSlots::BYTES, MemoryKind::Commands)?;
        let ring = device.allocate_attribute_ring()?;
        let config = StateBlockConfig::new(AttributeRing::new(ring.address)?);
        // SAFETY: the allocations are mapped, unused, and retained by the test queue.
        let state =
            unsafe { GraphicsStateBlock::new(generation, Self::range(&shadow)?, Self::range(&restore)?)? };
        let (context_ops, reset_registers) = DeviceConstants::shadow_sequences(state.shadow());
        let consts = DeviceConstants {
            host: HostGeneration::Gfx115,
            shader_engines: 2,
            // The register tests issue no draws. The draw test installs its own programs.
            null_pixel_program: 0,
            graphics_tmpring_size: 0,
            gds: 0,
            restore_slot: state.restore_slot().address(),
            display_slots: 0,
            interrupts: 0,
            breadcrumbs: 0,
            context_ops,
            reset_registers,
        };
        // SAFETY: the restore allocation is mapped and this queue has not used it.
        unsafe { state.restore_slot().initialize(&consts)? };
        let first = state.first_batch(&config, &consts, defaults_data::PUBLIC.len() - 1)?;
        let mut queue = Self {
            device,
            state,
            consts,
            shadow,
            restore,
            ring: ring.buffer,
        };
        let mut stream = PacketStream::new();
        stream.extend(&first);
        queue.submit(stream, &[])?;
        Ok(queue)
    }

    fn range(buffer: &Buffer) -> Outcome<Range> {
        let (cpu, bytes) = buffer.mapping().ok_or("state allocation has no CPU mapping")?;
        Ok(Range {
            cpu,
            gpu: buffer.address(),
            bytes,
        })
    }

    pub fn readback(&mut self, bytes: usize) -> Outcome<Buffer> {
        let mut buffer = self.device.allocate_kind(bytes, MemoryKind::Readback)?;
        buffer.fill(0)?;
        Ok(buffer)
    }

    /// Every call starts a distinct kernel submission. The preamble is an IB entry of its own; the
    /// main IB starts with the CP parameter replay (D85).
    pub fn submit(&mut self, stream: PacketStream, extra: &[&Buffer]) -> Outcome<()> {
        let mut main = PacketStream::new();
        main.extend(self.state.replay());
        main.extend(stream.words());
        let mut stream = main;
        stream.pad_to(8, 0);
        let mut buffers = vec![&self.shadow, &self.restore, &self.ring];
        buffers.extend_from_slice(extra);
        let targets = self.device.share_targets(&buffers)?;
        let serial = self.device.queue_images_after(
            QueueKind::Graphics,
            self.state.preamble(),
            &[stream.into_words()],
            &targets,
        )?;
        Self::wait(&mut self.device, serial)
    }

    /// One kernel submission of `images` (each padded) after `preamble` (none when empty), holding
    /// the queue's memory and `extra`.
    pub fn submit_images(&mut self, preamble: &[u32], images: Vec<PacketStream>, extra: &[&Buffer]) -> Outcome<()> {
        let mut buffers = vec![&self.shadow, &self.restore, &self.ring];
        buffers.extend_from_slice(extra);
        let targets = self.device.share_targets(&buffers)?;
        let images: Vec<Vec<u32>> = images
            .into_iter()
            .map(|mut image| {
                image.pad_to(8, 0);
                image.into_words()
            })
            .collect();
        let serial = self.device.queue_images_after(QueueKind::Graphics, preamble, &images, &targets)?;
        Self::wait(&mut self.device, serial)
    }

    pub fn wait(device: &mut Device, serial: u64) -> Outcome<()> {
        let started = Instant::now();
        while started.elapsed() < LIMIT {
            device.poll();
            if device.completed_on(QueueKind::Graphics) >= serial {
                return Ok(());
            }
            std::thread::yield_now();
        }
        Err(format!("graphics submission {serial} did not finish within {LIMIT:?}").into())
    }

    pub fn encode(&self, op: Op<'_>) -> Outcome<Vec<u32>> {
        let packets = HostPackets::new(&self.consts);
        let mut words = vec![0; packets.size(&op, Queue::Graphics)? as usize];
        packets.write(&op, Queue::Graphics, &mut words)?;
        Ok(words)
    }

    pub fn record(&self, stream: &mut PacketStream, op: Op<'_>) -> Outcome<()> {
        stream.extend(&self.encode(op)?);
        Ok(())
    }

    pub fn context_op(&self, stream: &mut PacketStream, operation: ContextStateOp) -> Outcome<()> {
        self.record(
            stream,
            Op::Notice(Notice::ContextState {
                operation: operation as u32,
                dwords: 0,
            }),
        )
    }

    pub fn reset(&self, stream: &mut PacketStream, operation: u32) -> Outcome<()> {
        self.record(stream, Op::Notice(Notice::ResetQueue { operation, state: 0 }))
    }

    pub fn read_flag(&self, stream: &mut PacketStream, address: u64) -> Outcome<()> {
        let flag = self
            .state
            .shadow()
            .pushed_address()
            .ok_or("missing pushed flag")?;
        let control = Copy::SRC_SEL.field.put(Copy::enums::src_sel::TC_L2)
            | Copy::DST_SEL.field.put(Copy::enums::dst_sel::TC_L2)
            | Copy::WR_CONFIRM.field.put(1);
        stream.raw_packet(
            Copy::OPCODE,
            0,
            &[
                control,
                flag as u32,
                (flag >> 32) as u32,
                address as u32,
                (address >> 32) as u32,
            ],
        )?;
        Ok(())
    }
}

/// A register that COPY_DATA can read, with its guest offset and host target given independently.
#[derive(Clone, Copy)]
pub struct Probe {
    pub guest_byte: u32,
    pub host: HostRegister,
}

impl Probe {
    pub fn set(self, stream: &mut PacketStream, writer: &RunWriter<'_>, value: u32) -> Outcome<()> {
        let mut words = [0; 3];
        writer.single(
            self.host.bank,
            self.guest_byte / 4 - self.host.bank.base(),
            value,
            &mut words,
        )?;
        stream.extend(&words);
        Ok(())
    }

    pub fn read(self, stream: &mut PacketStream, address: u64) -> Outcome<()> {
        let control = Copy::SRC_SEL.field.put(Copy::enums::src_sel::MEM_MAPPED_REGISTER)
            | Copy::DST_SEL.field.put(Copy::enums::dst_sel::TC_L2)
            | Copy::WR_CONFIRM.field.put(1);
        let source = self.host.bank.base() + self.host.dword;
        stream.raw_packet(
            Copy::OPCODE,
            0,
            &[control, source, 0, address as u32, (address >> 32) as u32],
        )?;
        Ok(())
    }
}

pub struct Words(Vec<u8>);

impl Words {
    /// Called after completion, when the GPU holds no CPU-dependent waits.
    pub fn of(buffer: &Buffer) -> Outcome<Self> {
        Ok(Self(buffer.read()?))
    }

    pub fn dword(&self, index: usize) -> u32 {
        u32::from_le_bytes(self.0[index * 4..][..4].try_into().unwrap())
    }

    pub fn row<const N: usize>(&self, row: usize) -> [u32; N] {
        std::array::from_fn(|i| self.dword(row * N + i))
    }
}
