//! HostPackets submissions and CPU-visible labels on the mix GPU.

use agcdrv::agc::cmd::{packets::HostPackets, DeviceConstants, HostGeneration};
use agcdrv::agc::target::{Op, Queue as Engine, ReleaseData};
use agcdrv::amd::defs::cp_gfx11::{meg::RELEASE_MEM, pfp::WRITE_DATA};
use agcdrv::backend::wddm::{Buffer, Device, MemoryKind, SubmitLayout};
use agcdrv::gpu::packets::event::BOTTOM_OF_PIPE_TS;
use agcdrv::residency::{Queue, Submission};
use std::error::Error;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::thread::{Scope, ScopedJoinHandle};
use std::time::{Duration, Instant};

pub type Outcome<T> = Result<T, Box<dyn Error + Send + Sync>>;
pub const TIMEOUT: Duration = Duration::from_millis(400);

pub struct Gpu {
    pub device: Device,
    pub consts: DeviceConstants,
}

impl Gpu {
    pub fn open() -> Outcome<Self> {
        // The WDDM backend opens the gfx1151 profile measured on mix.
        let device = Device::open()?;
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
            context_ops: std::array::from_fn(|_| Box::default()),
            reset_registers: Box::default(),
        };
        Ok(Self { device, consts })
    }

    pub fn encode(&self, engine: Engine, ops: &[Op<'_>]) -> Outcome<Vec<u32>> {
        Self::encode_with(HostPackets::new(&self.consts), engine, ops)
    }

    pub fn encode_with(
        packets: HostPackets<'_>,
        engine: Engine,
        ops: &[Op<'_>],
    ) -> Outcome<Vec<u32>> {
        let mut words = Vec::new();
        for op in ops {
            let start = words.len();
            words.resize(start + packets.size(op, engine)? as usize, 0);
            packets.write(op, engine, &mut words[start..])?;
        }
        Ok(words)
    }

    /// Each call queues a separate kernel submission and keeps its target buffers live.
    pub fn submit(
        &mut self,
        queue: Queue,
        words: &[u32],
        targets: &[&Buffer],
    ) -> Outcome<Submission> {
        let serial =
            self.device
                .queue_host_on(queue.into(), words, targets, SubmitLayout::Single)?;
        Ok(Submission { queue, serial })
    }

    /// A polling deadline leaves time to unblock a dependent GPU wait before the Windows TDR.
    pub fn wait(&mut self, batch: Submission, deadline: Instant) -> Outcome<()> {
        let kind = batch.queue.into();
        loop {
            self.device.poll();
            let completed = self.device.completed_on(kind);
            if completed >= batch.serial {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(
                    format!("{batch:?} did not retire (completed serial {completed})").into(),
                );
            }
            std::thread::yield_now();
        }
    }
}

/// Unblocks a GPU wait even if the submitting thread is stuck in a WDDM call.
pub struct WaitRecovery<'scope> {
    retired: Sender<()>,
    worker: ScopedJoinHandle<'scope, bool>,
}

impl<'scope> WaitRecovery<'scope> {
    pub fn arm<'env>(
        scope: &'scope Scope<'scope, 'env>,
        deadline: Instant,
        release: impl FnOnce() + Send + 'scope,
    ) -> Self {
        let (retired, done) = mpsc::channel();
        let worker = scope.spawn(move || {
            if done
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .is_ok()
            {
                return false;
            }
            release();
            true
        });
        Self { retired, worker }
    }

    /// Report whether the watchdog released the wait. Dropping the sender also covers early errors.
    pub fn finish(self, completed: bool) -> bool {
        if completed {
            let _ = self.retired.send(());
        }
        drop(self.retired);
        self.worker
            .join()
            .expect("GPU wait recovery thread panicked")
    }
}

/// GL2-bypassing memory that the CPU may observe while the GPU still uses it.
pub struct Readback(Buffer);

impl Readback {
    pub fn new(gpu: &mut Gpu, bytes: usize) -> Outcome<Self> {
        let mut buffer = gpu.device.allocate_kind(bytes, MemoryKind::Readback)?;
        buffer.fill(0)?;
        Ok(Self(buffer))
    }

    pub fn buffer(&self) -> &Buffer {
        &self.0
    }

    pub fn address(&self, offset: usize) -> u64 {
        self.0.address() + offset as u64
    }

    fn mapped(&self, offset: usize, width: usize) -> *mut u8 {
        let (base, bytes) = self.0.mapping().expect("readback is CPU-mapped");
        assert!(offset <= bytes && width <= bytes - offset);
        // SAFETY: the requested word lies in the live mapping.
        let cpu = unsafe { base.add(offset) };
        assert_eq!(cpu as usize % width, 0);
        cpu
    }

    pub fn word(&self, offset: usize) -> &AtomicU32 {
        // SAFETY: the word is aligned, live for the borrow, and accessed atomically by the CPU.
        unsafe { AtomicU32::from_ptr(self.mapped(offset, 4).cast()) }
    }

    pub fn quad(&self, offset: usize) -> &AtomicU64 {
        // SAFETY: as for word, at an 8-byte-aligned offset with no overlapping CPU accesses.
        unsafe { AtomicU64::from_ptr(self.mapped(offset, 8).cast()) }
    }

    pub fn observe(word: &AtomicU32, expected: u32, deadline: Instant) -> Outcome<Instant> {
        loop {
            let value = word.load(Ordering::Acquire);
            let now = Instant::now();
            if value == expected {
                return Ok(now);
            }
            if now >= deadline {
                return Err(format!("label stayed at {value:#x}, expected {expected:#x}").into());
            }
            std::hint::spin_loop();
        }
    }

    pub fn release(&self, offset: usize, value: u32, interrupt: u32) -> Op<'static> {
        Op::Release {
            event: BOTTOM_OF_PIPE_TS,
            gcr: 0,
            address: self.address(offset),
            data: ReleaseData::Value32(value),
            interrupt,
            context: 0,
            destination: RELEASE_MEM::enums::dst_sel::MEMORY_CONTROLLER,
            cache_policy: 0,
        }
    }

    pub fn write<'a>(&self, offset: usize, values: &'a [u32]) -> Op<'a> {
        Op::WriteData {
            dst: WRITE_DATA::enums::dst_sel::MEMORY,
            pfp: false,
            address: self.address(offset),
            values,
            increment: true,
            confirm: true,
            abi_control: 0,
        }
    }
}
