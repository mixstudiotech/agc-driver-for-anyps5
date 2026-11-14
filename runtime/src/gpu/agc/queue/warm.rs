//! The hardware queues a graphics batch may wait for in its IB (D90, D91). While a graphics IB
//! waits, the OS scheduler on mix does not bring back a compute queue that has never run or has sat
//! idle for about a second, so the batch waits until the OS GPU timeout. Every hardware queue a
//! graphics batch can wait for therefore stays warm:
//! - a compute queue is opened and run before a guest queue is given it: the spare;
//! - a warm queue idle for [`KEEP_ALIVE`] gets an empty batch ([`Device::feed_warm`]); the device
//!   feeds them wherever it may block, as well as at each poll (B106);
//! - the display conversion's queue is one of them, because a graphics batch waiting for a display
//!   buffer to be FREE waits for a present that runs there.
//!
//! Guest compute queues take hardware queues in the order they first submit, one each.

pub use crate::backend::platform::KEEP_ALIVE;
use crate::backend::platform::{Device, ParkProgram, QueueKind};
use crate::gpu::agc::NOP_PAD;
use crate::residency::Queue;
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::time::Instant;

/// The guest compute queues and the warm hardware queues they run on.
pub struct WarmQueues {
    /// Hardware compute queues by guest queue, and guest queues by hardware queue.
    hardware: BTreeMap<Queue, Queue>,
    guests: BTreeMap<Queue, Queue>,
    /// The warm compute queue the next guest queue gets.
    spare: u8,
}

impl WarmQueues {
    /// The image of an empty batch: one IB granule of NOPs.
    const EMPTY: [u32; 8] = [NOP_PAD; 8];

    /// Opens the display conversion's queue and the first spare compute queue and runs an empty
    /// batch on each, before any guest work.
    pub fn open(device: &mut Device) -> Result<Self> {
        let targets = device.share_targets(&[])?;
        device.open_driver_queue()?;
        device.keep_warm(QueueKind::Driver, Instant::now())?;
        let mut queues = Self { hardware: BTreeMap::new(), guests: BTreeMap::new(), spare: 1 };
        queues.open_spare(device, 1)?;
        for kind in [QueueKind::Driver, QueueKind::ComputeQueue(1)] {
            let serial = device.queue_images(kind, &[Self::EMPTY.to_vec()], &targets)?;
            device.wait_on(kind, serial)?;
        }
        Ok(queues)
    }

    /// Opens hardware compute queue `index` as the spare. It gets its first empty batch at the next
    /// look at the warm queues, long before a guest queue can be given it after the current spare.
    fn open_spare(&mut self, device: &mut Device, index: u8) -> Result<()> {
        device.open_guest_compute_queue(index)?;
        self.spare = index;
        let idle = Instant::now().checked_sub(KEEP_ALIVE).unwrap_or_else(Instant::now);
        device.keep_warm(QueueKind::ComputeQueue(index), idle)
    }

    /// The hardware queue guest queue `guest` runs on: the graphics queue for graphics; for a
    /// compute queue, the spare the first time, and a new spare is opened.
    pub fn assign(&mut self, device: &mut Device, guest: Queue) -> Result<Queue> {
        if guest == Queue::Graphics {
            return Ok(Queue::Graphics);
        }
        if let Some(&hardware) = self.hardware.get(&guest) {
            return Ok(hardware);
        }
        let hardware = Queue::ComputeQueue(self.spare);
        let next = self.spare.checked_add(1).ok_or_else(|| Error::unsupported("no hardware compute queue is left"))?;
        self.open_spare(device, next)?;
        self.hardware.insert(guest, hardware);
        self.guests.insert(hardware, guest);
        Ok(hardware)
    }

    /// The guest queue hardware queue `hardware` runs.
    pub fn guest(&self, hardware: Queue) -> Queue {
        self.guests.get(&hardware).copied().unwrap_or(hardware)
    }

    /// Gives every warm queue idle for [`KEEP_ALIVE`] an empty batch ([`Device::feed_warm`]).
    pub fn keep_alive(&mut self, device: &mut Device, now: Instant) -> Result<()> {
        device.feed_warm(now)
    }

    /// Keeps the compute engine active with the park kernel on a queue of its own (D135,
    /// [`Device::keep_engine_active`]): an empty batch cannot go in while the driver's
    /// submissions stop in the kernel. `APS5_AGC_PARKS=0` leaves it out, for comparisons.
    pub fn keep_engine_active(device: &mut Device, isa: shader::TargetIsa) -> Result<()> {
        if std::env::var("APS5_AGC_PARKS").as_deref() == Ok("0") {
            return Ok(());
        }
        let artifact = crate::gpu::kernels::park::compile(isa)?;
        let bytes = artifact.code_bytes();
        let mut code = device.allocate_executable(bytes.len())?;
        code.write(0, &bytes)?;
        device.keep_engine_active(ParkProgram { code, rsrc1: artifact.pgm_rsrc1, rsrc2: artifact.pgm_rsrc2, wave32: !artifact.options.wave64() })
    }
}
