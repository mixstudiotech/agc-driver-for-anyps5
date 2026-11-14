//! The guest's end-of-pipe interrupts (PLAN.html §12). An end of pipe that carries one writes
//! its context and then the GPU clock to the interrupt block. When a batch of a queue completes,
//! an event registered for that queue is triggered if the clock is not the one its last trigger
//! saw: once for the interrupts executed since, and not at all when there were none. A title
//! may count its events, so a batch without an interrupt must not wake it.
//!
//! The block is one for all queues: a record export does not know the queue its command buffer
//! will run on. An interrupt on one queue therefore also triggers, at their next completed
//! batch, the events of the other queues.

use crate::agc::cmd::InterruptBlock;
use crate::agc::driver::anyps5::EventQueues;
use crate::agc::driver::events::Registrations;
use crate::residency::Queue;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

/// The CPU's view of the [`InterruptBlock`]: a process constant address in memory that bypasses
/// GL2, so the CPU reads what the GPU wrote.
#[derive(Clone, Copy)]
pub struct Interrupts {
    cpu: *const u8,
}

// SAFETY: the mapping is shared with the GPU and accessed atomically.
unsafe impl Send for Interrupts {}
unsafe impl Sync for Interrupts {}

impl Interrupts {
    pub const BYTES: usize = InterruptBlock::BYTES as usize;
    /// The guest's context field.
    const CONTEXT: u32 = 0x07ff_ffff;

    /// # Safety
    /// `cpu` maps BYTES initialized, 8-byte aligned GL2-bypassing bytes that outlive this value.
    pub unsafe fn new(cpu: *mut u8) -> Self {
        Self { cpu }
    }

    /// The GPU clock at the last executed interrupt, 0 before the first.
    pub fn stamp(self) -> u64 {
        // SAFETY: `new`'s contract.
        unsafe { AtomicU64::from_ptr(self.cpu.add(InterruptBlock::STAMP as usize).cast_mut().cast()) }.load(Ordering::Acquire)
    }

    /// The context of the last executed interrupt. It stays until the next one, as the data of
    /// an EV_CLEAR event that is triggered again does.
    pub fn context(self) -> u32 {
        // SAFETY: `new`'s contract.
        unsafe { AtomicU32::from_ptr(self.cpu.add(InterruptBlock::CONTEXT as usize).cast_mut().cast()) }.load(Ordering::Acquire)
            & Self::CONTEXT
    }
}

/// Triggers the guest's graphics events at batch completion.
pub struct EventService {
    registrations: Arc<Registrations>,
    queues: Arc<dyn EventQueues>,
    interrupts: Interrupts,
}

impl EventService {
    pub fn new(registrations: Arc<Registrations>, queues: Arc<dyn EventQueues>, interrupts: Interrupts) -> Self {
        Self { registrations, queues, interrupts }
    }

    /// A batch of guest queue `queue` completed: its end-of-pipe actions have all executed.
    pub fn completed(&self, queue: Queue) {
        // The stamp first: the GPU writes the context before it.
        let stamp = self.interrupts.stamp();
        self.registrations.completed(&*self.queues, queue, stamp, self.interrupts.context());
    }
}
