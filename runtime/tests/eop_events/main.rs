//! The guest's end-of-pipe events (PLAN §12): a completed batch triggers the events registered
//! for its queue once for the interrupts executed since their last trigger, and not at all when
//! there were none.

use agcdrv::agc::cmd::InterruptBlock;
use agcdrv::agc::driver::anyps5::{EventQueues, EVFILT_GRAPHICS_CORE};
use agcdrv::agc::driver::events::Registrations;
use agcdrv::gpu::agc::services::events::{EventService, Interrupts};
use agcdrv::residency::Queue;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The triggers libkernel would deliver: event queue, ident, filter and data.
#[derive(Default)]
struct Recorded(Mutex<Vec<(i64, u64, i16, u64)>>);

impl EventQueues for Recorded {
    fn add_data_event(&self, _: i64, _: u64, _: i16, _: u16, _: i64, _: *mut c_void) -> i32 {
        0
    }

    fn trigger(&self, handle: i64, ident: u64, filter: i16, data: &mut u64) -> i32 {
        self.0.lock().unwrap().push((handle, ident, filter, *data));
        0
    }

    fn delete(&self, _: i64, _: u64, _: i16) -> i32 {
        0
    }
}

/// The interrupt block as the GPU writes it: the context, then the clock.
#[derive(Default)]
struct Block([AtomicU64; 2]);

impl Block {
    fn interrupt(&self, context: u32, clock: u64) {
        self.0[(InterruptBlock::CONTEXT / 8) as usize].store(context.into(), Ordering::Release);
        self.0[(InterruptBlock::STAMP / 8) as usize].store(clock, Ordering::Release);
    }
}

#[test]
fn a_completed_batch_triggers_its_queues_events_only_for_an_executed_interrupt() {
    let block = Block::default();
    let queues = Arc::new(Recorded::default());
    let registrations = Arc::new(Registrations::default());
    for (handle, guest, ident) in [(17, 0, 41), (18, 0x20, 42), (19, 0x23, 43)] {
        registrations
            .add(&*queues, handle, guest, ident, std::ptr::null_mut())
            .map_err(agcdrv::Error::from)
            .unwrap();
    }
    // SAFETY: the block outlives the service.
    let service = EventService::new(registrations, queues.clone(), unsafe { Interrupts::new(block.0.as_ptr().cast_mut().cast()) });
    let taken = || std::mem::take(&mut *queues.0.lock().unwrap());
    let data = |guest: u64, context: u64| guest | context << 16;

    // No interrupt has executed: a title that counts its events must not be woken.
    for queue in [Queue::Graphics, Queue::Compute, Queue::ComputeQueue(3)] {
        service.completed(queue);
    }
    assert_eq!(taken(), []);

    block.interrupt(0xabcd, 1000);
    service.completed(Queue::ComputeQueue(3));
    assert_eq!(taken(), [(19, 43, EVFILT_GRAPHICS_CORE, data(0x23, 0xabcd))]);
    // The queue's later batches executed none.
    service.completed(Queue::ComputeQueue(3));
    service.completed(Queue::ComputeQueue(3));
    assert_eq!(taken(), []);

    // Two interrupts before the next completion are one trigger, with the last context.
    block.interrupt(0x11, 2000);
    block.interrupt(0x22, 3000);
    service.completed(Queue::ComputeQueue(3));
    assert_eq!(taken(), [(19, 43, EVFILT_GRAPHICS_CORE, data(0x23, 0x22))]);

    // The block does not say which queue ran an interrupt: the other queues' events see it at
    // their next completion, each once.
    service.completed(Queue::Graphics);
    service.completed(Queue::Compute);
    assert_eq!(taken(), [(17, 41, EVFILT_GRAPHICS_CORE, data(0, 0x22)), (18, 42, EVFILT_GRAPHICS_CORE, data(0x20, 0x22))]);
    service.completed(Queue::Graphics);
    service.completed(Queue::Compute);
    assert_eq!(taken(), []);
}
