//! The guest's end-of-pipe events (PLAN §12): the batch that executed an interrupt triggers
//! them when it completes, and a batch that executed none triggers nothing.

use super::harness::{Gpu, Outcome, Readback, TIMEOUT};
use agcdrv::agc::driver::anyps5::{EventQueues, EVFILT_GRAPHICS_CORE};
use agcdrv::agc::driver::events::Registrations;
use agcdrv::agc::target::{Op, Queue as Engine, ReleaseData};
use agcdrv::amd::defs::cp_gfx11::meg::RELEASE_MEM;
use agcdrv::agc::cmd::InterruptBlock;
use agcdrv::gpu::agc::services::events::{EventService, Interrupts};
use agcdrv::gpu::packets::event::BOTTOM_OF_PIPE_TS;
use agcdrv::residency::Queue;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

const LABEL: usize = 0;
const INTERRUPT: usize = 8;

#[derive(Clone, Copy)]
struct Route {
    guest: u32,
    handle: i64,
    ident: u64,
}

impl Route {
    const GRAPHICS: Self = Self {
        guest: 0,
        handle: 17,
        ident: 41,
    };
    const COMPUTE: Self = Self {
        guest: 0x20,
        handle: 18,
        ident: 42,
    };

    fn check(self, trigger: Trigger, context: u32) {
        let data = u64::from(self.guest) | (u64::from(context) << 16);
        assert_eq!(
            (trigger.handle, trigger.ident, trigger.filter, trigger.data),
            (self.handle, self.ident, EVFILT_GRAPHICS_CORE, data),
            "event for guest queue {:#x}",
            self.guest
        );
    }
}

#[derive(Clone, Copy, Debug)]
struct Trigger {
    handle: i64,
    ident: u64,
    filter: i16,
    data: u64,
    label: u32,
}

struct RecordingQueues {
    label: *const AtomicU32,
    triggers: Sender<Trigger>,
}

// SAFETY: the mapping remains live through Events' borrow, and label is accessed atomically.
unsafe impl Send for RecordingQueues {}
// SAFETY: for the same reason, triggers can read the mapped label from any thread.
unsafe impl Sync for RecordingQueues {}

impl EventQueues for RecordingQueues {
    fn add_data_event(&self, _: i64, _: u64, _: i16, _: u16, _: i64, _: *mut c_void) -> i32 {
        0
    }

    fn trigger(&self, handle: i64, ident: u64, filter: i16, data: &mut u64) -> i32 {
        // SAFETY: Events retains the readback mapping for the life of the service.
        let label = unsafe { &*self.label }.load(Ordering::Acquire);
        let trigger = Trigger {
            handle,
            ident,
            filter,
            data: *data,
            label,
        };
        if self.triggers.send(trigger).is_ok() {
            0
        } else {
            -1
        }
    }

    fn delete(&self, _: i64, _: u64, _: i16) -> i32 {
        0
    }
}

struct Events<'a> {
    service: EventService,
    triggers: Receiver<Trigger>,
    _memory: &'a Readback,
}

impl<'a> Events<'a> {
    fn new(memory: &'a Readback, routes: &[Route]) -> Outcome<Self> {
        let (send, triggers) = mpsc::channel();
        let queues = Arc::new(RecordingQueues {
            label: memory.word(LABEL),
            triggers: send,
        });
        let registrations = Arc::new(Registrations::default());
        for route in routes {
            registrations
                .add(
                    &*queues,
                    route.handle,
                    route.guest,
                    route.ident,
                    std::ptr::null_mut(),
                )
                .map_err(agcdrv::Error::from)?;
        }
        // SAFETY: the aligned, GL2-bypassing block outlives Self and the service never escapes it.
        let block = unsafe { Interrupts::new(AtomicU32::as_ptr(memory.word(INTERRUPT)).cast()) };
        let service = EventService::new(registrations, queues, block);
        Ok(Self {
            service,
            triggers,
            _memory: memory,
        })
    }

    /// Like HostDevice, notify the service after the progress fence retires the batch.
    fn completed(&self, queue: Queue, serial: u64) -> Outcome<Trigger> {
        self.service.completed(queue);
        let trigger = self
            .triggers
            .recv_timeout(TIMEOUT)
            .map_err(|_| format!("{queue:?} batch {serial} triggered no event"))?;
        if let Ok(extra) = self.triggers.try_recv() {
            return Err(format!(
                "{queue:?} batch {serial} triggered multiple events: {trigger:?}, {extra:?}"
            )
            .into());
        }
        Ok(trigger)
    }

    /// The completion of a batch that executed no interrupt.
    fn completed_quietly(&self, queue: Queue, serial: u64) -> Outcome<()> {
        self.service.completed(queue);
        match self.triggers.try_recv() {
            Ok(trigger) => Err(format!("{queue:?} batch {serial} executed no interrupt and triggered {trigger:?}").into()),
            Err(_) => Ok(()),
        }
    }
}

#[test]
#[ignore = "requires the mix GPU"]
fn no_lost_wakeups() -> Outcome<()> {
    const BATCHES: u32 = 64;

    let mut gpu = Gpu::open()?;
    let memory = Readback::new(&mut gpu, INTERRUPT + Interrupts::BYTES)?;
    gpu.consts.interrupts = memory.address(INTERRUPT);
    let events = Events::new(&memory, &[Route::GRAPHICS])?;
    let mut last = 0;
    for index in 1..=BATCHES {
        // A batch whose end of pipe carries no interrupt wakes nobody: a title may count its
        // events (Ghost of Yotei releases a job counter once for each).
        let words = gpu.encode(Engine::Any, &[memory.release(LABEL, index, 0)])?;
        let batch = gpu.submit(Queue::Graphics, &words, &[memory.buffer()])?;
        gpu.wait(batch, Instant::now() + TIMEOUT)?;
        events.completed_quietly(batch.queue, batch.serial)?;
        let words = gpu.encode(Engine::Any, &[memory.release(LABEL, index, 2)])?;
        let batch = gpu.submit(Queue::Graphics, &words, &[memory.buffer()])?;
        gpu.wait(batch, Instant::now() + TIMEOUT)?;
        let trigger = events.completed(batch.queue, batch.serial)?;
        Route::GRAPHICS.check(trigger, 0);
        assert!(
            trigger.label >= index,
            "trigger after batch {index} saw label {}, data {:#x}",
            trigger.label,
            trigger.data
        );
        last = trigger.label;
    }
    println!("{BATCHES} graphics batches with an interrupt and {BATCHES} triggers, none for the {BATCHES} without. Last trigger saw label {last}.");
    assert_eq!(last, BATCHES);
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU"]
fn interrupt_context() -> Outcome<()> {
    const CONTEXT: u32 = 0xabcd;

    let mut gpu = Gpu::open()?;
    gpu.device.open_compute_queue()?;
    let memory = Readback::new(&mut gpu, INTERRUPT + Interrupts::BYTES)?;
    gpu.consts.interrupts = memory.address(INTERRUPT);
    let routes = [Route::GRAPHICS, Route::COMPUTE];
    let events = Events::new(&memory, &routes)?;
    // sceAgcCbReleaseMem records a queue-neutral operation, as in agc_simple_compute.
    let words = gpu.encode(
        Engine::Any,
        &[Op::Release {
            event: BOTTOM_OF_PIPE_TS,
            gcr: 0,
            address: 0,
            data: ReleaseData::None,
            interrupt: 2,
            context: CONTEXT,
            destination: RELEASE_MEM::enums::dst_sel::MEMORY_CONTROLLER,
            cache_policy: 0,
        }],
    )?;
    for (route, queue) in [
        (Route::GRAPHICS, Queue::Graphics),
        (Route::COMPUTE, Queue::Compute),
    ] {
        // Require a fresh GPU write even though both queues use the same context.
        let word = memory.word(INTERRUPT + InterruptBlock::CONTEXT as usize);
        let stamp = memory.quad(INTERRUPT + InterruptBlock::STAMP as usize);
        word.store(0, Ordering::SeqCst);
        let before = stamp.load(Ordering::Acquire);
        let batch = gpu.submit(queue, &words, &[memory.buffer()])?;
        gpu.wait(batch, Instant::now() + TIMEOUT)?;
        let trigger = events.completed(batch.queue, batch.serial)?;
        let context = word.load(Ordering::Acquire);
        let after = stamp.load(Ordering::Acquire);
        println!(
            "{queue:?} batch {}: context {context:#x}, stamp {before:#x} -> {after:#x}, event data {:#x}",
            batch.serial, trigger.data
        );
        assert_eq!(context, CONTEXT, "the GPU wrote the context for {queue:?}");
        assert!(after > before, "the GPU clock went from {before:#x} to {after:#x} for {queue:?}");
        route.check(trigger, CONTEXT);
        // The interrupt is delivered once: a later completion without one triggers nothing.
        events.completed_quietly(batch.queue, batch.serial)?;
    }
    Ok(())
}
