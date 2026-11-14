//! The guest's graphics events (`sceAgcDriverAddEqEvent`): event queues registered for a GPU
//! queue's end-of-pipe interrupts, triggered through libkernel when a batch of the queue
//! completes and an interrupt has executed since the event's last trigger (PLAN.html §12).
//! Registrations change rarely and are read at every completion: they live in atomic slots, and
//! a deleted one is leaked rather than freed, so a reader that loaded it may still use it.

use super::anyps5::{EventQueues, EVFILT_GRAPHICS_CORE, EV_ADD, EV_CLEAR};
use super::flips::{interrupt_data, Failure, Outcome};
use super::interface::result;
use crate::residency::Queue;
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

/// Graphics events registered at once.
const SLOTS: usize = 128;

#[derive(Debug)]
struct Registration {
    queue_handle: i64,
    queue: u32,
    ident: u64,
    /// The interrupt stamp its last trigger saw.
    seen: AtomicU64,
}

/// The event queues waiting for each GPU queue's interrupts.
pub struct Registrations {
    slots: [AtomicPtr<Registration>; SLOTS],
}

impl Default for Registrations {
    fn default() -> Self {
        Self { slots: std::array::from_fn(|_| AtomicPtr::new(std::ptr::null_mut())) }
    }
}

impl Registrations {
    fn each(&self) -> impl Iterator<Item = (&AtomicPtr<Registration>, &Registration)> {
        self.slots.iter().filter_map(|slot| {
            // SAFETY: registrations are never freed.
            unsafe { slot.load(Ordering::Acquire).as_ref() }.map(|registration| (slot, registration))
        })
    }

    /// Adds the event `ident` of event queue `queue_handle` for GPU queue `queue`'s interrupts.
    pub fn add(&self, queues: &dyn EventQueues, queue_handle: i64, queue: u32, ident: u64, udata: *mut c_void) -> Outcome<()> {
        if queue_handle == 0 {
            return Err(Failure::new(result::INVALID, "invalid event queue"));
        }
        if queues.add_data_event(queue_handle, ident, EVFILT_GRAPHICS_CORE, EV_ADD | EV_CLEAR, i64::from(queue), udata) != 0 {
            return Err(Failure::new(result::INVALID, "the event queue rejected the event"));
        }
        if self.each().any(|(_, registration)| registration.queue_handle == queue_handle && registration.ident == ident) {
            return Ok(());
        }
        let registration = Box::into_raw(Box::new(Registration { queue_handle, queue, ident, seen: AtomicU64::new(0) }));
        for slot in &self.slots {
            if slot.compare_exchange(std::ptr::null_mut(), registration, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                return Ok(());
            }
        }
        // SAFETY: the registration just made, never published.
        drop(unsafe { Box::from_raw(registration) });
        Err(Failure::new(result::FAILED, format!("more than {SLOTS} graphics events are registered")))
    }

    pub fn delete(&self, queues: &dyn EventQueues, queue_handle: i64, ident: u64) -> Outcome<()> {
        if queue_handle == 0 {
            return Err(Failure::new(result::INVALID, "invalid event queue"));
        }
        if queues.delete(queue_handle, ident, EVFILT_GRAPHICS_CORE) != 0 {
            return Err(Failure::new(result::INVALID, "the event is not registered"));
        }
        for (slot, registration) in self.each() {
            if registration.queue_handle == queue_handle && registration.ident == ident {
                slot.store(std::ptr::null_mut(), Ordering::Release);
            }
        }
        Ok(())
    }

    /// A batch of `queue` completed while the interrupt block held `stamp` and `context`:
    /// triggers the events registered for the queue that have not seen this stamp. An event
    /// registered after interrupts have executed is triggered at its queue's first completion.
    pub fn completed(&self, queues: &dyn EventQueues, queue: Queue, stamp: u64, context: u32) {
        for (_, registration) in self.each() {
            if Queue::from_guest(registration.queue) == queue && registration.seen.swap(stamp, Ordering::AcqRel) != stamp {
                let mut data = interrupt_data(registration.queue, context);
                queues.trigger(registration.queue_handle, registration.ident, EVFILT_GRAPHICS_CORE, &mut data);
            }
        }
    }
}
