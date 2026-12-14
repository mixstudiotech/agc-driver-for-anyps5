//! The VideoOut side of the C table, with the reuse-ticket semantics of BufferReuseTracker.

use super::harness::{Outcome, TIMEOUT};
use agcdrv::agc::driver::flips::Flips;
use agcdrv::agc::driver::interface::{
    DisplayBuffer, Error, FlipInfo, FlipRequest, RenderingWait, VideoOutput, result,
};
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, OnceLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

pub const OUTPUT: u32 = 1;
pub const BUFFERS: usize = 2;

#[derive(Clone, Copy, Debug)]
pub struct Delivery {
    pub at: Instant,
    pub info: FlipInfo,
    pub frame: u64,
    ticket: u64,
}

pub struct TestVideoOut {
    state: Arc<Callbacks>,
    delivered: Receiver<Delivery>,
}

impl TestVideoOut {
    pub fn register(flips: &Flips, present_immediately: bool) -> Outcome<Self> {
        let (ready, delivered) = mpsc::channel();
        let state = Arc::new(Callbacks {
            ready,
            present_immediately,
            stopping: AtomicBool::new(false),
            reuse: std::array::from_fn(|_| Reuse::default()),
        });
        // The table owns one reference, returned by release_output.
        let this = Arc::into_raw(state.clone()).cast_mut().cast();
        flips
            .register(
                OUTPUT,
                &VideoOutput {
                    this,
                    reserve: Some(Callbacks::reserve),
                    wait_for_flip_room: Some(Callbacks::room),
                    capture_rendering_wait: Some(Callbacks::capture),
                    describe_buffer: Some(Callbacks::describe),
                    fail: Some(Callbacks::fail),
                    release: Some(Callbacks::release_output),
                    flip_ready: Some(Callbacks::ready),
                    flip_fail: Some(Callbacks::flip_fail),
                    flip_release: Some(Callbacks::release_flip),
                    rendering_wait_for: Some(Callbacks::wait_for),
                    rendering_wait_release: Some(Callbacks::release_wait),
                },
            )
            .map_err(agcdrv::Error::from)?;
        Ok(Self { state, delivered })
    }

    pub fn next(&self) -> Outcome<Delivery> {
        Ok(self.delivered.recv_timeout(TIMEOUT)?)
    }

    pub fn extras(&self) -> Vec<Delivery> {
        self.delivered.try_iter().collect()
    }

    pub fn present(&self, delivery: Delivery) -> bool {
        self.state
            .reuse
            .get(delivery.info.index as usize)
            .is_some_and(|reuse| reuse.complete(delivery.ticket))
    }

    pub fn stop_rendering_waits(&self) {
        for reuse in &self.state.reuse {
            reuse.failure.store(result::SHUTDOWN, Ordering::Release);
            if let Some(waiter) = reuse.waiter.get() {
                waiter.unpark();
            }
        }
    }

    pub fn stop_reservations(&self) {
        self.state.stopping.store(true, Ordering::Release);
    }
}

/// Each reservation takes one bit. A captured wait includes all tickets issued so far and stays
/// pending until all of those bits clear. The latency test issues 50 tickets per buffer.
#[derive(Default)]
struct Reuse {
    failure: AtomicI32,
    issued: AtomicU64,
    pending: AtomicU64,
    waiter: OnceLock<Thread>,
}

impl Reuse {
    fn reserve(&self) -> Option<u64> {
        // Reserve and capture are called by the same delivery thread.
        let issued = self.issued.load(Ordering::Relaxed);
        let ticket = issued.checked_add(1)?;
        self.pending.fetch_or(ticket, Ordering::Relaxed);
        self.issued.store(issued | ticket, Ordering::Release);
        Some(ticket)
    }

    fn complete(&self, ticket: u64) -> bool {
        let pending = self.pending.fetch_and(!ticket, Ordering::Release) & ticket != 0;
        if let Some(waiter) = self.waiter.get() {
            waiter.unpark();
        }
        pending
    }

    fn wait_for(&self, through: u64, milliseconds: u32) -> bool {
        let deadline = Instant::now() + Duration::from_millis(u64::from(milliseconds));
        if milliseconds != 0 {
            // The service uses a single release thread for this output.
            self.waiter.get_or_init(thread::current);
        }
        loop {
            if self.pending.load(Ordering::Acquire) & through == 0 {
                return true;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            thread::park_timeout(remaining);
        }
    }
}

struct Reservation {
    reuse: *const Reuse,
    info: FlipInfo,
    ticket: u64,
    ready: bool,
    output: *const Callbacks,
}

impl Reservation {
    fn complete(&self) {
        // Blank and black flips do not read a buffer.
        if let Some(reuse) = unsafe { self.reuse.as_ref() } {
            reuse.complete(self.ticket);
        }
    }
}

struct CapturedWait {
    reuse: *const Reuse,
    through: u64,
}

struct Callbacks {
    ready: Sender<Delivery>,
    present_immediately: bool,
    stopping: AtomicBool,
    reuse: [Reuse; BUFFERS],
}

impl Callbacks {
    unsafe extern "C" fn reserve(
        this: *mut c_void,
        info: *const FlipInfo,
        _: bool,
        request: *mut *mut FlipRequest,
        error: *mut Error,
    ) -> i32 {
        // SAFETY: the registered table and its input/output parameters live through the call.
        let output = unsafe { &*this.cast::<Self>() };
        if output.stopping.load(Ordering::Acquire) {
            return result::SHUTDOWN;
        }
        let info = unsafe { *info };
        let (reuse, ticket) = match output.reuse.get(info.index as usize) {
            Some(reuse) => match reuse.reserve() {
                Some(ticket) => (reuse as *const Reuse, ticket),
                None => {
                    unsafe { Error::report(error, "test buffer ran out of reuse tickets") };
                    return result::FAILED;
                }
            },
            None if matches!(info.index, -1 | -2) => (std::ptr::null(), 0),
            None => {
                unsafe { Error::report(error, "invalid test buffer index") };
                return result::INVALID;
            }
        };
        let reserved = Reservation {
            reuse,
            info,
            ticket,
            ready: false,
            output,
        };
        unsafe { *request = Box::into_raw(Box::new(reserved)).cast() };
        result::OK
    }

    unsafe extern "C" fn ready(request: *mut FlipRequest, frame: u64, _: *mut Error) -> i32 {
        let at = Instant::now();
        // SAFETY: the driver owns the live request and calls ready once before releasing it.
        let request = unsafe { &mut *request.cast::<Reservation>() };
        let output = unsafe { &*request.output };
        if output.present_immediately {
            request.complete();
        }
        let delivery = Delivery {
            at,
            info: request.info,
            frame,
            ticket: request.ticket,
        };
        request.ready = output.ready.send(delivery).is_ok();
        if request.ready {
            result::OK
        } else {
            result::SHUTDOWN
        }
    }

    unsafe extern "C" fn capture(
        this: *mut c_void,
        index: u32,
        wait: *mut *mut RenderingWait,
        error: *mut Error,
    ) -> i32 {
        // SAFETY: as in reserve. The driver's wait holds the output until release_wait.
        let output = unsafe { &*this.cast::<Self>() };
        let Some(reuse) = output.reuse.get(index as usize) else {
            unsafe { Error::report(error, "invalid test buffer index") };
            return result::INVALID;
        };
        let captured = CapturedWait {
            reuse,
            through: reuse.issued.load(Ordering::Acquire),
        };
        unsafe { *wait = Box::into_raw(Box::new(captured)).cast() };
        result::OK
    }

    unsafe extern "C" fn wait_for(
        wait: *mut RenderingWait,
        milliseconds: u32,
        _: *mut Error,
    ) -> i32 {
        // SAFETY: wait and its output stay live until release_wait.
        let wait = unsafe { &*wait.cast::<CapturedWait>() };
        let reuse = unsafe { &*wait.reuse };
        let failure = reuse.failure.load(Ordering::Acquire);
        if failure != result::OK {
            return failure;
        }
        i32::from(reuse.wait_for(wait.through, milliseconds))
    }

    unsafe extern "C" fn release_wait(wait: *mut RenderingWait) {
        // SAFETY: capture passed ownership of this box to the driver.
        drop(unsafe { Box::from_raw(wait.cast::<CapturedWait>()) });
    }

    unsafe extern "C" fn flip_fail(request: *mut FlipRequest, _: *const c_char) {
        // SAFETY: the request stays live until release_flip.
        unsafe { &*request.cast::<Reservation>() }.complete();
    }

    unsafe extern "C" fn release_flip(request: *mut FlipRequest) {
        // SAFETY: reserve passed ownership of this box to the driver.
        let request = unsafe { Box::from_raw(request.cast::<Reservation>()) };
        if !request.ready {
            request.complete();
        }
    }

    unsafe extern "C" fn release_output(this: *mut c_void) {
        // SAFETY: register passed ownership of one reference to the driver.
        drop(unsafe { Arc::from_raw(this.cast::<Self>()) });
    }

    unsafe extern "C" fn room(_: *mut c_void, _: *mut Error) -> i32 {
        result::OK
    }
    unsafe extern "C" fn describe(_: *mut c_void, _: i32, _: *mut DisplayBuffer) -> bool {
        false
    }
    unsafe extern "C" fn fail(_: *mut c_void, _: *const c_char) {}
}
