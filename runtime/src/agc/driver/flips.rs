//! VideoOut's outputs and flips: the registered outputs, the flips handed to them, and the waits
//! for a display buffer to be read. A flip takes one path whether the title flips from the CPU
//! (`sceVideoOutSubmitFlip`) or the GPU wrote it into a display slot (setFlip, which the
//! DisplayService delivers, PLAN.html §11): wait for flip-queue room, reserve, ready.
//!
//! Nothing here takes a lock. Outputs live in per-handle slots; an unregistered output is retired,
//! not freed, until the registry is dropped, so a reader holding its slot's pointer can still
//! clone it. VideoOut unregisters its outputs after stopping the GPU, so shutdown keeps identities.

use super::interface::{result, DisplayBuffer, Error, FlipInfo, FlipRequest, RenderingWait, VideoOutput};
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Why a flip call failed: the interface's result code and message.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Failure {
    pub code: i32,
    pub message: String,
}

impl Failure {
    pub fn new(code: i32, message: impl Into<String>) -> Self {
        Self { code, message: message.into() }
    }

    fn invalid(message: impl Into<String>) -> Self {
        Self::new(result::INVALID, message)
    }

    /// Reports the failure through the interface's error out-parameter; its code.
    ///
    /// # Safety
    /// `error` is null or points at an `AgcDriverError`.
    pub unsafe fn report(&self, error: *mut Error) -> i32 {
        // SAFETY: the caller's contract.
        unsafe { Error::report(error, &self.message) };
        self.code
    }
}

pub type Outcome<T> = std::result::Result<T, Failure>;

impl From<Failure> for crate::Error {
    fn from(failure: Failure) -> Self {
        let kind = if failure.code == result::SHUTDOWN { crate::ErrorKind::Shutdown } else { crate::ErrorKind::System };
        Self::new(kind, failure.message)
    }
}

impl From<crate::Error> for Failure {
    fn from(error: crate::Error) -> Self {
        Self::new(if error.kind == crate::ErrorKind::Shutdown { result::SHUTDOWN } else { result::FAILED }, error.message)
    }
}

fn checked(code: i32, error: &Error, what: &str) -> Outcome<()> {
    match code {
        result::OK => Ok(()),
        code => Err(Failure::new(code, format!("{what}: {}", error.text()))),
    }
}

/// A registered VideoOut output: its table, released when the last reference goes.
#[derive(Debug)]
pub struct Output(VideoOutput);

// SAFETY: VideoOut's outputs may be called on any thread (`AgcDriver.h`).
unsafe impl Send for Output {}
// SAFETY: as above.
unsafe impl Sync for Output {}

impl Drop for Output {
    fn drop(&mut self) {
        // SAFETY: a complete table (checked at registration), released once.
        unsafe { (self.0.release.expect("complete table"))(self.0.this) }
    }
}

impl Output {
    /// Reserves a flip; with `limited`, `None` when the flip queue is full.
    pub fn reserve(self: &Arc<Self>, info: &FlipInfo, limited: bool) -> Outcome<Option<Request>> {
        crate::agc::diag::Recorder::flip_request(info, limited);
        let mut request = std::ptr::null_mut();
        let mut error = Error::default();
        // SAFETY: a complete table; the out-parameters outlive the call.
        let code = unsafe { (self.0.reserve.expect("complete table"))(self.0.this, info, limited, &mut request, &mut error) };
        match code {
            result::FULL if limited => Ok(None),
            result::OK if !request.is_null() => Ok(Some(Request { output: self.clone(), handle: request })),
            result::OK => Err(Failure::new(result::FAILED, "VideoOut returned a null flip reservation")),
            code => Err(Failure::new(code, format!("VideoOut refused the flip: {}", error.text()))),
        }
    }

    pub fn wait_for_flip_room(&self) -> Outcome<()> {
        let mut error = Error::default();
        // SAFETY: a complete table; `error` outlives the call.
        let code = unsafe { (self.0.wait_for_flip_room.expect("complete table"))(self.0.this, &mut error) };
        checked(code, &error, "VideoOut's flip queue")
    }

    pub fn capture_rendering_wait(self: &Arc<Self>, index: u32) -> Outcome<Wait> {
        let mut wait = std::ptr::null_mut();
        let mut error = Error::default();
        // SAFETY: a complete table; the out-parameters outlive the call.
        let code = unsafe { (self.0.capture_rendering_wait.expect("complete table"))(self.0.this, index, &mut wait, &mut error) };
        checked(code, &error, "VideoOut's rendering wait")?;
        if wait.is_null() {
            return Err(Failure::new(result::FAILED, "VideoOut returned a null rendering wait"));
        }
        Ok(Wait { output: self.clone(), handle: wait })
    }

    pub fn describe_buffer(&self, index: i32) -> Option<DisplayBuffer> {
        let mut buffer = DisplayBuffer::default();
        // SAFETY: a complete table; `buffer` outlives the call.
        unsafe { (self.0.describe_buffer.expect("complete table"))(self.0.this, index, &mut buffer) }.then_some(buffer)
    }

    fn fail(&self, message: &CString) {
        // SAFETY: a complete table and a NUL-terminated message.
        unsafe { (self.0.fail.expect("complete table"))(self.0.this, message.as_ptr()) }
    }
}

/// A reserved flip: dropped before [`Request::ready`], its reservation is released.
pub struct Request {
    output: Arc<Output>,
    handle: *mut FlipRequest,
}

// SAFETY: VideoOut's requests may be used on any thread.
unsafe impl Send for Request {}

impl Request {
    /// The work before the flip is done: VideoOut queues it.
    pub fn ready(self, frame: u64) -> Outcome<()> {
        let mut error = Error::default();
        // SAFETY: a live request of this output's table.
        let code = unsafe { (self.output.0.flip_ready.expect("complete table"))(self.handle, frame, &mut error) };
        checked(code, &error, "VideoOut's flip")
    }
}

impl Drop for Request {
    fn drop(&mut self) {
        // SAFETY: a live request, released once.
        unsafe { (self.output.0.flip_release.expect("complete table"))(self.handle) }
    }
}

/// A captured wait for a display buffer to be read by VideoOut.
pub struct Wait {
    output: Arc<Output>,
    handle: *mut RenderingWait,
}

// SAFETY: VideoOut's waits may be used on any thread.
unsafe impl Send for Wait {}

impl Wait {
    /// Waits at most `milliseconds`: whether the buffer may be rendered to again.
    pub fn wait_for(&self, milliseconds: u32) -> Outcome<bool> {
        let mut error = Error::default();
        // SAFETY: a live wait of this output's table.
        match unsafe { (self.output.0.rendering_wait_for.expect("complete table"))(self.handle, milliseconds, &mut error) } {
            1 => Ok(true),
            0 => Ok(false),
            code => Err(Failure::new(code, format!("VideoOut's rendering wait: {}", error.text()))),
        }
    }
}

impl Drop for Wait {
    fn drop(&mut self) {
        // SAFETY: a live wait, released once.
        unsafe { (self.output.0.rendering_wait_release.expect("complete table"))(self.handle) }
    }
}

/// Output handles VideoOut uses (`VIDEO_OUT_NUM_MAX` is smaller).
const OUTPUT_SLOTS: usize = 64;

/// A node of the retired outputs.
struct Retired {
    output: *const Output,
    next: *mut Retired,
}

/// VideoOut's outputs and the flips handed to them.
pub struct Flips {
    outputs: [AtomicPtr<Output>; OUTPUT_SLOTS],
    retired: AtomicPtr<Retired>,
    frames: AtomicU64,
    failure: OnceLock<String>,
    stopped: AtomicBool,
}

impl Default for Flips {
    fn default() -> Self {
        Self {
            outputs: std::array::from_fn(|_| AtomicPtr::new(std::ptr::null_mut())),
            retired: AtomicPtr::new(std::ptr::null_mut()),
            frames: AtomicU64::new(0),
            failure: OnceLock::new(),
            stopped: AtomicBool::new(false),
        }
    }
}

impl Flips {
    fn check_failure(&self) -> Outcome<()> {
        if self.stopped.load(Ordering::Acquire) {
            return Err(Failure::new(result::SHUTDOWN, "the video output driver has stopped"));
        }
        match self.failure.get() {
            Some(message) => Err(Failure::new(result::FAILED, message.clone())),
            None => Ok(()),
        }
    }

    fn slot(&self, handle: u32) -> Outcome<&AtomicPtr<Output>> {
        self.outputs
            .get(handle as usize)
            .ok_or_else(|| Failure::invalid(format!("video output handle {handle} is out of range")))
    }

    /// Whether an output is registered as `handle`.
    pub fn registered(&self, handle: u32) -> bool {
        self.outputs.get(handle as usize).is_some_and(|slot| !slot.load(Ordering::Acquire).is_null())
    }

    /// The output registered as `handle`.
    pub fn output(&self, handle: u32) -> Outcome<Arc<Output>> {
        self.check_failure()?;
        let pointer = self.slot(handle)?.load(Ordering::Acquire);
        if pointer.is_null() {
            return Err(Failure::invalid(format!("video output {handle} is not registered")));
        }
        // SAFETY: a pointer `Arc::into_raw` made, whose count a slot or the retired list holds
        // until this registry is dropped, after every user is gone.
        unsafe {
            Arc::increment_strong_count(pointer);
            Ok(Arc::from_raw(pointer))
        }
    }

    pub fn register(&self, handle: u32, table: &VideoOutput) -> Outcome<()> {
        self.check_failure()?;
        if !table.complete() {
            return Err(Failure::invalid("the video output's table is incomplete"));
        }
        let output = Arc::into_raw(Arc::new(Output(*table))).cast_mut();
        if self.slot(handle)?.compare_exchange(std::ptr::null_mut(), output, Ordering::AcqRel, Ordering::Acquire).is_err() {
            // SAFETY: the reference just made, never shared; dropping it releases the output.
            drop(unsafe { Arc::from_raw(output) });
            return Err(Failure::invalid(format!("video output {handle} is already registered")));
        }
        Ok(())
    }

    /// Ends the registration of the output `this` registered as `handle`.
    pub fn unregister(&self, handle: u32, this: *mut std::ffi::c_void) -> Outcome<()> {
        let slot = self.slot(handle)?;
        let current = slot.load(Ordering::Acquire);
        // SAFETY: as in `output`: the slot's count keeps it alive.
        if current.is_null() || unsafe { (*current).0.this } != this {
            return Err(Failure::invalid(format!("video output {handle} is registered for another output")));
        }
        if slot.compare_exchange(current, std::ptr::null_mut(), Ordering::AcqRel, Ordering::Acquire).is_err() {
            return Err(Failure::invalid(format!("video output {handle} changed during its unregistration")));
        }
        self.retire(current);
        Ok(())
    }

    fn retire(&self, output: *const Output) {
        let node = Box::into_raw(Box::new(Retired { output, next: std::ptr::null_mut() }));
        let mut head = self.retired.load(Ordering::Acquire);
        loop {
            // SAFETY: `node` is ours until it is published.
            unsafe { (*node).next = head };
            match self.retired.compare_exchange(head, node, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(current) => head = current,
            }
        }
    }

    fn next_frame(&self) -> u64 {
        self.frames.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn reserve_for_submit(&self, info: &FlipInfo) -> Outcome<Request> {
        let output = self.output(info.handle)?;
        output.wait_for_flip_room()?;
        output.reserve(info, false)?.ok_or_else(|| Failure::new(result::FAILED, "VideoOut refused an unlimited reservation"))
    }

    /// Hands a flip to VideoOut after waiting for room.
    pub fn submit(&self, info: &FlipInfo) -> Outcome<()> {
        self.reserve_for_submit(info)?.ready(self.next_frame())
    }

    /// A reservation already owns its buffer ticket. Capture it on the same output
    /// before publishing the flip, even if the guest concurrently unregisters the handle.
    pub fn submit_display(&self, info: &FlipInfo) -> Outcome<Option<Wait>> {
        let request = self.reserve_for_submit(info)?;
        let wait = match u32::try_from(info.index) {
            Ok(buffer) => Some(request.output.capture_rendering_wait(buffer)?),
            Err(_) => None,
        };
        request.ready(self.next_frame())?;
        Ok(wait)
    }

    /// The display buffer registered as `index` of output `handle`.
    pub fn describe_buffer(&self, handle: u32, index: i32) -> Outcome<Option<DisplayBuffer>> {
        Ok(self.output(handle)?.describe_buffer(index))
    }

    /// The wait until VideoOut has read every flip of buffer `index` of output `handle` handed to
    /// it so far.
    pub fn rendering_wait(&self, handle: u32, index: u32) -> Outcome<Wait> {
        self.output(handle)?.capture_rendering_wait(index)
    }

    /// Records the first failure (sticky) and fails every output with it.
    pub fn fail(&self, message: &str) {
        let first = self.failure.set(message.to_owned()).is_ok();
        let message = CString::new(message.replace('\0', " ")).expect("NULs replaced");
        for slot in &self.outputs {
            let pointer = slot.load(Ordering::Acquire);
            if !pointer.is_null() {
                // SAFETY: as in `output`.
                unsafe { (*pointer).fail(&message) };
            }
        }
        if first {
            crate::diag_flushed!("[agc] driver failure: {}", message.to_string_lossy());
        }
    }

    pub fn failure(&self) -> Option<&str> {
        self.failure.get().map(String::as_str)
    }

    /// Stops operations. VideoOut still owns registrations and unregisters them after its
    /// presenter has stopped; preserve their exact identities.
    pub fn shutdown(&self) {
        self.stopped.store(true, Ordering::Release);
    }
}

impl Drop for Flips {
    fn drop(&mut self) {
        // Device stop alone does not join guest callers. Only the final owner's drop makes the
        // raw-load -> Arc acquisition gap quiescent; the process-owned driver lives until exit.
        self.shutdown();
        for slot in &self.outputs {
            let pointer = slot.swap(std::ptr::null_mut(), Ordering::AcqRel);
            if !pointer.is_null() {
                self.retire(pointer);
            }
        }
        let mut node = self.retired.swap(std::ptr::null_mut(), Ordering::AcqRel);
        while !node.is_null() {
            // SAFETY: nodes `retire` published, each taken once here.
            let retired = unsafe { Box::from_raw(node) };
            // SAFETY: the count the slot held.
            drop(unsafe { Arc::from_raw(retired.output) });
            node = retired.next;
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/agc/driver/flips.rs"]
mod tests;

/// The interrupt `sceAgcDriverAddEqEvent` registrations receive: the queue in the low byte and
/// the context id from bit 16.
pub fn interrupt_data(queue: u32, context: u32) -> u64 {
    u64::from(queue as u8) | u64::from(context) << 16
}
