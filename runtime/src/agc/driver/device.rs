//! The thread that owns the device. The WDDM device is single-threaded: guest threads queue command
//! buffers, import releases and idle waits here and go on (PLAN.html §9).
//!
//! [`Worker`] is the control flow, over the [`Engine`] the target opens (`Target::open`). The
//! device thread never waits for a guest thread or for VideoOut: flips and event wake-ups are the
//! device's services (PLAN.html §11, §12), so import releases are always served.

use super::flips::{Failure, Flips, Outcome};
use super::interface::result;
use super::wake::WakeEvent;
use crate::present::{handoff::{NativeFrame, NativeTarget}, DisplayBufferDesc};
use crate::residency::{CachedWindows, GuestRange};
use crate::{Error, ErrorKind, Result};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SendError, SyncSender, TryRecvError, TrySendError};
use std::sync::Arc;
use std::thread::ThreadId;
use std::time::{Duration, Instant};

thread_local! {
    /// Whether this thread is the device thread: a process failure's check, which may not
    /// allocate (`thread::current` would on a thread Rust did not start).
    static DEVICE_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// A process failure's request that the device thread stop and end the waits of the batches on
/// the GPU (D149), and its answer. Set on the failing thread, which may hold the heap's lock:
/// nothing on that side allocates or locks.
#[derive(Default)]
struct Quiesce {
    requested: AtomicBool,
    done: AtomicBool,
}

/// How often the device thread looks at the GPU while work is outstanding.
const POLL_INTERVAL: Duration = Duration::from_micros(500);
/// How often it looks while nothing runs: the engine keeps the queues a graphics batch may wait
/// for schedulable (D91).
const IDLE_INTERVAL: Duration = Duration::from_millis(40);
/// Tasks queued at once: a guest that submits faster than the GPU runs blocks here.
const QUEUE_DEPTH: usize = 256;
/// How long a kernel callback waits for its device-thread reply.
const KERNEL_REPLY_TIMEOUT: Duration = Duration::from_secs(60);
/// A task that held the device thread this long is reported, the first few times (B118): while
/// it runs, nothing is submitted and no frame is converted.
const SLOW_TASK: Duration = Duration::from_millis(200);
const SLOW_TASK_REPORTS: u32 = 32;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum WakeSource { #[default] Channel, Timeout, Event, Completed }

/// One command buffer to run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Submission {
    pub queue: u32,
    /// The guest's command buffer: same VA as the host's.
    pub address: u64,
    pub dwords: u32,
}

/// What the device thread drives: the GPU, through the target's implementation.
pub trait Engine {
    /// Queues one submission for the GPU.
    fn submit(&mut self, submission: &Submission) -> Result<()>;
    /// Retires the work the GPU has finished, hands it the work that is due, and keeps the queues a
    /// graphics batch may wait for schedulable; called at least every [`IDLE_INTERVAL`].
    fn poll(&mut self) -> Result<()>;
    /// Whether work is queued or running.
    fn busy(&self) -> bool;
    /// Optional diagnostic snapshot. Called only with APS5_AGC_PROFILE_QUEUE=1.
    fn profile_queue_state(&self) -> Option<super::profile::QueueState> { None }
    /// Optional shared event for both guest input and GPU completions. Engines without one keep
    /// the original channel timeout behavior.
    fn wake_event(&self) -> Option<Arc<WakeEvent>> { None }
    /// Registers outstanding front fences once. True means a front is already complete, so the
    /// worker must poll it before sleeping. This never blocks on GPU execution.
    fn arm_wake(&mut self) -> bool { false }
    /// Releases the imports overlapping `range` and replies whether it released any: at once, or
    /// once the GPU work that holds them has finished (D148).
    fn release(&mut self, range: GuestRange, reply: SyncSender<bool>) -> Result<()>;
    /// The bitmap the APR thread reads before requesting a cache rinse.
    fn cached_windows(&self) -> Arc<CachedWindows>;
    /// Queues the cache rinse and replies once it retires.
    fn rinse(&mut self, reply: SyncSender<()>) -> Result<()>;
    fn wait_idle(&mut self) -> Result<()>;
    /// Brings the device up to date with guest mapping changes, before submissions run.
    fn synchronize(&mut self) -> Result<()>;
    /// The device's adapter, for presenters on the same GPU: LUID low and high.
    fn adapter(&self) -> (u32, i32);
    /// The process is failing (D149): what is on the GPU must finish while the process is frozen
    /// or torn down, with nobody left to write what its waits wait for. Nothing is submitted
    /// after it.
    fn quiesce(&mut self) {}
    /// The worker's step, its submissions and a poll, took `took`: an engine that keeps where a
    /// step's time went says so when it was long.
    fn step_done(&mut self, _took: Duration) {}
    /// The driver is stopping.
    fn close(&mut self);
    /// Stops accepting shader publications after execution failed.
    fn fail(&mut self, error: &Error);
    /// Converts the selected ready buffers on the device; replies on `reply` once source reads complete.
    fn present(&mut self, target: Option<NativeTarget>, frame: NativeFrame, reply: SyncSender<Result<()>>) -> Result<()>;
    /// Captures an overlay while VideoOut still holds its source's reuse reservation; replies on `reply` once source reads complete.
    fn capture_overlay(&mut self, buffer: Option<DisplayBufferDesc>, reply: SyncSender<Result<()>>) -> Result<()>;
}

/// What other threads ask of the device thread.
#[derive(Debug)]
pub enum Task {
    Submit { queue: u32, address: u64, dwords: u32, accepted: SyncSender<()> },
    Release { range: GuestRange, reply: SyncSender<bool> },
    Rinse { reply: SyncSender<()> },
    WaitIdle { reply: SyncSender<()> },
    Stop { reply: SyncSender<()> },
    Present { target: Option<NativeTarget>, frame: NativeFrame, reply: SyncSender<Result<()>> },
    CaptureOverlay { buffer: Option<DisplayBufferDesc>, reply: SyncSender<Result<()>> },
}

impl Task {
    fn kind(&self) -> &'static str {
        match self {
            Task::Submit { .. } => "a submission",
            Task::Release { .. } => "a memory release",
            Task::Rinse { .. } => "a cache rinse",
            Task::WaitIdle { .. } => "a wait for idle",
            Task::Stop { .. } => "the stop",
            Task::Present { .. } => "a presentation",
            Task::CaptureOverlay { .. } => "an overlay capture",
        }
    }
}

/// The device thread's control flow.
pub struct Worker {
    engine: Box<dyn Engine>,
    flips: Arc<Flips>,
    /// Submissions taken since the GPU was last fed, in submission order.
    submissions: Vec<Submission>,
    idle: Vec<SyncSender<()>>,
    failed: bool,
    accepted: Vec<SyncSender<()>>,
    quiesce: Arc<Quiesce>,
    slow_tasks: u32,
}

impl Worker {
    fn new(engine: Box<dyn Engine>, flips: Arc<Flips>, quiesce: Arc<Quiesce>) -> Self {
        Self { engine, flips, submissions: Vec::new(), idle: Vec::new(), failed: false, accepted: Vec::new(), quiesce, slow_tasks: 0 }
    }

    /// Reports a task that held the device thread [`SLOW_TASK`] or longer.
    fn task_done(&mut self, kind: &'static str, took: Duration) {
        if took >= SLOW_TASK && self.slow_tasks < SLOW_TASK_REPORTS {
            self.slow_tasks += 1;
            crate::diag!("[agc] slow device task: {kind} held the device thread for {took:?}");
        }
    }

    /// Answers a process failure's request ([`DeviceService::quiesce`]): the engine ends the GPU's
    /// waits, and the worker submits nothing more.
    fn quiesce_if_asked(&mut self) {
        if !self.quiesce.requested.load(Ordering::Acquire) || self.quiesce.done.load(Ordering::Relaxed) {
            return;
        }
        if !self.failed {
            self.engine.quiesce();
            self.failed = true;
            self.submissions.clear();
        }
        self.quiesce.done.store(true, Ordering::Release);
    }

    fn busy(&self) -> bool {
        !self.failed && (!self.submissions.is_empty() || self.engine.busy())
    }

    /// Serves `tasks` until told to stop or every sender is gone.
    fn run(mut self, tasks: Receiver<Task>) {
        let wake = self.engine.wake_event();
        let mut profile = super::profile::WorkerProfile::optional();
        let reply = 'run: loop {
            let busy = self.busy();
            let interval = if busy { POLL_INTERVAL } else { IDLE_INTERVAL };
            let snapshot = profile.as_ref().and_then(|_| self.engine.profile_queue_state());
            let received_at = profile.as_ref().map(|_| Instant::now());
            let mut source = WakeSource::Channel;
            let mut arm_elapsed = Duration::ZERO;
            let received = self.receive(&tasks, wake.as_deref(), interval, &mut source, profile.as_ref().map(|_| &mut arm_elapsed));
            if let (Some(profile), Some(started)) = (&mut profile, received_at) {
                profile.arming(arm_elapsed);
                profile.received(started.elapsed().saturating_sub(arm_elapsed), busy, source, snapshot);
            }
            let mut next = match received {
                Ok(task) => Some(task),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => break 'run None,
            };
            self.quiesce_if_asked();
            let take_started = profile.as_ref().map(|_| Instant::now());
            // Everything queued already, then the GPU.
            while let Some(task) = next {
                if let Task::Stop { reply } = task {
                    break 'run Some(reply);
                }
                if let Some(profile) = &mut profile { profile.task(matches!(&task, Task::Submit { .. })); }
                let kind = task.kind();
                let started = Instant::now();
                self.take(task);
                self.task_done(kind, started.elapsed());
                next = tasks.try_recv().ok();
            }
            if let (Some(profile), Some(started)) = (&mut profile, take_started) { profile.take_work(started.elapsed()); }
            let advance_started = profile.as_ref().map(|_| Instant::now());
            self.advance();
            if let (Some(profile), Some(started)) = (&mut profile, advance_started) { profile.advance(started.elapsed()); }
            let ack_started = profile.as_ref().map(|_| Instant::now());
            let accepted_count = self.accepted.len();
            for accepted in self.accepted.drain(..) {
                let _ = accepted.send(());
            }
            if let (Some(profile), Some(started)) = (&mut profile, ack_started) {
                profile.acknowledge(started.elapsed(), accepted_count);
                profile.report(false);
            }
        };
        if let Some(profile) = &mut profile { profile.report(true); }
        // A callback that raced with Stop must wake before close waits for the GPU.
        drop(tasks);
        self.engine.close();
        for waiter in self.idle.drain(..) {
            let _ = waiter.send(());
        }
        if let Some(reply) = reply {
            let _ = reply.send(());
        }
    }

    fn receive(&mut self, tasks: &Receiver<Task>, wake: Option<&WakeEvent>, interval: Duration, source: &mut WakeSource, arm_elapsed: Option<&mut Duration>) -> std::result::Result<Task, RecvTimeoutError> {
        let Some(wake) = wake else {
            let outcome = tasks.recv_timeout(interval);
            if matches!(&outcome, Err(RecvTimeoutError::Timeout)) { *source = WakeSource::Timeout; }
            return outcome;
        };
        // Guest tasks take priority, including Stop and APR replies. Checking again after the
        // asynchronous registration closes the enqueue-before-wait race; SetEvent covers an
        // enqueue immediately after that check. Never ResetEvent here.
        match tasks.try_recv() {
            Ok(task) => return Ok(task),
            Err(TryRecvError::Disconnected) => return Err(RecvTimeoutError::Disconnected),
            Err(TryRecvError::Empty) => {}
        }
        let arm_started = arm_elapsed.as_ref().map(|_| Instant::now());
        let ready = !self.failed && self.engine.arm_wake();
        if let (Some(elapsed), Some(started)) = (arm_elapsed, arm_started) { *elapsed = started.elapsed(); }
        match tasks.try_recv() {
            Ok(task) => return Ok(task),
            Err(TryRecvError::Disconnected) => return Err(RecvTimeoutError::Disconnected),
            Err(TryRecvError::Empty) => {}
        }
        if ready { *source = WakeSource::Completed; return Err(RecvTimeoutError::Timeout); }
        match wake.wait(interval) {
            Ok(true) => *source = WakeSource::Event,
            Ok(false) => *source = WakeSource::Timeout,
            Err(error) => {
                crate::diag!("[agc] {}; using bounded channel polling", error.message);
                let outcome = tasks.recv_timeout(interval);
                if matches!(&outcome, Err(RecvTimeoutError::Timeout)) { *source = WakeSource::Timeout; }
                return outcome;
            }
        }
        tasks.try_recv().map_err(|error| match error {
            TryRecvError::Empty => RecvTimeoutError::Timeout,
            TryRecvError::Disconnected => RecvTimeoutError::Disconnected,
        })
    }

    fn take(&mut self, task: Task) {
        match task {
            Task::Submit { queue, address, dwords, accepted } => {
                if !self.failed {
                    self.submissions.push(Submission { queue, address, dwords });
                }
                self.accepted.push(accepted);
            }
            Task::Release { range, reply } => {
                // A failed worker no longer polls, so it could never answer later.
                if self.failed {
                    let _ = reply.send(false);
                } else {
                    if let Err(error) = self.engine.release(range, reply) { self.fail(error); }
                }
            }
            Task::Rinse { reply } => {
                if !self.failed {
                    if let Err(error) = self.engine.rinse(reply) {
                        self.fail(error);
                    }
                }
            }
            Task::WaitIdle { reply } => self.idle.push(reply),
            Task::Present { target, frame, reply } => {
                if self.failed {
                    let _ = reply.send(Err(Error::new(ErrorKind::Shutdown, "the device worker has stopped")));
                } else if let Err(error) = self.engine.present(target, frame, reply) {
                    self.fail(error);
                }
            }
            Task::CaptureOverlay { buffer, reply } => {
                if self.failed {
                    let _ = reply.send(Err(Error::new(ErrorKind::Shutdown, "the device worker has stopped")));
                } else if let Err(error) = self.engine.capture_overlay(buffer, reply) {
                    self.fail(error);
                }
            }
            Task::Stop { .. } => unreachable!("`run` handles it"),
        }
    }

    fn advance(&mut self) {
        if !self.failed {
            let began = Instant::now();
            if let Err(error) = self.feed().and_then(|()| self.engine.poll()) {
                self.fail(error);
            }
            self.engine.step_done(began.elapsed());
        }
        if !self.busy() && !self.idle.is_empty() {
            if !self.failed {
                if let Err(error) = self.engine.wait_idle() {
                    self.fail(error);
                }
            }
            for waiter in self.idle.drain(..) {
                let _ = waiter.send(());
            }
        }
    }

    /// Hands the submissions taken to the engine in order, after the guest's mapping changes.
    fn feed(&mut self) -> Result<()> {
        if self.submissions.is_empty() {
            return Ok(());
        }
        match self.engine.synchronize() {
            Ok(()) => {}
            Err(error) if error.kind == ErrorKind::Busy => return Ok(()),
            Err(error) => return Err(error),
        }
        for submission in std::mem::take(&mut self.submissions) {
            self.engine.submit(&submission)?;
        }
        Ok(())
    }

    fn fail(&mut self, error: Error) {
        self.failed = true;
        self.engine.fail(&error);
        self.submissions.clear();
        // VideoOut cancels its waits when the process exits. This ends device work without
        // turning an orderly shutdown into a sticky failure of every output.
        if error.kind != ErrorKind::Shutdown {
            self.flips.fail(&error.message);
        }
    }
}

/// The handle other threads have on the device thread.
pub struct DeviceService {
    tasks: SyncSender<Task>,
    wake: Option<Arc<WakeEvent>>,
    thread: ThreadId,
    cached_windows: Arc<CachedWindows>,
    quiesce: Arc<Quiesce>,
}

impl DeviceService {
    /// Starts the device thread; `open` makes the engine on it, and its error is returned here.
    pub fn start<F>(open: F, flips: Arc<Flips>) -> Result<Self>
    where
        F: FnOnce() -> Result<Box<dyn Engine>> + Send + 'static,
    {
        let spawn_failed = |error: std::io::Error| Error::new(ErrorKind::System, format!("libSceAgcDriver: cannot start a thread: {error}"));
        let (tasks, receiver) = mpsc::sync_channel(QUEUE_DEPTH);
        let (opened, outcome) = mpsc::sync_channel(1);
        let quiesce = Arc::new(Quiesce::default());
        let worker_quiesce = quiesce.clone();
        let thread = std::thread::Builder::new()
            .name("agc-device".into())
            .spawn(move || match open() {
                Ok(engine) => {
                    DEVICE_THREAD.with(|device| device.set(true));
                    let _ = opened.send(Ok((engine.cached_windows(), engine.wake_event())));
                    Worker::new(engine, flips, worker_quiesce).run(receiver);
                }
                Err(error) => {
                    let _ = opened.send(Err(error));
                }
            })
            .map_err(spawn_failed)?;
        let (cached_windows, wake) = outcome.recv().map_err(|_| Error::new(ErrorKind::System, "libSceAgcDriver: the device thread ended while opening"))??;
        Ok(Self { tasks, wake, thread: thread.thread().id(), cached_windows, quiesce })
    }

    /// A process failure, on the failing thread before the process stops (libc's failure report):
    /// asks the device thread to submit nothing more and end the waits of the batches on the GPU
    /// (D149), and waits up to `limit` for it. Whether it did. Allocates nothing and takes no lock:
    /// the failing thread may hold the heap's. Refused on the device thread itself, whose state is
    /// halfway through whatever failed.
    pub fn quiesce(&self, limit: Duration) -> bool {
        if DEVICE_THREAD.with(Cell::get) {
            return false;
        }
        self.quiesce.requested.store(true, Ordering::Release);
        if let Some(wake) = &self.wake { wake.signal(); }
        let started = Instant::now();
        while !self.quiesce.done.load(Ordering::Acquire) {
            if started.elapsed() >= limit {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    fn send(&self, task: Task) -> std::result::Result<(), SendError<Task>> {
        self.tasks.send(task)?;
        if let Some(wake) = &self.wake { wake.signal(); }
        Ok(())
    }

    fn stopped() -> Failure {
        Failure::new(result::SHUTDOWN, "the device thread has stopped")
    }

    /// Queues a command buffer and waits until the device thread has taken it up: queued for the
    /// GPU, or failed. It is not waiting for the GPU.
    pub fn submit(&self, queue: u32, address: u64, dwords: u32) -> Outcome<()> {
        let (accepted, answer) = mpsc::sync_channel(1);
        self.send(Task::Submit { queue, address, dwords, accepted }).map_err(|_| Self::stopped())?;
        answer.recv().map_err(|_| Self::stopped())
    }

    /// Releases the imports overlapping `range`, on the device thread: whether it released any.
    /// The answer waits for the GPU work that holds them (D148), up to `KERNEL_REPLY_TIMEOUT`.
    /// Refused on the device thread itself, which cannot wait for itself.
    pub fn release(&self, range: GuestRange) -> bool {
        crate::agc::diag::Recorder::mapping(crate::agc::diag::Mapping::GuestRelease, range);
        if std::thread::current().id() == self.thread {
            return false;
        }
        let (reply, answer) = mpsc::sync_channel(1);
        if self.send(Task::Release { range, reply }).is_err() {
            return false;
        }
        answer.recv_timeout(KERNEL_REPLY_TIMEOUT).unwrap_or(false)
    }

    /// Rinses the GPU caches before APR publishes its writes. Most spans only touch memory
    /// that bypasses GL2 and can finish on the APR thread.
    pub fn rinse(&self, range: GuestRange, may_alias: impl FnOnce() -> bool) -> bool {
        if !self.cached_windows.needs_rinse(range, may_alias) {
            return true;
        }
        if std::thread::current().id() == self.thread {
            return false;
        }
        let (reply, answer) = mpsc::sync_channel(1);
        let mut task = Task::Rinse { reply };
        let deadline = Instant::now() + KERNEL_REPLY_TIMEOUT;
        loop {
            match self.tasks.try_send(task) {
                Ok(()) => {
                    if let Some(wake) = &self.wake { wake.signal(); }
                    return answer.recv_timeout(deadline.saturating_duration_since(Instant::now())).is_ok();
                }
                Err(TrySendError::Full(pending)) => task = pending,
                Err(TrySendError::Disconnected(_)) => return false,
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            std::thread::sleep(POLL_INTERVAL.min(remaining));
        }
    }

    /// Waits until the work submitted so far has finished.
    pub fn wait_idle(&self) {
        let (reply, done) = mpsc::sync_channel(1);
        if self.send(Task::WaitIdle { reply }).is_ok() {
            let _ = done.recv();
        }
    }

    /// Stops the device thread once it has closed the device.
    pub fn stop(&self) {
        let (reply, done) = mpsc::sync_channel(1);
        if self.send(Task::Stop { reply }).is_ok() {
            let _ = done.recv();
        }
    }

    pub fn present(&self, target: Option<NativeTarget>, frame: NativeFrame) -> Result<()> {
        let (reply, answer) = mpsc::sync_channel(1);
        self.send(Task::Present { target, frame, reply }).map_err(|_| Error::new(ErrorKind::Shutdown, "the device thread has stopped"))?;
        answer.recv().map_err(|_| Error::new(ErrorKind::Shutdown, "the device thread has stopped"))?
    }

    pub fn capture_overlay(&self, buffer: Option<DisplayBufferDesc>) -> Result<()> {
        let (reply, answer) = mpsc::sync_channel(1);
        self.send(Task::CaptureOverlay { buffer, reply }).map_err(|_| Error::new(ErrorKind::Shutdown, "the device thread has stopped"))?;
        answer.recv().map_err(|_| Error::new(ErrorKind::Shutdown, "the device thread has stopped"))?
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/agc/driver/device.rs"]
mod tests;
