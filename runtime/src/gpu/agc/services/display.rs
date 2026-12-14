//! The display slots and the DisplayService (PLAN.html §11).
//!
//! setFlip claims the FREE slot of its (video out, buffer) on the GPU, writes the flip mode and
//! argument, and publishes the GPU clock at the flip's end-of-pipe
//! event, after the render backends and GL2 have written the frame back. The service sees the
//! timestamp change and hands the flip to VideoOut (Reserve, FlipReady). The mailbox reopens
//! immediately. A separate reader count keeps waitUntilSafeForRendering blocked until VideoOut
//! has finished each outstanding read. The slots are the only state, kept per display
//! buffer; nothing about the command buffers is (PLAN P5).
//!
//! Two threads, because a delivery can wait for flip-queue room and a free waits for VideoOut to
//! present: the delivery thread scans the display slots when a batch completes,
//! and every [`PENDING_POLL`] while a setFlip's micro-engine write waits for its end-of-pipe
//! timestamp (a long batch can hold a flip); the release thread waits on VideoOut's rendering waits.
//!
//! VideoOut lets a buffer go once the driver's conversion has read it (D155), so a graphics batch
//! waiting in its IB for a slot waits for the Driver queue, not for the 3D engine. A read still
//! outstanding after [`READ_LIMIT`], while a graphics batch has been on the GPU as long, is let go
//! anyway and reported: an unforeseen dependency then costs a hitch instead of the OS's two-second
//! reset. With no such batch a slow read keeps its buffer.

use crate::agc::cmd::DisplaySlot;
use crate::agc::driver::flips::{Failure, Flips, Wait};
use crate::agc::driver::interface::{result, FlipInfo};
use crate::{Error, ErrorKind, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Slots of every (video out, buffer).
const SLOTS: usize = DisplaySlot::SLOTS;
/// How often the delivery thread looks at the slots while a flip's timestamp is still to come.
const PENDING_POLL: Duration = Duration::from_micros(250);
/// How often it looks otherwise: a batch's completion wakes it at once.
const IDLE_POLL: Duration = Duration::from_millis(2);
/// How long the release thread waits on the oldest shown buffer before looking at the others.
const RELEASE_STEP: Duration = Duration::from_millis(1);
/// How long a delivered buffer may stay unread before the title gets it back regardless (D155).
const READ_LIMIT: Duration = Duration::from_millis(500);
/// Buffers let go that way that are reported one by one; the count goes on.
const READ_LIMIT_REPORTS: u64 = 16;

/// The display slots, read and written by the CPU through their mapping. The memory bypasses GL2:
/// the GPU's writes reach it without a writeback, and the CPU's FREE reaches the GPU's wait.
#[derive(Clone, Copy)]
pub struct DisplaySlots {
    cpu: *mut u8,
}

// SAFETY: the slots are memory shared with the GPU, accessed only through atomics.
unsafe impl Send for DisplaySlots {}
// SAFETY: as above.
unsafe impl Sync for DisplaySlots {}

impl DisplaySlots {
    pub const BYTES: usize = SLOTS * DisplaySlot::BYTES as usize;

    /// # Safety
    /// `cpu` maps [`Self::BYTES`] bytes of GL2-bypassing GPU memory, 8-byte aligned, that outlive
    /// every copy of the slots.
    pub unsafe fn new(cpu: *mut u8) -> Self {
        Self { cpu }
    }

    /// The slot of `buffer` on video-out port `video_out`, as the encoder addresses it.
    pub fn index(video_out: u32, buffer: u32) -> usize {
        (video_out * DisplaySlot::BUFFERS + buffer) as usize
    }

    fn at(&self, slot: usize, offset: u64) -> *mut u8 {
        debug_assert!(slot < SLOTS && offset < DisplaySlot::BYTES);
        // SAFETY: within the mapping (`new`'s contract).
        unsafe { self.cpu.add(slot * DisplaySlot::BYTES as usize + offset as usize) }
    }

    fn word(&self, slot: usize, offset: u64) -> &AtomicU32 {
        // SAFETY: aligned and live (`new`'s contract); the GPU shares it, so only atomics touch it.
        unsafe { AtomicU32::from_ptr(self.at(slot, offset).cast()) }
    }

    fn quad(&self, slot: usize, offset: u64) -> &AtomicU64 {
        // SAFETY: as in `word`; the 64-bit fields are 8-byte aligned in the slot.
        unsafe { AtomicU64::from_ptr(self.at(slot, offset).cast()) }
    }

    /// Every slot FREE, with no flip written.
    pub fn clear(&self) {
        for slot in 0..SLOTS {
            for offset in (0..DisplaySlot::BYTES).step_by(8) {
                self.quad(slot, offset).store(0, Ordering::Relaxed);
            }
        }
    }

    /// The GPU clock at the end of the slot's last flip; 0 before its first.
    pub fn timestamp(&self, slot: usize) -> u64 {
        self.quad(slot, DisplaySlot::TIMESTAMP).load(Ordering::Acquire)
    }

    pub fn busy(&self, slot: usize) -> bool {
        self.quad(slot, DisplaySlot::STATE).load(Ordering::Acquire) != 0
    }

    fn claimed(&self, slot: usize) -> bool {
        self.quad(slot, DisplaySlot::STATE).load(Ordering::Acquire) as u32 == DisplaySlot::BUSY
    }

    /// A coherent sample of the exact 64-bit value polled by waitUntilSafeForRendering.
    /// CPU accesses to this pair all use the same atomic width; GPU claims modify its low half.
    pub fn rendering_wait_value(&self, slot: usize) -> Option<u64> {
        (slot < SLOTS).then(|| self.quad(slot, DisplaySlot::STATE).load(Ordering::Acquire))
    }

    fn acknowledge(&self, slot: usize) {
        self.quad(slot, DisplaySlot::STATE).fetch_and(u64::from(u32::MAX) << 32, Ordering::Release);
    }

    fn add_reader(&self, slot: usize) {
        self.quad(slot, DisplaySlot::STATE).fetch_add(1u64 << 32, Ordering::AcqRel);
    }

    fn finish_read(&self, slot: usize) {
        // A test watchdog or shutdown can also cancel the slot.
        let _ = self.quad(slot, DisplaySlot::STATE).fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| value.checked_sub(1u64 << 32));
    }

    /// The flip the slot holds: the micro engine wrote its mode and argument before the
    /// end-of-pipe timestamp.
    pub fn flip(&self, slot: usize) -> FlipInfo {
        let (handle, index) = DisplaySlot::output_buffer(slot);
        FlipInfo {
            handle,
            index,
            mode: self.word(slot, DisplaySlot::MODE).load(Ordering::Acquire),
            reserved: 0,
            argument: self.quad(slot, DisplaySlot::ARGUMENT).load(Ordering::Acquire) as i64,
        }
    }

    /// Cancels the mailbox and outstanding reads when presentation has stopped.
    pub fn free(&self, slot: usize) {
        self.quad(slot, DisplaySlot::STATE).store(0, Ordering::Release);
    }
}

/// What the two threads share.
struct Shared {
    slots: DisplaySlots,
    flips: Arc<Flips>,
    stop: AtomicBool,
    delivered: AtomicU64,
    /// Buffers given back after [`READ_LIMIT`] without VideoOut having read them (D155).
    forced: AtomicU64,
    /// When the oldest graphics batch still on the GPU was sent, in microseconds after [`epoch`]
    /// plus one; 0 while none is (D155). The device thread publishes it.
    graphics_since: AtomicU64,
}

/// The clock origin of [`Shared::graphics_since`].
fn epoch() -> Instant {
    static EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

impl Shared {
    /// Hands the flip in `slot` to VideoOut, waiting for flip-queue room: meanwhile the slot stays
    /// BUSY, and the title's next waitUntilSafeForRendering holds it back on the GPU. Returns the
    /// wait for VideoOut to have read the buffer.
    fn deliver(&self, slot: usize) -> std::result::Result<Option<Wait>, Failure> {
        let flip = self.slots.flip(slot);
        let wait = self.flips.submit_display(&flip)?;
        self.delivered.fetch_add(1, Ordering::Release);
        Ok(wait)
    }

    /// Report an invalid flip and acknowledge its mailbox, preserving earlier reads. Anything else
    /// stops the service.
    fn refused(&self, slot: usize, failure: Failure) -> std::result::Result<(), Failure> {
        if failure.code != result::INVALID {
            return Err(failure);
        }
        let flip = self.slots.flip(slot);
        crate::diag!("[agc] display: VideoOut refused the flip of output {} to buffer {}: {}", flip.handle, flip.index, failure.message);
        self.slots.acknowledge(slot);
        Ok(())
    }
}

/// A delivered flip whose buffer VideoOut has still to read.
struct Shown {
    slots: DisplaySlots,
    slot: usize,
    wait: Wait,
    since: Instant,
}

impl Drop for Shown {
    fn drop(&mut self) {
        self.slots.finish_read(self.slot);
    }
}

/// The DisplayService: started when the device opens, stopped before the slots' memory goes.
pub struct DisplayService {
    shared: Arc<Shared>,
    delivery: Option<JoinHandle<()>>,
    release: Option<JoinHandle<()>>,
}

impl DisplayService {
    /// Clears the slots and starts the threads.
    pub fn start(slots: DisplaySlots, flips: Arc<Flips>) -> Result<Self> {
        slots.clear();
        let shared = Arc::new(Shared {
            slots,
            flips,
            stop: AtomicBool::new(false),
            delivered: AtomicU64::new(0),
            forced: AtomicU64::new(0),
            graphics_since: AtomicU64::new(0),
        });
        let spawn_failed = |error: std::io::Error| Error::new(ErrorKind::System, format!("DisplayService: cannot start a thread: {error}"));
        let (shown, freeing) = mpsc::channel();
        let releasing = shared.clone();
        let release = std::thread::Builder::new()
            .name("agc-display-release".into())
            .spawn(move || Release::new(releasing).run(freeing))
            .map_err(spawn_failed)?;
        let delivering = shared.clone();
        let delivery = match std::thread::Builder::new()
            .name("agc-display".into())
            .spawn(move || Delivery::new(delivering, shown).run())
        {
            Ok(delivery) => delivery,
            Err(error) => {
                // The failed spawn dropped the only sender.
                let _ = release.join();
                return Err(spawn_failed(error));
            }
        };
        Ok(Self { shared, delivery: Some(delivery), release: Some(release) })
    }

    /// A batch has completed: a flip it ended may be in the slots.
    pub fn wake(&self) {
        if let Some(delivery) = &self.delivery {
            delivery.thread().unpark();
        }
    }

    /// Flips handed to VideoOut, and buffers freed before VideoOut had read them.
    pub fn counts(&self) -> (u64, u64) {
        (self.delivered(), self.shared.forced.load(Ordering::Relaxed))
    }

    pub(crate) fn rendering_wait_value(&self, slot: usize) -> Option<u64> {
        self.shared.slots.rendering_wait_value(slot)
    }

    /// The oldest graphics batch still on the GPU was sent at `since`; `None` when none is.
    pub fn graphics_on_gpu(&self, since: Option<Instant>) {
        let micros = since.map_or(0, |since| since.saturating_duration_since(epoch()).as_micros() as u64 + 1);
        self.shared.graphics_since.store(micros, Ordering::Release);
    }

    /// The delivered-flip counter the device thread uses for frame boundaries.
    pub fn delivered(&self) -> u64 {
        self.shared.delivered.load(Ordering::Acquire)
    }

    /// Stops accepting flips and joins the VideoOut callbacks.
    pub fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(delivery) = self.delivery.take() {
            delivery.thread().unpark();
            let _ = delivery.join();
        }
        // The delivery thread's end closes the channel the release thread waits on.
        if let Some(release) = self.release.take() {
            let _ = release.join();
        }
    }

    /// Stops the service threads and immediately frees every display slot so any waiting
    /// graphics batch can drain on shutdown without spinning.
    pub fn free_all_on_shutdown(&mut self) {
        self.stop();
        for slot in 0..SLOTS {
            self.shared.slots.free(slot);
        }
    }

    /// VideoOut has stopped its presenter and cancelled its reservations. Submitted
    /// GPU work may still claim the same slot several more times while the queues drain.
    pub fn drain_on_shutdown<T>(&mut self, wait_idle: impl FnOnce() -> T) -> T {
        self.stop();
        let slots = self.shared.slots;
        std::thread::scope(|scope| {
            let (done, draining) = mpsc::channel::<()>();
            scope.spawn(move || loop {
                for slot in 0..SLOTS {
                    if slots.busy(slot) {
                        slots.free(slot);
                    }
                }
                if draining.recv_timeout(PENDING_POLL) != Err(RecvTimeoutError::Timeout) {
                    break;
                }
            });
            let result = wait_idle();
            drop(done);
            result
        })
    }
}

impl Drop for DisplayService {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The delivery thread.
struct Delivery {
    shared: Arc<Shared>,
    shown: Sender<Shown>,
    /// The timestamp of each slot's last delivered flip.
    seen: [u64; SLOTS],
    /// New flips of one scan, by timestamp and slot.
    new: Vec<(u64, usize)>,
}

impl Delivery {
    fn new(shared: Arc<Shared>, shown: Sender<Shown>) -> Self {
        Self { shared, shown, seen: [0; SLOTS], new: Vec::with_capacity(SLOTS) }
    }

    fn run(mut self) {
        let mut shutting_down = false;
        while !self.shared.stop.load(Ordering::Acquire) {
            if shutting_down {
                for slot in 0..SLOTS {
                    self.shared.slots.acknowledge(slot);
                }
                std::thread::park_timeout(PENDING_POLL);
                continue;
            }
            let pending = match self.scan() {
                Ok(pending) => pending,
                Err(failure) => {
                    if failure.code == result::SHUTDOWN {
                        shutting_down = true;
                        continue;
                    }
                    self.shared.flips.fail(&failure.message);
                    return;
                }
            };
            std::thread::park_timeout(if pending { PENDING_POLL } else { IDLE_POLL });
        }
    }

    /// Delivers the flips written since the last scan, in the order the GPU ended them; whether a
    /// setFlip's timestamp is still to come.
    fn scan(&mut self) -> std::result::Result<bool, Failure> {
        let slots = self.shared.slots;
        let mut pending = false;
        self.new.clear();
        for slot in 0..SLOTS {
            let timestamp = slots.timestamp(slot);
            if timestamp != self.seen[slot] {
                self.new.push((timestamp, slot));
            } else if slots.claimed(slot) {
                pending = true;
            }
        }
        self.new.sort_unstable();
        for index in 0..self.new.len() {
            let (timestamp, slot) = self.new[index];
            self.seen[slot] = timestamp;
            let wait = match self.shared.deliver(slot) {
                Ok(Some(wait)) => wait,
                Ok(None) => {
                    slots.acknowledge(slot);
                    continue;
                }
                Err(failure) => {
                    self.shared.refused(slot, failure)?;
                    continue;
                }
            };
            // Install the read before releasing the claim. The GPU's 64-bit wait
            // sees a nonzero claim or reader count until every earlier read finishes.
            slots.add_reader(slot);
            let delivered = self.shown.send(Shown { slots, slot, wait, since: Instant::now() });
            slots.acknowledge(slot);
            if delivered.is_err() {
                return Err(Failure::new(result::SHUTDOWN, "the display release thread has stopped"));
            }
        }
        Ok(pending)
    }
}

/// The release thread.
struct Release {
    shared: Arc<Shared>,
    /// Delivered flips in delivery order: VideoOut reads an output's buffers in that order.
    shown: VecDeque<Shown>,
}

impl Release {
    fn new(shared: Arc<Shared>) -> Self {
        Self { shared, shown: VecDeque::new() }
    }

    fn run(mut self, delivered: Receiver<Shown>) {
        loop {
            if self.shown.is_empty() {
                match delivered.recv_timeout(IDLE_POLL) {
                    Ok(shown) => self.shown.push_back(shown),
                    Err(RecvTimeoutError::Timeout) if !self.shared.stop.load(Ordering::Acquire) => continue,
                    Err(_) => break,
                }
            }
            while let Ok(shown) = delivered.try_recv() {
                self.shown.push_back(shown);
            }
            if self.shared.stop.load(Ordering::Acquire) {
                break;
            }
            if let Err(failure) = self.release() {
                if failure.code != result::SHUTDOWN {
                    self.shared.flips.fail(&failure.message);
                }
                return;
            }
        }
        // No GPU wait may outlive the service.
        while let Ok(shown) = delivered.try_recv() {
            self.shown.push_back(shown);
        }
        self.shown.clear();
    }

    /// How long the oldest graphics batch still on the GPU has been there; zero when none is.
    fn graphics_waited(&self) -> Duration {
        match self.shared.graphics_since.load(Ordering::Acquire) {
            0 => Duration::ZERO,
            micros => (epoch() + Duration::from_micros(micros - 1)).elapsed(),
        }
    }

    /// Releases a buffer only after VideoOut completes its reuse ticket.
    fn release(&mut self) -> std::result::Result<(), Failure> {
        if let Some(oldest) = self.shown.front() {
            oldest.wait.wait_for(RELEASE_STEP.as_millis() as u32)?;
        }
        let mut index = 0;
        while index < self.shown.len() {
            let shown = &self.shown[index];
            let read = shown.wait.wait_for(0)?;
            let waited = shown.since.elapsed();
            if read || (waited >= READ_LIMIT && self.graphics_waited() >= READ_LIMIT) {
                let slot = shown.slot;
                self.shown.remove(index);
                if !read {
                    let forced = self.shared.forced.fetch_add(1, Ordering::Relaxed) + 1;
                    if forced <= READ_LIMIT_REPORTS || forced % 1000 == 0 {
                        let (output, buffer) = DisplaySlot::output_buffer(slot);
                        crate::diag!("[agc] display: buffer {buffer} of output {output} given back unread after {waited:?} ({forced} so far, D155)");
                    }
                }
            } else {
                index += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod rendering_wait_tests {
    use super::*;

    #[test]
    fn rendering_wait_includes_mailbox_and_every_reader_in_one_sample() {
        let mut backing = vec![0u64; DisplaySlots::BYTES / 8];
        let slots = unsafe { DisplaySlots::new(backing.as_mut_ptr().cast()) };
        let slot = 3;
        let word = slots.quad(slot, DisplaySlot::STATE);
        assert_eq!(slots.rendering_wait_value(slot), Some(0));
        word.store(u64::from(DisplaySlot::BUSY), Ordering::Release);
        assert_eq!(slots.rendering_wait_value(slot), Some(1));
        slots.add_reader(slot);
        slots.add_reader(slot);
        slots.acknowledge(slot);
        assert_eq!(slots.rendering_wait_value(slot), Some(2u64 << 32));
        slots.finish_read(slot);
        assert_eq!(slots.rendering_wait_value(slot), Some(1u64 << 32));
        slots.finish_read(slot);
        assert_eq!(slots.rendering_wait_value(slot), Some(0));
        slots.finish_read(slot);
        assert_eq!(slots.rendering_wait_value(slot), Some(0), "cancellation must not underflow readers");
        assert_eq!(slots.rendering_wait_value(SLOTS), None);
    }

    #[test]
    fn cpu_mailbox_transitions_preserve_concurrent_reader_updates() {
        let mut backing = vec![0u64; DisplaySlots::BYTES / 8];
        let slots = unsafe { DisplaySlots::new(backing.as_mut_ptr().cast()) };
        let reader = std::thread::spawn(move || {
            for _ in 0..10_000 { slots.add_reader(0); slots.finish_read(0); }
        });
        for _ in 0..10_000 {
            slots.quad(0, DisplaySlot::STATE).fetch_or(u64::from(DisplaySlot::BUSY), Ordering::AcqRel);
            slots.acknowledge(0);
        }
        reader.join().unwrap();
        assert_eq!(slots.rendering_wait_value(0), Some(0));
    }
}
