//! Opt-in wall-clock phase counters. Disabled paths do not sample clocks or fences.
//! All counters have one owner: the device worker. No scheduling decision uses them.

use std::{
    sync::OnceLock,
    time::{Duration, Instant},
};

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("APS5_AGC_PROFILE_QUEUE").as_deref() == Ok("1"))
}

/// Snapshot immediately before recv_timeout. Only one front batch's mapped
/// monitored fence is sampled; no KMT query or retirement is performed.
#[derive(Clone, Copy, Debug, Default)]
pub struct QueueState {
    pub running_queues: usize,
    pub waiting_queues: usize,
    pub retired_total: u64,
    pub fence_sampled: bool,
    pub fence_ready: bool,
}

struct Window {
    last: Instant,
}
impl Window {
    fn new() -> Self {
        let now = Instant::now();
        let _ = origin();
        Self { last: now }
    }
    #[cfg(any(all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu")))]
    fn due(&self) -> bool {
        self.last.elapsed() >= Duration::from_secs(1)
    }
    fn take(&mut self, force: bool) -> Option<(f64, f64)> {
        let now = Instant::now();
        if !force && now.duration_since(self.last) < Duration::from_secs(1) {
            return None;
        }
        let span = now.duration_since(self.last).as_secs_f64() * 1000.0;
        self.last = now;
        Some((now.duration_since(*origin()).as_secs_f64() * 1000.0, span))
    }
}

fn origin() -> &'static Instant {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now)
}
fn ms(nanos: u128) -> f64 {
    nanos as f64 / 1_000_000.0
}

#[derive(Default)]
struct WorkerCounts {
    receives: u64,
    timeouts: u64,
    event_wakes: u64,
    completed_skips: u64,
    tasks: u64,
    submissions: u64,
    advances: u64,
    accepted: u64,
    busy_receives: u64,
    fence_samples: u64,
    fence_ready: u64,
    no_batch_busy: u64,
    after_retire: u64,
    recv: u128,
    /// The longest single receive and task phase: a wait past its interval means the thread
    /// did not run (B106).
    recv_max: u128,
    take_max: u128,
    arm: u128,
    take: u128,
    advance: u128,
    /// The longest single advance: a step that long leaves the warm queues unfed unless it feeds
    /// them itself (B106).
    advance_max: u128,
    ack: u128,
    ready_fence_recv: u128,
    no_batch_recv: u128,
    after_retire_recv: u128,
    running_max: usize,
    waiting_max: usize,
}

pub(crate) struct WorkerProfile {
    window: Window,
    counts: WorkerCounts,
    last_retired: u64,
}
impl WorkerProfile {
    pub(crate) fn optional() -> Option<Self> {
        enabled().then(|| Self {
            window: Window::new(),
            counts: WorkerCounts::default(),
            last_retired: 0,
        })
    }
    pub(crate) fn received(
        &mut self,
        elapsed: Duration,
        busy: bool,
        source: super::device::WakeSource,
        state: Option<QueueState>,
    ) {
        let c = &mut self.counts;
        let ns = elapsed.as_nanos();
        c.receives += 1;
        c.timeouts += u64::from(source == super::device::WakeSource::Timeout);
        c.event_wakes += u64::from(source == super::device::WakeSource::Event);
        c.completed_skips += u64::from(source == super::device::WakeSource::Completed);
        c.busy_receives += u64::from(busy);
        c.recv += ns;
        c.recv_max = c.recv_max.max(ns);
        if let Some(s) = state {
            c.running_max = c.running_max.max(s.running_queues);
            c.waiting_max = c.waiting_max.max(s.waiting_queues);
            c.fence_samples += u64::from(s.fence_sampled);
            if s.fence_ready {
                c.fence_ready += 1;
                c.ready_fence_recv += ns;
            }
            if busy && s.running_queues == 0 {
                c.no_batch_busy += 1;
                c.no_batch_recv += ns;
            }
            if s.retired_total > self.last_retired {
                c.after_retire += 1;
                c.after_retire_recv += ns;
            }
            self.last_retired = s.retired_total;
        }
    }
    pub(crate) fn task(&mut self, submission: bool) {
        self.counts.tasks += 1;
        self.counts.submissions += u64::from(submission);
    }
    pub(crate) fn arming(&mut self, elapsed: Duration) {
        self.counts.arm += elapsed.as_nanos();
    }
    pub(crate) fn take_work(&mut self, elapsed: Duration) {
        self.counts.take += elapsed.as_nanos();
        self.counts.take_max = self.counts.take_max.max(elapsed.as_nanos());
    }
    pub(crate) fn advance(&mut self, elapsed: Duration) {
        self.counts.advances += 1;
        self.counts.advance += elapsed.as_nanos();
        self.counts.advance_max = self.counts.advance_max.max(elapsed.as_nanos());
    }
    pub(crate) fn acknowledge(&mut self, elapsed: Duration, count: usize) {
        self.counts.ack += elapsed.as_nanos();
        self.counts.accepted += count as u64;
    }
    pub(crate) fn report(&mut self, force: bool) {
        let Some((at, span)) = self.window.take(force) else {
            return;
        };
        let c = std::mem::take(&mut self.counts);
        crate::diag!("[agc-queue-profile] worker at_ms={at:.3} span_ms={span:.3} recv_ms={:.3} recv_max_ms={:.3} arm_ms={:.3} take_ms={:.3} take_max_ms={:.3} advance_ms={:.3} advance_max_ms={:.3} ack_ms={:.3} recv={} timeouts={} event_wakes={} completed_skips={} busy_recv={} tasks={} submit_tasks={} advances={} accepted={} fence_samples={} recv_fence_ready={} recv_fence_ready_ms={:.3} recv_no_batch_busy={} recv_no_batch_busy_ms={:.3} recv_after_retire={} recv_after_retire_ms={:.3} running_queues_max={} waiting_queues_max={}",
            ms(c.recv), ms(c.recv_max), ms(c.arm), ms(c.take), ms(c.take_max), ms(c.advance), ms(c.advance_max), ms(c.ack), c.receives, c.timeouts, c.event_wakes, c.completed_skips, c.busy_receives,
            c.tasks, c.submissions, c.advances, c.accepted, c.fence_samples, c.fence_ready, ms(c.ready_fence_recv),
            c.no_batch_busy, ms(c.no_batch_recv), c.after_retire,
            ms(c.after_retire_recv), c.running_max, c.waiting_max);
    }
}

#[cfg(any(all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu")))]
mod host {
    use super::*;
    use crate::backend::platform::QueueTimings;

    pub(crate) struct PollSample {
        start: Instant,
        lap: Instant,
        phases: [u128; 6],
        retired_before: u64,
        running_before: bool,
    }
    impl PollSample {
        pub(crate) fn mark(&mut self, phase: usize) {
            let now = Instant::now();
            self.phases[phase] += now.duration_since(self.lap).as_nanos();
            self.lap = now;
        }
    }

    pub(crate) struct BatchSample {
        start: Instant,
        lap: Instant,
        phases: [u128; 4],
    }
    impl BatchSample {
        pub(crate) fn mark(&mut self, phase: usize) {
            let now = Instant::now();
            self.phases[phase] += now.duration_since(self.lap).as_nanos();
            self.lap = now;
        }
    }

    #[derive(Default)]
    struct Counts {
        polls: u64,
        no_retire: u64,
        pending_no_retire: u64,
        errors: u64,
        retired: u64,
        batches: u64,
        source_dw: u64,
        main_ibs: u64,
        main_dw: u64,
        preamble_dw: u64,
        poll_ns: u128,
        poll_phases: [u128; 6],
        batch_ns: u128,
        batch_phases: [u128; 4],
        /// The longest poll and batch, and the phase that took most of each.
        poll_max: (u128, usize),
        batch_max: (u128, usize),
    }

    /// The phases of a poll ([`PollSample::mark`]) and of a batch ([`BatchSample::mark`]).
    const POLL_PHASES: [&str; 6] = ["report", "device_poll", "image_writes", "frame", "pump", "warm"];
    const BATCH_PHASES: [&str; 4] = ["residency", "images", "targets", "submit"];

    fn longest(phases: &[u128]) -> usize {
        (0..phases.len()).max_by_key(|&index| phases[index]).unwrap_or(0)
    }

    pub(crate) struct HostProfile {
        window: Window,
        counts: Counts,
        pub(crate) retired_total: u64,
    }
    impl HostProfile {
        pub(crate) fn optional() -> Option<Self> {
            enabled().then(|| Self {
                window: Window::new(),
                counts: Counts::default(),
                retired_total: 0,
            })
        }
        pub(crate) fn begin_poll(&self, running: bool) -> PollSample {
            let now = Instant::now();
            PollSample {
                start: now,
                lap: now,
                phases: [0; 6],
                retired_before: self.retired_total,
                running_before: running,
            }
        }
        pub(crate) fn retired(&mut self, count: usize) {
            self.retired_total += count as u64;
            self.counts.retired += count as u64;
        }
        pub(crate) fn polled(&mut self, sample: PollSample, error: bool) {
            let c = &mut self.counts;
            c.polls += 1;
            c.errors += u64::from(error);
            let none = self.retired_total == sample.retired_before;
            c.no_retire += u64::from(none);
            c.pending_no_retire += u64::from(none && sample.running_before);
            let elapsed = sample.start.elapsed().as_nanos();
            c.poll_ns += elapsed;
            if elapsed > c.poll_max.0 {
                c.poll_max = (elapsed, longest(&sample.phases));
            }
            for (out, value) in c.poll_phases.iter_mut().zip(sample.phases) {
                *out += value;
            }
        }
        pub(crate) fn begin_batch(&self) -> BatchSample {
            let now = Instant::now();
            BatchSample {
                start: now,
                lap: now,
                phases: [0; 4],
            }
        }
        /// One kernel submission: `source_dw` dwords of the game's commands behind its stubs,
        /// `main_ibs` IBs of `main_dw` dwords written by the driver, and the preamble.
        pub(crate) fn batch(
            &mut self,
            sample: BatchSample,
            source_dw: u32,
            main_ibs: usize,
            main_dw: usize,
            preamble_dw: usize,
        ) {
            let c = &mut self.counts;
            c.batches += 1;
            c.source_dw += u64::from(source_dw);
            c.main_ibs += main_ibs as u64;
            c.main_dw += main_dw as u64;
            c.preamble_dw += preamble_dw as u64;
            let elapsed = sample.start.elapsed().as_nanos();
            c.batch_ns += elapsed;
            if elapsed > c.batch_max.0 {
                c.batch_max = (elapsed, longest(&sample.phases));
            }
            for (out, value) in c.batch_phases.iter_mut().zip(sample.phases) {
                *out += value;
            }
        }
        pub(crate) fn due(&self) -> bool {
            self.window.due()
        }
        pub(crate) fn report(&mut self, backend: QueueTimings, force: bool) {
            let Some((at, span)) = self.window.take(force) else {
                return;
            };
            let c = std::mem::take(&mut self.counts);
            let p = c.poll_phases;
            let f = c.batch_phases;
            crate::diag!("[agc-queue-profile] host at_ms={at:.3} span_ms={span:.3} polls={} poll_no_retire={} poll_pending_no_retire={} poll_errors={} retired_batches={} batches={} source_dw={} main_ibs={} main_dw={} preamble_dw={} poll_ms={:.3} report_ms={:.3} device_poll_ms={:.3} retire_ms={:.3} frame_ms={:.3} pump_ms={:.3} warm_ms={:.3} batch_ms={:.3} residency_ms={:.3} images_ms={:.3} targets_ms={:.3} submit_ms={:.3} poll_max_ms={:.3} poll_max_in={} batch_max_ms={:.3} batch_max_in={}",
                c.polls, c.no_retire, c.pending_no_retire, c.errors, c.retired, c.batches,
                c.source_dw, c.main_ibs, c.main_dw, c.preamble_dw, ms(c.poll_ns), ms(p[0]), ms(p[1]), ms(p[2]), ms(p[3]), ms(p[4]), ms(p[5]),
                ms(c.batch_ns), ms(f[0]), ms(f[1]), ms(f[2]), ms(f[3]),
                ms(c.poll_max.0), POLL_PHASES[c.poll_max.1], ms(c.batch_max.0), BATCH_PHASES[c.batch_max.1]);
            crate::diag!("[agc-queue-profile] backend at_ms={at:.3} span_ms={span:.3} submissions={} targets={} target_sets={} retired_targets={} hold_ms={:.3} poll_ms={:.3} ib_ms={:.3} encode_ms={:.3} kernel_ms={:.3} mark_ms={:.3} retire_ms={:.3} paging_ms={:.3} warm_gap_ms={:.3} warm_batches={} parks={} releases={} release_max_ms={:.3}",
                backend.submissions, backend.targets, backend.target_sets, backend.retired_targets, ms(backend.hold_nanos), ms(backend.poll_nanos),
                ms(backend.ib_nanos), ms(backend.encode_nanos), ms(backend.kernel_nanos), ms(backend.mark_nanos), ms(backend.retire_nanos), ms(backend.paging_nanos),
                ms(backend.warm_gap_nanos), backend.warm_batches, backend.parks, backend.releases, ms(backend.release_max_nanos));
        }
    }
}

#[cfg(any(all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu")))]
pub(crate) use host::HostProfile;
