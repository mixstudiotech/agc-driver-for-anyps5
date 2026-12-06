//! A frame snapshot (feature `capture`, `APS5_AGC_SNAPSHOT=<directory>`; PLAN.html §15.4): the
//! batches one frame of a title handed the kernel and the GPU-visible memory right after they
//! ran, which `agc-player` maps at the same addresses and runs again on the machine. Off unless
//! asked for, and the driver never reads one.
//!
//! `APS5_AGC_SNAPSHOT_AT=<seconds>` after the device opened (120 without it), or with
//! `APS5_AGC_SNAPSHOT_AT=file` once a file named `take` appears in the snapshot's directory (looked
//! for once a second, and removed), the device thread
//! starts ending its batches at the title's flips, which it finds by following the command
//! buffers a stub chains to: a title may flip from a buffer its stub only reaches. A frame is
//! the stubs that arrive after one flip up to the next. The snapshot watches one frame to
//! learn the labels the title's queues wait for each other with, and at its flip lets nothing
//! of the next frame run until the queues have run dry: what the labels hold then is what the
//! next frame starts from. That frame is the one kept: every batch as the kernel got it, with
//! the command memory its stubs reach as it was then. After its flip, again, only stubs that
//! arrived before it still go. Once the queues have run dry the caches are written back, every
//! other thread of the process is suspended so that nothing writes guest memory, and the memory
//! is written: the physical backings of the guest's imports, the driver memory the mirror maps
//! and the driver's own allocations. `file` describes what is on disk.
//!
//! What the snapshot holds is the end of the frame: a frame run again from it starts from
//! history one frame newer than the title's did, and from the labels as they were before it.
//!
//! `APS5_AGC_SNAPSHOT_PROGRAMS=<guest address>,...` keeps only a frame that runs one of those
//! guest programs: one whose translation a program register of the frame is set to, by a
//! SET_SH_REG or by the table a LOAD_SH_REG_INDEX names (a converted copy of the title's table,
//! [`TableCopies`], or guest memory). A frame that runs none is let go
//! at its flip, and the one after it is recorded once the queues have run dry: work a title does
//! once, such as the ray casts of a cloth being made, is found in whatever frame it comes.
//!
//! A frame may wait for work its title submits after its flip: a queue then waits in its IB for
//! a stub the snapshot holds back, and no queue gets further. When no queue has finished a batch
//! for [`STALL`], the oldest stub held back goes, and so on until the queues run dry: what goes
//! then belongs to the frame before the cut. Holding a frame back is only safe while nothing on
//! the GPU waits for long: a graphics batch that waits in its IB past the OS's two seconds
//! resets the GPU. A hold therefore ends after [`HOLD_LIMIT`], and the snapshot with it.
//!
//! `APS5_AGC_SNAPSHOT_AT=failure` keeps the last batches all the time instead, each with the
//! command memory its stubs reach, holds nothing back, and writes them with the memory when the
//! device fails: what the title had submitted when the GPU stopped, with the breadcrumbs
//! (`APS5_AGC_BREADCRUMBS=1`) that say how far it got. The GPU is not idle then, its caches are
//! not written back, and no labels are kept: such a snapshot is to be read, not run.
//!
//! `APS5_AGC_SNAPSHOT_AT=stall:<seconds>` keeps them the same way and writes them at the first
//! batch that has been on the GPU for a second ([`Self::at_stall`]), that many seconds after the
//! device opened or later: a hang resets the engine before the device fails, and what the queues
//! held when it stopped is gone by then. The seconds pass over a stall the title gets through.

pub mod file;

use self::file::{Batch, Binding, Image, Index, QueueId, QueueInit, Region, RegionKind, DATA_START, PAGE};
use crate::agc::driver::anyps5::GuestArena;
use crate::agc::driver::memory::GuestAccess;
use super::queue::copies::TableCopies;
use super::queue::reach::{MemoryWait, Reach};
use crate::backend::platform::QueueKind;
use crate::backend::{va, MemoryKind};
use crate::residency::{GuestResidency, ImportCache, Queue, PlatformWindow};
use crate::{Buffer, Error, ErrorKind, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

impl From<QueueKind> for QueueId {
    fn from(kind: QueueKind) -> Self {
        match kind {
            QueueKind::Graphics => Self::Graphics,
            QueueKind::Compute => Self::Compute,
            QueueKind::ComputeQueue(index) => Self::ComputeQueue(index),
            QueueKind::Driver => Self::Driver,
            // The keeper's parks are never recorded: as driver work if one were.
            QueueKind::Keeper => Self::Driver,
        }
    }
}

impl From<QueueId> for QueueKind {
    fn from(queue: QueueId) -> Self {
        match queue {
            QueueId::Graphics => Self::Graphics,
            QueueId::Compute => Self::Compute,
            QueueId::ComputeQueue(index) => Self::ComputeQueue(index),
            QueueId::Driver => Self::Driver,
        }
    }
}

/// The GL2 policy of a backing as [`Region::policy`] has it.
pub fn cache_code(cache: ImportCache) -> u8 {
    match cache {
        ImportCache::Bypass => 0,
        ImportCache::Cached => 1,
        ImportCache::Noncoherent => 2,
        ImportCache::Coherent => 3,
    }
}

pub fn cache_of(code: u8) -> ImportCache {
    match code {
        1 => ImportCache::Cached,
        2 => ImportCache::Noncoherent,
        3 => ImportCache::Coherent,
        _ => ImportCache::Bypass,
    }
}

/// The kind of driver memory as [`Region::policy`] has it.
pub fn kind_code(kind: MemoryKind) -> u8 {
    match kind {
        MemoryKind::Code => 0,
        MemoryKind::Data => 1,
        MemoryKind::Device => 2,
        MemoryKind::Readback => 3,
        MemoryKind::Commands => 4,
    }
}

pub fn kind_of(code: u8) -> MemoryKind {
    match code {
        0 => MemoryKind::Code,
        1 => MemoryKind::Data,
        3 => MemoryKind::Readback,
        4 => MemoryKind::Commands,
        _ => MemoryKind::Device,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum State {
    /// Before the time asked for.
    Waiting,
    /// Batches end at the title's flips; the next flip starts the frame that is watched.
    Armed,
    /// A frame is watched for the labels it waits for; its flip ends it.
    Watching,
    /// The watched frame's flip has gone to the kernel: nothing that arrived after it goes
    /// until the queues have run dry and the labels are read.
    Settling,
    /// The frame's batches are kept; its flip ends it.
    Recording,
    /// The frame's flip has gone to the kernel: nothing that arrived after it goes until the
    /// memory is written.
    Draining,
    /// The last batches are kept until the device fails.
    Rolling,
    Done,
}

/// What the device does for a snapshot that holds a frame back, once the queues have run dry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Hold {
    /// Read the labels: the frame to keep starts from them.
    Labels,
    /// Write the memory.
    Memory,
}

/// Batches of a frame before the snapshot gives up: a title that never flips.
const MAX_BATCHES: usize = 4096;
/// Batches kept for a failure at least: a few frames of a title with ten queues.
const ROLLING: usize = 64;
/// How long the queues may take to run dry while the next frame is held back. A frame takes a
/// fraction of this; a batch that waits for what is held back is let go well inside the OS's
/// two seconds for a graphics submission.
const HOLD_LIMIT: Duration = Duration::from_millis(1200);
/// How long no queue may finish a batch before the oldest stub held back goes.
const STALL: Duration = Duration::from_millis(200);
/// SH dwords (from 0x2c00) that hold a program's address, bits 39:8: SPI_SHADER_PGM_LO of PS,
/// GS, ES, HS, LS and COMPUTE_PGM_LO.
const PROGRAM_LO: [u32; 6] = [0x008, 0x088, 0x0c8, 0x108, 0x148, 0x20c];

/// A stub that waits to go to the kernel: its arrival number, and whether it flips once known.
struct Arrival {
    number: u64,
    flips: Option<bool>,
}

/// The frame snapshot of a run.
pub struct FrameSnapshot {
    directory: PathBuf,
    /// When the frame is taken: at a time, or when a file appears (the file and when to look for
    /// it next).
    at: Option<Instant>,
    trigger: Option<(PathBuf, Instant)>,
    state: State,
    /// The display slots, whose claim is a flip: address and bytes.
    display: (u64, u64),
    /// Stubs taken so far, and those still waiting, by hardware queue.
    arrived: u64,
    waiting: BTreeMap<Queue, VecDeque<Arrival>>,
    /// While a frame is held back: the arrival number of the last stub that may go (the one
    /// whose flip started the hold, or the last let go since), and when the hold started.
    admitted: u64,
    ended: Instant,
    /// The queues' progress (the sum of their completed serials) when it last changed, and when.
    progress: (u64, Instant),
    /// Stubs let go during the holds so far.
    released: usize,
    /// The memory the title's queues wait for, in 8-byte units, and what it held before the frame.
    labels: BTreeSet<u64>,
    values: Vec<(u64, u64)>,
    batches: Vec<Batch>,
    /// A recorded frame of fewer batches is let go and the next one tried
    /// (`APS5_AGC_SNAPSHOT_MIN_BATCHES`): a title can show frames of another kind in between.
    min_batches: usize,
    /// The guest programs one of which a recorded frame must run, or it is let go
    /// (`APS5_AGC_SNAPSHOT_PROGRAMS`), and the program addresses (bits 39:8) the frame being
    /// recorded has set so far.
    wanted: Vec<u64>,
    set: HashSet<u32>,
    /// The checksum of each command buffer kept, by address and dwords: memory that has not
    /// changed since is kept once.
    kept: HashMap<(u64, u32), u32>,
    /// From when a stalled batch writes the snapshot (`stall:<seconds>`).
    stall_after: Option<Instant>,
}

impl FrameSnapshot {
    /// The snapshot `APS5_AGC_SNAPSHOT` asks for; `display` is the address and the bytes of the
    /// display slots.
    pub fn from_env(display: (u64, u64)) -> Option<Self> {
        let directory = PathBuf::from(std::env::var_os("APS5_AGC_SNAPSHOT")?);
        let at = std::env::var("APS5_AGC_SNAPSHOT_AT").ok();
        let at = at.as_deref().map(str::trim);
        let stall: Option<u64> = at.and_then(|at| at.strip_prefix("stall:")).and_then(|seconds| seconds.parse().ok());
        let failure = at == Some("failure") || stall.is_some();
        let file = at == Some("file");
        let seconds = at.and_then(|seconds| seconds.parse().ok()).unwrap_or(120);
        let now = Instant::now();
        let trigger = file.then(|| (directory.join("take"), now));
        let wanted: Vec<u64> = std::env::var("APS5_AGC_SNAPSHOT_PROGRAMS")
            .map(|list| list.split(',').filter_map(|address| u64::from_str_radix(address.trim().trim_start_matches("0x"), 16).ok()).collect())
            .unwrap_or_default();
        if !wanted.is_empty() {
            crate::diag!("[agc] frame snapshot: only a frame that runs one of the guest programs {wanted:x?} is kept");
        }
        if let Some(stall) = stall {
            crate::diag!("[agc] frame snapshot: the last {ROLLING} batches go to {} with the memory at the first batch stalled {stall} s from now or later, or when the device fails", directory.display());
        } else if failure {
            crate::diag!("[agc] frame snapshot: the last {ROLLING} batches go to {} with the memory when the device fails", directory.display());
        } else if let Some((take, _)) = &trigger {
            crate::diag!("[agc] frame snapshot: a frame goes to {} once {} appears", directory.display(), take.display());
        } else {
            crate::diag!("[agc] frame snapshot: a frame {seconds} s from now goes to {}", directory.display());
        }
        Some(Self {
            directory,
            at: (!file).then(|| now + Duration::from_secs(seconds)),
            trigger,
            state: if failure { State::Rolling } else { State::Waiting },
            display,
            arrived: 0,
            waiting: BTreeMap::new(),
            admitted: 0,
            ended: now,
            progress: (0, now),
            released: 0,
            labels: BTreeSet::new(),
            values: Vec::new(),
            batches: Vec::new(),
            kept: HashMap::new(),
            min_batches: std::env::var("APS5_AGC_SNAPSHOT_MIN_BATCHES").ok().and_then(|count| count.trim().parse().ok()).unwrap_or(0),
            wanted,
            set: HashSet::new(),
            stall_after: stall.map(|seconds| now + Duration::from_secs(seconds)),
        })
    }

    /// Whether the file that takes the frame has appeared (`file`), looked for once a second.
    fn triggered(&mut self, now: Instant) -> bool {
        let Some((take, next)) = &mut self.trigger else { return false };
        if now < *next {
            return false;
        }
        *next = now + Duration::from_secs(1);
        if !take.exists() {
            return false;
        }
        let _ = std::fs::remove_file(&*take);
        self.trigger = None;
        true
    }

    /// A stub joined `queue`'s waiting ones.
    pub fn arrived(&mut self, queue: Queue) {
        self.arrived += 1;
        self.waiting.entry(queue).or_default().push_back(Arrival { number: self.arrived, flips: None });
    }

    fn holds(&self) -> bool {
        matches!(self.state, State::Settling | State::Draining)
    }

    /// How many of `queue`'s first `count` waiting stubs may go to the kernel now, and whether
    /// their batch ends at a flip ([`Self::flips`]).
    pub fn admit(&mut self, queue: Queue, count: usize, now: Instant) -> (usize, bool) {
        if self.state == State::Waiting && (self.at.is_some_and(|at| now >= at) || self.triggered(now)) {
            self.state = State::Armed;
            crate::diag!("[agc] frame snapshot: batches end at the title's flips from stub {} on", self.arrived);
        }
        match self.state {
            State::Waiting | State::Done | State::Rolling => (count, false),
            State::Armed | State::Watching | State::Recording => (count, true),
            State::Settling | State::Draining => {
                let before = self.waiting.get(&queue).map_or(0, |waiting| waiting.iter().take_while(|arrival| arrival.number <= self.admitted).count());
                (count.min(before), false)
            }
        }
    }

    /// Whether `queue`'s waiting stub `place`, the command buffer of `dwords` at `address`,
    /// flips: whether a buffer it reaches claims a display slot.
    pub fn flips<A: GuestArena + ?Sized>(&mut self, queue: Queue, place: usize, address: u64, dwords: u32, arena: &Arc<A>) -> bool {
        if let Some(Some(known)) = self.waiting.get(&queue).and_then(|waiting| waiting.get(place)).map(|arrival| arrival.flips) {
            return known;
        }
        let mut flips = false;
        let display = self.display;
        let mut access = GuestAccess::new(arena.clone());
        Reach::walk(address, dwords, &mut access, |_, _| {}, |packet| flips |= Self::claims_display(display, packet));
        if let Some(arrival) = self.waiting.get_mut(&queue).and_then(|waiting| waiting.get_mut(place)) {
            arrival.flips = Some(flips);
        }
        flips
    }

    /// An ATOMIC_MEM on the state of a display slot: how a flip starts.
    fn claims_display((slots, bytes): (u64, u64), packet: &[u32]) -> bool {
        const ATOMIC_MEM: u32 = 0x1e;
        (packet[0] >> 8) & 0xff == ATOMIC_MEM && packet.len() >= 4 && {
            let address = u64::from(packet[2]) | u64::from(packet[3]) << 32;
            address >= slots && address - slots < bytes
        }
    }

    /// `queue`'s first `count` waiting stubs went to the kernel as the batch `batch` makes;
    /// `flip` when the last of them flips. `programs` gives every translation so far (its host
    /// address, guest program and stage), asked for at a recorded frame's flip when only a frame
    /// that runs certain programs is kept; `copies` holds the register tables LOADs read.
    #[allow(clippy::too_many_arguments)]
    pub fn flushed<A: GuestArena + ?Sized>(&mut self, queue: Queue, count: usize, flip: bool, batch: impl FnOnce() -> Batch, programs: impl FnOnce() -> Vec<(u64, u64, u8)>, copies: &TableCopies, arena: &Arc<A>) {
        let waiting = self.waiting.entry(queue).or_default();
        let last = waiting.drain(..count.min(waiting.len())).last().map_or(0, |arrival| arrival.number);
        if self.state == State::Rolling {
            // Every batch whole: one kept before it may be gone when the device fails.
            let mut batch = batch();
            let mut access = GuestAccess::new(arena.clone());
            for &(address, dwords) in &batch.stubs {
                let buffers = &mut batch.buffers;
                Reach::walk(address, dwords, &mut access, |base, words| buffers.push((base, words.to_vec())), |_| {});
            }
            self.batches.push(batch);
            if self.batches.len() >= 2 * ROLLING {
                self.batches.drain(..ROLLING);
            }
            return;
        }
        if matches!(self.state, State::Waiting | State::Armed | State::Done) {
            if self.state == State::Armed && flip {
                self.state = State::Watching;
                crate::diag!("[agc] frame snapshot: {queue:?} flipped at stub {last}; the next frame is watched for its labels");
            }
            return;
        }
        let mut batch = batch();
        batch.flip = flip;
        let mut access = GuestAccess::new(arena.clone());
        let keep = matches!(self.state, State::Recording | State::Draining);
        let watch = self.state == State::Recording && !self.wanted.is_empty();
        let mut tables = Vec::new();
        for &(address, dwords) in &batch.stubs {
            let (labels, kept, buffers, set) = (&mut self.labels, &mut self.kept, &mut batch.buffers, &mut self.set);
            Reach::walk(
                address,
                dwords,
                &mut access,
                |base, words| {
                    if keep {
                        // SAFETY: the words `walk` just read.
                        let checksum = crc32fast::hash(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) });
                        if kept.insert((base, words.len() as u32), checksum) != Some(checksum) {
                            buffers.push((base, words.to_vec()));
                        }
                    }
                },
                |packet| {
                    labels.extend(MemoryWait::decode(packet).map(|wait| wait.address & !7));
                    if watch {
                        Self::programs_set(packet, set, &mut tables);
                    }
                },
            );
        }
        for (address, pairs) in tables {
            // SAFETY: guest memory readable for the pairs, as just checked.
            let guest = access.accessible(address, pairs as u64 * 8, false).then(|| unsafe { std::slice::from_raw_parts(address as *const u32, pairs * 2) });
            if let Some(words) = guest.or_else(|| copies.published(address, pairs * 2)) {
                self.set.extend(words.chunks_exact(2).filter(|pair| PROGRAM_LO.contains(&(pair[0] & 0xffff))).map(|pair| pair[1]));
            }
        }
        match self.state {
            State::Watching if flip => self.hold(State::Settling, last),
            State::Recording | State::Draining => {
                self.batches.push(batch);
                if self.state == State::Recording && flip && self.batches.len() < self.min_batches {
                    crate::diag!("[agc] frame snapshot: the frame had {} batches, fewer than {}; a later one is tried", self.batches.len(), self.min_batches);
                    self.state = State::Armed;
                    self.batches = Vec::new();
                    self.kept = HashMap::new();
                    self.labels = BTreeSet::new();
                    self.values = Vec::new();
                    self.set = HashSet::new();
                } else if self.state == State::Recording && flip && !self.runs_wanted(programs) {
                    // The labels learnt so far stay: the next frame starts from them once the
                    // queues have run dry.
                    crate::diag!("[agc] frame snapshot: the frame ran none of the programs asked for; the next one is recorded");
                    self.batches = Vec::new();
                    self.kept = HashMap::new();
                    self.hold(State::Settling, last);
                } else if self.state == State::Recording && flip {
                    self.hold(State::Draining, last);
                } else if self.batches.len() >= MAX_BATCHES {
                    crate::diag!("[agc] frame snapshot: given up after {MAX_BATCHES} batches without a flip");
                    self.abandon();
                }
            }
            _ => {}
        }
    }

    /// The program addresses a packet sets ([`PROGRAM_LO`]): those of a SET_SH_REG go to `set`;
    /// a LOAD_SH_REG_INDEX of offset-and-data pairs at a direct address goes to `tables` (its
    /// address and pairs), to be read once the walk is done.
    fn programs_set(packet: &[u32], set: &mut HashSet<u32>, tables: &mut Vec<(u64, usize)>) {
        const LOAD_SH_REG_INDEX: u32 = 0x63;
        const SET_SH_REG: u32 = 0x76;
        match (packet[0] >> 8) & 0xff {
            SET_SH_REG if packet.len() >= 3 => {
                let first = packet[1] & 0xffff;
                set.extend(packet[2..].iter().enumerate().filter(|&(place, _)| PROGRAM_LO.contains(&(first + place as u32))).map(|(_, &value)| value));
            }
            LOAD_SH_REG_INDEX if packet.len() >= 5 && packet[1] & 3 == 0 && packet[3] >> 31 != 0 => {
                tables.push((u64::from(packet[1] & !3) | u64::from(packet[2]) << 32, (packet[4] & 0x3fff) as usize));
            }
            _ => {}
        }
    }

    /// Whether the frame just recorded ran one of the programs asked for, by the translations
    /// `programs` gives (always, when none were asked for). Forgets what the frame set.
    fn runs_wanted(&mut self, programs: impl FnOnce() -> Vec<(u64, u64, u8)>) -> bool {
        let set = std::mem::take(&mut self.set);
        self.wanted.is_empty() || programs().iter().any(|&(host, guest, _)| self.wanted.contains(&guest) && set.contains(&((host >> 8) as u32)))
    }

    /// Nothing that arrived after stub `last` goes to the kernel from now on.
    fn hold(&mut self, state: State, last: u64) {
        let held: usize = self.waiting.values().map(|waiting| waiting.iter().filter(|arrival| arrival.number > last).count()).sum();
        crate::diag!("[agc] frame snapshot: flipped at stub {last}; {held} stubs held back until the queues run dry ({state:?})");
        let now = Instant::now();
        self.state = state;
        self.admitted = last;
        self.ended = now;
        self.progress = (u64::MAX, now);
    }

    /// While a frame is held back and the queues have not run dry: `progress` is the sum of
    /// their completed serials. When it has not changed for [`STALL`], the oldest stub held back
    /// may go. Returns whether one may.
    pub fn stalled(&mut self, progress: u64, now: Instant) -> bool {
        if progress != self.progress.0 {
            self.progress = (progress, now);
            return false;
        }
        if now.saturating_duration_since(self.progress.1) < STALL {
            return false;
        }
        let Some(next) = self.waiting.values().flat_map(|waiting| waiting.iter()).map(|arrival| arrival.number).filter(|&number| number > self.admitted).min() else {
            return false;
        };
        self.admitted = next;
        self.released += 1;
        self.progress.1 = now;
        crate::diag!("[agc] frame snapshot: no queue has finished a batch for {STALL:?}; stub {next}, held back, goes");
        true
    }

    /// What the device is to do once the queues have run dry, while the snapshot holds the next
    /// frame back.
    pub fn held(&self) -> Option<Hold> {
        match self.state {
            State::Settling => Some(Hold::Labels),
            State::Draining => Some(Hold::Memory),
            _ => None,
        }
    }

    /// Whether every stub that may go during the hold has gone to the kernel.
    pub fn flushed_out(&self) -> bool {
        self.waiting.values().all(|waiting| waiting.front().is_none_or(|arrival| arrival.number > self.admitted))
    }

    /// Whether the queues have taken longer to run dry than the next frame may be held back.
    pub fn overdue(&self, now: Instant) -> bool {
        self.holds() && now.saturating_duration_since(self.ended) > HOLD_LIMIT
    }

    /// Whether the snapshot is the one a device failure writes.
    pub fn at_failure(&self) -> bool {
        self.state == State::Rolling
    }

    /// Whether a batch that has stalled now writes the snapshot (`stall:<seconds>`).
    pub fn at_stall(&self, now: Instant) -> bool {
        self.state == State::Rolling && self.stall_after.is_some_and(|after| now >= after)
    }

    /// Gives the snapshot up: the device goes on as without one.
    pub fn abandon(&mut self) {
        self.state = State::Done;
        self.batches = Vec::new();
        self.kept = HashMap::new();
        self.labels = BTreeSet::new();
    }

    /// Reads the labels: the frame that starts now is the one kept. The GPU is idle and its
    /// caches are written back.
    pub fn read_labels<A: GuestArena + ?Sized>(&mut self, arena: &Arc<A>) {
        let mut access = GuestAccess::new(arena.clone());
        self.values = self
            .labels
            .iter()
            // Guest memory only: the display slots a flip waits for are the driver's.
            .filter(|&&address| (va::GUEST_WINDOW_BASE..va::GUEST_END).contains(&address) && access.accessible(address, 8, false))
            // SAFETY: readable, as just checked.
            .map(|&address| (address, unsafe { std::ptr::read_volatile(address as *const u64) }))
            .collect();
        crate::diag!(
            "[agc] frame snapshot: the frame starts after stub {} ({} let go while held back, {:?} after the cut), from {} labels of {} waited for",
            self.admitted,
            self.released,
            self.ended.elapsed(),
            self.values.len(),
            self.labels.len()
        );
        self.state = State::Recording;
    }

    /// Writes the frame: the memory `residency` has on the GPU and `driver`, with every other
    /// thread of the process suspended meanwhile, then the index. The GPU is idle and its
    /// caches are written back.
    ///
    /// Each of `driver` comes with the bytes of it that are in use: the rest is not read, and
    /// reads as zero in the snapshot. The guest programs of `programs` no binding covers are
    /// read from `arena` ([`Self::uncovered_programs`]).
    #[allow(clippy::too_many_arguments)]
    pub fn write<A: GuestArena + ?Sized>(&mut self, residency: &GuestResidency<PlatformWindow>, driver: &[(&Buffer, usize)], queues: Vec<QueueInit>, images: Vec<Image>, programs: Vec<(u64, u64, u8)>, names: Vec<(String, u64)>, translations: (Vec<super::program::TranslationRecord>, super::program::TranslationTargets), arena: &Arc<A>) -> Result<()> {
        let started = Instant::now();
        let failed = |what: &str, error: std::io::Error| Error::new(ErrorKind::System, format!("frame snapshot: {what}: {error}"));
        let window = residency.window().guest_window();
        let mut sources: Vec<Source> = Vec::new();
        let mut source = |kind, id, address, policy, buffer: &Buffer, used: usize, offset: usize| -> Result<()> {
            if let Some((cpu, bytes)) = buffer.mapping() {
                let available = bytes.checked_sub(offset).ok_or_else(|| Error::invalid("snapshot mirror offset exceeds its physical backing"))?;
                let bytes = if matches!(kind, RegionKind::Mirror) { used } else { available };
                if bytes > available { return Err(Error::invalid("snapshot mirror fragment exceeds its physical backing")); }
                // SAFETY: checked above against the live allocation's mapped byte count.
                let cpu = unsafe { cpu.add(offset) };
                sources.push(Source { region: Region::new(kind, id, address, bytes as u64, policy), cpu, used: used.min(bytes) });
            }
            Ok(())
        };
        for (id, buffer) in window.backings() {
            source(RegionKind::Backing, id, buffer.address(), cache_code(residency.backing_cache(id).unwrap_or(ImportCache::Bypass)), buffer, usize::MAX, 0)?;
        }
        for (guest, bytes, offset, buffer) in window.mirror_runs() {
            source(RegionKind::Mirror, bytes, guest, kind_code(MemoryKind::Device), buffer, bytes as usize, offset as usize)?;
        }
        for (place, &(buffer, used)) in driver.iter().enumerate() {
            source(RegionKind::Driver, place as u64, buffer.address(), kind_code(buffer.kind()), buffer, used, 0)?;
        }
        let bindings: Vec<Binding> = window.bindings().map(|(guest, bytes, backing, offset)| Binding { guest, bytes, backing, offset }).collect();
        let program_images = Self::uncovered_programs(&bindings, &programs, arena);
        for (place, (address, bytes)) in program_images.iter().enumerate() {
            sources.push(Source { region: Region::new(RegionKind::Program, place as u64, *address, bytes.len() as u64, 0), cpu: bytes.as_ptr(), used: bytes.len() });
        }
        let mut index = Index {
            regions: Vec::new(),
            bindings,
            sparse: residency.sparse_ranges().into_iter().map(|range| (range.address, range.bytes)).collect(),
            queues,
            batches: std::mem::take(&mut self.batches),
            labels: std::mem::take(&mut self.values),
            images,
            programs,
            names,
            translations: translations.0,
            translation_targets: Some(translations.1),
            translation_switches: super::program::translation_switches(),
        };
        self.abandon();
        std::fs::create_dir_all(&self.directory).map_err(|error| failed("its directory", error))?;
        let mut file = File::create(self.directory.join("frame.bin")).map_err(|error| failed("frame.bin", error))?;
        Index::start(&mut file).map_err(|error| failed("the header", error))?;
        let mut bounce = vec![0u8; 1 << 20];
        // Nothing below allocates, prints or takes a lock until the threads run again: one of
        // them may hold the heap's or the standard streams'.
        let world = World::stop();
        let written = write_regions(&mut file, &mut sources, &mut bounce);
        let stopped = world.0.len();
        drop(world);
        let end = written.map_err(|error| failed("the memory", error))?;
        index.regions = sources.into_iter().map(|source| source.region).collect();
        index.finish(&mut file, end).map_err(|error| failed("the index", error))?;
        let total = |kind: RegionKind| index.regions.iter().filter(|region| region.kind == kind).fold((0u64, 0u64, 0u64), |(count, bytes, kept), region| (count + 1, bytes + region.bytes, kept + region.kept()));
        let line = |name: &str, (count, bytes, kept): (u64, u64, u64)| format!("{count} {name} of {} MiB ({} MiB not zero)", bytes >> 20, kept >> 20);
        crate::diag!(
            "[agc] frame snapshot: {} stubs let go while held back in all; {} batches ({} stubs, {} command buffers of {} dwords), {}, {}, {}, {}, {} bindings, {} images, {} labels; {} MiB written in {:?} with {stopped} threads suspended",
            self.released,
            index.batches.len(),
            index.batches.iter().map(|batch| batch.stubs.len()).sum::<usize>(),
            index.batches.iter().map(|batch| batch.buffers.len()).sum::<usize>(),
            index.batches.iter().flat_map(|batch| &batch.buffers).map(|(_, words)| words.len()).sum::<usize>(),
            line("backings", total(RegionKind::Backing)),
            line("mirror runs", total(RegionKind::Mirror)),
            line("driver allocations", total(RegionKind::Driver)),
            line("programs outside GPU memory", total(RegionKind::Program)),
            index.bindings.len(),
            index.images.len(),
            index.labels.len(),
            end >> 20,
            started.elapsed(),
        );
        Ok(())
    }
}

impl FrameSnapshot {
    /// The guest programs of `programs` no binding covers, a title's own code in its executable,
    /// which is not GPU memory, as they are now: each from its page to the page past the
    /// compiler's footer behind it ("barefoot" at an 8-byte step within 0x9fff8 bytes of the
    /// program, then 48 bytes: what the PS5's tools read of a program), merged where they meet.
    /// A program whose footer is not there is left out.
    fn uncovered_programs<A: GuestArena + ?Sized>(bindings: &[Binding], programs: &[(u64, u64, u8)], arena: &Arc<A>) -> Vec<(u64, Vec<u8>)> {
        const FOOTER: u64 = u64::from_le_bytes(*b"barefoot");
        const FOOTER_BYTES: u64 = 48;
        const REACH: u64 = 0x9fff8;
        let page = PAGE as u64;
        let mut covered: Vec<(u64, u64)> = bindings.iter().map(|binding| (binding.guest, binding.guest + binding.bytes)).collect();
        covered.sort_unstable();
        let is_covered = |address: u64| {
            let after = covered.partition_point(|&(start, _)| start <= address);
            after.checked_sub(1).is_some_and(|at| address < covered[at].1)
        };
        let mut guests: Vec<u64> = programs.iter().map(|&(_, guest, _)| guest).filter(|&guest| !is_covered(guest)).collect();
        guests.sort_unstable();
        guests.dedup();
        let mut access = GuestAccess::new(arena.clone());
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        for guest in guests {
            let mut at = guest;
            while at <= guest + REACH {
                if (at == guest || at % page == 0) && !access.accessible(at & !(page - 1), page, false) {
                    break;
                }
                // SAFETY: guest memory of this process at its guest address, readable as just
                // checked for its page.
                if unsafe { std::ptr::read_unaligned(at as *const u64) } == FOOTER {
                    ranges.push((guest & !(page - 1), (at + FOOTER_BYTES).next_multiple_of(page)));
                    break;
                }
                at += 8;
            }
        }
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (start, end) in ranges {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        merged.into_iter().filter(|&(start, end)| access.accessible(start, end - start, false)).map(|(start, end)| {
            let mut bytes = vec![0u8; (end - start) as usize];
            // SAFETY: readable guest memory, as just checked.
            unsafe { std::ptr::copy_nonoverlapping(start as *const u8, bytes.as_mut_ptr(), bytes.len()) };
            (start, bytes)
        }).collect()
    }
}

/// A region, where this process has it mapped and how many of its bytes are in use.
struct Source {
    region: Region,
    cpu: *const u8,
    used: usize,
}

/// Writes the pages of every source that are not zero, and returns where the file ends. It
/// allocates nothing: the threads that may hold the heap's lock are suspended.
fn write_regions(file: &mut File, sources: &mut [Source], bounce: &mut [u8]) -> std::io::Result<u64> {
    static ZERO: [u8; PAGE] = [0; PAGE];
    let mut at = DATA_START;
    for source in sources {
        source.region.data = at;
        let bytes = source.used;
        let mut offset = 0;
        while offset < bytes {
            let chunk = (bytes - offset).min(bounce.len());
            // SAFETY: the mapping is at least `bytes` long; the GPU is idle and no other thread runs.
            unsafe { std::ptr::copy_nonoverlapping(source.cpu.add(offset), bounce.as_mut_ptr(), chunk) };
            let pages = chunk.div_ceil(PAGE);
            let page_of = |page: usize| page * PAGE..((page + 1) * PAGE).min(chunk);
            let mut page = 0;
            while page < pages {
                if bounce[page_of(page)] == ZERO[..page_of(page).len()] {
                    page += 1;
                    continue;
                }
                let first = page;
                while page < pages && bounce[page_of(page)] != ZERO[..page_of(page).len()] {
                    let global = offset / PAGE + page;
                    source.region.pages[global / 8] |= 1 << (global % 8);
                    page += 1;
                }
                let run = &bounce[first * PAGE..(page * PAGE).min(chunk)];
                file.write_all(run)?;
                at += run.len() as u64;
            }
            offset += chunk;
        }
    }
    Ok(at)
}

/// Every other thread of the process, suspended until this is dropped.
struct World(Vec<windows_sys::Win32::Foundation::HANDLE>);

impl World {
    fn stop() -> Self {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
        use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId, OpenThread, SuspendThread, THREAD_SUSPEND_RESUME};
        // Room for every thread, so that taking the handles does not allocate between suspensions.
        let mut threads = Vec::with_capacity(8192);
        // SAFETY: plain system calls over this process's own threads.
        unsafe {
            let (process, this) = (GetCurrentProcessId(), GetCurrentThreadId());
            let list = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if list != INVALID_HANDLE_VALUE {
                let mut entry: THREADENTRY32 = std::mem::zeroed();
                entry.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
                let mut more = Thread32First(list, &mut entry) != 0;
                while more {
                    if entry.th32OwnerProcessID == process && entry.th32ThreadID != this && threads.len() < threads.capacity() {
                        let thread = OpenThread(THREAD_SUSPEND_RESUME, 0, entry.th32ThreadID);
                        if !thread.is_null() {
                            threads.push(thread);
                        }
                    }
                    more = Thread32Next(list, &mut entry) != 0;
                }
                CloseHandle(list);
            }
            for &thread in &threads {
                SuspendThread(thread);
            }
        }
        Self(threads)
    }
}

impl Drop for World {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::ResumeThread;
        for &thread in &self.0 {
            // SAFETY: the handles `stop` opened.
            unsafe {
                ResumeThread(thread);
                CloseHandle(thread);
            }
        }
    }
}
