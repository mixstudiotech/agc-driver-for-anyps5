//! GPU residency of same-VA guest memory (guest-memory-integration.md §9): the guest pages
//! imported into the device's guest window, made on demand for each submission, released when
//! AnyPS5 changes the guest mapping, and kept under an import budget.
//!
//! [`GuestResidency`] owns the guest window and, for every import, the alias AnyPS5 made for it
//! (`map_import`). It hands each alias back (`unmap_import`) exactly once, after its GPU import is
//! gone, and never on a lost device, which keeps its imports pinned until process exit.
//!
//! A submission:
//!
//! ```ignore
//! let residents = residency.prepare(&mut device, Reach { ranges: &ranges, computed_addresses })?;
//! let mut targets = residency.targets(&residents)?;
//! targets.extend(runtime_buffers);
//! let serial = device.queue_host(&words, &targets, layout)?;
//! residency.queued(&residents, Submission::graphics(serial));
//! ```
//!
//! Every import is also mapped in the mirror window at guest VA + 2^40, where tiled surfaces
//! are addressed in the host's layout. A guest range whose contents the host converts maps driver
//! memory there instead ([`GuestResidency::detach_mirror`]); submissions hold it through
//! [`GuestResidency::shared_targets`], which a run of submissions that all use the same memory
//! passes instead of listing it each time.
//!
//! Residency runs on the thread that owns the device. Other threads can read its cached-window
//! bitmap to decide whether a CPU write needs an APR cache rinse.

mod imports;
pub mod sparse;
#[cfg(test)]
#[path = "../../tests/unit/residency/mirror_lifetimes.rs"]
mod mirror_lifetimes;
#[cfg(all(feature = "wddm", target_os = "windows"))]
mod wddm;

#[cfg(all(feature = "wddm", target_os = "windows"))]
pub use wddm::{guest_window_reserved, WddmWindow};
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
mod linux;
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
pub use linux::{LinuxWindow, SharedRuns};
/// The guest window of this platform's device.
#[cfg(all(feature = "wddm", target_os = "windows"))]
pub type PlatformWindow = WddmWindow;
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
pub type PlatformWindow = LinuxWindow;
pub use imports::{CachedWindows, ImportCache};
use imports::{BackingRun, CacheWindowUsage, ImportPages, PhysicalPages};

use crate::{
    backend::va::{self, GUEST_PAGE_BYTES, IMPORT_WINDOW_BYTES},
    types::AccessRange,
    Error, ErrorKind, Result,
};
use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet, VecDeque},
    ffi::c_void,
    fmt,
    ptr::NonNull,
    sync::Arc,
    time::{Duration, Instant},
};

/// A range of guest addresses.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct GuestRange {
    pub address: u64,
    pub bytes: u64,
}

impl GuestRange {
    pub const fn new(address: u64, bytes: u64) -> Self {
        Self { address, bytes }
    }

    /// The first address past the range. `address + bytes` must not overflow.
    pub const fn end(self) -> u64 {
        self.address + self.bytes
    }

    pub(crate) fn intersection(self, other: Self) -> Option<Self> {
        let start = self.address.max(other.address);
        let end = self.end().min(other.end());
        (start < end).then(|| Self::new(start, end - start))
    }
}

impl From<AccessRange> for GuestRange {
    fn from(access: AccessRange) -> Self {
        Self::new(access.address.raw(), access.bytes as u64)
    }
}

impl fmt::Display for GuestRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:x}+0x{:x}", self.address, self.bytes)
    }
}

/// The hardware queue a submission went to.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Queue {
    Graphics,
    Compute,
    ComputeQueue(u8),
}

impl Queue {
    pub const ALL: [Queue; 2] = [Queue::Graphics, Queue::Compute];

    pub fn from_guest(raw: u32) -> Self {
        if raw < 0x20 { Self::Graphics } else if raw == 0x20 { Self::Compute } else { Self::ComputeQueue((raw - 0x20) as u8) }
    }

    pub fn index(self) -> usize {
        match self {
            Queue::Graphics => 0,
            Queue::Compute => 1,
            Queue::ComputeQueue(index) => 1 + usize::from(index),
        }
    }
}

/// A queued submission: its queue and its serial there.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Submission {
    pub queue: Queue,
    pub serial: u64,
}

impl Submission {
    pub const fn graphics(serial: u64) -> Self {
        Self {
            queue: Queue::Graphics,
            serial,
        }
    }

    pub const fn compute(serial: u64) -> Self {
        Self {
            queue: Queue::Compute,
            serial,
        }
    }
}

/// Why AnyPS5 made no import alias: `GuestArena::ImportRefusal`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImportRefusal {
    /// Not wholly registered GPU-visible guest memory, or a mapping change is under way there.
    NotGpuVisible,
    /// GPU-visible memory with no section behind it: flexible memory (anonymous, zero-page or
    /// guest-heap pages). AnyPS5 reports each such allocation once, with where it became
    /// GPU-visible.
    NotSectionMemory,
    NotWholePages,
    CrossesWindow,
    /// A host write stayed open on resident direct memory in the range past `map_import`'s wait.
    HostWriteOpen,
    /// A code this runtime does not know.
    Unknown(u32),
}

impl ImportRefusal {
    pub fn from_code(code: u32) -> Self {
        match code {
            1 => Self::NotGpuVisible,
            2 => Self::NotSectionMemory,
            3 => Self::NotWholePages,
            4 => Self::CrossesWindow,
            5 => Self::HostWriteOpen,
            other => Self::Unknown(other),
        }
    }

    pub fn code(self) -> u32 {
        match self {
            Self::NotGpuVisible => 1,
            Self::NotSectionMemory => 2,
            Self::NotWholePages => 3,
            Self::CrossesWindow => 4,
            Self::HostWriteOpen => 5,
            Self::Unknown(code) => code,
        }
    }

    fn reason(self) -> String {
        match self {
            Self::NotGpuVisible => "it is not wholly registered GPU-visible guest memory, or a mapping change is under way there".into(),
            Self::NotSectionMemory => "it is GPU-visible flexible memory with no section behind it, and same-VA imports need section-backed (direct) memory; AnyPS5 logged the allocation once with where it became GPU-visible".into(),
            Self::NotWholePages => "AnyPS5 found it is not whole 16 KiB guest pages".into(),
            Self::CrossesWindow => "AnyPS5 found it crosses an 8 MiB import window".into(),
            Self::HostWriteOpen => "a host write stayed open on resident direct memory there for longer than map_import waits".into(),
            Self::Unknown(code) => format!("AnyPS5 refused it with unknown refusal code {code}"),
        }
    }
}

/// AnyPS5's guest memory. Called on
/// the device's owning thread; an implementation never calls back into the residency.
pub trait GuestMemory {
    fn mapping_generation(&self) -> u64;
    /// A read-write alias of the guest pages `[guest, guest + bytes)`, whole 16 KiB pages inside
    /// one 8 MiB import window, that shares their pages until [`Self::unmap_import`].
    fn map_import(
        &mut self,
        guest: u64,
        bytes: u64,
    ) -> std::result::Result<NonNull<c_void>, ImportRefusal>;

    /// Unmaps an alias [`Self::map_import`] returned. Called once per alias, after its GPU import
    /// is gone.
    fn unmap_import(&mut self, alias: NonNull<c_void>);
    fn import_pages(&self, alias: NonNull<c_void>, bytes: u64) -> Result<Vec<u64>>;
    /// GL2 policies of the pieces of `range`, in address order. Unreported pages bypass GL2.
    fn import_cache(&self, _range: GuestRange) -> Result<Vec<(GuestRange, ImportCache)>> { Ok(Vec::new()) }
    fn map_backing(&mut self, guest: u64, bytes: u64) -> Result<NonNull<c_void>>;
    fn unmap_backing(&mut self, alias: NonNull<c_void>);

    /// The registered GPU-visible guest memory inside `range`, clipped to it, in address order:
    /// one range per allocation (the pieces of one allocation merged).
    fn gpu_ranges(&mut self, range: GuestRange) -> Vec<GuestRange>;
    fn collect_writes(&mut self, _address: u64, _bytes: u64) -> Result<u64> { Ok(0) }
    fn write_generation(&self) -> u64 { 0 }
    fn unchanged_since(&mut self, _address: u64, _bytes: u64, _generation: u64) -> Result<bool> { Ok(false) }
    /// The pieces of `ranges` the CPU wrote after `since` (an earlier call's generation, or 0),
    /// collected once each, and the generation to pass next time; `None` when the callbacks do
    /// not offer it (then [`Self::unchanged_since`] per range).
    fn written_since(&mut self, _ranges: &[GuestRange], _since: u64) -> Result<Option<(u64, Vec<GuestRange>)>> { Ok(None) }
    /// Forgets the CPU writes to `range` made so far: what reads the range next already sees them.
    fn absorb_writes(&mut self, _range: GuestRange) {}
    /// Event counter that advances whenever any clean/armed range is invalidated by a CPU write
    /// or mapping change; `None` when unsupported by the host arena.
    fn clean_write_generation(&self) -> Option<u64> { None }
    /// Whether `[address, address + bytes)` is cached as armed & clean at the current event epoch.
    fn is_range_clean(&mut self, _address: u64, _bytes: u64) -> bool { false }
}

/// The device that owns the guest window, as residency uses it.
pub trait ResidencyDevice {
    /// The last completed serial of `queue`, after retiring what the queues finished. Never
    /// blocks.
    fn completed(&mut self, queue: Queue) -> u64;

    /// Waits until every queue is idle.
    fn wait_idle(&mut self) -> Result<()>;

    /// Whether the device is lost (quarantined). A lost device keeps everything the GPU may still
    /// use, imports included, until process exit.
    fn is_lost(&self) -> bool;

    /// Waits for the paging work the imports made so far have queued: a batch of imports waits
    /// once, after its last one.
    fn settle_paging(&mut self) -> Result<()> {
        Ok(())
    }

    /// Leaves that paging work to the GPU: the next batch on every queue waits for it there, and
    /// nothing waits on the CPU (D153). Only for mappings that GPU work alone reads.
    fn defer_paging(&mut self) -> Result<()> {
        self.settle_paging()
    }

    /// This process's local segment group usage and budget.
    fn local_memory(&self) -> Result<LocalMemory>;
}

/// The guest window, reserved at the guest's own GPU addresses, and the imports in it.
///
/// Dropping it waits until no submission uses an import, then frees the window and destroys
/// every import in it; a lost device keeps them instead.
pub trait ResidencyWindow {
    type Device: ResidencyDevice;
    /// What a submission passes to its queue for an import (a [`crate::Buffer`] on WDDM).
    type Import;
    /// Imports held as one for a run of submissions ([`GuestResidency::shared_targets`]).
    type Targets;

    fn share_targets(&self, device: &Self::Device, targets: &[&Self::Import]) -> Result<Self::Targets>;

    fn base(&self) -> u64;

    fn end(&self) -> u64;
    fn sparse_zero(&mut self, _device: &mut Self::Device, _range: GuestRange) -> Result<()> { Err(Error::unsupported("this window cannot map sparse holes")) }

    /// Imports stable physical backing with `cache`, initially mapped at `guest`.
    ///
    /// # Safety
    ///
    /// `alias` stays mapped read-write until `release_backing` returns or the healthy window is
    /// dropped. Guest binding changes do not end this lifetime.
    unsafe fn import_backing(
        &mut self,
        device: &mut Self::Device,
        id: u64,
        guest: u64,
        bytes: u64,
        alias: NonNull<c_void>,
        cache: ImportCache,
    ) -> Result<()>;

    fn bind_backing(&mut self, device: &mut Self::Device, guest: u64, bytes: u64, id: u64, offset: u64) -> Result<()>;
    fn release_bindings(&mut self, device: &mut Self::Device, guest: u64, bytes: u64) -> Result<()>;
    /// Retires the bindings of `[guest, guest + bytes)` as PRT pages that go (D153): the range
    /// reads zero for later GPU work, the backings stay, and nothing waits for queued work.
    fn release_bindings_zero(&mut self, device: &mut Self::Device, guest: u64, bytes: u64) -> Result<()> {
        self.release_bindings(device, guest, bytes)
    }
    /// Cuts the binding that straddles `at` into two that map as it did.
    fn split_binding(&mut self, _at: u64) {}
    /// The physical backings the bindings of `[guest, guest + bytes)` map, each once.
    fn binding_backings(&self, _guest: u64, _bytes: u64) -> Vec<u64> { Vec::new() }
    /// Whether [`Self::release_bindings`] of `[guest, guest + bytes)` would find no queued
    /// submission to wait for. Never blocks.
    fn bindings_idle(&self, _guest: u64, _bytes: u64) -> bool { true }
    fn release_backing(&mut self, device: &mut Self::Device, id: u64) -> Result<()>;
    fn backing_at(&self, id: u64) -> Option<&Self::Import>;

    /// Maps driver memory at the mirror of `[guest, guest + bytes)`: whole GPU pages no other
    /// driver memory overlaps. A window without a mirror window refuses.
    fn mirror_detach(&mut self, _device: &mut Self::Device, guest: u64, bytes: u64) -> Result<()> {
        Err(Error::unsupported(format!("this guest window has no mirror window for 0x{guest:x}+0x{bytes:x}")))
    }

    /// Waits for every submission that uses the driver memory whose mirror starts at `guest`,
    /// maps the mirror's aliases there again and frees the memory.
    fn mirror_attach(&mut self, _device: &mut Self::Device, guest: u64) -> Result<()> {
        Err(Error::invalid(format!("no driver memory is mapped at the mirror of 0x{guest:x}")))
    }

    /// Checks the mirror's last GPU uses without blocking the submission thread.
    fn mirror_idle(&self, _guest: u64) -> bool { true }

    /// Whether a guest invalidation covers every actual private run it meets, with no Driver
    /// use outstanding. Guest uses alone do not block this mapping change.
    fn mirror_can_invalidate(&self, _guest: u64, _bytes: u64) -> bool { false }

    /// Restores whole private runs after rechecking mirror_can_invalidate. No guest queue wait.
    fn mirror_invalidate(&mut self, _device: &mut Self::Device, _guest: u64, _bytes: u64) -> Result<u64> {
        Err(Error::unsupported("the guest window cannot invalidate live mirror runs"))
    }

    /// Exact host-page cuts whose source/retile closure was checked by the caller. Backends
    /// without independently retained physical fragments keep this operation disabled.
    fn mirror_can_invalidate_pages(&self, _guest: u64, _bytes: u64) -> bool { false }
    fn mirror_invalidate_pages(&mut self, _device: &mut Self::Device, _guest: u64, _bytes: u64) -> Result<u64> {
        Err(Error::unsupported("this guest window cannot invalidate partial mirror pages"))
    }
    /// Actual physical storage, including unmapped storage retained by GPU or paging fences.
    /// None preserves the existing mapped-byte accounting on other backends.
    fn mirror_physical_bytes(&self) -> Option<u64> { None }
    fn mirror_allocation_bytes(&self, bytes: u64) -> u64 { bytes }
    fn reap_mirror_memory(&mut self, _device: &mut Self::Device) -> Result<()> { Ok(()) }

    /// The driver memory whose mirror starts at `guest`.
    fn mirror_memory(&self, _guest: u64) -> Option<&Self::Import> {
        None
    }

    /// What a submission reaching `[guest, guest + bytes)` through the mirror holds, or `None`
    /// when some of it maps nothing.
    fn mirror_targets(&self, _guest: u64, _bytes: u64) -> Option<Vec<&Self::Import>> {
        None
    }
}

/// Host-copy memory of the earlier per-view copies is allocated in whole granules of this size,
/// the alignment of device allocations at fixed GPU addresses
/// ([`GuestResidency::ensure_host_copy`]).
pub const COPY_GRANULE_BYTES: u64 = 64 << 10;

/// Usage and budget of the local segment group for this process (D3DKMTQueryVideoMemoryInfo).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LocalMemory {
    pub usage: u64,
    pub budget: u64,
}

/// What `memory_info` reports.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryInfo {
    pub window_base: u64,
    pub window_end: u64,
    pub imported_bytes: u64,
    pub imports: u64,
    /// Actual driver allocation bytes, including unmapped storage whose fences have not retired.
    pub host_copy_bytes: u64,
    /// Bytes currently mapped to driver storage; several fragments can share one allocation.
    pub host_copy_mapped_bytes: u64,
    pub host_copies: u64,
    pub import_budget: u64,
    pub local: LocalMemory,
    /// AnyPS5's callbacks are installed ([`GuestResidency::set_memory`]).
    pub imports_enabled: bool,
}

/// What one submission can reach in guest memory.
#[derive(Clone, Copy, Debug, Default)]
pub struct Reach<'a> {
    /// The guest ranges the submission names.
    pub ranges: &'a [GuestRange],
    /// A program computes addresses (flat or global accesses through pointers in memory), so it
    /// may reach every GPU-visible guest allocation in the window.
    pub computed_addresses: bool,
}

/// Where the guest window goes and how much imports may pin.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidencyOptions {
    pub window_base: u64,
    pub window_end: u64,
    /// Bytes imports may pin; 0 means half of the local segment budget.
    pub import_budget: u64,
}

impl Default for ResidencyOptions {
    fn default() -> Self {
        Self {
            window_base: va::GUEST_WINDOW_BASE,
            window_end: va::GUEST_END,
            import_budget: 0,
        }
    }
}

/// The import budget for a requested one: `requested`, or half of the local budget for 0.
pub fn import_budget(requested: u64, local_budget: u64) -> u64 {
    if requested == 0 {
        local_budget / 2
    } else {
        requested
    }
}

/// The imports one submission uses, from [`GuestResidency::prepare`], in address order.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[must_use = "pass the targets to the queue, then report the serial with GuestResidency::queued"]
pub struct Residents {
    starts: Arc<[u64]>,
    backings: Arc<[u64]>,
    imported: usize,
    mapping_generation: u64,
    binding_generation: u64,
    incarnations: Arc<[u64]>,
}

impl Residents {
    pub fn mapping_generation(&self) -> u64 { self.mapping_generation }
    /// The guest addresses where the imports start.
    pub fn starts(&self) -> &[u64] {
        &self.starts
    }

    /// How many of them [`GuestResidency::prepare`] made.
    pub fn imported(&self) -> usize {
        self.imported
    }

    pub fn len(&self) -> usize {
        self.starts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }
}

/// One import: the alias it was made from, which only `unmap_import` frees, and its last use.
struct Import {
    bytes: u64,
    alias: NonNull<c_void>,
    backings: Vec<u64>,
    cached: bool,
    incarnation: u64,
    /// The least-recently-used clock when a submission last used it.
    last_use: u64,
    /// The last submission on each queue ([`Queue::index`]) that used it.
    last: BTreeMap<Queue, u64>,
}

struct PhysicalBacking {
    alias: NonNull<c_void>,
    /// The original guest VA at which the allocation was imported.
    address: u64,
    cache: ImportCache,
    pages: Vec<u64>,
    last_use: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BindingStats {
    pub created: u64,
    pub imported_bytes: u64,
    pub reused_bytes: u64,
    pub unmapped_bytes: u64,
    pub evicted_bytes: u64,
    /// Imports made, and the time AnyPS5 took to make them and name their pages.
    pub imports: u64,
    pub aliasing: Duration,
    /// The time the window took to import the new backings and map them.
    pub importing: Duration,
}

impl PhysicalBacking {
    fn bytes(&self) -> u64 { self.pages.len() as u64 * GUEST_PAGE_BYTES }
}

/// A run of mirror pages mapped to driver memory, and the guest ranges it is held for: a run
/// goes once the guest memory of all of them is gone, or the last lets it go.
struct PrivateRun {
    bytes: u64,
    owners: Vec<GuestRange>,
}

/// The set [`GuestResidency::shared_targets`] last built, and the backings it holds.
struct SharedTargets<T> {
    backings: Arc<[u64]>,
    targets: T,
}

/// The submissions queued since the imports' own records were last brought up to date
/// ([`GuestResidency::settle_uses`]): every one of them used `starts`.
struct RecentUse {
    starts: Arc<[u64]>,
    /// The least-recently-used clock at the latest of them.
    tick: u64,
    /// The latest of them on each queue.
    last: BTreeMap<Queue, u64>,
}

/// A guest range AnyPS5 is changing the mapping of while the GPU keeps running
/// ([`GuestResidency::release_retiring`]).
#[derive(Clone, Copy)]
struct Retiring {
    range: GuestRange,
    /// The mapping generation when its imports were released: the entry goes once the mapping
    /// changed after that.
    released: Option<u64>,
    /// Imports released so far, one a step.
    imports: u64,
}

/// What one import's release took: its GPU mapping change, with the wait for the paging queue,
/// and AnyPS5's unmapping of its alias.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReleaseTimes {
    pub bindings: Duration,
    pub alias: Duration,
}

/// What one call of [`GuestResidency::release_retiring`] did.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Retirement {
    /// Nothing: GPU work still holds the range, for this reason.
    Held(String),
    /// One import went and more are still to go.
    Step { times: ReleaseTimes },
    /// The last went, `times` when this call released an import: how many imports and runs of
    /// the mirror's driver memory went in all.
    Done { released: u64, times: Option<ReleaseTimes> },
}

/// Where a piece of a submission's reach came from, for the refusal message.
#[derive(Clone, Copy)]
enum Origin {
    Named(GuestRange),
    Computed,
    Sparse(GuestRange),
}

/// The guest pages imported into one device's guest window (§9.1).
///
/// Dropping it without [`Self::close`] destroys the imports but never unmaps their aliases: they
/// stay mapped until process exit.
pub struct GuestResidency<W: ResidencyWindow> {
    window: W,
    memory: Option<Box<dyn GuestMemory>>,
    imports: BTreeMap<u64, Import>,
    imported_bytes: u64,
    backings: BTreeMap<u64, PhysicalBacking>,
    physical_pages: PhysicalPages,
    backing_bytes: u64,
    cached: CacheWindowUsage,
    next_backing: u64,
    binding_generation: u64,
    stats: BindingStats,
    /// Runs of mirror pages mapped to driver memory, by guest address.
    private: BTreeMap<u64, PrivateRun>,
    private_bytes: u64,
    mirror_generation: u64,
    /// The imports the last [`Self::prepare`] returned whose submission is not queued yet: room
    /// for driver memory is never made by releasing them.
    prepared: Option<Arc<[u64]>>,
    budget: u64,
    /// The least-recently-used clock: every queued submission advances it.
    tick: u64,
    sparse: sparse::SparseRegistry,
    /// Empty whenever a backing or host copy is about to go: its release needs it held alone.
    shared: Option<SharedTargets<W::Targets>>,
    /// A run of submissions costs one record however much it uses; `None` once settled.
    recent: Option<RecentUse>,
    computed: Option<Residents>,
    /// The imports each queue's unfinished batches were prepared with, oldest first, with the
    /// serial of the last batch that used each set: a queue has several batches in flight, and
    /// consecutive batches usually share one set.
    logical: BTreeMap<Queue, VecDeque<(u64, Arc<[u64]>)>>,
    /// What AnyPS5 is changing the mapping of while the GPU runs (D148): submissions whose
    /// programs compute their addresses leave it out once it is here.
    retiring: Vec<Retiring>,
    /// Parts of registered sparse ranges whose import went while the range stayed (a release
    /// AnyPS5 asked for): the next sparse synchronization binds the ones still resident (D150).
    /// Disjoint ranges, start to end, merged with their neighbours (D153).
    sparse_lost: BTreeMap<u64, u64>,
}

impl<W: ResidencyWindow> GuestResidency<W> {
    /// Residency over a reserved guest window, with no callbacks yet ([`Self::set_memory`]).
    pub fn new(window: W, budget: u64) -> Self {
        let cached = CacheWindowUsage::new(window.base(), window.end());
        Self {
            window,
            memory: None,
            imports: BTreeMap::new(),
            imported_bytes: 0,
            backings: BTreeMap::new(),
            physical_pages: PhysicalPages::new(),
            backing_bytes: 0,
            cached,
            next_backing: 1,
            binding_generation: 0,
            stats: BindingStats::default(),
            private: BTreeMap::new(),
            private_bytes: 0,
            mirror_generation: 0,
            prepared: None,
            budget,
            tick: 0,
            sparse: sparse::SparseRegistry::default(),
            shared: None,
            recent: None,
            computed: None,
            logical: BTreeMap::new(),
            retiring: Vec::new(),
            sparse_lost: BTreeMap::new(),
        }
    }

    pub fn window(&self) -> &W {
        &self.window
    }

    pub fn budget(&self) -> u64 {
        self.budget
    }

    pub fn imported_bytes(&self) -> u64 {
        self.backing_bytes
    }

    pub fn import_count(&self) -> usize {
        self.backings.len()
    }

    pub fn take_binding_stats(&mut self) -> BindingStats { std::mem::take(&mut self.stats) }
    pub fn sparse_ranges(&self) -> Vec<GuestRange> { self.sparse.ranges() }

    /// The cached import windows, published for the APR thread.
    pub fn cached_windows(&self) -> Arc<CachedWindows> {
        self.cached.windows.clone()
    }

    /// Physical bytes retained for the mirror, counted once per allocation.
    pub fn host_copy_bytes(&self) -> u64 {
        self.window.mirror_physical_bytes().unwrap_or(self.private_bytes)
    }

    pub fn host_copy_mapped_bytes(&self) -> u64 { self.private_bytes }

    /// Releases only physical storage whose GPU and VM-update lifetimes have already ended.
    pub fn reap_mirror_memory(&mut self, device: &mut W::Device) -> Result<()> {
        self.window.reap_mirror_memory(device)
    }

    /// Runs of driver memory in the mirror window.
    pub fn host_copy_count(&self) -> usize {
        self.private.len()
    }

    pub fn imports_enabled(&self) -> bool {
        self.memory.is_some()
    }

    /// The GL2 policy physical backing `id` was imported with.
    #[cfg(feature = "capture")]
    pub fn backing_cache(&self, id: u64) -> Option<ImportCache> {
        self.backings.get(&id).map(|backing| backing.cache)
    }

    pub fn collect_writes(&mut self, address: u64, bytes: u64) -> Result<u64> {
        match self.memory.as_mut() { Some(memory) => memory.collect_writes(address, bytes), None => Ok(0) }
    }

    pub fn write_generation(&self) -> u64 { self.memory.as_ref().map_or(0, |memory| memory.write_generation()) }

    pub fn mapping_generation(&self) -> u64 { self.memory.as_ref().map_or(0, |memory| memory.mapping_generation()) }

    pub fn mirror_generation(&self) -> u64 { self.mirror_generation }

    pub fn clean_write_generation(&self) -> Option<u64> {
        self.memory.as_ref().and_then(|memory| memory.clean_write_generation())
    }

    pub fn is_range_clean(&mut self, address: u64, bytes: u64) -> bool {
        self.memory.as_mut().is_some_and(|memory| memory.is_range_clean(address, bytes))
    }

    pub fn written_since(&mut self, ranges: &[GuestRange], since: u64) -> Result<Option<(u64, Vec<GuestRange>)>> {
        match self.memory.as_mut() { Some(memory) => memory.written_since(ranges, since), None => Ok(None) }
    }

    /// See [`GuestMemory::absorb_writes`].
    pub fn absorb_writes(&mut self, range: GuestRange) {
        if let Some(memory) = self.memory.as_mut() {
            memory.absorb_writes(range);
        }
    }

    pub fn unchanged_since(&mut self, address: u64, bytes: u64, generation: u64) -> Result<bool> {
        if generation == 0 { return Ok(false); }
        match self.memory.as_mut() { Some(memory) => memory.unchanged_since(address, bytes, generation), None => Ok(false) }
    }

    /// Installs AnyPS5's callbacks (`set_guest_memory`), or removes them with `None`. Refused
    /// while imports live: their aliases belong to the callbacks that made them, so release them
    /// first ([`Self::trim`] to 0).
    pub fn set_memory(&mut self, memory: Option<Box<dyn GuestMemory>>) -> Result<()> {
        if !self.imports.is_empty() || !self.backings.is_empty() {
            return Err(Error::invalid(format!(
                "{} guest imports are live; release them (trim_imports to 0) before changing the guest-memory callbacks",
                self.imports.len()
            )));
        }
        self.computed = None;
        self.memory = memory;
        Ok(())
    }

    /// Makes everything `reach` names resident for one submission and returns the imports it
    /// uses (§9.3):
    ///
    /// 1. Each range is cut at 8 MiB import windows and rounded out to whole guest pages. A range
    ///    outside the guest window fails the submission (§7).
    /// 2. Each part no import covers grows to its GPU-visible allocation inside the import window,
    ///    up to the neighbouring imports, so later uses of the allocation hit the same import. When
    ///    that would not fit the budget beside this submission's other imports, only the part is
    ///    imported.
    /// 3. Room is made under the budget, which host copies share, by releasing the
    ///    least-recently-used imports this submission does not use, retired ones first. AnyPS5
    ///    then maps an alias and the window imports it.
    ///
    /// A refusal or a failed import fails the submission; the imports made before it stay.
    pub fn prepare(&mut self, device: &mut W::Device, reach: Reach<'_>) -> Result<Residents> {
        self.prepared = None;
        if device.is_lost() {
            return Err(device_lost("no submission can be prepared"));
        }
        let mapping_generation = self.refresh_retirements()?;
        if reach.computed_addresses {
            if let Some(cached) = self.computed.as_ref().filter(|cached| cached.mapping_generation == mapping_generation && self.valid(cached)) {
                let covered = reach.ranges.iter().all(|range| {
                    let mut cursor = range.address;
                    while cursor < range.end() {
                        let Some((&start, import)) = self.imports.range(..=cursor).next_back() else { return false };
                        if cursor >= start + import.bytes || cached.starts.binary_search(&start).is_err() { return false; }
                        cursor = (start + import.bytes).min(range.end());
                    }
                    true
                });
                if covered {
                    let mut residents = cached.clone();
                    residents.imported = 0;
                    self.prepared = Some(residents.starts.clone());
                    return Ok(residents);
                }
            }
        }
        let mut pieces = Vec::new();
        for &range in reach.ranges {
            if range.bytes != 0 {
                self.check_inside(range)?;
                pieces.extend(window_pieces(range).map(|piece| (piece, Origin::Named(range))));
            }
        }
        if reach.computed_addresses {
            let window =
                GuestRange::new(self.window.base(), self.window.end() - self.window.base());
            let visible = self.memory()?.gpu_ranges(window);
            for inside in visible.into_iter().filter_map(|allocation| allocation.intersection(window)) {
                self.outside_retiring(inside, |part| pieces.extend(window_pieces(part).map(|piece| (piece, Origin::Computed))));
            }
        }
        let mut used = BTreeSet::new();
        for &(piece, _) in &pieces {
            used.extend(self.overlapping(piece));
        }
        let mut visible: BTreeMap<u64, Vec<GuestRange>> = BTreeMap::new();
        let mut imported = 0;
        for &(piece, origin) in &pieces {
            for gap in self.gaps(piece).into_iter().flat_map(|gap| self.sparse.unregistered(gap)).collect::<Vec<_>>() {
                let window = window_of(gap.address);
                let around = match visible.entry(window) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        // An import never grows into what is being retired.
                        let allocations = self.memory()?.gpu_ranges(GuestRange::new(window, IMPORT_WINDOW_BYTES));
                        let mut kept = Vec::with_capacity(allocations.len());
                        for allocation in allocations {
                            self.outside_retiring(allocation, |part| kept.push(part));
                        }
                        entry.insert(kept)
                    }
                };
                let mut import = self.extend(gap, around);
                import = self.sparse.unregistered(import).into_iter().find(|range| range.address <= gap.address && range.end() >= gap.end()).ok_or_else(|| Error::invalid("ordinary import would cover a sparse hole"))?;
                let held = used
                    .iter()
                    .map(|start| self.imports[start].bytes)
                    .sum::<u64>()
                    + self.host_copy_bytes();
                if held + import.bytes > self.budget && held + gap.bytes <= self.budget {
                    import = gap;
                }
                let start = self.make_import(device, import, origin, &used)?;
                used.insert(start);
                imported += 1;
            }
        }
        // The submission waits for the new mappings on the GPU (D153).
        device.defer_paging()?;
        if self.memory()?.mapping_generation() != mapping_generation {
            return Err(Error::new(ErrorKind::Busy, "guest mappings changed during residency preparation"));
        }
        let residents = Residents {
            backings: used.iter().flat_map(|start| self.imports[start].backings.iter().copied()).collect::<BTreeSet<_>>().into_iter().collect(),
            incarnations: used.iter().map(|start| self.imports[start].incarnation).collect(),
            starts: used.into_iter().collect(),
            imported,
            mapping_generation,
            binding_generation: self.binding_generation,
        };
        self.prepared = Some(residents.starts.clone());
        if reach.computed_addresses { self.computed = Some(residents.clone()); }
        Ok(residents)
    }

    /// The imports to pass to the queue for `residents`, in address order. Fails if one was
    /// released since [`Self::prepare`].
    pub fn valid(&self, residents: &Residents) -> bool { residents.binding_generation == self.binding_generation }

    fn bindings_match(&self, residents: &Residents) -> bool {
        self.valid(residents) || residents.starts.iter().zip(residents.incarnations.iter()).all(|(start, incarnation)| self.imports.get(start).is_some_and(|import| import.incarnation == *incarnation))
    }

    /// Holds `residents` for `queue`'s batch `serial` until [`Self::finish_logical`] sees it done.
    pub fn retain_logical(&mut self, queue: Queue, serial: u64, residents: &Residents) -> Result<()> {
        self.protect(residents)?;
        let leases = self.logical.entry(queue).or_default();
        match leases.back_mut() {
            Some((last, starts)) if Arc::ptr_eq(starts, &residents.starts) || **starts == *residents.starts => *last = serial,
            _ => leases.push_back((serial, residents.starts.clone())),
        }
        Ok(())
    }

    /// Ends the leases of `queue`'s batches up to serial `completed`.
    pub fn finish_logical(&mut self, queue: Queue, completed: u64) {
        let Some(leases) = self.logical.get_mut(&queue) else { return };
        while leases.front().is_some_and(|&(serial, _)| serial <= completed) {
            leases.pop_front();
        }
        if leases.is_empty() {
            self.logical.remove(&queue);
        }
    }

    fn logically_held(&self, start: u64) -> bool {
        self.logical.values().flatten().any(|(_, starts)| starts.binary_search(&start).is_ok())
    }

    pub fn logically_used(&self, range: GuestRange) -> bool {
        self.overlapping(range).iter().any(|&start| self.logically_held(start))
    }

    pub fn protect(&mut self, residents: &Residents) -> Result<()> {
        if !self.bindings_match(residents) { return Err(Error::new(ErrorKind::Busy, "resident bindings changed before protection")); }
        self.prepared = Some(residents.starts.clone());
        Ok(())
    }

    /// The backings to pass to the queue for `residents`. Fails if a binding was released
    /// since [`Self::prepare`].
    pub fn targets(&self, residents: &Residents) -> Result<Vec<&W::Import>> {
        if !self.bindings_match(residents) {
            return Err(Error::new(ErrorKind::Busy, "resident bindings changed after preparation"));
        }
        let mut targets = Vec::with_capacity(residents.backings.len());
        for &id in residents.backings.iter() {
            targets.push(self.window.backing_at(id).ok_or_else(|| Error::invalid("a resident physical backing is missing"))?);
        }
        Ok(targets)
    }

    /// What the submissions of `residents` pass to their queue as one: its backings, all driver
    /// memory of the mirror window and `others`. Built once, and again only when driver memory
    /// comes or goes or `residents` holds other backings: a segment then costs the same however
    /// much memory is resident. All the mirror's driver memory is in it, not just what a segment
    /// uses, as computed addresses can reach any of it through descriptors in memory.
    pub fn shared_targets(&mut self, device: &W::Device, residents: &Residents, others: &[W::Import]) -> Result<&W::Targets> {
        self.shared_targets_with(device, residents, &others.iter().collect::<Vec<_>>())
    }

    /// The device added a driver allocation to the set passed with every batch.
    #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
    pub(crate) fn driver_memory_changed(&mut self) {
        self.shared = None;
    }

    /// [`Self::shared_targets`] with `others` from several owners (the engine's memory and the
    /// surfaces' own).
    pub fn shared_targets_with(&mut self, device: &W::Device, residents: &Residents, others: &[&W::Import]) -> Result<&W::Targets> {
        if !self.bindings_match(residents) {
            return Err(Error::new(ErrorKind::Busy, "resident bindings changed after preparation"));
        }
        let current = self.shared.as_ref().is_some_and(|shared| Arc::ptr_eq(&shared.backings, &residents.backings) || shared.backings == residents.backings);
        if !current {
            let mut targets = self.targets(residents)?;
            for &start in self.private.keys() {
                targets.push(self.window.mirror_memory(start).ok_or_else(|| Error::invalid("the mirror's driver memory is missing"))?);
            }
            targets.extend(others);
            let built = self.window.share_targets(device, &targets)?;
            self.shared = Some(SharedTargets { backings: residents.backings.clone(), targets: built });
        }
        Ok(&self.shared.as_ref().expect("built above").targets)
    }

    /// Records that `submission` was queued with the targets of `residents` (§9.3 step 6). Only
    /// the first of a run with the same imports walks them; the rest update [`RecentUse`].
    pub fn queued(&mut self, residents: &Residents, submission: Submission) {
        self.prepared = None;
        if !self.recent.as_ref().is_some_and(|recent| Arc::ptr_eq(&recent.starts, &residents.starts) || recent.starts == residents.starts) {
            self.settle_uses();
            self.recent = Some(RecentUse { starts: residents.starts.clone(), tick: 0, last: BTreeMap::new() });
        }
        let recent = self.recent.as_mut().expect("set above");
        recent.tick = self.tick;
        recent.last.insert(submission.queue, submission.serial);
        self.tick += 1;
    }

    /// Brings the imports' and backings' last uses up to date. Called before they are read or an
    /// import goes.
    fn settle_uses(&mut self) {
        let Some(recent) = self.recent.take() else { return };
        for start in recent.starts.iter() {
            if let Some(import) = self.imports.get_mut(start) {
                import.last_use = recent.tick;
                import.last.extend(recent.last.iter().map(|(&queue, &serial)| (queue, serial)));
                for id in &import.backings {
                    self.backings.get_mut(id).expect("live binding backing").last_use = recent.tick;
                }
            }
        }
    }

    /// Maps driver memory at the mirror of the guest range `owner` (rounded out to whole GPU
    /// pages), held for `owner` until [`Self::attach_mirror`] lets it go or its guest memory is
    /// released. Pages already mapped to driver memory are held for `owner` too. Returns the runs
    /// it newly mapped: their contents are undefined, and the caller fills them through the
    /// mirror before anything reads them there. A page that leaves the alias is copied whole.
    ///
    /// The memory counts against the import budget. Room is made as [`Self::prepare`] makes it,
    /// never from the imports of `owner` (the conversion reads them), of the guest ranges in
    /// `reading` (what the caller's work not yet submitted reads, such as earlier conversions of
    /// the same submission), the imports the last `prepare` returned for a submission not yet
    /// queued, or other driver memory, which may hold the only current contents of what it was
    /// made for. When a run cannot be made, the runs this call made are freed again.
    pub fn detach_mirror(&mut self, device: &mut W::Device, owner: GuestRange, reading: &[GuestRange]) -> Result<Vec<GuestRange>> {
        self.detach_span(device, owner, mirror_span(owner, va::MIRROR_PAGE_BYTES), reading)
    }

    /// Exact imported intersections, without GPU calls or outward page rounding.
    pub fn mapped_parts(&self, range: GuestRange) -> Vec<GuestRange> {
        self.overlapping(range).into_iter().filter_map(|start| {
            GuestRange::new(start, self.imports[&start].bytes).intersection(range)
        }).collect()
    }

    /// Detaches only these live parts but retains the full image geometry as each run's owner.
    /// On failure, removes this call's added owners and returns its newly made runs to aliases.
    pub fn detach_mirror_parts(&mut self, device: &mut W::Device, owner: GuestRange, parts: &[GuestRange], reading: &[GuestRange]) -> Result<Vec<GuestRange>> {
        self.check_inside(owner)?;
        let mut spans: Vec<GuestRange> = Vec::new();
        for &part in parts {
            let end = part.address.checked_add(part.bytes).ok_or_else(|| Error::invalid("mirror part address overflows"))?;
            if part.bytes == 0 || part.address < owner.address || end > owner.end() {
                return Err(Error::invalid("a mirror part must lie inside its owner"));
            }
            spans.push(mirror_span(part, va::MIRROR_PAGE_BYTES));
        }
        spans.sort_unstable_by_key(|span| span.address);
        let mut merged: Vec<GuestRange> = Vec::new();
        for span in spans {
            if let Some(last) = merged.last_mut().filter(|last| last.end() >= span.address) {
                last.bytes = last.end().max(span.end()) - last.address;
            } else { merged.push(span); }
        }
        let held_before: BTreeSet<u64> = merged.iter().flat_map(|&span| self.runs_overlapping(span))
            .filter(|start| self.private[start].owners.contains(&owner)).collect();
        // Every part belongs to this one pending conversion. Allocation for an early/later
        // part must not evict another part's imported source before the caller can queue it.
        let mut protected = reading.to_vec();
        protected.push(owner);
        let mut made = Vec::new();
        for &span in &merged {
            match self.detach_span(device, owner, span, &protected) {
                Ok(new) => made.extend(new),
                Err(error) => {
                    for start in merged.iter().flat_map(|&span| self.runs_overlapping(span)).collect::<BTreeSet<_>>() {
                        if !held_before.contains(&start) {
                            self.private.get_mut(&start).expect("listed above").owners.retain(|held| *held != owner);
                        }
                    }
                    for run in made { self.release_run(device, run.address)?; }
                    return Err(error);
                }
            }
        }
        Ok(made)
    }

    fn detach_span(&mut self, device: &mut W::Device, owner: GuestRange, span: GuestRange, reading: &[GuestRange]) -> Result<Vec<GuestRange>> {
        if device.is_lost() {
            return Err(device_lost("no mirror memory can be made"));
        }
        if owner.bytes == 0 {
            return Err(Error::invalid(format!("the mirror memory of guest range {owner} is empty")));
        }
        self.check_inside(owner)?;
        let mut keep: BTreeSet<u64> = self.overlapping(span).into_iter().collect();
        for &range in reading {
            keep.extend(self.overlapping(range));
        }
        let mut made: Vec<GuestRange> = Vec::new();
        for gap in self.private_gaps(span) {
            let charge = self.window.mirror_allocation_bytes(gap.bytes);
            let result = self.make_room(device, charge, &keep).and_then(|()| {
                self.window.mirror_detach(device, gap.address, gap.bytes).map_err(|error| {
                    Error::new(error.kind, format!("mapping driver memory at the mirror of {gap} for guest range {owner} failed: {error}"))
                })
            });
            if let Err(error) = result {
                for run in made {
                    self.release_run(device, run.address)?;
                }
                return Err(error);
            }
            self.private.insert(gap.address, PrivateRun { bytes: gap.bytes, owners: Vec::new() });
            self.mirror_generation += 1;
            self.shared = None;
            self.private_bytes += gap.bytes;
            made.push(gap);
        }
        for start in self.runs_overlapping(span) {
            if let Some(run) = self.private.get_mut(&start) {
                if !run.owners.contains(&owner) {
                    run.owners.push(owner);
                }
            }
        }
        Ok(made)
    }

    /// `owner` no longer holds the mirror's driver memory ([`Self::detach_mirror`]): runs no one
    /// holds map the alias again and are freed, once no submission uses them. Returns their
    /// bytes.
    pub fn attach_mirror(&mut self, device: &mut W::Device, owner: GuestRange) -> Result<u64> {
        let span = mirror_span(owner, va::MIRROR_PAGE_BYTES);
        // Check every run before releasing any owners. A Busy retry retains the complete
        // ownership set, and must leave the current layout mapped for older submissions.
        if self.runs_overlapping(span).iter().any(|&start| {
            let run = &self.private[&start];
            run.owners.iter().all(|held| *held == owner) && !self.window.mirror_idle(start)
        }) {
            return Err(Error::new(ErrorKind::Busy, "the texture mirror is still used by queued GPU work"));
        }
        let mut released = 0;
        for start in self.runs_overlapping(span) {
            let run = self.private.get_mut(&start).expect("listed above");
            run.owners.retain(|held| *held != owner);
            if run.owners.is_empty() {
                released += self.release_run(device, start)?;
            }
        }
        Ok(released)
    }

    /// The mirror's driver memory held for `old` is held for `new` from now on: a copy whose
    /// range changed while it keeps its pages ([`Self::detach_mirror`] then adds what `new`
    /// reaches beyond them).
    pub fn transfer_mirror(&mut self, old: GuestRange, new: GuestRange) {
        if old == new { return; }
        for start in self.runs_overlapping(mirror_span(old, va::MIRROR_PAGE_BYTES)) {
            let owners = &mut self.private.get_mut(&start).expect("listed above").owners;
            if owners.contains(&new) {
                owners.retain(|held| *held != old);
            } else if let Some(held) = owners.iter_mut().find(|held| **held == old) {
                *held = new;
            }
        }
    }

    pub fn mirror_idle(&self, range: GuestRange) -> bool {
        self.runs_overlapping(mirror_span(range, va::MIRROR_PAGE_BYTES)).iter().all(|&start| self.window.mirror_idle(start))
    }

    /// True only when the invalidated guest pages contain every logical and physical mirror
    /// run they meet, and Driver work no longer accesses those allocations.
    pub fn can_invalidate_mirror(&self, range: GuestRange) -> bool {
        let Some(end) = range.address.checked_add(range.bytes) else { return false };
        if !self.window.mirror_can_invalidate(range.address, range.bytes) { return false; }
        self.runs_overlapping(range).iter().all(|&start| {
            let bytes = self.private[&start].bytes;
            range.address <= start && start + bytes <= end && self.window.mirror_can_invalidate(start, bytes)
        })
    }

    /// The guest guarantees no further access to these invalidated pages. Earlier guest
    /// batches keep their conservative allocation references until their fences retire.
    /// Partial runs and outstanding Driver work are refused without changing any mapping.
    pub fn invalidate_mirror(&mut self, device: &mut W::Device, range: GuestRange) -> Result<u64> {
        if device.is_lost() { return Err(device_lost("invalidating texture mirror runs")); }
        if !self.can_invalidate_mirror(range) {
            return Err(Error::new(ErrorKind::Busy, "mirror invalidation cuts a private run or Driver work still uses it"));
        }
        self.shared = None;
        let mut released = 0;
        for start in self.runs_overlapping(range) {
            let bytes = self.private[&start].bytes;
            self.window.mirror_invalidate(device, start, bytes)?;
            self.private.remove(&start);
            self.mirror_generation += 1;
            self.private_bytes -= bytes;
            released += bytes;
        }
        Ok(released)
    }

    /// Only the caller's proven-invalid host pages change mapping. Retained fragments keep
    /// their full logical owners; ordinary promotion still requires all-queue idleness.
    pub fn can_invalidate_mirror_pages(&self, range: GuestRange) -> bool {
        range.address.checked_add(range.bytes).is_some()
            && self.window.mirror_can_invalidate_pages(range.address, range.bytes)
    }

    pub fn invalidate_mirror_pages(&mut self, device: &mut W::Device, range: GuestRange) -> Result<u64> {
        if device.is_lost() { return Err(device_lost("invalidating texture mirror pages")); }
        if !self.can_invalidate_mirror_pages(range) {
            return Err(Error::new(ErrorKind::Busy, "partial mirror invalidation is unsupported or Driver work still uses it"));
        }
        let starts = self.runs_overlapping(range);
        // Backend preflight covers every actual physical fragment before any mapping changes.
        self.window.mirror_invalidate_pages(device, range.address, range.bytes)?;
        self.shared = None;
        let mut released = 0;
        for start in starts {
            let run = self.private.remove(&start).expect("listed above");
            let stop = start + run.bytes;
            let (cut_start, cut_end) = (start.max(range.address), stop.min(range.end()));
            if start < cut_start {
                self.private.insert(start, PrivateRun { bytes: cut_start - start, owners: run.owners.clone() });
            }
            if cut_end < stop {
                self.private.insert(cut_end, PrivateRun { bytes: stop - cut_end, owners: run.owners });
            }
            released += cut_end - cut_start;
        }
        self.private_bytes -= released;
        if released != 0 { self.mirror_generation += 1; }
        Ok(released)
    }

    /// Whether driver memory backs the mirror of all of `range`.
    pub fn mirror_detached(&self, range: GuestRange) -> bool {
        if range.bytes == 0 {
            return false;
        }
        let span = mirror_span(range, va::MIRROR_PAGE_BYTES);
        let first = self.private.range(..=span.address).next_back().map_or(span.address, |(&start, _)| start);
        let mut cursor = span.address;
        for (&start, run) in self.private.range(first..span.end()) {
            let end = start + run.bytes;
            if end <= cursor {
                continue;
            }
            if start > cursor {
                return false;
            }
            cursor = cursor.max(end);
            if cursor >= span.end() {
                return true;
            }
        }
        cursor >= span.end()
    }

    /// Whether any mirror page reached by this range still uses driver-owned storage.
    pub fn mirror_has_private(&self, range: GuestRange) -> bool {
        range.bytes != 0 && !self.runs_overlapping(mirror_span(range, va::MIRROR_PAGE_BYTES)).is_empty()
    }

    /// What a submission that reaches `[guest_base, guest_base + bytes)` through the mirror
    /// window holds: the driver memory there and the imports the mirror aliases. `None` when some
    /// of it maps nothing.
    pub fn mirror_targets(&self, guest_base: u64, bytes: u64) -> Option<Vec<&W::Import>> {
        self.window.mirror_targets(guest_base, bytes)
    }

    /// Every run of the mirror's driver memory: what a submission whose programs compute their
    /// addresses may reach.
    pub fn mirror_memory(&self) -> Vec<&W::Import> {
        self.private.keys().filter_map(|&start| self.window.mirror_memory(start)).collect()
    }

    /// The parts of the guest range `span` no driver memory backs the mirror of, by address.
    fn private_gaps(&self, span: GuestRange) -> Vec<GuestRange> {
        let mut gaps = Vec::new();
        let mut cursor = span.address;
        for start in self.runs_overlapping(span) {
            if start > cursor {
                gaps.push(GuestRange::new(cursor, start - cursor));
            }
            cursor = cursor.max(start + self.private[&start].bytes);
        }
        if cursor < span.end() {
            gaps.push(GuestRange::new(cursor, span.end() - cursor));
        }
        gaps
    }

    /// The runs of driver memory that overlap the guest range `span`, by start.
    fn runs_overlapping(&self, span: GuestRange) -> Vec<u64> {
        let first = self.private.range(..=span.address).next_back().map_or(span.address, |(&start, _)| start);
        self.private.range(first..span.end()).filter(|&(&start, run)| start + run.bytes > span.address).map(|(&start, _)| start).collect()
    }

    /// Frees the run of driver memory at `start` once no submission uses it. Returns its size.
    fn release_run(&mut self, device: &mut W::Device, start: u64) -> Result<u64> {
        if device.is_lost() {
            return Err(device_lost(&format!("the mirror's driver memory at 0x{start:x} stays until process exit")));
        }
        self.shared = None;
        if let Err(error) = self.window.mirror_attach(device, start) {
            return Err(if device.is_lost() {
                device_lost(&format!("releasing the mirror's driver memory at 0x{start:x}: {error}; it stays until process exit"))
            } else {
                error
            });
        }
        let Some(run) = self.private.remove(&start) else {
            return Ok(0);
        };
        self.mirror_generation += 1;
        self.private_bytes -= run.bytes;
        Ok(run.bytes)
    }

    /// The physical backings the imports of `[guest_base, guest_base + bytes)` map, when imports
    /// cover all of it: what GPU work that reads the guest memory there holds.
    pub fn guest_backings(&self, guest_base: u64, bytes: u64) -> Option<Vec<&W::Import>> {
        let range = GuestRange::new(guest_base, bytes.max(1));
        if !self.gaps(range).is_empty() {
            return None;
        }
        let mut ids: Vec<u64> = self.overlapping(range).into_iter().flat_map(|start| self.imports[&start].backings.iter().copied()).collect();
        ids.sort_unstable();
        ids.dedup();
        ids.into_iter().map(|id| self.window.backing_at(id)).collect()
    }

    /// Releases what AnyPS5 is changing the guest mapping of at `range` (`release_guest_range`,
    /// §9.5): every import that overlaps it, and every run of the mirror's driver memory all of
    /// whose holders it overlaps. Each waits for the submissions that use it and is destroyed,
    /// then an import's alias is unmapped. Returns how many it released. On a lost device it
    /// releases nothing and fails with `DeviceLost`: the imports and their aliases stay until
    /// process exit.
    pub fn release_range(&mut self, device: &mut W::Device, range: GuestRange) -> Result<u64> {
        let starts = self.overlapping(range);
        if starts.iter().any(|&start| self.logically_held(start)) {
            return Err(Error::new(ErrorKind::Busy, "guest range belongs to an unfinished logical submission"));
        }
        if !self.mirror_idle(range) {
            return Err(Error::new(ErrorKind::Busy, "guest range has a texture mirror still used by queued GPU work"));
        }
        for &start in &starts {
            self.release_import(device, start)?;
        }
        for sparse in self.sparse.overlaps(range) { self.window.sparse_zero(device, sparse)?; }
        let mut emptied = Vec::new();
        for (&start, run) in &mut self.private {
            let held = run.owners.len();
            // What only part of whose memory goes (a streamed mip) keeps its memory.
            run.owners.retain(|owner| !(range.address <= owner.address && owner.end() <= range.end()));
            if held != 0 && run.owners.is_empty() {
                emptied.push(start);
            }
        }
        for &start in &emptied {
            self.release_run(device, start)?;
        }
        Ok((starts.len() + emptied.len()) as u64)
    }

    /// [`Self::release_range`] for what AnyPS5 is changing the mapping of while the GPU keeps
    /// running (D148), a step at a time and never waiting for the GPU. Every submission whose
    /// programs compute their addresses holds every import, so from now on they leave out what
    /// lies inside `range`. Until the batches prepared before have finished and nothing queued
    /// uses an import's pages, that import is `Held`. Each call looks only at the first import
    /// still in the range and releases it, a GPU mapping change and a wait for the paging queue, so
    /// that the caller's thread gets back to its queues between imports: a 233 MiB range released
    /// in one go held the device thread 2.4 s, and a graphics batch waiting for a display slot ran
    /// into the OS's timeout (B118). A call costs O(log n) besides that import's own work; looking
    /// at every import of the range on every call made the release of a range of 14918 sparse
    /// pages take 0.78 s a call (B118, run 14). An import that reaches past `range` is held by the
    /// later batches too, so it goes only once no batch holds it. A run of the mirror's driver
    /// memory there still goes only once no submission holds the mirror.
    pub fn release_retiring(&mut self, device: &mut W::Device, range: GuestRange) -> Result<Retirement> {
        let first = page_floor(range.address);
        let range = GuestRange::new(first, page_ceil(range.end()) - first);
        let index = match self.retiring.iter().position(|entry| entry.range == range) {
            Some(index) => index,
            None => {
                self.retiring.push(Retiring { range, released: None, imports: 0 });
                self.computed = None;
                self.retiring.len() - 1
            }
        };
        let mut times = None;
        if let Some(start) = self.first_overlapping(range) {
            let import = GuestRange::new(start, self.imports[&start].bytes);
            if self.logically_held(start) {
                return Ok(Retirement::Held(if import.address < range.address || import.end() > range.end() {
                    format!("its import {import} reaches past it, so the batches prepared since hold the import too")
                } else {
                    "batches prepared before it went still hold its imports".to_string()
                }));
            }
            if !self.window.bindings_idle(start, import.bytes) {
                return Ok(Retirement::Held("queued GPU work still uses the physical pages of its imports".to_string()));
            }
            let step = self.release_import_timed(device, start)?.1;
            self.retiring[index].imports += 1;
            if self.first_overlapping(range).is_some() {
                return Ok(Retirement::Step { times: step });
            }
            times = Some(step);
        }
        // The imports are gone: the mirror's driver memory and the sparse holes go as
        // `release_range` lets them.
        let runs = match self.release_range(device, range) {
            Ok(runs) => runs,
            Err(error) if error.kind == ErrorKind::Busy => return Ok(Retirement::Held(error.message)),
            Err(error) => return Err(error),
        };
        let generation = self.memory()?.mapping_generation();
        let entry = &mut self.retiring[index];
        entry.released = Some(generation);
        Ok(Retirement::Done { released: entry.imports + runs, times })
    }

    /// Releases least-recently-used imports, retired ones first, until at most `target_bytes`
    /// are imported (`trim_imports`, §9.6), and returns the bytes released.
    pub fn trim(&mut self, device: &mut W::Device, target_bytes: u64) -> Result<u64> {
        self.settle_uses();
        let mut released = 0;
        while self.backing_bytes > target_bytes {
            if let Some(bytes) = self.evict_backing(device)? {
                released += bytes;
                continue;
            }
            let Some(start) = self.least_recently_used(device, &BTreeSet::new()) else {
                break;
            };
            self.release_import(device, start)?;
        }
        Ok(released)
    }

    pub fn memory_info(&self, device: &W::Device) -> Result<MemoryInfo> {
        Ok(MemoryInfo {
            window_base: self.window.base(),
            window_end: self.window.end(),
            imported_bytes: self.backing_bytes,
            imports: self.backings.len() as u64,
            host_copy_bytes: self.host_copy_bytes(),
            host_copy_mapped_bytes: self.private_bytes,
            host_copies: self.private.len() as u64,
            import_budget: self.budget,
            local: device.local_memory()?,
            imports_enabled: self.memory.is_some(),
        })
    }

    /// Teardown (`close`, §9.7): waits until the device is idle, drops the window, which frees it
    /// and destroys every import and all of the mirror's driver memory, then unmaps every alias.
    /// Returns how many it unmapped. On a lost device the aliases stay mapped and it fails with
    /// `DeviceLost`.
    pub fn close(self, device: &mut W::Device) -> Result<u64> {
        let idle = device.wait_idle();
        let Self {
            window,
            memory,
            imports,
            backings,
            shared,
            ..
        } = self;
        drop(shared);
        drop(window);
        let lost = match idle {
            Err(error) => Some(error.to_string()),
            Ok(()) if device.is_lost() => Some("the device is lost".to_string()),
            Ok(()) => None,
        };
        if let Some(reason) = lost {
            return Err(Error::new(
                ErrorKind::DeviceLost,
                format!(
                    "closing guest residency: {reason}; {} import aliases stay mapped until process exit",
                    imports.len()
                ),
            ));
        }
        let mut unmapped = 0;
        if let Some(mut memory) = memory {
            for import in imports.into_values() {
                memory.unmap_import(import.alias);
                unmapped += 1;
            }
            for backing in backings.into_values() {
                memory.unmap_backing(backing.alias);
                unmapped += 1;
            }
        }
        Ok(unmapped)
    }

    fn memory(&mut self) -> Result<&mut dyn GuestMemory> {
        match self.memory.as_deref_mut() {
            Some(memory) => Ok(memory),
            None => Err(Error::unsupported(
                "same-VA guest memory needs AnyPS5's guest-memory callbacks (set_guest_memory)",
            )),
        }
    }

    fn check_inside(&self, range: GuestRange) -> Result<()> {
        let Some(end) = range.address.checked_add(range.bytes) else {
            return Err(Error::invalid(format!(
                "guest range 0x{:x}+0x{:x} overflows",
                range.address, range.bytes
            )));
        };
        if range.address < self.window.base() || end > self.window.end() {
            return Err(Error::invalid(format!(
                "guest range {range} is outside the guest window 0x{:x}..0x{:x}: the GPU reaches guest memory at its own address only inside the window, and staged copies of memory outside it do not exist yet",
                self.window.base(),
                self.window.end()
            )));
        }
        Ok(())
    }

    /// Whether `range` is guest memory the title mapped GPU-visible all through (and so mapped at
    /// the same address in this process).
    pub fn guest_visible(&mut self, range: GuestRange) -> bool {
        if !(self.window.base()..self.window.end()).contains(&range.address) {
            return false;
        }
        let Ok(memory) = self.memory() else { return false };
        let mut covered = range.address;
        for part in memory.gpu_ranges(range) {
            if part.address > covered {
                break;
            }
            covered = covered.max(part.end());
        }
        covered >= range.end()
    }

    /// Whether the GPU may write `range`: memory outside the guest window (the driver's and the
    /// mirror), or guest memory the title mapped GPU-visible all through. Without installed guest
    /// memory nothing can be told, and the answer is yes.
    pub fn gpu_writable(&mut self, range: GuestRange) -> bool {
        !(self.window.base()..self.window.end()).contains(&range.address) || self.memory.is_none() || self.guest_visible(range)
    }

    /// What the residency knows of guest `address`, for a GPU fault report: the import that
    /// covers it, whether a registered PRT range holds it, and whether guest memory reports it
    /// GPU-visible.
    pub fn describe_address(&mut self, address: u64) -> String {
        let page = GuestRange::new(address & !0xfff, 0x1000);
        let mut parts = Vec::new();
        if !(self.window.base()..self.window.end()).contains(&address) {
            parts.push("outside the guest window".to_string());
        }
        match self.overlapping(page).first() {
            Some(&start) => parts.push(format!(
                "imported in 0x{start:x}+0x{:x}",
                self.imports[&start].bytes
            )),
            None => parts.push("not imported".to_string()),
        }
        if !self.sparse.overlaps(page).is_empty() {
            parts.push("inside a registered PRT range".to_string());
        }
        let around = GuestRange::new(address & !0xffff, 0x10000);
        match self.memory() {
            Ok(memory) => {
                let visible = memory.gpu_ranges(around);
                if visible.iter().any(|range| range.address <= address && address < range.end()) {
                    parts.push("GPU-visible guest memory".to_string());
                } else {
                    let near: Vec<String> = visible.iter().map(|range| range.to_string()).collect();
                    parts.push(format!(
                        "not GPU-visible guest memory (GPU-visible in its 64 KiB: [{}])",
                        near.join(", ")
                    ));
                }
            }
            Err(_) => parts.push("no guest memory installed".to_string()),
        }
        parts.join(", ")
    }

    /// The imports that overlap `range`, by start.
    /// The start of the first import that overlaps `range`, in O(log n): imports never overlap one
    /// another, so it is the last one starting at or below `range.address` if that one reaches
    /// into the range, or else the first one starting inside it.
    fn first_overlapping(&self, range: GuestRange) -> Option<u64> {
        let below = self.imports.range(..=range.address).next_back().filter(|&(&start, import)| start + import.bytes > range.address);
        below.or_else(|| self.imports.range(range.address..range.end()).next()).map(|(&start, _)| start)
    }

    fn overlapping(&self, range: GuestRange) -> Vec<u64> {
        let first = self
            .imports
            .range(..=range.address)
            .next_back()
            .map_or(range.address, |(&start, _)| start);
        self.imports
            .range(first..range.end())
            .filter(|&(&start, import)| start + import.bytes > range.address)
            .map(|(&start, _)| start)
            .collect()
    }

    /// The first part of `range` no import covers: what keeps [`Self::guest_backings`] from
    /// naming its backings.
    pub fn first_gap(&self, range: GuestRange) -> Option<GuestRange> {
        self.gaps(range).into_iter().next()
    }

    /// The parts of `piece` no import covers.
    fn gaps(&self, piece: GuestRange) -> Vec<GuestRange> {
        let mut gaps = Vec::new();
        let mut cursor = piece.address;
        for start in self.overlapping(piece) {
            if start > cursor {
                gaps.push(GuestRange::new(cursor, start - cursor));
            }
            cursor = cursor.max(start + self.imports[&start].bytes);
        }
        if cursor < piece.end() {
            gaps.push(GuestRange::new(cursor, piece.end() - cursor));
        }
        gaps
    }

    /// Whether pages of registered sparse ranges lost their import while staying registered
    /// ([`Self::bind_lost_sparse`]).
    pub fn sparse_lost(&self) -> bool {
        !self.sparse_lost.is_empty()
    }

    fn refresh_retirements(&mut self) -> Result<u64> {
        let generation = self.memory()?.mapping_generation();
        self.retiring.retain(|entry| entry.released.is_none_or(|at| at == generation));
        Ok(generation)
    }

    /// Imports again the parts of registered sparse ranges whose import a release took while they
    /// stayed resident (D150), `resident` giving the parts of a range that still are; the others
    /// are forgotten. A run of them is one import a window (D153), and a part AnyPS5 is still
    /// changing the mapping of waits for the next call. Returns the runs bound.
    pub fn bind_lost_sparse(&mut self, device: &mut W::Device, resident: impl Fn(GuestRange) -> Vec<GuestRange>) -> Result<Vec<GuestRange>> {
        let lost: Vec<GuestRange> = std::mem::take(&mut self.sparse_lost).into_iter().map(|(start, end)| GuestRange::new(start, end - start)).collect();
        let mut bound = Vec::new();
        for (index, &range) in lost.iter().enumerate() {
            let outcome = (|| -> Result<()> {
                for registered in self.sparse.overlaps(range) {
                    for part in resident(registered) {
                        bound.extend(self.bind_sparse_runs(device, part)?);
                    }
                }
                Ok(())
            })();
            if let Err(error) = outcome {
                // A failed run may follow successful ones. Keep this range and all those not
                // visited yet; their next attempt skips imports that already succeeded.
                for &pending in &lost[index..] { self.lose_sparse(pending); }
                return Err(error);
            }
        }
        if !bound.is_empty() {
            device.defer_paging()?;
        }
        Ok(bound)
    }

    /// Hands `each` the parts of `range` outside what is being retired
    /// ([`Self::release_retiring`]), in address order: `range` itself, with no work, while nothing
    /// is (the steady state). Otherwise O(parts × retiring ranges), both a handful.
    fn outside_retiring(&self, range: GuestRange, mut each: impl FnMut(GuestRange)) {
        if !self.retiring.iter().any(|entry| entry.range.address < range.end() && range.address < entry.range.end()) {
            return each(range);
        }
        let mut parts = vec![range];
        for cut in self.retiring.iter().map(|entry| entry.range) {
            parts = parts
                .into_iter()
                .flat_map(|part| {
                    if cut.end() <= part.address || part.end() <= cut.address {
                        return [Some(part), None];
                    }
                    [
                        (part.address < cut.address).then(|| GuestRange::new(part.address, cut.address - part.address)),
                        (cut.end() < part.end()).then(|| GuestRange::new(cut.end(), part.end() - cut.end())),
                    ]
                })
                .flatten()
                .collect();
        }
        parts.into_iter().for_each(each);
    }

    /// `gap` grown to the GPU-visible allocation that holds it, inside its import window and up to
    /// the neighbouring imports. A gap no single allocation holds stays as it is, for
    /// `map_import` to judge.
    fn extend(&self, gap: GuestRange, visible: &[GuestRange]) -> GuestRange {
        let Some(allocation) = visible
            .iter()
            .find(|allocation| allocation.address <= gap.address && gap.end() <= allocation.end())
        else {
            return gap;
        };
        let window = window_of(gap.address);
        let below = self
            .imports
            .range(..gap.address)
            .next_back()
            .map_or(0, |(&start, import)| start + import.bytes);
        let above = self
            .imports
            .range(gap.end()..)
            .next()
            .map_or(u64::MAX, |(&start, _)| start);
        let start = page_ceil(allocation.address).max(window).max(below);
        let end = page_floor(allocation.end())
            .min(window + IMPORT_WINDOW_BYTES)
            .min(above);
        GuestRange::new(start, end - start)
    }

    /// Releases least-recently-used imports outside `keep` until `bytes` more fit the budget
    /// beside the imports and the mirror's driver memory. The uses of the last submissions are
    /// settled only when something has to go: that walks every import they hold, and a texture
    /// copy makes room for each run of mirror memory it maps (ETW trace-20261125-004937: 43% of
    /// the device thread while the graphics queue had nothing to do).
    fn make_room(
        &mut self,
        device: &mut W::Device,
        bytes: u64,
        keep: &BTreeSet<u64>,
    ) -> Result<()> {
        self.window.reap_mirror_memory(device)?;
        while self.backing_bytes + self.host_copy_bytes() + bytes > self.budget {
            self.settle_uses();
            if self.evict_backing(device)?.is_some() { continue; }
            let Some(start) = self.least_recently_used(device, keep) else {
                return Err(Error::new(
                    ErrorKind::System,
                    format!(
                        "import budget exhausted: 0x{bytes:x} more bytes do not fit the budget of 0x{:x} beside 0x{:x} bytes of imports the submission uses and 0x{:x} bytes of the mirror's driver memory",
                        self.budget, self.backing_bytes, self.host_copy_bytes()
                    ),
                ));
            };
            self.release_import(device, start)?;
        }
        Ok(())
    }

    /// The import to release first, outside `keep`: retired before pending, then least recently
    /// used.
    fn least_recently_used(&self, device: &mut W::Device, keep: &BTreeSet<u64>) -> Option<u64> {
        let completed: BTreeMap<_, _> = self.imports.values().flat_map(|import| import.last.keys().copied()).map(|queue| (queue, device.completed(queue))).collect();
        self.imports
            .iter()
            .filter(|&(start, _)| !keep.contains(start) && !self.logically_held(*start) && !self.prepared.as_ref().is_some_and(|starts| starts.binary_search(start).is_ok()) && !self.sparse.contains(GuestRange::new(*start, self.imports[start].bytes)))
            .min_by_key(|&(&start, import)| {
                let pending = import
                    .last
                    .iter()
                    .any(|(queue, serial)| *serial > completed[queue]);
                (pending, import.last_use, start)
            })
            .map(|(&start, _)| start)
    }

    fn evict_backing(&mut self, device: &mut W::Device) -> Result<Option<u64>> {
        let bound: BTreeSet<_> = self.imports.values().flat_map(|import| import.backings.iter().copied()).collect();
        let candidate = self.backings.iter().filter(|(id, _)| !bound.contains(id)).min_by_key(|(_, backing)| backing.last_use).map(|(&id, _)| id);
        let Some(id) = candidate else { return Ok(None) };
        self.shared = None;
        self.window.release_backing(device, id)?;
        let backing = self.backings.remove(&id).expect("selected physical backing");
        let bytes = backing.bytes();
        for &page in &backing.pages {
            self.physical_pages.remove(&(page, backing.cache));
        }
        self.backing_bytes -= bytes;
        self.stats.evicted_bytes += bytes;
        self.memory()?.unmap_backing(backing.alias);
        if backing.cache.uses_gl2() {
            self.cached.release(backing.address);
        }
        Ok(Some(bytes))
    }

    /// Registers a guest binding, reusing physical pages already imported with its GL2 policy.
    fn make_import(
        &mut self,
        device: &mut W::Device,
        import: GuestRange,
        origin: Origin,
        keep: &BTreeSet<u64>,
    ) -> Result<u64> {
        let began = Instant::now();
        let alias = self.memory()?.map_import(import.address, import.bytes).map_err(|why| {
            if why == ImportRefusal::NotGpuVisible && matches!(origin, Origin::Computed | Origin::Sparse(_)) {
                Error::new(ErrorKind::Busy, format!("guest mapping changed while preparing {import}"))
            } else {
                refused(import, origin, why)
            }
        })?;
        let plan = (|| {
            let memory = self.memory()?;
            let pages = memory.import_pages(alias, import.bytes)?;
            ImportPages::new(import, pages, &memory.import_cache(import)?)
        })();
        let pages = match plan {
            Ok(pages) => pages,
            Err(error) => { self.memory()?.unmap_import(alias); return Err(error); }
        };
        self.stats.imports += 1;
        self.stats.aliasing += began.elapsed();
        let (existing, needed) = pages.requirements(&self.physical_pages);
        let cached = pages.uses_gl2();
        self.imports.insert(
            import.address,
            Import {
                bytes: import.bytes,
                alias,
                backings: existing.into_iter().collect(),
                cached,
                incarnation: self.binding_generation + 1,
                last_use: self.tick,
                last: BTreeMap::new(),
            },
        );
        if cached {
            self.cached.retain(import.address);
        }
        self.imported_bytes += import.bytes;
        self.binding_generation += 1;
        let mut keep = keep.clone();
        keep.insert(import.address);
        let made = (|| -> Result<()> {
            self.make_room(device, needed, &keep)?;
            let mut first = 0;
            while first < pages.len() {
                let guest = import.address + first as u64 * GUEST_PAGE_BYTES;
                let (id, offset, stop) = match pages.run(first, &self.physical_pages) {
                    BackingRun::Reuse { stop, id, offset } => {
                        self.stats.reused_bytes += (stop - first) as u64 * GUEST_PAGE_BYTES;
                        (id, offset, stop)
                    }
                    BackingRun::New { stop, cache } => {
                        let bytes = (stop - first) as u64 * GUEST_PAGE_BYTES;
                        let id = self.next_backing;
                        self.next_backing = id.checked_add(1).ok_or_else(|| Error::invalid("physical backing identity exhausted"))?;
                        let began = Instant::now();
                        let backing_alias = self.memory()?.map_backing(guest, bytes)?;
                        // SAFETY: this independent CPU alias stays pinned across guest binding changes.
                        if let Err(error) = unsafe { self.window.import_backing(device, id, guest, bytes, backing_alias, cache) } {
                            if !device.is_lost() { self.memory()?.unmap_backing(backing_alias); }
                            return Err(error);
                        }
                        self.stats.importing += began.elapsed();
                        let owned = pages.ids(first, stop);
                        for (index, &page) in owned.iter().enumerate() {
                            self.physical_pages.insert((page, cache), (id, index as u64 * GUEST_PAGE_BYTES));
                        }
                        self.backings.insert(id, PhysicalBacking { alias: backing_alias, address: guest, cache, pages: owned, last_use: self.tick });
                        if cache.uses_gl2() {
                            self.cached.retain(guest);
                        }
                        self.backing_bytes += bytes;
                        self.stats.created += 1;
                        self.stats.imported_bytes += bytes;
                        self.imports.get_mut(&import.address).expect("binding under construction").backings.push(id);
                        (id, 0, stop)
                    }
                };
                self.window.bind_backing(device, guest, (stop - first) as u64 * GUEST_PAGE_BYTES, id, offset)?;
                first = stop;
            }
            Ok(())
        })();
        if let Err(error) = made {
            if !device.is_lost() { self.release_import(device, import.address)?; }
            return Err(error);
        }
        Ok(import.address)
    }

    /// §9.5 for one import: the window waits for its submissions and destroys it, then AnyPS5
    /// unmaps its alias. Returns its size.
    fn release_import(&mut self, device: &mut W::Device, start: u64) -> Result<u64> {
        Ok(self.release_import_timed(device, start)?.0)
    }

    /// [`Self::release_import`], and what its parts took.
    fn release_import_timed(&mut self, device: &mut W::Device, start: u64) -> Result<(u64, ReleaseTimes)> {
        let mut times = ReleaseTimes::default();
        if self.logically_held(start) {
            return Err(Error::new(ErrorKind::Busy, "resident import belongs to an unfinished logical submission"));
        }
        if device.is_lost() {
            return Err(device_lost(&format!(
                "the guest import at 0x{start:x} and its alias stay until process exit"
            )));
        }
        let Some(bytes) = self.imports.get(&start).map(|import| import.bytes) else { return Ok((0, times)) };
        self.settle_uses();
        let began = Instant::now();
        let bound = self.window.release_bindings(device, start, bytes);
        times.bindings = began.elapsed();
        if let Err(error) = bound {
            return Err(if device.is_lost() {
                device_lost(&format!(
                    "releasing the guest import at 0x{start:x}: {error}; it and its alias stay until process exit"
                ))
            } else {
                error
            });
        }
        if self.prepared.as_ref().is_some_and(|starts| starts.binary_search(&start).is_ok()) {
            self.prepared = None;
        }
        let Some(import) = self.imports.remove(&start) else {
            return Ok((0, times));
        };
        if self.sparse.contains(GuestRange::new(start, import.bytes)) {
            self.lose_sparse(GuestRange::new(start, import.bytes));
        }
        self.binding_generation += 1;
        self.imported_bytes -= import.bytes;
        self.stats.unmapped_bytes += import.bytes;
        if let Some(memory) = self.memory.as_deref_mut() {
            let began = Instant::now();
            memory.unmap_import(import.alias);
            times.alias = began.elapsed();
        }
        if import.cached {
            self.cached.release(start);
        }
        Ok((import.bytes, times))
    }
}

fn device_lost(what: &str) -> Error {
    Error::new(ErrorKind::DeviceLost, format!("the device is lost: {what}"))
}

fn refused(import: GuestRange, origin: Origin, why: ImportRefusal) -> Error {
    let reach = match origin {
        Origin::Named(range) => format!("the submission reaches guest range {range}"),
        Origin::Sparse(range) => format!("the sparse mapping snapshot names guest range {range}"),
        Origin::Computed => {
            "a program computes addresses, so every GPU-visible guest allocation in the window must be imported".to_string()
        }
    };
    Error::invalid(format!(
        "guest memory {import} cannot be imported for the GPU ({reach}): {} (map_import refusal {})",
        why.reason(),
        why.code()
    ))
}

fn window_of(address: u64) -> u64 {
    address & !(IMPORT_WINDOW_BYTES - 1)
}

/// `range` rounded out to whole `granule`s (a power of two), whose mirror is mapped as one.
fn mirror_span(range: GuestRange, granule: u64) -> GuestRange {
    let first = range.address & !(granule - 1);
    let last = range
        .address
        .saturating_add(range.bytes)
        .checked_next_multiple_of(granule)
        .unwrap_or(!(granule - 1));
    GuestRange::new(first, last - first)
}

fn page_floor(address: u64) -> u64 {
    address & !(GUEST_PAGE_BYTES - 1)
}

fn page_ceil(address: u64) -> u64 {
    address.next_multiple_of(GUEST_PAGE_BYTES)
}

/// `range` cut at 8 MiB import windows, each piece rounded out to whole guest pages.
fn window_pieces(range: GuestRange) -> impl Iterator<Item = GuestRange> {
    let end = range.end();
    let mut cursor = range.address;
    std::iter::from_fn(move || {
        if cursor >= end {
            return None;
        }
        let piece_end = end.min(window_of(cursor) + IMPORT_WINDOW_BYTES);
        let start = page_floor(cursor);
        cursor = piece_end;
        Some(GuestRange::new(start, page_ceil(piece_end) - start))
    })
}
