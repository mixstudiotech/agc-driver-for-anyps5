//! Guest memory for the driver's device: the imports the
//! residency maps through libc, and the CPU writes it asks about, which [`WriteTracker`] collects
//! from libc's write watch (GetWriteWatch over the guest arena) and stamps. Both belong to the
//! thread that owns the device, so neither takes a lock.

use super::anyps5::GuestArena;
use super::interface::{self, import};
use crate::agc::diag::{Mapping, Recorder};
use crate::residency::{GuestMemory, GuestRange, ImportCache, ImportRefusal};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The write watch's page.
pub(super) const WRITE_PAGE: u64 = 4096;
const PAGE: u64 = WRITE_PAGE;
/// Pages one stamp block covers.
const BLOCK_PAGES: usize = 16;
const BLOCK: u64 = PAGE * BLOCK_PAGES as u64;
/// Page addresses one collect call returns at most.
const COLLECT_PAGES: usize = 4096;

/// The collect that last found each page of a block written.
#[derive(Clone, Copy, Default)]
struct Block {
    pages: [u64; BLOCK_PAGES],
    newest: u64,
}

/// CPU writes to guest memory: each collect that observes written pages (or an unwatched range)
/// advances `generation` and stamps those pages, so a page stamped after `g` was written after
/// the collect that returned `g`. Clean collects do not advance `generation`, making clean
/// `unchanged_since` checks O(1) without walking stamp blocks; when the host arena exports an
/// event-driven `clean_write_generation`, already-clean ranges skip the OS write-watch collect
/// entirely until a write invalidates a clean range.
pub struct WriteTracker {
    generation: u64,
    /// Sparse ordered map of 64 KiB blocks that have been stamped at least once.
    blocks: BTreeMap<u64, Block>,
    pages: Vec<*mut c_void>,
    /// The write-watched arena: base and bytes.
    arena: (u64, u64),
    /// Event epoch from `GuestArena::clean_write_generation` at which `clean_ranges` were verified.
    clean_epoch: Option<u64>,
    /// Merged `[start, end)` page intervals known to be armed & clean at `clean_epoch`.
    clean_ranges: BTreeMap<u64, u64>,
}

impl WriteTracker {
    pub fn generation(&self) -> u64 { self.generation }
    pub fn new(arena: (u64, u64)) -> Self {
        Self {
            generation: 1,
            blocks: BTreeMap::new(),
            pages: vec![std::ptr::null_mut(); COLLECT_PAGES],
            arena,
            clean_epoch: None,
            clean_ranges: BTreeMap::new(),
        }
    }

    fn watched(&self, address: u64, bytes: u64) -> bool {
        let (base, size) = self.arena;
        size != 0 && address >= base && address.checked_add(bytes).is_some_and(|end| end <= base + size)
    }

    fn sync_clean_epoch<G: GuestArena + ?Sized>(&mut self, arena: &G) -> Option<u64> {
        let epoch = arena.clean_write_generation()?;
        if self.clean_epoch != Some(epoch) {
            self.clean_ranges.clear();
            self.clean_epoch = Some(epoch);
        }
        Some(epoch)
    }

    fn is_cached_clean(&self, first: u64, stop: u64) -> bool {
        self.clean_ranges
            .range(..=first)
            .next_back()
            .is_some_and(|(_, &end)| end >= stop)
    }

    fn remember_clean_range(&mut self, mut start: u64, mut end: u64) {
        let lower = self
            .clean_ranges
            .range(..=start)
            .next_back()
            .filter(|&(_, &prev_end)| prev_end >= start)
            .map_or(start, |(&prev_start, _)| prev_start);
        let mut remove = Vec::new();
        for (&s, &e) in self.clean_ranges.range(lower..=end) {
            start = start.min(s);
            end = end.max(e);
            remove.push(s);
        }
        for s in remove {
            self.clean_ranges.remove(&s);
        }
        self.clean_ranges.insert(start, end);
    }

    /// Monotonic event epoch from the host arena, if supported.
    pub fn clean_write_generation<G: GuestArena + ?Sized>(&self, arena: &G) -> Option<u64> {
        arena.clean_write_generation()
    }

    /// Whether `[address, address + bytes)` is cached as armed & clean at the current event epoch.
    pub fn is_range_clean<G: GuestArena + ?Sized>(&mut self, arena: &G, address: u64, bytes: u64) -> bool {
        let Some(end) = address.checked_add(bytes) else { return false; };
        if bytes == 0 { return true; }
        if self.sync_clean_epoch(arena).is_none() { return false; }
        let first = address & !(PAGE - 1);
        let stop = end.div_ceil(PAGE) * PAGE;
        self.is_cached_clean(first, stop)
    }

    fn stamp(&mut self, page: u64, generation: u64) {
        let block = self.blocks.entry(page / BLOCK).or_default();
        block.pages[((page % BLOCK) / PAGE) as usize] = generation;
        block.newest = block.newest.max(generation);
    }

    fn stamp_range(&mut self, first: u64, stop: u64, generation: u64) {
        let mut page = first;
        while page < stop {
            self.stamp(page, generation);
            page += PAGE;
        }
    }

    fn has_write_after(&self, first: u64, stop: u64, since: u64) -> bool {
        if self.generation <= since || first >= stop {
            return false;
        }
        let first_block = first / BLOCK;
        let last_block = (stop - 1) / BLOCK;
        for (&block, stamps) in self.blocks.range(first_block..=last_block) {
            if stamps.newest <= since {
                continue;
            }
            let block_base = block * BLOCK;
            let start_slot = ((first.max(block_base) - block_base) / PAGE) as usize;
            let end_slot = ((stop.min(block_base + BLOCK) - block_base) / PAGE) as usize;
            if stamps.pages[start_slot..end_slot].iter().any(|&g| g > since) {
                return true;
            }
        }
        false
    }

    /// Collects the writes in `[address, address + bytes)`: the current write generation, or 0
    /// when libc cannot watch the range (no history to compare against later).
    pub fn collect<G: GuestArena + ?Sized>(&mut self, arena: &G, address: u64, bytes: u64) -> u64 {
        let Some(end) = address.checked_add(bytes).filter(|_| bytes != 0) else {
            return 0;
        };
        let first = address & !(PAGE - 1);
        let stop = end.div_ceil(PAGE) * PAGE;
        if !self.watched(first, stop - first) {
            self.generation += 1;
            let generation = self.generation;
            self.stamp_range(first, stop, generation);
            return 0;
        }
        let epoch_before = self.sync_clean_epoch(arena);
        if epoch_before.is_some() && self.is_cached_clean(first, stop) {
            return self.generation;
        }
        let mut bumped = false;
        let mut cursor = first;
        while cursor < stop {
            let mut pages = std::mem::take(&mut self.pages);
            let collected = arena.collect_writes(cursor, stop - cursor, &mut pages, true);
            let Some(count) = collected else {
                self.pages = pages;
                if !bumped {
                    self.generation += 1;
                }
                let generation = self.generation;
                self.stamp_range(cursor, stop, generation);
                return 0;
            };
            if count != 0 {
                if !bumped {
                    self.generation += 1;
                    bumped = true;
                }
                let generation = self.generation;
                for &page in &pages[..count] {
                    self.stamp(page as u64 & !(PAGE - 1), generation);
                }
            }
            let next = (count == pages.len()).then(|| pages[count - 1] as u64 + PAGE);
            self.pages = pages;
            match next {
                Some(next) => cursor = next,
                None => break,
            }
        }
        if let Some(e0) = epoch_before {
            if arena.is_clean(first, stop - first) && arena.clean_write_generation() == Some(e0) {
                self.remember_clean_range(first, stop);
            }
        }
        self.generation
    }

    /// Whether no CPU write touched the range after the collect that returned `generation`.
    pub fn unchanged_since<G: GuestArena + ?Sized>(&mut self, arena: &G, address: u64, bytes: u64, generation: u64) -> bool {
        if generation == 0 || self.collect(arena, address, bytes) == 0 {
            return false;
        }
        let first = address & !(PAGE - 1);
        let stop = (address + bytes).div_ceil(PAGE) * PAGE;
        !self.has_write_after(first, stop, generation)
    }

    /// Forgets the CPU writes made to `[address, address + bytes)` so far: a retile of the range
    /// about to run reads them. A range libc cannot watch stays as `collect` stamped it.
    pub fn absorb<G: GuestArena + ?Sized>(&mut self, arena: &G, address: u64, bytes: u64) {
        let Some(end) = address.checked_add(bytes).filter(|_| bytes != 0) else {
            return;
        };
        let first = address & !(PAGE - 1);
        let stop = end.div_ceil(PAGE) * PAGE;
        if !self.watched(first, stop - first) {
            self.generation += 1;
            let generation = self.generation;
            self.stamp_range(first, stop, generation);
            return;
        }
        let epoch_before = self.sync_clean_epoch(arena);
        if epoch_before.is_some() && self.is_cached_clean(first, stop) {
            return;
        }
        let mut cursor = first;
        while cursor < stop {
            let mut pages = std::mem::take(&mut self.pages);
            let collected = arena.collect_writes(cursor, stop - cursor, &mut pages, true);
            let Some(count) = collected else {
                self.pages = pages;
                self.generation += 1;
                let generation = self.generation;
                self.stamp_range(cursor, stop, generation);
                return;
            };
            let next = (count == pages.len()).then(|| pages[count - 1] as u64 + PAGE);
            self.pages = pages;
            match next {
                Some(next) => cursor = next,
                None => break,
            }
        }
        if let Some(e0) = epoch_before {
            if arena.is_clean(first, stop - first) && arena.clean_write_generation() == Some(e0) {
                self.remember_clean_range(first, stop);
            }
        }
    }

    /// The pieces of `ranges` the CPU wrote after `since`, collected once each, merged, and the
    /// generation to pass next time.
    pub fn written_since<G: GuestArena + ?Sized>(&mut self, arena: &G, ranges: &[GuestRange], since: u64) -> (u64, Vec<GuestRange>) {
        let mut written: Vec<GuestRange> = Vec::new();
        let mut append = |address: u64, end: u64| match written.last_mut() {
            Some(last) if last.end() == address => last.bytes = end - last.address,
            _ => written.push(GuestRange::new(address, end - address)),
        };
        for &range in ranges {
            if range.bytes == 0 {
                continue;
            }
            if self.collect(arena, range.address, range.bytes) == 0 {
                append(range.address, range.end());
                continue;
            }
            if self.generation <= since {
                continue;
            }
            let first = range.address & !(PAGE - 1);
            let stop = range.end().div_ceil(PAGE) * PAGE;
            let first_block = first / BLOCK;
            let last_block = (stop - 1) / BLOCK;
            for (&block, stamps) in self.blocks.range(first_block..=last_block) {
                if stamps.newest <= since {
                    continue;
                }
                let block_base = block * BLOCK;
                let start_slot = ((first.max(block_base) - block_base) / PAGE) as usize;
                let end_slot = ((stop.min(block_base + BLOCK) - block_base) / PAGE) as usize;
                for slot in start_slot..end_slot {
                    if stamps.pages[slot] > since {
                        let page = block_base + slot as u64 * PAGE;
                        append(page.max(range.address), (page + PAGE).min(range.end()));
                    }
                }
            }
        }
        (self.generation, written)
    }
}

/// An import on Linux (D157): its range, and where its pages are in the memfd behind them.
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
struct SharedImport {
    range: GuestRange,
    /// The memfd's tag in [`Imports::files`].
    file: u64,
    /// (offset, bytes) of the memfd, in guest order.
    runs: Vec<(u64, u64)>,
}

/// The bits of a Linux page identity below the memfd's tag: the 4 KiB page of the memfd.
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
const FILE_PAGE_BITS: u32 = 40;

/// How long `map_import` retries while a host write stays open on the pages, 1 ms apart.
const HOST_WRITE_WAIT: Duration = Duration::from_secs(1);
/// How many times the GPU-visible pieces are asked again with room for the count reported.
const RANGE_QUERY_ATTEMPTS: usize = 3;

/// A device-thread handle to the live import aliases and their guest ranges from [`Imports`].
pub struct ImportRecord<A: GuestArena + ?Sized> {
    arena: Arc<A>,
    aliases: Rc<RefCell<HashMap<usize, GuestRange>>>,
}

impl<A: GuestArena + ?Sized> ImportRecord<A> {
    /// Ends the import records of the aliases overlapping `range` without unmapping them: a lost
    /// device keeps their pages pinned until the process exits. How many.
    pub fn abandon(&self, range: GuestRange) -> usize {
        let mut aliases = self.aliases.borrow_mut();
        let abandoned: Vec<(usize, GuestRange)> = aliases
            .iter()
            .filter(|(_, alias)| alias.address < range.end() && range.address < alias.end())
            .map(|(&address, &alias)| (address, alias))
            .collect();
        for (address, alias) in &abandoned {
            aliases.remove(address);
            self.arena.forget_import(alias.address, alias.bytes);
        }
        abandoned.len()
    }
}

/// The residency's guest memory over libc: import aliases, GPU-visible ranges and CPU writes.
pub struct Imports<A: GuestArena + ?Sized> {
    arena: Arc<A>,
    writes: WriteTracker,
    aliases: Rc<RefCell<HashMap<usize, GuestRange>>>,
    /// MTYPE_C_SHARED is imported through GL2 as MTYPE_C is (D103, PLAN §13.1). The host has no
    /// mtype in which a CPU write drops a clean GL2 line as it does on PS5: what the CPU writes
    /// before a submission reaches the GPU because every kernel batch's preamble invalidates
    /// GL2, and a title's wait polls without allocating a line. `APS5_AGC_SHARED_GL2=0` imports
    /// it bypassing GL2 instead, to tell a stale read from another fault.
    shared_through_gl2: bool,
    /// The memfds behind imported pages, by (device, inode), and each one's tag: a Linux page
    /// identity is the tag and the 4 KiB page of the memfd, so one physical page has one
    /// identity whichever guest address maps it.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    files: HashMap<(u64, u64), u64>,
}

impl<A: GuestArena + ?Sized> Imports<A> {
    pub fn new(arena: Arc<A>) -> Self {
        let watched = arena.arena();
        let shared_through_gl2 = std::env::var("APS5_AGC_SHARED_GL2").as_deref() != Ok("0");
        if !shared_through_gl2 {
            crate::diag!("[agc] MTYPE_C_SHARED guest memory bypasses GL2 (APS5_AGC_SHARED_GL2=0)");
        }
        Self {
            arena,
            writes: WriteTracker::new(watched),
            aliases: Rc::default(),
            shared_through_gl2,
            #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
            files: HashMap::new(),
        }
    }

    /// The record of the aliases, for the device thread.
    pub fn record(&self) -> ImportRecord<A> {
        ImportRecord { arena: self.arena.clone(), aliases: self.aliases.clone() }
    }

    /// Makes `[guest, guest + bytes)` an import: libc's alias of its pages.
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn import_alias(&mut self, guest: u64, bytes: u64) -> Result<NonNull<c_void>, u32> {
        self.arena.map_import_alias(guest, bytes)
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn release_alias(&mut self, alias: NonNull<c_void>) {
        self.arena.unmap_import_alias(alias);
    }

    /// Makes `[guest, guest + bytes)` an import: a [`SharedImport`] of where its pages are. The
    /// memfd is only asked who it is, then closed.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn import_alias(&mut self, guest: u64, bytes: u64) -> Result<NonNull<c_void>, u32> {
        let super::anyps5::SharedBacking { file, runs } = self.arena.import_shared_backing(guest, bytes)?;
        let Some(file) = self.file_tag(file) else {
            self.arena.forget_import(guest, bytes);
            return Err(import::NOT_SECTION_MEMORY);
        };
        let import = Box::new(SharedImport { range: GuestRange::new(guest, bytes), file, runs });
        Ok(NonNull::from(Box::leak(import)).cast())
    }

    /// Ends the import an [`Self::import_alias`] made.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn release_alias(&mut self, alias: NonNull<c_void>) {
        // SAFETY: a `SharedImport` `import_alias` made, released once.
        let import = unsafe { Box::from_raw(alias.cast::<SharedImport>().as_ptr()) };
        self.arena.forget_import(import.range.address, import.range.bytes);
    }

    /// The tag of the memfd `file` describes; `None` when it cannot be asked or the tags ran out.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn file_tag(&mut self, file: std::os::fd::OwnedFd) -> Option<u64> {
        use std::os::unix::fs::MetadataExt;
        let metadata = std::fs::File::from(file).metadata().ok()?;
        let next = self.files.len() as u64 + 1;
        let tag = *self.files.entry((metadata.dev(), metadata.ino())).or_insert(next);
        (tag < 1 << (u64::BITS - FILE_PAGE_BITS)).then_some(tag)
    }
}

impl<A: GuestArena + ?Sized> GuestMemory for Imports<A> {
    fn mapping_generation(&self) -> u64 { self.arena.gpu_generation() }
    fn map_import(&mut self, guest: u64, bytes: u64) -> Result<NonNull<c_void>, ImportRefusal> {
        let deadline = Instant::now() + HOST_WRITE_WAIT;
        loop {
            match self.import_alias(guest, bytes) {
                Ok(alias) => {
                    self.aliases.borrow_mut().insert(alias.as_ptr() as usize, GuestRange::new(guest, bytes));
                    Recorder::mapping(Mapping::MapImport, GuestRange::new(guest, bytes));
                    return Ok(alias);
                }
                Err(import::HOST_WRITE_OPEN) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(1)),
                Err(import::MADE) => return Err(ImportRefusal::NotGpuVisible),
                Err(code) => return Err(ImportRefusal::from_code(code)),
            }
        }
    }

    fn unmap_import(&mut self, alias: NonNull<c_void>) {
        self.release_alias(alias);
        if let Some(range) = self.aliases.borrow_mut().remove(&(alias.as_ptr() as usize)) {
            Recorder::mapping(Mapping::ReleaseImport, range);
        }
    }

    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn import_pages(&self, alias: NonNull<c_void>, bytes: u64) -> crate::Result<Vec<u64>> {
        use crate::backend::va::GUEST_PAGE_BYTES;
        // SAFETY: a live import `import_alias` made.
        let import = unsafe { alias.cast::<SharedImport>().as_ref() };
        let count = (bytes / GUEST_PAGE_BYTES) as usize;
        let mut pages = Vec::with_capacity(count);
        for &(offset, run) in &import.runs {
            if offset % PAGE != 0 || run % GUEST_PAGE_BYTES != 0 || offset >> 12 >= 1 << FILE_PAGE_BITS {
                return Err(crate::Error::invalid(format!(
                    "libc's run 0x{offset:x}+0x{run:x} of {} is not whole guest pages at a page of the memfd",
                    import.range
                )));
            }
            pages.extend((0..run / GUEST_PAGE_BYTES).map(|page| import.file << FILE_PAGE_BITS | (offset + page * GUEST_PAGE_BYTES) >> 12));
        }
        if pages.len() != count {
            return Err(crate::Error::invalid(format!("libc's runs of {} cover {} guest pages, not {count}", import.range, pages.len())));
        }
        Ok(pages)
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn import_pages(&self, alias: NonNull<c_void>, bytes: u64) -> crate::Result<Vec<u64>> {
        let mut pages = vec![0; (bytes / crate::backend::va::GUEST_PAGE_BYTES) as usize];
        if self.arena.import_alias_pages(alias, &mut pages) != pages.len() || pages.contains(&0) {
            return Err(crate::Error::invalid("libc returned incomplete physical import page identities"));
        }
        Ok(pages)
    }

    fn import_cache(&self, range: GuestRange) -> crate::Result<Vec<(GuestRange, ImportCache)>> {
        const SCE_KERNEL_MTYPE_C: i32 = 11;
        const SCE_KERNEL_MTYPE_C_SHARED: i32 = 12;

        let mut small = [interface::GuestMemoryType::default(); 16];
        let mut large = Vec::new();
        let mut runs = small.as_mut_slice();
        for _ in 0..RANGE_QUERY_ATTEMPTS {
            let count = self.arena.memory_types(range.address, range.bytes, runs);
            if count <= runs.len() {
                return Ok(runs[..count].iter()
                    .filter(|run| run.memory_type == SCE_KERNEL_MTYPE_C
                        || (self.shared_through_gl2 && run.memory_type == SCE_KERNEL_MTYPE_C_SHARED))
                    .map(|run| (GuestRange::new(run.address as u64, run.bytes as u64), ImportCache::Cached))
                    .collect());
            }
            large.resize(count, interface::GuestMemoryType::default());
            runs = &mut large;
        }
        Err(crate::Error::new(crate::ErrorKind::Busy, "guest memory types changed during import"))
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn map_backing(&mut self, guest: u64, bytes: u64) -> crate::Result<NonNull<c_void>> {
        self.arena.map_backing_alias(guest, bytes)
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn unmap_backing(&mut self, alias: NonNull<c_void>) {
        self.arena.unmap_backing_alias(alias);
    }

    /// A [`crate::residency::SharedRuns`] of the memfd behind `[guest, guest + bytes)`, which the
    /// window imports.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn map_backing(&mut self, guest: u64, bytes: u64) -> crate::Result<NonNull<c_void>> {
        let super::anyps5::SharedBacking { file, runs } = self
            .arena
            .shared_backing(guest, bytes)
            .ok_or_else(|| crate::Error::invalid(format!("libc has no shared backing for 0x{guest:x}+0x{bytes:x}")))?;
        let shared = Box::new(crate::residency::SharedRuns { file: std::cell::Cell::new(Some(file)), runs });
        Ok(NonNull::from(Box::leak(shared)).cast())
    }

    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn unmap_backing(&mut self, alias: NonNull<c_void>) {
        // SAFETY: a `SharedRuns` `map_backing` made, released once.
        drop(unsafe { Box::from_raw(alias.cast::<crate::residency::SharedRuns>().as_ptr()) });
    }

    fn gpu_ranges(&mut self, range: GuestRange) -> Vec<GuestRange> {
        let mut pieces = vec![interface::GuestRange::default(); 16];
        for attempt in 1..=RANGE_QUERY_ATTEMPTS {
            let count = self.arena.gpu_visible(range.address, range.bytes, &mut pieces);
            if count <= pieces.len() {
                pieces.truncate(count);
                break;
            }
            if attempt == RANGE_QUERY_ATTEMPTS {
                break;
            }
            pieces.resize(count, interface::GuestRange::default());
        }
        pieces.iter().map(|piece| GuestRange::new(piece.address as u64, piece.bytes as u64)).collect()
    }

    fn collect_writes(&mut self, address: u64, bytes: u64) -> crate::Result<u64> {
        Ok(self.writes.collect(&*self.arena, address, bytes))
    }

    fn write_generation(&self) -> u64 { self.writes.generation() }

    fn unchanged_since(&mut self, address: u64, bytes: u64, generation: u64) -> crate::Result<bool> {
        Ok(self.writes.unchanged_since(&*self.arena, address, bytes, generation))
    }

    fn written_since(&mut self, ranges: &[GuestRange], since: u64) -> crate::Result<Option<(u64, Vec<GuestRange>)>> {
        Ok(Some(self.writes.written_since(&*self.arena, ranges, since)))
    }

    fn absorb_writes(&mut self, range: GuestRange) {
        self.writes.absorb(&*self.arena, range.address, range.bytes);
    }

    fn clean_write_generation(&self) -> Option<u64> {
        self.writes.clean_write_generation(&*self.arena)
    }

    fn is_range_clean(&mut self, address: u64, bytes: u64) -> bool {
        self.writes.is_range_clean(&*self.arena, address, bytes)
    }
}

/// One run of pages with the same access, as `VirtualQuery` describes it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Region {
    base: u64,
    end: u64,
    readable: bool,
    writable: bool,
}

/// Same-address access to guest memory: whether a range is mapped with the
/// access asked for, from `VirtualQuery`, cached until libc's guest mappings change.
pub struct GuestAccess<A: GuestArena + ?Sized> {
    arena: Arc<A>,
    generation: u64,
    /// Regions queried since the mappings last changed, in address order.
    regions: Vec<Region>,
}

impl<A: GuestArena + ?Sized> GuestAccess<A> {
    pub fn new(arena: Arc<A>) -> Self {
        Self { arena, generation: 0, regions: Vec::new() }
    }

    /// Checks an uncached host mapping without resolving an arena or opening a GPU. Compound
    /// patch prefixes use it before their metadata can extend a packet's readable footprint.
    pub fn mapped_range(address: u64, bytes: u64, writable: bool) -> bool {
        let Some(end) = address.checked_add(bytes).filter(|_| address != 0) else { return false };
        let mut cursor = address;
        while cursor < end {
            match Self::query(cursor) {
                Some(region) if region.readable && (!writable || region.writable) && region.end > cursor => cursor = region.end,
                _ => return false,
            }
        }
        true
    }

    fn region(&mut self, address: u64) -> Option<Region> {
        let found = self.regions.partition_point(|region| region.end <= address);
        if let Some(&region) = self.regions.get(found).filter(|region| region.base <= address) {
            return Some(region);
        }
        let region = Self::query(address)?;
        self.regions.insert(found, region);
        Some(region)
    }

    #[cfg(all(feature = "wddm", target_os = "windows"))]
    fn query(address: u64) -> Option<Region> {
        use windows_sys::Win32::System::Memory::{
            VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
            PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
        };
        let mut memory: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<MEMORY_BASIC_INFORMATION>();
        // SAFETY: `memory` has room for the answer.
        if unsafe { VirtualQuery(address as usize as *const c_void, &mut memory, size) } != size {
            return None;
        }
        let base = memory.BaseAddress as u64;
        let protect = memory.Protect;
        let committed = memory.State == MEM_COMMIT && protect & (PAGE_GUARD | PAGE_NOACCESS) == 0;
        let writable = protect & (PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY) != 0;
        let readable = writable || protect & (PAGE_READONLY | PAGE_EXECUTE_READ) != 0;
        Some(Region { base, end: base + memory.RegionSize as u64, readable: committed && readable, writable: committed && writable })
    }

    /// The mapping of `/proc/self/maps` that holds `address`; `None` when none does. Read only
    /// when the cache above misses, which it does again only after libc's guest mappings change.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn query(address: u64) -> Option<Region> {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        maps.lines().find_map(|line| {
            let mut fields = line.split_ascii_whitespace();
            let (range, permissions) = (fields.next()?, fields.next()?);
            let (start, end) = range.split_once('-')?;
            let (base, end) = (u64::from_str_radix(start, 16).ok()?, u64::from_str_radix(end, 16).ok()?);
            if !(base..end).contains(&address) {
                return None;
            }
            let bytes = permissions.as_bytes();
            Some(Region { base, end, readable: bytes.first() == Some(&b'r'), writable: bytes.get(1) == Some(&b'w') })
        })
    }

    #[cfg(not(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux"))))]
    fn query(_address: u64) -> Option<Region> {
        None
    }

    /// How many of the `bytes` from `address` on are mapped readable: the readable start of the
    /// range.
    pub fn readable_bytes(&mut self, address: u64, bytes: u64) -> u64 {
        let Some(end) = address.checked_add(bytes).filter(|_| address != 0) else {
            return 0;
        };
        let generation = self.arena.generation();
        if generation != self.generation {
            self.regions.clear();
            self.generation = generation;
        }
        let mut cursor = address;
        while cursor < end {
            match self.region(cursor) {
                Some(region) if region.readable => cursor = region.end,
                _ => break,
            }
        }
        cursor.min(end) - address
    }

    /// Whether `[address, address + bytes)` is mapped guest memory with the access asked for.
    pub fn accessible(&mut self, address: u64, bytes: u64, writable: bool) -> bool {
        let Some(end) = address.checked_add(bytes).filter(|_| address != 0) else {
            return false;
        };
        let generation = self.arena.generation();
        if generation != self.generation {
            self.regions.clear();
            self.generation = generation;
        }
        let mut cursor = address;
        while cursor < end {
            match self.region(cursor) {
                Some(region) if region.readable && (region.writable || !writable) => cursor = region.end,
                _ => return false,
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agc::driver::interface::{GuestImportRelease, GuestSparseRange};
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct FakeArena {
        base: u64,
        bytes: u64,
        dirty: Mutex<BTreeSet<u64>>,
        collect_calls: AtomicUsize,
        clean_epoch: Option<AtomicU64>,
        clean_ok: AtomicBool,
        bump_during_collect: AtomicBool,
    }

    impl FakeArena {
        fn new(base: u64, bytes: u64, with_events: bool) -> Self {
            Self {
                base,
                bytes,
                dirty: Mutex::new(BTreeSet::new()),
                collect_calls: AtomicUsize::new(0),
                clean_epoch: with_events.then(|| AtomicU64::new(1)),
                clean_ok: AtomicBool::new(true),
                bump_during_collect: AtomicBool::new(false),
            }
        }

        fn write_page(&self, page: u64) {
            self.dirty.lock().unwrap().insert(page & !(PAGE - 1));
            if let Some(epoch) = &self.clean_epoch {
                epoch.fetch_add(1, Ordering::Release);
            }
        }

        fn calls(&self) -> usize {
            self.collect_calls.load(Ordering::Acquire)
        }
    }

    impl GuestArena for FakeArena {
        #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
        fn map_import_alias(&self, _: u64, _: u64) -> Result<NonNull<c_void>, u32> { Err(import::NOT_GPU_VISIBLE) }
        #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
        fn unmap_import_alias(&self, _: NonNull<c_void>) {}
        #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
        fn import_alias_pages(&self, _: NonNull<c_void>, _: &mut [u64]) -> usize { 0 }
        #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
        fn map_backing_alias(&self, _: u64, _: u64) -> crate::Result<NonNull<c_void>> { Err(crate::Error::unsupported("fake")) }
        #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
        fn unmap_backing_alias(&self, _: NonNull<c_void>) {}
        fn gpu_visible(&self, _: u64, _: u64, _: &mut [interface::GuestRange]) -> usize { 0 }
        fn forget_import(&self, _: u64, _: u64) {}
        fn generation(&self) -> u64 { 1 }
        fn arena(&self) -> (u64, u64) { (self.base, self.bytes) }
        fn set_import_release(&self, _: Option<(GuestImportRelease, *mut c_void)>) {}
        fn sparse_ranges(&self, _: &mut [GuestSparseRange]) -> (usize, u64) { (0, 0) }

        fn collect_writes(&self, address: u64, bytes: u64, pages: &mut [*mut c_void], clear: bool) -> Option<usize> {
            self.collect_calls.fetch_add(1, Ordering::AcqRel);
            if self.bump_during_collect.swap(false, Ordering::AcqRel) {
                if let Some(epoch) = &self.clean_epoch {
                    epoch.fetch_add(1, Ordering::Release);
                }
            }
            let first = address & !(PAGE - 1);
            let stop = (address + bytes).div_ceil(PAGE) * PAGE;
            let mut dirty = self.dirty.lock().unwrap();
            let matched: Vec<u64> = dirty.range(first..stop).copied().take(pages.len()).collect();
            for (slot, &page) in pages.iter_mut().zip(&matched) {
                *slot = page as *mut c_void;
            }
            let count = matched.len();
            if clear {
                for page in matched {
                    dirty.remove(&page);
                }
            }
            Some(count)
        }

        fn clean_write_generation(&self) -> Option<u64> {
            self.clean_epoch.as_ref().map(|e| e.load(Ordering::Acquire))
        }

        fn is_clean(&self, _: u64, _: u64) -> bool {
            self.clean_ok.load(Ordering::Acquire)
        }
    }

    #[test]
    fn clean_collect_does_not_bump_generation_and_detects_sparse_writes() {
        const BASE: u64 = 0x1_0000_0000;
        const SIZE: u64 = 64 << 20;
        let arena = FakeArena::new(BASE, SIZE, false);
        let mut tracker = WriteTracker::new((BASE, SIZE));

        let g0 = tracker.collect(&arena, BASE, 32 << 20);
        assert_eq!(g0, 1);
        assert!(tracker.unchanged_since(&arena, BASE, 32 << 20, g0));
        assert_eq!(tracker.generation(), g0, "clean collect must not bump generation");

        // Write a single page inside the first 32 MiB range; disjoint second 32 MiB stays clean.
        arena.write_page(BASE + (16 << 20));
        assert!(tracker.unchanged_since(&arena, BASE + (32 << 20), 32 << 20, g0));
        assert!(!tracker.unchanged_since(&arena, BASE, 32 << 20, g0));
        assert!(tracker.generation() > g0);

        // Once re-collected, subsequent checks are clean again without bumping generation.
        let g1 = tracker.generation();
        assert!(tracker.unchanged_since(&arena, BASE, 32 << 20, g1));
        assert_eq!(tracker.generation(), g1);
    }

    #[test]
    fn absorb_clears_new_writes_without_erasing_older_stamps() {
        const BASE: u64 = 0x2_0000_0000;
        const SIZE: u64 = 1 << 20;
        let arena = FakeArena::new(BASE, SIZE, false);
        let mut tracker = WriteTracker::new((BASE, SIZE));

        let g0 = tracker.collect(&arena, BASE, PAGE * 4);
        arena.write_page(BASE + PAGE);
        let g1 = tracker.collect(&arena, BASE, PAGE * 4);
        assert!(g1 > g0);

        // New write absorbed before retile: callers since g0 still see the g1 write,
        // while callers since g1 do not see the absorbed write.
        arena.write_page(BASE + PAGE * 2);
        tracker.absorb(&arena, BASE, PAGE * 4);
        assert_eq!(tracker.generation(), g1, "absorb must not bump generation");
        assert!(!tracker.unchanged_since(&arena, BASE, PAGE * 4, g0));
        assert!(tracker.unchanged_since(&arena, BASE, PAGE * 4, g1));
    }

    #[test]
    fn event_driven_clean_epoch_skips_collect_until_invalidated() {
        const BASE: u64 = 0x3_0000_0000;
        const SIZE: u64 = 64 << 20;
        let arena = FakeArena::new(BASE, SIZE, true);
        let mut tracker = WriteTracker::new((BASE, SIZE));

        let g0 = tracker.collect(&arena, BASE, 32 << 20);
        assert_eq!(arena.calls(), 1);
        assert!(tracker.is_range_clean(&arena, BASE, 32 << 20));

        // Repeated steady-state checks make ZERO collect_writes calls.
        for _ in 0..100 {
            assert!(tracker.unchanged_since(&arena, BASE, 32 << 20, g0));
        }
        assert_eq!(arena.calls(), 1);

        // A CPU write bumps the clean epoch -> next check re-collects and sees the dirty page.
        arena.write_page(BASE + PAGE * 3);
        assert!(!tracker.unchanged_since(&arena, BASE, 32 << 20, g0));
        assert_eq!(arena.calls(), 2);

        // Range is re-armed and clean at the new epoch -> back to zero collect_writes calls.
        let g1 = tracker.generation();
        for _ in 0..100 {
            assert!(tracker.unchanged_since(&arena, BASE, 32 << 20, g1));
        }
        assert_eq!(arena.calls(), 2);
    }

    #[test]
    fn concurrent_epoch_bump_or_unclean_range_is_not_cached_clean() {
        const BASE: u64 = 0x4_0000_0000;
        const SIZE: u64 = 1 << 20;
        let arena = FakeArena::new(BASE, SIZE, true);
        let mut tracker = WriteTracker::new((BASE, SIZE));

        // Case 1: epoch advances during collect_writes -> must NOT cache as clean.
        arena.bump_during_collect.store(true, Ordering::Release);
        let g0 = tracker.collect(&arena, BASE, PAGE * 4);
        assert!(!tracker.is_range_clean(&arena, BASE, PAGE * 4));
        assert_eq!(arena.calls(), 1);
        // Next collect succeeds cleanly and caches.
        assert!(tracker.unchanged_since(&arena, BASE, PAGE * 4, g0));
        assert_eq!(arena.calls(), 2);
        assert!(tracker.is_range_clean(&arena, BASE, PAGE * 4));

        // Case 2: is_clean returns false (e.g. pinned/private page) -> never caches.
        arena.clean_ok.store(false, Ordering::Release);
        arena.write_page(BASE);
        assert!(!tracker.unchanged_since(&arena, BASE, PAGE * 4, g0));
        assert!(!tracker.is_range_clean(&arena, BASE, PAGE * 4));
        let g1 = tracker.generation();
        let before = arena.calls();
        assert!(tracker.unchanged_since(&arena, BASE, PAGE * 4, g1));
        assert_eq!(arena.calls(), before + 1);
    }
}
