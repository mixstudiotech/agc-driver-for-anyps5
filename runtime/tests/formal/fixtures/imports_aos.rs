//! Physical import planning and the cached import windows visible to the APR thread.

use super::{page_ceil, page_floor, window_of, GuestRange, GUEST_PAGE_BYTES, IMPORT_WINDOW_BYTES};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// The allocation's GL2 policy, shared by its guest and mirror mappings.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ImportCache {
    /// Bypass GL2 for memory shared with the CPU, including labels and command buffers.
    Bypass,
    /// The KMD default, used for PS5 MTYPE_C.
    Cached,
    /// PAL's explicit CachedNoncoherent mtype.
    Noncoherent,
    /// PAL's explicit CachedCoherent mtype.
    Coherent,
}

impl ImportCache {
    pub(super) fn uses_gl2(self) -> bool {
        self != Self::Bypass
    }
}

/// The physical page and its policy identify the import. Values are backing id and byte offset.
pub(super) type PhysicalPages = HashMap<(u64, ImportCache), (u64, u64)>;

/// The physical pages of one guest binding, in guest address order.
pub(super) struct ImportPages(Vec<(u64, ImportCache)>);

#[derive(Debug, Eq, PartialEq)]
pub(super) enum BackingRun {
    Reuse { stop: usize, id: u64, offset: u64 },
    New { stop: usize, cache: ImportCache },
}

impl ImportPages {
    pub(super) fn new(range: GuestRange, pages: Vec<u64>, policies: &[(GuestRange, ImportCache)]) -> Result<Self> {
        if pages.len() as u64 * GUEST_PAGE_BYTES != range.bytes {
            return Err(Error::invalid("incomplete physical import page identities"));
        }
        let mut pages: Vec<_> = pages.into_iter().map(|page| (page, ImportCache::Bypass)).collect();
        for &(piece, policy) in policies {
            if let Some(piece) = range.intersection(piece) {
                let first = ((page_ceil(piece.address) - range.address) / GUEST_PAGE_BYTES) as usize;
                let stop = ((page_floor(piece.end()) - range.address) / GUEST_PAGE_BYTES) as usize;
                if first < stop {
                    for (_, cache) in &mut pages[first..stop] {
                        *cache = policy;
                    }
                }
            }
        }
        Ok(Self(pages))
    }

    pub(super) fn len(&self) -> usize { self.0.len() }

    pub(super) fn uses_gl2(&self) -> bool {
        self.0.iter().any(|&(_, cache)| cache.uses_gl2())
    }

    pub(super) fn ids(&self, first: usize, stop: usize) -> Vec<u64> {
        self.0[first..stop].iter().map(|&(page, _)| page).collect()
    }

    /// The backings to protect before making room, and how many more bytes must be pinned.
    pub(super) fn requirements(&self, physical: &PhysicalPages) -> (BTreeSet<u64>, u64) {
        let mut held = BTreeSet::new();
        let mut missing = HashSet::new();
        for &page in &self.0 {
            if let Some(&(id, _)) = physical.get(&page) {
                held.insert(id);
            } else {
                missing.insert(page);
            }
        }
        (held, missing.len() as u64 * GUEST_PAGE_BYTES)
    }

    /// Reuses consecutive pages of one backing, or imports up to the next policy change,
    /// already-imported page or repeated physical identity.
    pub(super) fn run(&self, first: usize, physical: &PhysicalPages) -> BackingRun {
        let page = self.0[first];
        let mut stop = first + 1;
        if let Some(&(id, offset)) = physical.get(&page) {
            while stop < self.len()
                && physical.get(&self.0[stop]) == Some(&(id, offset + (stop - first) as u64 * GUEST_PAGE_BYTES))
            {
                stop += 1;
            }
            BackingRun::Reuse { stop, id, offset }
        } else {
            let mut distinct = HashSet::from([page.0]);
            while let Some(&next) = self.0.get(stop) {
                if next.1 != page.1 || physical.contains_key(&next) || !distinct.insert(next.0) {
                    break;
                }
                stop += 1;
            }
            BackingRun::New { stop, cache: page.1 }
        }
    }
}

/// One bit per 8 MiB of guest VA. The device thread publishes changes and APR reads without
/// taking a lock or contacting the device thread.
pub struct CachedWindows {
    base: u64,
    end: u64,
    words: Box<[AtomicU64]>,
    occupied: AtomicBool,
}

impl CachedWindows {
    pub(crate) fn new(base: u64, end: u64) -> Self {
        let windows = (end - base).div_ceil(IMPORT_WINDOW_BYTES);
        let words = (0..windows.div_ceil(64)).map(|_| AtomicU64::new(0)).collect();
        Self { base, end, words, occupied: AtomicBool::new(false) }
    }

    fn index(&self, address: u64) -> usize {
        ((address - self.base) / IMPORT_WINDOW_BYTES) as usize
    }

    fn set(&self, window: u64, cached: bool) {
        let index = self.index(window);
        let mask = 1 << (index % 64);
        let word = &self.words[index / 64];
        if cached {
            word.fetch_or(mask, Ordering::Release);
        } else {
            word.fetch_and(!mask, Ordering::Release);
        }
    }

    /// Whether any cached import window intersects the APR write span.
    pub fn intersects(&self, range: GuestRange) -> bool {
        let first = range.address.max(self.base);
        let end = range.address.saturating_add(range.bytes).min(self.end);
        if first >= end {
            return false;
        }
        let (first, last) = (self.index(first), self.index(end - 1));
        let (first_word, last_word) = (first / 64, last / 64);
        (first_word..=last_word).any(|index| {
            let low = if index == first_word { u64::MAX << (first % 64) } else { u64::MAX };
            let high = if index == last_word { u64::MAX >> (63 - last % 64) } else { u64::MAX };
            self.words[index].load(Ordering::Acquire) & low & high != 0
        })
    }

    /// A write outside the marked windows can still reach cached pages via a physical alias.
    /// Look up aliases only on a bitmap miss while some cached import exists.
    pub(crate) fn needs_rinse(&self, range: GuestRange, may_alias: impl FnOnce() -> bool) -> bool {
        range.bytes != 0 && (self.intersects(range) || (self.occupied.load(Ordering::Acquire) && may_alias()))
    }
}

/// Device-thread counts for retained backings and their live guest bindings. A backing can
/// remain pinned after its binding goes, or be reused in a different guest window.
pub(super) struct CacheWindowUsage {
    pub(super) windows: Arc<CachedWindows>,
    counts: BTreeMap<u64, usize>,
}

impl CacheWindowUsage {
    pub(super) fn new(base: u64, end: u64) -> Self {
        Self { windows: Arc::new(CachedWindows::new(base, end)), counts: BTreeMap::new() }
    }

    pub(super) fn retain(&mut self, address: u64) {
        let window = window_of(address);
        if self.counts.is_empty() {
            self.windows.occupied.store(true, Ordering::Release);
        }
        let count = self.counts.entry(window).or_default();
        if *count == 0 {
            self.windows.set(window, true);
        }
        *count += 1;
    }

    pub(super) fn release(&mut self, address: u64) {
        let window = window_of(address);
        let count = self.counts.get_mut(&window).expect("retained cached window");
        *count -= 1;
        if *count == 0 {
            self.counts.remove(&window);
            self.windows.set(window, false);
            if self.counts.is_empty() {
                self.windows.occupied.store(false, Ordering::Release);
            }
        }
    }
}

impl Drop for CacheWindowUsage {
    fn drop(&mut self) {
        for &window in self.counts.keys() {
            self.windows.set(window, false);
        }
        self.windows.occupied.store(false, Ordering::Release);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/residency/imports.rs"]
mod tests;
