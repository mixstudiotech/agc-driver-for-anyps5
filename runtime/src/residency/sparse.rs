//! Guest PRT registrations and backing changes within the reserved guest window.

use super::{GuestRange, GuestResidency, Origin, ResidencyDevice, ResidencyWindow};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};

/// Logical PRT registration is separate from physical imports. A hole remains owned and
/// addressable, while its PTE does not acquire a resident allocation merely because it reads 0.
#[derive(Default, Debug)]
pub struct SparseRegistry {
    ranges: BTreeMap<u64, u64>,
}

impl SparseRegistry {
    pub fn ranges(&self) -> Vec<GuestRange> {
        self.ranges
            .iter()
            .map(|(&address, &end)| GuestRange::new(address, end - address))
            .collect()
    }
    pub fn contains(&self, range: GuestRange) -> bool {
        range.bytes != 0
            && self
                .ranges
                .range(..=range.address)
                .next_back()
                .is_some_and(|(_, &end)| {
                    range
                        .address
                        .checked_add(range.bytes)
                        .is_some_and(|last| last <= end)
                })
    }
    pub fn overlaps(&self, range: GuestRange) -> Vec<GuestRange> {
        self.ranges()
            .into_iter()
            .filter_map(|registered| registered.intersection(range))
            .collect()
    }
    pub fn unregistered(&self, range: GuestRange) -> Vec<GuestRange> {
        let mut result = Vec::new();
        let mut at = range.address;
        for held in self.overlaps(range) {
            if at < held.address {
                result.push(GuestRange::new(at, held.address - at));
            }
            at = held.end();
        }
        if at < range.end() {
            result.push(GuestRange::new(at, range.end() - at));
        }
        result
    }
    pub fn register(&mut self, range: GuestRange) {
        let mut begin = range.address;
        let mut end = range.end();
        let merged: Vec<_> = self
            .ranges
            .iter()
            .filter(|(&start, &last)| start <= end && last >= begin)
            .map(|(&start, &last)| (start, last))
            .collect();
        for (start, last) in merged {
            self.ranges.remove(&start);
            begin = begin.min(start);
            end = end.max(last);
        }
        self.ranges.insert(begin, end);
    }
    pub fn unregister(&mut self, range: GuestRange) {
        let old = self.ranges();
        self.ranges.clear();
        for held in old {
            if held.address >= range.end() || held.end() <= range.address {
                self.ranges.insert(held.address, held.end());
                continue;
            }
            if held.address < range.address {
                self.ranges.insert(held.address, range.address);
            }
            if held.end() > range.end() {
                self.ranges.insert(range.end(), held.end());
            }
        }
    }
}

impl<W: ResidencyWindow> GuestResidency<W> {
    /// Checks allocation uses without waiting, so the device thread can keep accepting a producer
    /// whose GPU signal would retire an older sparse mapping before applying a remap.
    pub fn range_idle(&self, device: &mut W::Device, range: GuestRange) -> Result<bool> {
        self.check_inside(range)?;
        if !self.mirror_idle(range) { return Ok(false); }
        let mut completed = BTreeMap::new();
        for start in self.overlapping(range) {
            for (&queue, &serial) in &self.imports[&start].last {
                let done = *completed
                    .entry(queue)
                    .or_insert_with(|| super::ResidencyDevice::completed(device, queue));
                if serial > done {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
    pub fn require_range_idle(&self, device: &mut W::Device, range: GuestRange) -> Result<()> {
        if !self.range_idle(device, range)? {
            return Err(Error::new(
                crate::ErrorKind::Busy,
                format!("guest mapping {range} is busy on an unfinished GPU queue"),
            ));
        }
        Ok(())
    }
    fn check_sparse_range(&self, range: GuestRange) -> Result<()> {
        self.check_inside(range)?;
        if range.bytes == 0
            || range.address % super::GUEST_PAGE_BYTES != 0
            || range.bytes % super::GUEST_PAGE_BYTES != 0
        {
            return Err(Error::invalid(
                "PRT mapping needs nonempty whole 16 KiB guest pages",
            ));
        }
        Ok(())
    }
    /// Registers `range` as PRT (`registered`) or ends its registration: what imports map there
    /// goes at once and the range reads zero (D153).
    pub fn sparse_reserve(
        &mut self,
        device: &mut W::Device,
        range: GuestRange,
        registered: bool,
    ) -> Result<()> {
        self.check_sparse_range(range)?;
        if !registered && !self.sparse.contains(range) {
            return Err(Error::invalid(
                "PRT unregister is outside a registered sparse range",
            ));
        }
        if registered && self.sparse.contains(range) {
            return Ok(());
        }
        self.release_sparse_imports(device, range)?;
        self.forget_lost_sparse(range);
        self.window.sparse_zero(device, range)?;
        if registered {
            self.sparse.register(range);
        } else {
            self.sparse.unregister(range);
        }
        Ok(())
    }

    /// Adds `range` to the parts of sparse ranges to bind again ([`Self::bind_lost_sparse`]),
    /// merged with its neighbours.
    pub(super) fn lose_sparse(&mut self, range: GuestRange) {
        if range.bytes == 0 {
            return;
        }
        let (mut start, mut end) = (range.address, range.end());
        if let Some((&before, &reach)) = self.sparse_lost.range(..=start).next_back() {
            if reach >= start {
                start = before;
                end = end.max(reach);
            }
        }
        let merged: Vec<u64> = self.sparse_lost.range(start..=end).map(|(&at, _)| at).collect();
        for at in merged {
            if let Some(reach) = self.sparse_lost.remove(&at) {
                end = end.max(reach);
            }
        }
        self.sparse_lost.insert(start, end);
    }

    /// The parts of `range` are unbound or unregistered on purpose: none is to be bound again.
    fn forget_lost_sparse(&mut self, range: GuestRange) {
        let mut touched: Vec<(u64, u64)> = self
            .sparse_lost
            .range(..range.address)
            .next_back()
            .filter(|&(_, &end)| end > range.address)
            .map(|(&start, &end)| (start, end))
            .into_iter()
            .collect();
        touched.extend(self.sparse_lost.range(range.address..range.end()).map(|(&start, &end)| (start, end)));
        for (start, end) in touched {
            self.sparse_lost.remove(&start);
            if start < range.address {
                self.sparse_lost.insert(start, range.address);
            }
            if end > range.end() {
                self.sparse_lost.insert(range.end(), end);
            }
        }
    }

    /// Binds the resident pages `range` of a registered sparse range: one import a run of pages
    /// no import covers inside an 8 MiB window, whose physical backings are the ones the pages
    /// already have when they were bound before, so binding them again only maps GPU addresses,
    /// as PAL remaps real memory into virtual memory (D153). The batches queued from now on wait
    /// for the mappings on the GPU.
    pub fn sparse_bind(&mut self, device: &mut W::Device, range: GuestRange) -> Result<()> {
        self.check_sparse_range(range)?;
        if !self.sparse.contains(range) {
            return Err(Error::invalid(
                "PRT bind is outside a registered sparse range",
            ));
        }
        self.bind_sparse_runs(device, range)?;
        device.defer_paging()
    }

    /// The imports [`Self::sparse_bind`] makes for `range`, and the runs they cover: O(windows,
    /// imports and physical runs met), not O(pages). A part AnyPS5 is changing the mapping of (a
    /// range a release retires) refuses imports until it has, so it waits as a lost part for a
    /// later synchronization (D150). The sparse snapshot and CPU mappings are published
    /// separately: a refusal can also precede the device's release request. Keep successful
    /// runs and remember the refused part, rather than failing the whole logical transition.
    pub(super) fn bind_sparse_runs(&mut self, device: &mut W::Device, range: GuestRange) -> Result<Vec<GuestRange>> {
        if !self.retiring.is_empty() { self.refresh_retirements()?; }
        let mut bound = Vec::new();
        for piece in super::window_pieces(range) {
            for gap in self.gaps(piece) {
                let mut parts = Vec::new();
                self.outside_retiring(gap, |part| parts.push(part));
                let mut at = gap.address;
                for part in parts {
                    self.lose_sparse(GuestRange::new(at, part.address - at));
                    // No resident sparse page is evicted to make room for another binding:
                    // physical residency changes only through binds, unbinds and AnyPS5's
                    // releases.
                    match self.make_import(device, part, Origin::Sparse(range), &BTreeSet::new()) {
                        Ok(_) => bound.push(part),
                        Err(error) if error.kind == crate::ErrorKind::Busy => {
                            self.lose_sparse(part);
                            if std::env::var_os("APS5_AGC_TRACE_SPARSE_IMPORTS").is_some() {
                                crate::diag!("[agc] sparse import deferred for {part}: {}", error.message);
                            }
                        }
                        Err(error) => return Err(error),
                    }
                    at = part.end();
                }
                self.lose_sparse(GuestRange::new(at, gap.end() - at));
            }
        }
        Ok(bound)
    }

    /// Unbinds `range` of a registered sparse range: what imports map there goes at once, and
    /// the range reads zero (D153).
    pub fn sparse_unbind(&mut self, device: &mut W::Device, range: GuestRange) -> Result<()> {
        self.check_sparse_range(range)?;
        if !self.sparse.contains(range) {
            return Err(Error::invalid(
                "PRT unbind is outside a registered sparse range",
            ));
        }
        self.release_sparse_imports(device, range)?;
        self.forget_lost_sparse(range);
        self.window.sparse_zero(device, range)
    }

    /// Releases what AnyPS5 is about to change the mapping of inside registered sparse ranges
    /// (`release_guest_range`) at once, where [`Self::release_retiring`] waits for the batches
    /// prepared before: the PS5's AMM changes a PRT mapping only once the guest's GPU work is
    /// done with it, as Vulkan's sparse binds and PAL's remaps leave that order to the
    /// application (D153). Imports that reach past `range` are cut at its ends and their parts
    /// outside it stay. New imports leave the range out until AnyPS5's mapping has changed, and
    /// the next synchronization binds again what is still resident then. Returns how many
    /// imports it cut or released.
    pub fn release_sparse(&mut self, device: &mut W::Device, range: GuestRange) -> Result<u64> {
        let first = super::page_floor(range.address);
        let range = GuestRange::new(first, super::page_ceil(range.end()) - first);
        let released = self.release_sparse_imports(device, range)?;
        let generation = self.memory()?.mapping_generation();
        self.retiring.push(super::Retiring { range, released: Some(generation), imports: released });
        self.computed = None;
        Ok(released)
    }

    /// The imports that overlap `range`: the part of each inside it goes as PRT pages go
    /// ([`ResidencyWindow::release_bindings_zero`]: one mapping change, no wait), and its parts
    /// outside stay mapped as they are, registered with AnyPS5 anew before the whole is forgotten,
    /// so AnyPS5 never sees them unregistered. A part of a registered sparse range that goes is
    /// remembered as lost, for [`Self::bind_lost_sparse`] to bind again if it stays resident.
    fn release_sparse_imports(&mut self, device: &mut W::Device, range: GuestRange) -> Result<u64> {
        if device.is_lost() {
            return Err(super::device_lost(&format!("the guest imports of {range} and their aliases stay until process exit")));
        }
        let starts = self.overlapping(range);
        if starts.is_empty() {
            return Ok(0);
        }
        self.settle_uses();
        for &start in &starts {
            let whole = GuestRange::new(start, self.imports[&start].bytes);
            let inside = whole.intersection(range).expect("an overlapping import");
            let outside = [
                (whole.address < inside.address).then(|| GuestRange::new(whole.address, inside.address - whole.address)),
                (inside.end() < whole.end()).then(|| GuestRange::new(inside.end(), whole.end() - inside.end())),
            ];
            self.window.split_binding(inside.address);
            self.window.split_binding(inside.end());
            let mut kept = Vec::new();
            for part in outside.into_iter().flatten() {
                match self.memory()?.map_import(part.address, part.bytes) {
                    Ok(alias) => kept.push((part, alias)),
                    Err(why) => {
                        crate::diag!("[agc] the part {part} of the guest import {whole} cannot stay imported: {}; it is bound again later", why.reason());
                        self.release_part(device, part)?;
                    }
                }
            }
            self.release_part(device, inside)?;
            let old = self.imports.remove(&start).expect("an overlapping import");
            self.binding_generation += 1;
            for (part, alias) in kept {
                if old.cached {
                    self.cached.retain(part.address);
                }
                let backings = self.window.binding_backings(part.address, part.bytes);
                self.imports.insert(part.address, super::Import {
                    bytes: part.bytes,
                    alias,
                    backings,
                    cached: old.cached,
                    incarnation: self.binding_generation,
                    last_use: old.last_use,
                    last: old.last.clone(),
                });
            }
            if old.cached {
                self.cached.release(start);
            }
            if self.prepared.as_ref().is_some_and(|prepared| prepared.binary_search(&start).is_ok()) {
                self.prepared = None;
            }
            self.memory()?.unmap_import(old.alias);
        }
        device.defer_paging()?;
        Ok(starts.len() as u64)
    }

    /// Unmaps `part` of an import as PRT pages that go, and counts it out.
    fn release_part(&mut self, device: &mut W::Device, part: GuestRange) -> Result<()> {
        self.window.release_bindings_zero(device, part.address, part.bytes)?;
        self.imported_bytes -= part.bytes;
        self.stats.unmapped_bytes += part.bytes;
        if self.sparse.contains(part) {
            self.lose_sparse(part);
        }
        Ok(())
    }

    /// Whether all of `range` lies inside one registered sparse range.
    pub fn sparse_registered(&self, range: GuestRange) -> bool {
        self.sparse.contains(range)
    }
}
