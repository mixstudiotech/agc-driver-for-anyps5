//! Same-VA guest memory (FINAL-REPORT §2-C): a GPU VA window reserved at the guest's own
//! addresses, the guest pages imported into it at those addresses, and the mirror window at guest
//! VA + 2^40.
//!
//! A backing is imported from a read-write alias view of the pagefile sections that back the
//! guest pages (AnyPS5's `GuestArenaMapAliasForImport`), never from the guest's own view: the guest
//! view is write-watched and re-protected while the KMD keeps the imported pages pinned. A binding
//! never crosses an 8 MiB boundary of guest address space, so a guest unmap or remap only touches
//! the bindings of the windows it covers.
//!
//! The mirror window maps every binding a second time, at its guest address + 2^40: tiled
//! surfaces are addressed there in the host's layout, so a render target the GPU draws there is
//! drawn into the guest's own pages. Both windows map the same allocation and share its cache
//! policy and GL2 lines (D92). A run of mirror pages can map
//! driver memory instead of the alias ([`GuestWindow::detach_mirror`]), for contents the host has
//! to convert. A mirror page no binding and no run maps reads zero. Every change of a mirror page
//! maps resident memory over resident memory or the zero page: no page table entry is ever
//! invalid.

use super::{
    Buffer, Device, ErrorKind, ImportCache, Kmt, MemoryKind, VaReservation, D3DDDI_MAPGPUVIRTUALADDRESS,
    D3DKMTMapGpuVirtualAddress, GPU_PAGE_BYTES,
};
pub use crate::backend::va::{GUEST_PAGE_BYTES, IMPORT_WINDOW_BYTES};
use crate::backend::guest_layout::{BackingBinding, Bindings, MirrorPiece};
use crate::{backend::va, Error, Result};
use std::{cell::Cell, collections::BTreeMap, ffi::c_void, mem::size_of, rc::Rc};
use windows_sys::Win32::System::Memory::{
    VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_MAPPED, PAGE_EXECUTE_READWRITE,
    PAGE_READWRITE,
};

/// D3DDDIGPUVIRTUALADDRESS_PROTECTION_TYPE: a writable mapping, the zero page, no access.
const PROTECTION_WRITE: u64 = 1;
const PROTECTION_ZERO: u64 = 1 << 2;
const PROTECTION_NO_ACCESS: u64 = 1 << 3;
/// Device allocations are made in whole units of this size.
const ALLOCATION_GRANULE: u64 = 64 << 10;

/// A reserved address space for immutable low guest resources, outside the OS's GPU mappings.
pub struct ReadOnlyWindow {
    reservation: VaReservation,
}

impl ReadOnlyWindow {
    pub fn open(device: &mut Device) -> Result<Self> {
        Ok(Self { reservation: device.reserve_va(va::LOW_GUEST_OFFSET, va::GUEST_WINDOW_BASE)? })
    }

    /// The caller retains `buffer` as a resident target of every submission that can read it.
    /// Remapping is allowed only after every previous GPU use has retired.
    pub fn map(&self, device: &mut Device, guest: u64, bytes: u64, buffer: Option<&Buffer>) -> Result<()> {
        let address = va::LOW_GUEST_OFFSET + guest;
        if guest < va::GUEST_BASE || guest.checked_add(bytes).is_none_or(|end| end > va::GUEST_WINDOW_BASE)
            || bytes == 0 || guest % GPU_PAGE_BYTES as u64 != 0 || bytes % GPU_PAGE_BYTES as u64 != 0
            || !Rc::ptr_eq(&self.reservation.inner.session, &device.session)
            || buffer.is_some_and(|buffer| bytes > buffer.size() as u64 || !Rc::ptr_eq(&buffer.allocation.session, &device.session))
        {
            return Err(Error::invalid("invalid low guest resource mapping"));
        }
        let mut map = D3DDDI_MAPGPUVIRTUALADDRESS {
            hPagingQueue: device.session.paging,
            BaseAddress: address,
            hAllocation: buffer.map_or(0, |buffer| buffer.allocation.handle),
            SizeInPages: bytes / GPU_PAGE_BYTES as u64,
            ..Default::default()
        };
        // No WRITE bit: a GPU store to a read-only guest resource must fault.
        map.Protection.Anonymous.Value = if buffer.is_some() { 0 } else { PROTECTION_NO_ACCESS };
        Kmt::status(unsafe { D3DKMTMapGpuVirtualAddress(&mut map) }, "MapGpuVirtualAddress(low read-only guest)")?;
        if map.VirtualAddress != address {
            device.session.poison("low guest resource changed virtual address");
            return Err(Error::new(ErrorKind::DeviceLost, "low guest resource changed virtual address"));
        }
        device.pending_paging = device.pending_paging.max(map.PagingFenceValue);
        Ok(())
    }
}

/// The reserved guest window and the guest ranges imported into it, by guest address.
pub struct GuestWindow {
    reservation: VaReservation,
    backings: BTreeMap<u64, Buffer>,
    bindings: Bindings,
    mirror: Option<Mirror>,
}

/// The mirror window and what it maps besides the aliases of the bindings.
struct Mirror {
    reservation: VaReservation,
    /// Mirror addresses nothing maps read zero; without it they fault the device.
    zero: bool,
    /// Runs of mirror pages that map driver memory instead of the alias, by guest address.
    private: BTreeMap<u64, PrivateRun>,
    /// One Buffer per physical allocation, including allocations whose last mapping went but
    /// whose GPU uses or page-table update have not retired yet.
    backings: BTreeMap<u32, Rc<MirrorBacking>>,
    physical_bytes: u64,
}

struct PrivateRun {
    bytes: u64,
    backing: Rc<MirrorBacking>,
    offset: u64,
}

struct MirrorBacking {
    memory: Buffer,
    mapped: Cell<u64>,
    paging: Cell<u64>,
}

impl Device {
    /// Reserves `[base, end)` at the guest's own GPU addresses. Call it right after
    /// [`Device::open`], before anything else maps GPU VA: dxgkrnl and the KMD place later
    /// mappings (fences, queues) in free VA, which could otherwise fall inside the window.
    /// `base` and `end` are 8 MiB aligned, at or above [`va::OS_LOW_END`] and at most
    /// [`va::GUEST_END`]; [`va::GUEST_WINDOW_BASE`] is the base to use.
    pub fn reserve_guest_window(&mut self, base: u64, end: u64) -> Result<GuestWindow> {
        check_window(base, end)?;
        Ok(GuestWindow {
            reservation: self.reserve_va(base, end - base)?,
            backings: BTreeMap::new(),
            bindings: Bindings::default(),
            mirror: None,
        })
    }
}

/// `[base, end)` is a whole number of import windows between the OS's low range and the end of
/// the guest address space.
pub(super) fn check_window(base: u64, end: u64) -> Result<()> {
    if base < va::OS_LOW_END
        || end > va::GUEST_END
        || base >= end
        || base % IMPORT_WINDOW_BYTES != 0
        || end % IMPORT_WINDOW_BYTES != 0
    {
        return Err(Error::invalid(format!(
            "guest window 0x{base:x}..0x{end:x} is not whole 8 MiB windows inside 0x{:x}..0x{:x}",
            va::OS_LOW_END,
            va::GUEST_END
        )));
    }
    Ok(())
}

/// The import source is committed read-write section memory (mapped views) throughout, not
/// private memory and not a page the guest's write watching may protect.
pub(super) fn check_source(source: *const u8, bytes: u64) -> Result<()> {
    let start = source as usize;
    let end = usize::try_from(bytes)
        .ok()
        .and_then(|bytes| start.checked_add(bytes))
        .ok_or_else(|| Error::invalid("import source range overflows"))?;
    let mut at = start;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        let written = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if written == 0 {
            return Err(Error::invalid(format!(
                "import source {source:p}: VirtualQuery failed at 0x{at:x}"
            )));
        }
        if info.State != MEM_COMMIT
            || info.Type != MEM_MAPPED
            || !matches!(info.Protect, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
        {
            return Err(Error::invalid(format!(
                "import source {source:p}+0x{bytes:x}: memory at {:p} is not committed read-write section memory (state 0x{:x}, type 0x{:x}, protection 0x{:x})",
                info.BaseAddress, info.State, info.Type, info.Protect
            )));
        }
        at = info.BaseAddress as usize + info.RegionSize;
    }
    Ok(())
}

impl GuestWindow {
    pub fn base(&self) -> u64 {
        self.reservation.base()
    }

    pub fn end(&self) -> u64 {
        self.reservation.base() + self.reservation.size()
    }

    pub(super) fn sparse_reservation(&self) -> &VaReservation {
        &self.reservation
    }

    /// The physical backings by identity, for a frame snapshot (PLAN.html §15.4): each one's
    /// address is where it was imported and its mapping the alias it was imported from.
    #[cfg(feature = "capture")]
    pub fn backings(&self) -> impl Iterator<Item = (u64, &Buffer)> + '_ {
        self.backings.iter().map(|(&id, buffer)| (id, buffer))
    }

    /// The guest ranges bound: guest address, bytes, the backing and the offset into it.
    #[cfg(feature = "capture")]
    pub fn bindings(&self) -> impl Iterator<Item = (u64, u64, u64, u64)> + '_ {
        self.bindings.iter().map(|(&guest, binding)| (guest, binding.bytes, binding.backing, binding.offset))
    }

    /// The runs of driver memory the mirror maps: guest address, bytes, physical offset and memory.
    #[cfg(feature = "capture")]
    pub fn mirror_runs(&self) -> impl Iterator<Item = (u64, u64, u64, &Buffer)> + '_ {
        self.mirror.iter().flat_map(|mirror| mirror.private.iter().map(|(&guest, run)| (guest, run.bytes, run.offset, &run.backing.memory)))
    }

    /// Reserves the mirror window, `[va::HOST_COPY_BASE, va::HOST_COPY_END)`, and maps every
    /// binding there from now on. Unmapped mirror addresses read zero: a program that finds an
    /// image at run time reads its mirror address whether or not anything is there. A
    /// driver that refuses a zero reservation gets one whose unmapped addresses fault, and is
    /// told. Returns whether unmapped addresses read zero.
    pub fn reserve_mirror(&mut self, device: &mut Device) -> Result<bool> {
        if let Some(mirror) = &self.mirror {
            return Ok(mirror.zero);
        }
        let (base, size) = (va::HOST_COPY_BASE, va::HOST_COPY_END - va::HOST_COPY_BASE);
        let (reservation, zero) = match device.reserve_va_zero(base, size) {
            Ok(reservation) => (reservation, true),
            Err(error) => {
                crate::diag!("[agc-rust] the mirror window faults where nothing is mapped: a zero reservation failed: {}", error.message);
                (device.reserve_va(base, size)?, false)
            }
        };
        self.mirror = Some(Mirror { reservation, zero, private: BTreeMap::new(), backings: BTreeMap::new(), physical_bytes: 0 });
        let bound: Vec<(u64, BackingBinding)> = self.bindings.iter().map(|(&guest, &binding)| (guest, binding)).collect();
        for (guest, binding) in bound {
            self.map_mirror_alias(device, guest, binding.bytes, binding.backing, binding.offset)?;
        }
        Ok(zero)
    }

    /// The mirror window's reservation, once reserved.
    pub fn mirror_reservation(&self) -> Option<&VaReservation> {
        self.mirror.as_ref().map(|mirror| &mirror.reservation)
    }

    /// Imports stable physical pages with `cache`. Subsequent guest bindings of the same policy
    /// reuse this allocation. The pages are mapped at `guest` and in its mirror outside driver
    /// memory.
    ///
    /// # Safety
    /// `source` remains committed read-write until `release_backing` succeeds, including every
    /// guest unmap/remap that happens while this backing is cached.
    pub unsafe fn import_backing(&mut self, device: &mut Device, id: u64, guest: u64, bytes: u64, source: *mut u8, cache: ImportCache) -> Result<()> {
        if self.backings.contains_key(&id) {
            return Err(Error::invalid("physical backing identity is already imported"));
        }
        self.check_import(guest, bytes)?;
        check_source(source, bytes)?;
        // SAFETY: the caller retains the stable CPU alias for the backing's full lifetime.
        let buffer = unsafe { device.import_host_memory_with(source, bytes as usize, guest, &self.reservation, cache) }?;
        self.backings.insert(id, buffer);
        self.bindings.insert(guest, BackingBinding { bytes, backing: id, offset: 0 });
        if let Err(error) = self.map_mirror_alias(device, guest, bytes, id, 0) {
            // The caller can release the CPU alias on failure unless the device is lost.
            if let Err(cleanup) = self.release_bindings(device, guest, bytes)
                .and_then(|()| self.release_backing(device, id))
            {
                device.session.poison(&format!("rolling back guest backing {id}: {cleanup}"));
            }
            return Err(error);
        }
        Ok(())
    }

    /// Puts backing `id` in local-heap device memory ([`Device::allocate_local`]) instead of
    /// importing pages, mapped as an import is, at `guest` and in its mirror; its CPU mapping is
    /// the buffer's. Only the frame player does this, to measure what the place of guest memory
    /// costs (feature `capture`).
    #[cfg(feature = "capture")]
    pub fn place_backing_local(&mut self, device: &mut Device, id: u64, guest: u64, bytes: u64, mall: bool) -> Result<()> {
        if self.backings.contains_key(&id) {
            return Err(Error::invalid("physical backing identity is already imported"));
        }
        self.check_import(guest, bytes)?;
        let buffer = device.allocate_local(bytes as usize, 0, mall)?;
        self.map(device, &self.reservation, guest, bytes, buffer.allocation.handle, 0, PROTECTION_WRITE)?;
        self.backings.insert(id, buffer);
        self.bindings.insert(guest, BackingBinding { bytes, backing: id, offset: 0 });
        self.map_mirror_alias(device, guest, bytes, id, 0)
    }

    /// Maps a subrange of an already resident physical backing, without creating an allocation,
    /// at `guest` and at its mirror address where no driver memory is. Paging is batched until
    /// `Device::settle_paging` before the next GPU submission.
    pub fn bind_backing(&mut self, device: &mut Device, guest: u64, bytes: u64, id: u64, offset: u64) -> Result<()> {
        let buffer = self.backings.get(&id).ok_or_else(|| Error::invalid("unknown physical backing"))?;
        if offset % GUEST_PAGE_BYTES != 0 || offset.checked_add(bytes).is_none_or(|end| end > buffer.size() as u64) {
            return Err(Error::invalid("guest binding exceeds its physical backing"));
        }
        if self.bindings.get(&guest).is_some_and(|binding| binding.bytes == bytes && binding.backing == id && binding.offset == offset) {
            return Ok(());
        }
        self.check_import(guest, bytes)?;
        let handle = buffer.allocation.handle;
        self.map(device, &self.reservation, guest, bytes, handle, offset, PROTECTION_WRITE)?;
        self.bindings.insert(guest, BackingBinding { bytes, backing: id, offset });
        self.map_mirror_alias(device, guest, bytes, id, offset)
    }

    /// Maps `bytes` of allocation `handle` from `offset` at `address` inside `reservation`, or
    /// the zero page or no access there when `handle` is 0.
    fn map(&self, device: &mut Device, reservation: &VaReservation, address: u64, bytes: u64, handle: u32, offset: u64, protection: u64) -> Result<()> {
        if !Rc::ptr_eq(&reservation.inner.session, &device.session) {
            return Err(Error::invalid("guest binding belongs to another device"));
        }
        if bytes == 0 || address % GPU_PAGE_BYTES as u64 != 0 || bytes % GPU_PAGE_BYTES as u64 != 0 || !reservation.contains(address, bytes) {
            return Err(Error::invalid(format!("0x{address:x}+0x{bytes:x} is not whole GPU pages of its window")));
        }
        device.session.healthy()?;
        let mut map = D3DDDI_MAPGPUVIRTUALADDRESS {
            hPagingQueue: device.session.paging,
            BaseAddress: address,
            hAllocation: handle,
            OffsetInPages: offset / GPU_PAGE_BYTES as u64,
            SizeInPages: bytes / GPU_PAGE_BYTES as u64,
            ..Default::default()
        };
        map.Protection.Anonymous.Value = protection;
        Kmt::status(unsafe { D3DKMTMapGpuVirtualAddress(&mut map) }, "MapGpuVirtualAddress(guest binding)")?;
        if map.VirtualAddress != address {
            device.session.poison("guest binding changed virtual address");
            return Err(Error::new(ErrorKind::DeviceLost, "guest binding changed virtual address"));
        }
        device.pending_paging = device.pending_paging.max(map.PagingFenceValue);
        Ok(())
    }

    /// The pieces of the mirror of `[guest, guest + bytes)` outside driver memory, and what
    /// should map there: the bindings' aliases, or nothing.
    fn mirror_pieces(&self, guest: u64, bytes: u64) -> Vec<MirrorPiece> {
        match &self.mirror {
            Some(mirror) => MirrorPiece::cover(&self.bindings, &mirror.private, |run| run.bytes, guest, bytes),
            None => MirrorPiece::cover(&self.bindings, &BTreeMap::<u64, u64>::new(), |&bytes| bytes, guest, bytes),
        }
    }

    /// Maps the mirror of `[guest, guest + bytes)`, where binding `id` from `offset` is, outside
    /// driver memory.
    fn map_mirror_alias(&self, device: &mut Device, guest: u64, bytes: u64, id: u64, offset: u64) -> Result<()> {
        let Some(mirror) = &self.mirror else { return Ok(()) };
        let handle = self.backings.get(&id).ok_or_else(|| Error::invalid("unknown physical backing"))?.allocation.handle;
        for piece in self.mirror_pieces(guest, bytes) {
            if let MirrorPiece::Alias { guest: at, bytes: count, .. } = piece {
                self.map(device, &mirror.reservation, va::mirror(at), count, handle, offset + (at - guest), PROTECTION_WRITE)?;
            }
        }
        Ok(())
    }

    /// Maps the mirror of `[guest, guest + bytes)` outside driver memory as the bindings say:
    /// their aliases, or the zero page where there is none.
    fn restore_mirror(&self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        let Some(mirror) = &self.mirror else { return Ok(()) };
        let background = if mirror.zero { PROTECTION_ZERO } else { PROTECTION_NO_ACCESS };
        for piece in self.mirror_pieces(guest, bytes) {
            match piece {
                MirrorPiece::Alias { guest: at, bytes: count, backing, offset } => {
                    let handle = self.backings.get(&backing).ok_or_else(|| Error::invalid("unknown physical backing"))?.allocation.handle;
                    self.map(device, &mirror.reservation, va::mirror(at), count, handle, offset, PROTECTION_WRITE)?;
                }
                MirrorPiece::Unbound { guest: at, bytes: count } => self.map(device, &mirror.reservation, va::mirror(at), count, 0, 0, background)?,
            }
        }
        Ok(())
    }

    /// Maps the mirror of `[guest, guest + bytes)` outside driver memory to the zero page (no
    /// access without a zero reservation), whatever the bindings say.
    fn clear_mirror(&self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        let Some(mirror) = &self.mirror else { return Ok(()) };
        let background = if mirror.zero { PROTECTION_ZERO } else { PROTECTION_NO_ACCESS };
        for piece in self.mirror_pieces(guest, bytes) {
            let (MirrorPiece::Alias { guest: at, bytes: count, .. } | MirrorPiece::Unbound { guest: at, bytes: count }) = piece;
            self.map(device, &mirror.reservation, va::mirror(at), count, 0, 0, background)?;
        }
        Ok(())
    }

    /// The bindings that overlap `[guest, end)`, in address order. Bindings never overlap one
    /// another, so only the last one starting below `guest` can reach into the range: the walk
    /// costs O(log n + overlapping), not the bindings below `end`.
    fn bindings_over(&self, guest: u64, end: u64) -> impl Iterator<Item = (u64, BackingBinding)> + '_ {
        self.bindings.over(guest, end)
    }

    /// Whether no queued submission still uses the physical backings of the bindings that overlap
    /// `[guest, guest + bytes)`, so that [`Self::release_bindings`] would not wait. Never blocks.
    pub fn bindings_idle(&self, guest: u64, bytes: u64) -> bool {
        self.bindings_over(guest, guest.saturating_add(bytes))
            .all(|(_, binding)| self.backings.get(&binding.backing).is_none_or(|backing| backing.allocation.idle()))
    }

    /// Retires guest mappings while retaining their physical allocations and CPU aliases. Their
    /// mirror outside driver memory reads zero again.
    pub fn release_bindings(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        let end = guest.checked_add(bytes).ok_or_else(|| Error::invalid("guest binding release overflows"))?;
        if bytes == 0 || guest % GUEST_PAGE_BYTES != 0 || bytes % GUEST_PAGE_BYTES != 0 || guest < self.base() || end > self.end() {
            return Err(Error::invalid("guest binding release is outside whole guest pages"));
        }
        if !Rc::ptr_eq(&self.reservation.inner.session, &device.session) {
            return Err(Error::invalid("guest binding belongs to another device"));
        }
        let bindings: Vec<_> = self.bindings_over(guest, end).collect();
        for (start, binding) in &bindings {
            if *start < guest || *start + binding.bytes > end {
                return Err(Error::invalid("guest binding release cuts a live mapping"));
            }
            self.backings[&binding.backing].allocation.await_gpu()?;
        }
        device.poll();
        if !bindings.is_empty() {
            self.clear_mirror(device, guest, bytes)?;
            self.map(device, &self.reservation, guest, bytes, 0, 0, PROTECTION_NO_ACCESS)?;
            device.settle_paging()?;
            for (start, _) in bindings {
                self.bindings.remove(&start);
            }
        }
        Ok(())
    }

    /// Retires the guest mappings of `[guest, guest + bytes)` at once, as PRT pages that go
    /// (D153): the range and its mirror outside driver memory read zero for the batches queued
    /// from now on ([`Device::defer_paging`]), and the physical backings stay for the next binding
    /// of their pages. Nothing waits for queued GPU work: the guest changes a PRT mapping only
    /// once its GPU work is done with it (the PS5's AMM orders that), and a stray read sees zero
    /// rather than faulting the device. One mapping change for the range and one for its mirror,
    /// whatever the bindings in it.
    pub fn release_bindings_zero(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        let end = guest.checked_add(bytes).ok_or_else(|| Error::invalid("guest binding release overflows"))?;
        if bytes == 0 || guest % GUEST_PAGE_BYTES != 0 || bytes % GUEST_PAGE_BYTES != 0 || guest < self.base() || end > self.end() {
            return Err(Error::invalid("guest binding release is outside whole guest pages"));
        }
        if !Rc::ptr_eq(&self.reservation.inner.session, &device.session) {
            return Err(Error::invalid("guest binding belongs to another device"));
        }
        let starts: Vec<(u64, u64)> = self.bindings_over(guest, end).map(|(start, binding)| (start, binding.bytes)).collect();
        if starts.first().is_some_and(|&(start, _)| start < guest) || starts.last().is_some_and(|&(start, size)| start + size > end) {
            return Err(Error::invalid("guest binding release cuts a live mapping"));
        }
        self.clear_mirror(device, guest, bytes)?;
        self.map(device, &self.reservation, guest, bytes, 0, 0, PROTECTION_ZERO)?;
        for (start, _) in starts {
            self.bindings.remove(&start);
        }
        device.defer_paging();
        Ok(())
    }

    /// Cuts the binding that straddles `at` into two that meet there, each mapping what it did:
    /// no page table changes, only bindings [`Self::release_bindings_zero`] can release apart.
    pub fn split_binding(&mut self, at: u64) {
        self.bindings.split(at);
    }

    /// The physical backings the bindings of `[guest, guest + bytes)` map, each once.
    pub fn binding_backings(&self, guest: u64, bytes: u64) -> Vec<u64> {
        self.bindings.backings(guest, bytes)
    }

    /// A submission lifetime target. Its address is the initial mapping, not a current binding.
    pub fn backing(&self, id: u64) -> Option<&Buffer> { self.backings.get(&id) }

    pub fn release_backing(&mut self, device: &mut Device, id: u64) -> Result<()> {
        if !Rc::ptr_eq(&self.reservation.inner.session, &device.session) {
            return Err(Error::invalid("physical backing belongs to another device"));
        }
        device.session.healthy()?;
        if self.bindings.values().any(|binding| binding.backing == id) {
            return Err(Error::invalid("physical backing still has guest bindings"));
        }
        let buffer = self.backings.get(&id).ok_or_else(|| Error::invalid("unknown physical backing"))?;
        buffer.allocation.await_gpu()?;
        device.poll();
        if Rc::strong_count(&buffer.allocation) != 1 {
            return Err(Error::invalid("physical backing is still held after its uses retired"));
        }
        self.backings.remove(&id);
        device.session.healthy()
    }

    /// Maps driver memory at the mirror of `[guest, guest + bytes)` in place of what is there,
    /// whole GPU pages inside the guest window that no other run of driver memory overlaps. The
    /// memory is GL2-cached device memory, resident before it is mapped; its contents are
    /// undefined until the caller writes them through the mirror. The mapping is in effect for
    /// what is queued after the next `Device::settle_paging`.
    pub fn detach_mirror(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<&Buffer> {
        let end = guest.checked_add(bytes).ok_or_else(|| Error::invalid("mirror detach overflows"))?;
        if bytes == 0 || guest % va::MIRROR_PAGE_BYTES != 0 || bytes % va::MIRROR_PAGE_BYTES != 0 || guest < self.base() || end > self.end() {
            return Err(Error::invalid(format!("mirror detach 0x{guest:x}+0x{bytes:x} is not whole GPU pages of the guest window")));
        }
        let mirror = self.mirror.as_ref().ok_or_else(|| Error::invalid("the mirror window is not reserved"))?;
        let lower = mirror.private.range(..=guest).next_back().map_or(guest, |(&start, _)| start);
        if mirror.private.range(lower..end).any(|(&start, run)| start + run.bytes > guest) {
            return Err(Error::invalid(format!("mirror detach 0x{guest:x}+0x{bytes:x} overlaps driver memory there")));
        }
        let size = usize::try_from(bytes.next_multiple_of(ALLOCATION_GRANULE)).map_err(|_| Error::invalid("mirror detach size overflows"))?;
        // Made resident by the allocation, before the mirror maps it.
        let started = std::time::Instant::now();
        let usage = |device: &Device| device.video_memory().map(|m| format!("local {}/{} MiB, system {}/{} MiB",
            m.local.usage >> 20, m.local.budget >> 20, m.non_local.usage >> 20, m.non_local.budget >> 20)).unwrap_or_default();
        crate::gpu::agc::service_trace(format_args!("mirror 0x{guest:x}+0x{bytes:x}: allocate 0x{size:x} ({})", usage(device)));
        let memory = device.allocate_kind(size, MemoryKind::Device)?;
        crate::gpu::agc::service_trace(format_args!("mirror 0x{guest:x}: allocated after {:?} ({}); map", started.elapsed(), usage(device)));
        self.map(device, &mirror.reservation, va::mirror(guest), bytes, memory.allocation.handle, 0, PROTECTION_WRITE)?;
        crate::gpu::agc::service_trace(format_args!("mirror 0x{guest:x}: mapped after {:?}", started.elapsed()));
        let mirror = self.mirror.as_mut().expect("checked above");
        let backing = Rc::new(MirrorBacking { memory, mapped: Cell::new(bytes), paging: Cell::new(device.pending_paging) });
        mirror.physical_bytes += backing.memory.size() as u64;
        mirror.backings.insert(backing.memory.allocation.handle, backing.clone());
        mirror.private.insert(guest, PrivateRun { bytes, backing, offset: 0 });
        Ok(&mirror.private[&guest].backing.memory)
    }

    /// Ends the run of driver memory that starts at `guest`: once no submission uses it, its
    /// mirror pages map the aliases of the bindings there again, or read zero, and the memory is
    /// freed. Returns its bytes.
    pub fn attach_mirror(&mut self, device: &mut Device, guest: u64) -> Result<u64> {
        let mirror = self.mirror.as_ref().ok_or_else(|| Error::invalid("the mirror window is not reserved"))?;
        let run = mirror.private.get(&guest).ok_or_else(|| Error::invalid(format!("no driver memory starts at mirror 0x{:x}", va::mirror(guest))))?;
        if !run.backing.memory.allocation.idle() {
            return Err(Error::new(crate::ErrorKind::Busy, "the texture mirror is still used by queued GPU work"));
        }
        device.poll();
        if Rc::strong_count(&run.backing.memory.allocation) != 1 {
            return Err(Error::invalid(format!("the driver memory at mirror 0x{:x} is still held after its submissions retired", va::mirror(guest))));
        }
        let bytes = run.bytes;
        let run = self.mirror.as_mut().expect("checked above").private.remove(&guest).expect("found above");
        // The alias is mapped over the memory before the memory goes: destroying an allocation
        // leaves no mapping behind, not even the zero page.
        if let Err(error) = self.restore_mirror(device, guest, bytes) {
            device.session.poison("mirror attachment mapping failed after replacement began");
            return Err(error);
        }
        run.backing.paging.set(run.backing.paging.get().max(device.pending_paging));
        if let Err(error) = device.settle_paging() {
            // The PTE update was already submitted. Its old physical storage remains retained;
            // returning to the old metadata would falsely describe a rolled-back mapping.
            device.session.poison("mirror attachment paging did not complete");
            return Err(error);
        }
        run.backing.mapped.set(run.backing.mapped.get() - bytes);
        drop(run);
        self.reap_mirror_memory(device)?;
        Ok(bytes)
    }

    pub fn mirror_idle(&self, guest: u64) -> bool {
        self.mirror.as_ref().and_then(|mirror| mirror.private.get(&guest)).is_none_or(|run| run.backing.memory.allocation.idle())
    }

    /// Only a guest mapping invalidation may replace a live mirror: every actual run must be
    /// wholly invalidated, and no Driver work may still access its allocation.
    pub fn can_invalidate_mirror(&self, guest: u64, bytes: u64) -> bool {
        let Some(end) = guest.checked_add(bytes) else { return false };
        if bytes == 0 || guest % va::MIRROR_PAGE_BYTES != 0 || bytes % va::MIRROR_PAGE_BYTES != 0 || guest < self.base() || end > self.end() {
            return false;
        }
        let Some(mirror) = &self.mirror else { return false };
        let lower = mirror.private.range(..=guest).next_back().map_or(guest, |(&start, _)| start);
        mirror.private.range(lower..end).filter(|(&start, run)| start + run.bytes > guest)
            .all(|(&start, run)| guest <= start && start + run.bytes <= end && run.backing.memory.allocation.idle_on(super::QueueKind::Driver))
    }

    /// Restores whole runs the guest has invalidated. Old guest submissions retain the old
    /// allocations, but must no longer access these VAs. Ordinary RT promotion uses attach_mirror.
    pub fn invalidate_mirror(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<u64> {
        if !Rc::ptr_eq(&self.reservation.inner.session, &device.session) {
            return Err(Error::invalid("guest mirror belongs to another device"));
        }
        device.session.healthy()?;
        if !self.can_invalidate_mirror(guest, bytes) {
            return Err(Error::new(crate::ErrorKind::Busy, "mirror invalidation cuts a private run or Driver work still uses it"));
        }
        self.invalidate_mirror_pages(device, guest, bytes)
    }

    /// The caller proves that these exact host VAs are invalidated, including the retile
    /// source-to-destination page closure. Older guest work may still read every page outside
    /// this cut. Driver conversions must have retired, including uses through target sets.
    pub fn can_invalidate_mirror_pages(&self, guest: u64, bytes: u64) -> bool {
        let Some(end) = guest.checked_add(bytes) else { return false };
        if bytes == 0 || guest % va::MIRROR_PAGE_BYTES != 0 || bytes % va::MIRROR_PAGE_BYTES != 0 || guest < self.base() || end > self.end() {
            return false;
        }
        let Some(mirror) = &self.mirror else { return false };
        let lower = mirror.private.range(..=guest).next_back().map_or(guest, |(&start, _)| start);
        mirror.private.range(lower..end).filter(|(&start, run)| start + run.bytes > guest)
            .all(|(_, run)| run.backing.memory.allocation.idle_on(super::QueueKind::Driver))
    }

    /// Restores only the invalidated pages. Prefix/suffix mappings keep the same allocation and
    /// physical offsets; their old submissions need no wait and no command-stream changes.
    pub fn invalidate_mirror_pages(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<u64> {
        if !Rc::ptr_eq(&self.reservation.inner.session, &device.session) {
            return Err(Error::invalid("guest mirror belongs to another device"));
        }
        device.session.healthy()?;
        if !self.can_invalidate_mirror_pages(guest, bytes) {
            return Err(Error::new(ErrorKind::Busy, "mirror page invalidation is unaligned or Driver work still uses it"));
        }
        let end = guest + bytes;
        let mirror = self.mirror.as_ref().expect("checked above");
        let lower = mirror.private.range(..=guest).next_back().map_or(guest, |(&start, _)| start);
        let starts: Vec<u64> = mirror.private.range(lower..end).filter(|(&start, run)| start + run.bytes > guest).map(|(&start, _)| start).collect();
        let mut released = 0;
        for start in starts {
            let run = self.mirror.as_mut().expect("checked above").private.remove(&start).expect("listed above");
            let stop = start + run.bytes;
            let (cut_start, cut_end) = (guest.max(start), end.min(stop));
            {
                let private = &mut self.mirror.as_mut().expect("checked above").private;
                if start < cut_start {
                    private.insert(start, PrivateRun { bytes: cut_start - start, backing: run.backing.clone(), offset: run.offset });
                }
                if cut_end < stop {
                    private.insert(cut_end, PrivateRun { bytes: stop - cut_end, backing: run.backing.clone(), offset: run.offset + cut_end - start });
                }
            }
            if let Err(error) = self.restore_mirror(device, cut_start, cut_end - cut_start) {
                // A prior piece may already have changed its PTE. Retain all physical backings
                // and stop the device rather than pretending that reinserted metadata rolls back.
                device.session.poison("partial mirror mapping failed after invalidation began");
                return Err(error);
            }
            let count = cut_end - cut_start;
            run.backing.mapped.set(run.backing.mapped.get() - count);
            run.backing.paging.set(run.backing.paging.get().max(device.pending_paging));
            released += count;
        }
        device.defer_paging();
        self.reap_mirror_memory(device)?;
        Ok(released)
    }

    /// Physical allocation bytes, counted once even when several fragments share a backing.
    /// Unmapped backing storage is still charged while a GPU use or paging operation retains it.
    pub fn mirror_physical_bytes(&self) -> u64 {
        self.mirror.as_ref().map_or(0, |mirror| mirror.physical_bytes)
    }

    pub fn mirror_allocation_bytes(bytes: u64) -> u64 {
        bytes.next_multiple_of(ALLOCATION_GRANULE)
    }

    /// Reclaims only already idle storage; it never waits for a guest queue or future producer.
    pub fn reap_mirror_memory(&mut self, device: &mut Device) -> Result<()> {
        device.session.healthy()?;
        let Some(mirror) = &mut self.mirror else { return Ok(()) };
        let paging = device.session.paging_fence.current();
        mirror.backings.retain(|_, backing| {
            let releasable = backing.mapped.get() == 0
                && (backing.paging.get() == 0 || paging.is_some_and(|done| done >= backing.paging.get()))
                && backing.memory.allocation.idle()
                && Rc::strong_count(&backing.memory.allocation) == 1;
            if releasable { mirror.physical_bytes -= backing.memory.size() as u64; }
            !releasable
        });
        device.session.healthy()
    }

    /// The driver memory of the run that starts at `guest`.
    pub fn mirror_memory(&self, guest: u64) -> Option<&Buffer> {
        self.mirror.as_ref()?.private.get(&guest).map(|run| &run.backing.memory)
    }

    /// What a submission that reaches `[guest, guest + bytes)` through the mirror holds: the
    /// driver memory there and the imports the mirror aliases. `None` when some of it maps
    /// nothing.
    pub fn mirror_targets(&self, guest: u64, bytes: u64) -> Option<Vec<&Buffer>> {
        let mirror = self.mirror.as_ref()?;
        let start = guest & !(va::MIRROR_PAGE_BYTES - 1);
        let end = guest.checked_add(bytes.max(1))?.next_multiple_of(va::MIRROR_PAGE_BYTES);
        let mut targets: Vec<&Buffer> = Vec::new();
        let lower = mirror.private.range(..=start).next_back().map_or(start, |(&at, _)| at);
        targets.extend(mirror.private.range(lower..end).filter(|(&at, run)| at + run.bytes > start).map(|(_, run)| &run.backing.memory));
        for piece in self.mirror_pieces(start, end - start) {
            match piece {
                MirrorPiece::Alias { backing, .. } => targets.push(self.backings.get(&backing)?),
                MirrorPiece::Unbound { .. } => return None,
            }
        }
        targets.sort_unstable_by_key(|buffer| buffer.allocation.handle);
        targets.dedup_by_key(|buffer| buffer.allocation.handle);
        Some(targets)
    }

    /// Whole guest pages inside one import window of this guest window, overlapping no binding.
    pub(super) fn check_import(&self, guest: u64, bytes: u64) -> Result<()> {
        self.bindings.check_import(self.base(), self.end(), guest, bytes)
    }

    /// Releases every binding that overlaps `[guest, guest + bytes)`: the guest unmapped or
    /// remapped memory there. Returns how many were released.
    pub fn release_range(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<usize> {
        let bindings: Vec<_> = self.bindings_over(guest, guest.saturating_add(bytes)).map(|(start, binding)| (start, binding.bytes)).collect();
        for &(start, size) in &bindings {
            self.release_bindings(device, start, size)?;
        }
        Ok(bindings.len())
    }

    /// The guest addresses of the bindings that overlap `[guest, guest + bytes)`.
    pub(super) fn overlapping(&self, guest: u64, bytes: u64) -> Vec<u64> {
        self.bindings_over(guest, guest.saturating_add(bytes)).map(|(start, _)| start).collect()
    }

    /// Maps the mirror of `[guest, guest + bytes)` outside driver memory to the zero page, as for
    /// the guest window's own PRT holes.
    pub(super) fn sparse_zero_mirror(&self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        self.clear_mirror(device, guest, bytes)
    }
}

impl Drop for GuestWindow {
    /// Waits until no submission uses a backing or driver memory, frees the whole window, which
    /// unmaps every binding in it, then destroys the backings. The alias views can be unmapped
    /// once this returns. If the GPU cannot be confirmed idle the device is quarantined and keeps
    /// them.
    fn drop(&mut self) {
        let mirror_memory = self.mirror.iter().flat_map(|mirror| mirror.backings.values().map(|backing| &backing.memory));
        if self.backings.values().chain(mirror_memory).any(|buffer| buffer.allocation.await_gpu().is_err()) {
            return;
        }
        let paging = self.mirror.iter().flat_map(|mirror| mirror.backings.values()).map(|backing| backing.paging.get()).max().unwrap_or(0);
        if paging != 0 && self.reservation.inner.session.wait_paging(paging).is_err() {
            return;
        }
        let _ = self.reservation.inner.free_now();
        if let Some(mirror) = &self.mirror {
            let _ = mirror.reservation.inner.free_now();
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/backend/wddm/guest.rs"]
mod tests;
