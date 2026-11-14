//! The memory of a frame snapshot, in this process and on the GPU at the addresses it had.
//!
//! Every physical backing lies in one pagefile section and is imported from there, as the driver
//! imports a title's pages from their alias views; the guest ranges are bound to the backings as
//! the snapshot says, so two ranges that shared pages share them again. The mirror's runs of
//! driver memory and the driver's own allocations are device memory at their addresses. A second
//! copy of everything stays in ordinary memory: what the snapshot held, to put back before a
//! run and to compare a run with.
//!
//! With `local` the GL2-cached backings and driver memory are local-heap device memory instead
//! (`Device::allocate_local`), at the same addresses and bound the same way, the last-level cache
//! on when it says so: what the place of guest memory costs (B103, B104). Memory that bypasses
//! GL2 stays where it was, so that what the CPU and the GPU see of each other does not change.

use agcdrv::backend::va;
use agcdrv::backend::wddm::{Device, GuestWindow, ImportCache, TargetSet};
use agcdrv::gpu::agc::snapshot::file::{Index, RegionKind, PAGE};
use agcdrv::gpu::agc::snapshot::{cache_of, kind_of};
use agcdrv::gpu::agc::target_dump::GuestBytes;
use agcdrv::backend::MemoryKind;
use agcdrv::{Buffer, Error, ErrorKind, Result};
use shader::debug_probe::DebugProbe;
use std::fs::File;
use std::rc::Rc;

/// Sections are mapped in units of the allocation granularity.
const GRANULE: u64 = 64 << 10;

/// A piece of GPU address space: where this process has it, and the snapshot's copy of it.
#[derive(Clone, Copy)]
struct Span {
    start: u64,
    end: u64,
    cpu: *mut u8,
    pristine: *const u8,
}

/// One region: its mapping and the snapshot's bytes.
struct Mapped {
    cpu: *mut u8,
    pristine: Vec<u8>,
    /// Bytes from the start that a run can change or that are not zero: what a restore copies.
    live: usize,
}

/// The pagefile section the backings lie in.
struct Section {
    handle: windows_sys::Win32::Foundation::HANDLE,
    view: *mut u8,
}

impl Section {
    fn new(bytes: u64) -> Result<Self> {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, MapViewOfFile, FILE_MAP_ALL_ACCESS, PAGE_READWRITE};
        // SAFETY: plain system calls; the view is checked below.
        let handle = unsafe { CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, (bytes >> 32) as u32, bytes as u32, std::ptr::null()) };
        if handle.is_null() {
            return Err(Error::new(ErrorKind::System, format!("no section of {} MiB for the snapshot's guest memory: {}", bytes >> 20, std::io::Error::last_os_error())));
        }
        let view = unsafe { MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, 0) }.Value.cast::<u8>();
        if view.is_null() {
            return Err(Error::new(ErrorKind::System, format!("the snapshot's guest memory ({} MiB) cannot be mapped: {}", bytes >> 20, std::io::Error::last_os_error())));
        }
        Ok(Self { handle, view })
    }
}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{UnmapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS};
        // SAFETY: the view and the handle `new` made; the imports from the view are gone.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.view.cast() });
            CloseHandle(self.handle);
        }
    }
}

/// The snapshot's memory.
pub struct Memory {
    /// The guest bindings and the driver's allocations by GPU address, in order.
    spans: Vec<Span>,
    /// The mirror's runs of driver memory by their GPU address, in order.
    private: Vec<Span>,
    regions: Vec<Mapped>,
    /// What every submission holds.
    pub targets: Rc<TargetSet>,
    _driver: Vec<Buffer>,
    /// The replay end's memory for the shader debugger.
    pub debug: Option<DebugMemory>,
    _window: GuestWindow,
    _section: Section,
}

fn io(what: &str) -> impl Fn(std::io::Error) -> Error + '_ {
    move |error| Error::new(ErrorKind::System, format!("{what}: {error}"))
}

impl Memory {
    /// Maps everything `index` names at its GPU addresses on `device`, which has made nothing
    /// yet but its graphics queue, and fills it from `file`; with `debug`, [`DebugMemory`] too.
    pub fn map(device: &mut Device, index: &Index, file: &mut File, local: Option<bool>, debug: bool) -> Result<Self> {
        let mut window = device.reserve_guest_window(va::GUEST_WINDOW_BASE, va::GUEST_END)?;
        if !window.reserve_mirror(device)? {
            eprintln!("the mirror window faults where nothing is mapped; the title's run had it read zero");
        }
        // The backings, one after the other in the section.
        let mut slots = Vec::new();
        let mut total = 0u64;
        for region in index.regions.iter().filter(|region| region.kind == RegionKind::Backing) {
            slots.push(total);
            total += region.bytes.next_multiple_of(GRANULE);
        }
        let section = Section::new(total.max(GRANULE))?;
        let bound = |region: &agcdrv::gpu::agc::snapshot::file::Region| {
            index.bindings.iter().any(|binding| binding.guest == region.address && binding.bytes == region.bytes && binding.backing == region.id && binding.offset == 0)
        };
        // The driver's allocations go first, at their addresses: the title's run made them when
        // its device opened, and the mirror's memory, which may go anywhere, could take them.
        // A backing is imported where the title had it first. Those the snapshot no longer has
        // bound there go before the others and are unbound at once, so that none is in the way
        // of another.
        let mut order: Vec<usize> = (0..index.regions.len()).collect();
        order.sort_by_key(|&place| {
            let region = &index.regions[place];
            let kind = match region.kind {
                RegionKind::Driver => 0,
                RegionKind::Backing => 1,
                RegionKind::Mirror => 2,
                RegionKind::Program => 3,
            };
            (kind, bound(region), place)
        });
        let mut slot_of = std::collections::HashMap::new();
        for (place, _) in index.regions.iter().enumerate().filter(|(_, region)| region.kind == RegionKind::Backing) {
            slot_of.insert(place, slots[slot_of.len()]);
        }
        let mut regions: Vec<Option<Mapped>> = (0..index.regions.len()).map(|_| None).collect();
        let mut driver = Vec::new();
        let mut backing_at = std::collections::HashMap::new();
        for place in order {
            let region = &index.regions[place];
            let bytes = region.bytes as usize;
            let mut pristine = vec![0u8; bytes];
            region.read(file, &mut pristine, false).map_err(io("reading a region of the snapshot"))?;
            let last_kept = (0..bytes.div_ceil(PAGE)).rev().find(|&page| region.has(page)).map_or(0, |page| ((page + 1) * PAGE).min(bytes));
            let what = || format!("{:?} region 0x{:x}+0x{bytes:x} ({})", region.kind, region.address, region.id);
            let (cpu, live) = match region.kind {
                RegionKind::Backing => {
                    let cache = cache_of(region.policy);
                    let cpu = match local.filter(|_| cache != ImportCache::Bypass) {
                        Some(mall) => {
                            window.place_backing_local(device, region.id, region.address, region.bytes, mall).map_err(|error| Error::new(error.kind, format!("{}: {}", what(), error.message)))?;
                            window.backing(region.id).and_then(Buffer::mapping).map(|(cpu, _)| cpu).ok_or_else(|| Error::unsupported("local memory has no CPU mapping"))?
                        }
                        None => {
                            // SAFETY: inside the section's view, which lives as long as the imports.
                            let cpu = unsafe { section.view.add(slot_of[&place] as usize) };
                            // SAFETY: the view stays mapped read-write until the window is dropped.
                            unsafe { window.import_backing(device, region.id, region.address, region.bytes, cpu, cache) }.map_err(|error| Error::new(error.kind, format!("{}: {}", what(), error.message)))?;
                            cpu
                        }
                    };
                    if !bound(region) {
                        window.release_bindings(device, region.address, region.bytes).map_err(|error| Error::new(error.kind, format!("{}: {}", what(), error.message)))?;
                    }
                    backing_at.insert(region.id, place);
                    (cpu, bytes)
                }
                RegionKind::Mirror => {
                    let memory = window.detach_mirror(device, region.address, region.id).map_err(|error| Error::new(error.kind, format!("{}: {}", what(), error.message)))?;
                    let (cpu, mapped) = memory.mapping().ok_or_else(|| Error::unsupported("mirror memory has no CPU mapping"))?;
                    if mapped < bytes {
                        return Err(Error::invalid(format!("the mirror run at 0x{:x} is {mapped} bytes here and {bytes} in the snapshot", region.address)));
                    }
                    (cpu, bytes)
                }
                RegionKind::Driver => {
                    let kind = kind_of(region.policy);
                    let buffer = match local.filter(|_| !kind.bypasses_gl2()) {
                        Some(mall) => device.allocate_local(bytes, region.address, mall),
                        None => device.allocate_kind_at(region.address, bytes, kind),
                    }
                    .map_err(|error| Error::new(error.kind, format!("{}: {}", what(), error.message)))?;
                    let (cpu, mapped) = buffer.mapping().ok_or_else(|| Error::unsupported("driver memory has no CPU mapping"))?;
                    if buffer.address() != region.address || mapped < bytes {
                        return Err(Error::invalid(format!("driver memory 0x{:x}+0x{bytes:x} came out as 0x{:x}+0x{mapped:x}", region.address, buffer.address())));
                    }
                    driver.push(buffer);
                    // Code is only ever added: what lies past the last page kept is never written.
                    (cpu, if region.policy == 0 { last_kept } else { bytes })
                }
                // Guest programs outside GPU memory: read, never run, never put back.
                RegionKind::Program => (pristine.as_ptr().cast_mut(), 0),
            };
            regions[place] = Some(Mapped { cpu, pristine, live });
        }
        let regions: Vec<Mapped> = regions.into_iter().map(|region| region.expect("every region was mapped")).collect();
        for binding in &index.bindings {
            window.bind_backing(device, binding.guest, binding.bytes, binding.backing, binding.offset)
                .map_err(|error| Error::new(error.kind, format!("binding 0x{:x}+0x{:x} of backing {} at +0x{:x}: {}", binding.guest, binding.bytes, binding.backing, binding.offset, error.message)))?;
        }
        // What the guest registered as partially resident reads zero where nothing is bound.
        for &(address, bytes) in &index.sparse {
            let mut at = address;
            let end = address + bytes;
            let mut bound: Vec<(u64, u64)> = index.bindings.iter().filter(|binding| binding.guest < end && binding.guest + binding.bytes > address).map(|binding| (binding.guest, binding.guest + binding.bytes)).collect();
            bound.sort_unstable();
            for (start, stop) in bound.into_iter().chain([(end, end)]) {
                if start > at {
                    window.sparse_zero(device, at, start - at)?;
                }
                at = at.max(stop);
            }
        }
        device.settle_paging()?;

        let mut spans = Vec::new();
        let mut private = Vec::new();
        for (region, mapped) in index.regions.iter().zip(&regions) {
            let span = |start: u64, bytes: u64| Span { start, end: start + bytes, cpu: mapped.cpu, pristine: mapped.pristine.as_ptr() };
            match region.kind {
                RegionKind::Backing => {}
                RegionKind::Mirror => private.push(span(va::mirror(region.address), region.id.min(region.bytes))),
                RegionKind::Driver | RegionKind::Program => spans.push(span(region.address, region.bytes)),
            }
        }
        for binding in &index.bindings {
            let place = *backing_at.get(&binding.backing).ok_or_else(|| Error::invalid(format!("the binding at 0x{:x} names backing {} the snapshot does not have", binding.guest, binding.backing)))?;
            let mapped = &regions[place];
            if binding.offset + binding.bytes > mapped.pristine.len() as u64 {
                return Err(Error::invalid(format!("the binding at 0x{:x} reaches past its backing", binding.guest)));
            }
            // SAFETY: inside the backing, as just checked.
            spans.push(Span { start: binding.guest, end: binding.guest + binding.bytes, cpu: unsafe { mapped.cpu.add(binding.offset as usize) }, pristine: unsafe { mapped.pristine.as_ptr().add(binding.offset as usize) } });
        }
        spans.sort_unstable_by_key(|span| span.start);
        private.sort_unstable_by_key(|span| span.start);

        // After the snapshot's memory, which has its own addresses: the system picks these.
        let debug = if debug { Some(DebugMemory::allocate(device)?) } else { None };
        let mut held: Vec<&Buffer> = driver.iter().collect();
        held.extend(debug.iter().flat_map(|debug| [&debug.code, &debug.probes]));
        for region in &index.regions {
            match region.kind {
                RegionKind::Backing => held.extend(window.backing(region.id)),
                RegionKind::Mirror => held.extend(window.mirror_memory(region.address)),
                RegionKind::Driver | RegionKind::Program => {}
            }
        }
        let targets = device.share_targets(&held)?;
        let memory = Self { spans, private, regions, targets, _driver: driver, debug, _window: window, _section: section };
        memory.restore();
        Ok(memory)
    }

    /// Puts back what the snapshot held. The GPU is idle and its caches hold nothing of this
    /// memory.
    pub fn restore(&self) {
        for region in &self.regions {
            // SAFETY: both are at least `live` bytes, and the GPU does not use the mapping.
            unsafe { std::ptr::copy_nonoverlapping(region.pristine.as_ptr(), region.cpu, region.live) };
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    /// The span that has GPU address `address`.
    fn span(&self, address: u64) -> Option<Span> {
        let find = |spans: &[Span], address: u64| {
            let after = spans.partition_point(|span| span.start <= address);
            after.checked_sub(1).map(|at| spans[at]).filter(|span| address < span.end)
        };
        if (va::HOST_COPY_BASE..va::HOST_COPY_END).contains(&address) {
            // The mirror: its own driver memory, else the alias of the guest's.
            return find(&self.private, address).or_else(|| {
                let guest = address - va::MIRROR_OFFSET;
                find(&self.spans, guest).map(|span| Span { start: span.start + va::MIRROR_OFFSET, end: span.end + va::MIRROR_OFFSET, ..span })
            });
        }
        find(&self.spans, address)
    }

    /// Copies from `address` on up to the first byte that is not mapped; returns how many.
    fn copy(&self, address: u64, out: &mut [u8], pristine: bool) -> usize {
        let mut done = 0;
        while done < out.len() {
            let at = address + done as u64;
            let Some(span) = self.span(at) else { break };
            let count = ((span.end - at) as usize).min(out.len() - done);
            let from = if pristine { span.pristine } else { span.cpu.cast_const() };
            // SAFETY: `count` bytes from `at` are inside the span.
            unsafe { std::ptr::copy_nonoverlapping(from.add((at - span.start) as usize), out[done..].as_mut_ptr(), count) };
            done += count;
        }
        done
    }

    /// Reads GPU memory as it is now.
    pub fn read(&self, address: u64, out: &mut [u8]) -> bool {
        self.copy(address, out, false) == out.len()
    }

    /// Reads GPU memory as it is now from `address` up to the first byte that is not mapped;
    /// returns how many bytes it read.
    pub fn read_mapped(&self, address: u64, out: &mut [u8]) -> usize {
        self.copy(address, out, false)
    }

    /// `dwords` of command memory at `address`, as it is now.
    pub fn words(&self, address: u64, dwords: usize) -> Option<Vec<u32>> {
        let mut bytes = vec![0u8; dwords * 4];
        self.read(address, &mut bytes).then(|| bytes.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().expect("four bytes"))).collect())
    }

    /// Writes GPU memory; false when some of it is not mapped. The GPU must not be using it.
    pub fn write(&self, address: u64, bytes: &[u8]) -> bool {
        let mut done = 0;
        while done < bytes.len() {
            let at = address + done as u64;
            let Some(span) = self.span(at) else { return false };
            let count = ((span.end - at) as usize).min(bytes.len() - done);
            // SAFETY: `count` bytes from `at` are inside the span.
            unsafe { std::ptr::copy_nonoverlapping(bytes[done..].as_ptr(), span.cpu.add((at - span.start) as usize), count) };
            done += count;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        true
    }

    pub fn write_words(&self, address: u64, words: &[u32]) -> bool {
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.write(address, &bytes)
    }

    /// The memory as it is now, or as the snapshot held it.
    pub fn view(&self, pristine: bool) -> View<'_> {
        View { memory: self, pristine }
    }

    /// Bytes mapped, and bytes a restore copies.
    pub fn sizes(&self) -> (u64, u64) {
        (self.regions.iter().map(|region| region.pristine.len() as u64).sum(), self.regions.iter().map(|region| region.live as u64).sum())
    }
}

/// The replay end's memory for the shader debugger (D144): translations made again with
/// breakpoint probes, and the buffer the probes record in (`shader::debug_probe`). It is in
/// every submission's targets like the snapshot's memory.
pub struct DebugMemory {
    code: Buffer,
    probes: Buffer,
}

impl DebugMemory {
    const CODE_BYTES: usize = 4 << 20;
    /// Waves the probes record in one run: as many as one SIMD of every WGP holds and more than
    /// the debugger lists at once.
    pub const CAPACITY: u32 = 64;

    fn allocate(device: &mut Device) -> Result<Self> {
        let code = device.allocate_kind(Self::CODE_BYTES, MemoryKind::Code)?;
        let probes = device.allocate_kind(DebugProbe::bytes(Self::CAPACITY) as usize, MemoryKind::Readback)?;
        for (buffer, what) in [(&code, "code"), (&probes, "probe")] {
            if buffer.mapping().is_none() {
                return Err(Error::unsupported(format!("the debugger's {what} memory has no CPU mapping")));
            }
        }
        Ok(Self { code, probes })
    }

    /// Puts `words` at `offset` in the code memory; returns their GPU address.
    pub fn put_code(&self, offset: usize, words: &[u32]) -> Option<u64> {
        let (cpu, bytes) = self.code.mapping()?;
        if offset % 4 != 0 || offset + 4 * words.len() > bytes {
            return None;
        }
        // SAFETY: inside the mapping, as just checked; the GPU runs none of it now.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), cpu.add(offset), 4 * words.len()) };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        Some(self.code.address() + offset as u64)
    }

    pub fn code_bytes(&self) -> usize {
        self.code.mapping().map_or(0, |(_, bytes)| bytes)
    }

    /// The probes at `breakpoints`, recording in this buffer; when they stop waves is the
    /// caller's to say.
    pub fn probe(&self, breakpoints: [u64; shader::debug_probe::BREAKPOINTS]) -> DebugProbe {
        DebugProbe { buffer: self.probes.address(), capacity: Self::CAPACITY, breakpoints, ..DebugProbe::default() }
    }

    /// The probes' buffer as a run starts with it: no record claimed, none written.
    pub fn clear_probes(&self) {
        let (cpu, _) = self.probes.mapping().expect("checked when allocated");
        // SAFETY: the count and each record's magic are inside the buffer; the GPU is idle.
        unsafe {
            cpu.cast::<u32>().write_volatile(0);
            for record in 0..u64::from(Self::CAPACITY) {
                let at = shader::debug_probe::RECORDS_OFFSET + record * shader::debug_probe::RECORD_BYTES;
                cpu.add(at as usize).cast::<u32>().write_volatile(0);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    }

    /// `out.len()` bytes of the probes' buffer from `offset`.
    pub fn read_probes(&self, offset: u64, out: &mut [u8]) -> bool {
        let Some((cpu, bytes)) = self.probes.mapping() else { return false };
        if offset as usize + out.len() > bytes {
            return false;
        }
        // SAFETY: inside the mapping, as just checked; the GPU is idle.
        unsafe { std::ptr::copy_nonoverlapping(cpu.add(offset as usize), out.as_mut_ptr(), out.len()) };
        true
    }
}

/// One of the two states of the memory, for the target dump and comparisons.
pub struct View<'a> {
    memory: &'a Memory,
    pristine: bool,
}

impl GuestBytes for View<'_> {
    fn read(&self, address: u64, out: &mut [u8]) -> bool {
        self.memory.copy(address, out, self.pristine) == out.len()
    }
}
