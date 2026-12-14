//! Immutable GPU resources in low PE image pages cannot share the OS's low GPU addresses.
//! Keep read-only copies in an explicitly reserved alias window. Mapping changes invalidate
//! the copies, and cannot replace them until all queues using the previous copies have retired.

use crate::agc::driver::anyps5::GuestArena;
use crate::agc::driver::interface::GuestRange;
use crate::backend::{va, wddm::ReadOnlyWindow, MemoryKind};
use crate::{Buffer, Device, Error, ErrorKind, Result};
use std::ffi::c_void;

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn ReadProcessMemory(process: *mut c_void, source: *const c_void, dest: *mut c_void, bytes: usize, read: *mut usize) -> i32;
}

struct Copy {
    address: u64,
    bytes: u64,
    buffer: Buffer,
    contents: Vec<u8>,
}

pub(super) struct LowMemory {
    copies: Vec<Copy>,
    window: ReadOnlyWindow,
    generation: Option<u64>,
}

impl LowMemory {
    pub fn open(device: &mut Device) -> Result<Self> {
        Ok(Self { copies: Vec::new(), window: ReadOnlyWindow::open(device)?, generation: None })
    }

    pub fn buffers(&self) -> impl Iterator<Item = &Buffer> { self.copies.iter().map(|copy| &copy.buffer) }

    fn readonly(arena: &dyn GuestArena, address: u64, bytes: u64) -> Result<()> {
        let mut cursor = address;
        while cursor < address + bytes {
            let Some((_, end, protection)) = arena.memory_protection(cursor) else {
                return Err(Error::new(ErrorKind::Busy, format!("low GPU resource 0x{cursor:x} changed protection")));
            };
            // CPU_READ | GPU_READ, without CPU_WRITE or GPU_WRITE. Execute does not alter data.
            if protection & 0x33 != 0x11 {
                return Err(Error::new(ErrorKind::Busy, format!("low GPU resource 0x{cursor:x} changed to protection 0x{protection:x}")));
            }
            cursor = end.min(address + bytes);
        }
        Ok(())
    }

    pub fn synchronize(&mut self, device: &mut Device, arena: &dyn GuestArena) -> Result<bool> {
        let generation = arena.gpu_generation();
        if self.generation == Some(generation) { return Ok(false); }
        let mut ranges = vec![GuestRange::default(); 16];
        loop {
            let count = arena.gpu_visible(va::GUEST_BASE, va::GUEST_WINDOW_BASE - va::GUEST_BASE, &mut ranges);
            if count <= ranges.len() { ranges.truncate(count); break; }
            ranges.resize(count, GuestRange::default());
        }
        // GPU-visible enumeration coalesces adjacent protection runs. CPU-writable shader
        // objects can sit next to immutable model arrays: split them, rather than copying a
        // mutable neighbour. Unmapped aliases remain inaccessible if a program uses one.
        let mut readonly = Vec::new();
        for range in ranges {
            let end = (range.address as u64).checked_add(range.bytes as u64)
                .filter(|end| *end <= va::GUEST_WINDOW_BASE)
                .ok_or_else(|| Error::invalid("low GPU resource exceeds its window"))?;
            let mut cursor = range.address as u64;
            while cursor < end {
                let Some((_, next, protection)) = arena.memory_protection(cursor) else {
                    return Err(Error::unsupported(format!("cannot query protection of low GPU resource 0x{cursor:x}")));
                };
                let next = next.min(end);
                if protection & 0x33 == 0x11 {
                    readonly.push(GuestRange { address: cursor as usize, bytes: (next - cursor) as usize });
                }
                cursor = next;
            }
        }
        let mut snapshots = Vec::with_capacity(readonly.len());
        for range in readonly {
            let (address, bytes) = (range.address as u64, range.bytes as u64);
            if address < va::GUEST_BASE || bytes == 0 || address.checked_add(bytes).is_none_or(|end| end > va::GUEST_WINDOW_BASE)
                || address % 4096 != 0 || bytes % 4096 != 0
            {
                return Err(Error::invalid("low GPU resource is not a whole-page range"));
            }
            Self::readonly(arena, address, bytes)?;
            let mut data = vec![0; bytes as usize];
            let mut read = 0;
            // SAFETY: Windows validates the source and reports partial/unmapped reads instead
            // of dereferencing a stale pointer if another thread changes the image mapping.
            let copied = unsafe { ReadProcessMemory(GetCurrentProcess(), address as *const c_void, data.as_mut_ptr().cast(), data.len(), &mut read) };
            if copied == 0 || read != data.len() {
                return Err(Error::new(ErrorKind::Busy, "low GPU resource changed while being copied"));
            }
            // Query again under the host registry's lock, then check its completed mutation
            // generation: protection/unload/remap during the copy must not publish that copy.
            Self::readonly(arena, address, bytes)?;
            snapshots.push((address, data));
        }
        if arena.gpu_generation() != generation {
            return Err(Error::new(ErrorKind::Busy, "low GPU mappings changed during capture"));
        }
        if snapshots.len() == self.copies.len() && snapshots.iter().zip(&self.copies)
            .all(|((address, data), copy)| *address == copy.address && *data == copy.contents)
        {
            // An unrelated high mapping changed. Do not hold a producer batch behind another
            // queue that is waiting for it just to remap identical immutable resources.
            self.generation = Some(generation);
            return Ok(false);
        }
        device.poll();
        if !self.copies.is_empty() && !device.is_idle() {
            return Err(Error::new(ErrorKind::Busy, "previous low GPU resource copies are still in use"));
        }
        for copy in &self.copies { self.window.map(device, copy.address, copy.bytes, None)?; }
        device.settle_paging()?;
        self.copies.clear();
        for (address, data) in snapshots {
            let mut buffer = device.allocate_kind(data.len(), MemoryKind::Data)?;
            buffer.write(0, &data)?;
            self.window.map(device, address, data.len() as u64, Some(&buffer))?;
            self.copies.push(Copy { address, bytes: data.len() as u64, buffer, contents: data });
        }
        device.settle_paging()?;
        self.generation = Some(generation);
        Ok(true)
    }
}
