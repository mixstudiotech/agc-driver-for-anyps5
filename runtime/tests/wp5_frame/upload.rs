//! A section-backed guest allocation with write-watch callbacks for the real WriteTracker.

use agcdrv::agc::driver::{
    anyps5::GuestArena,
    interface::{import, GuestImportRelease, GuestRange, GuestSparseRange},
};
use agcdrv::backend::va;
use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::sync::atomic::{fence, AtomicU64, Ordering};
use windows_sys::Win32::{
    Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE},
    System::Memory::{
        CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS,
        MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE,
    },
};

pub const BASE: u64 = va::GUEST_WINDOW_BASE;
const CPU_PAGE: u64 = 4096;
pub const BYTES: u64 = CPU_PAGE * u64::BITS as u64;

pub struct Upload {
    section: HANDLE,
    dirty: AtomicU64,
}

// SAFETY: the section handle supports concurrent mapping operations, and write-watch is atomic.
unsafe impl Send for Upload {}
unsafe impl Sync for Upload {}

impl Upload {
    pub fn new() -> std::io::Result<Self> {
        // SAFETY: creates a pagefile-backed section of the requested size.
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_READWRITE,
                0,
                BYTES as u32,
                ptr::null(),
            )
        };
        if section.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self {
            section,
            dirty: AtomicU64::new(0),
        })
    }

    fn map(&self, guest: u64, bytes: u64) -> Option<NonNull<c_void>> {
        // The test imports this one whole allocation and writes it from its base.
        if guest != BASE || bytes > BYTES {
            return None;
        }
        // SAFETY: the live handle owns this committed section.
        let view =
            unsafe { MapViewOfFile(self.section, FILE_MAP_ALL_ACCESS, 0, 0, BYTES as usize) };
        NonNull::new(view.Value)
    }

    fn unmap(view: NonNull<c_void>) {
        // SAFETY: each mapping returned by map has a single owner.
        assert_ne!(
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view.as_ptr(),
                })
            },
            0
        );
    }

    /// # Safety
    /// The test must have retired every GPU reader of the source and serialize CPU writes.
    pub unsafe fn write(&self, bytes: &[u8]) -> std::io::Result<()> {
        assert!(!bytes.is_empty() && bytes.len() as u64 <= BYTES);
        let view = self
            .map(BASE, BYTES)
            .ok_or_else(std::io::Error::last_os_error)?;
        // SAFETY: the view covers the source texture, and the caller excludes readers and writers.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), view.as_ptr().cast(), bytes.len()) };
        fence(Ordering::SeqCst);
        Self::unmap(view);
        let written_pages = (bytes.len() as u64).div_ceil(CPU_PAGE) as u32;
        self.dirty
            .fetch_or(u64::MAX >> (u64::BITS - written_pages), Ordering::Release);
        Ok(())
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        // SAFETY: the section is owned by this allocation.
        unsafe { CloseHandle(self.section) };
    }
}

impl GuestArena for Upload {
    fn map_import_alias(&self, guest: u64, bytes: u64) -> Result<NonNull<c_void>, u32> {
        self.map(guest, bytes).ok_or(import::NOT_GPU_VISIBLE)
    }

    fn unmap_import_alias(&self, alias: NonNull<c_void>) {
        Self::unmap(alias);
    }

    fn import_alias_pages(&self, _alias: NonNull<c_void>, pages: &mut [u64]) -> usize {
        for (index, page) in pages.iter_mut().enumerate() {
            *page = index as u64 + 1;
        }
        pages.len()
    }

    fn map_backing_alias(&self, guest: u64, bytes: u64) -> agcdrv::Result<NonNull<c_void>> {
        self.map(guest, bytes)
            .ok_or_else(|| agcdrv::Error::invalid("map texture upload backing"))
    }

    fn unmap_backing_alias(&self, alias: NonNull<c_void>) {
        Self::unmap(alias);
    }

    fn gpu_visible(&self, address: u64, bytes: u64, pieces: &mut [GuestRange]) -> usize {
        let start = address.max(BASE);
        let end = (address + bytes).min(BASE + BYTES);
        if start >= end {
            return 0;
        }
        if let Some(piece) = pieces.first_mut() {
            *piece = GuestRange {
                address: start as usize,
                bytes: (end - start) as usize,
            };
        }
        1
    }

    fn generation(&self) -> u64 {
        1
    }
    fn arena(&self) -> (u64, u64) {
        (BASE, BYTES)
    }
    fn forget_import(&self, _address: u64, _bytes: u64) {}
    fn set_import_release(&self, _release: Option<(GuestImportRelease, *mut c_void)>) {}
    fn sparse_ranges(&self, _ranges: &mut [GuestSparseRange]) -> (usize, u64) {
        (0, 0)
    }

    fn collect_writes(
        &self,
        address: u64,
        bytes: u64,
        pages: &mut [*mut c_void],
        clear: bool,
    ) -> Option<usize> {
        assert!(address >= BASE && bytes != 0 && address + bytes <= BASE + BYTES);
        let first = (address - BASE) / CPU_PAGE;
        let end = (address + bytes - BASE) / CPU_PAGE;
        let mask = (u64::MAX << first) & (u64::MAX >> (u64::from(u64::BITS) - end));
        let mut dirty = self.dirty.load(Ordering::Acquire) & mask;
        let mut cleared = 0;
        let mut count = 0;
        for page in pages {
            if dirty == 0 {
                break;
            }
            let index = dirty.trailing_zeros();
            let bit = 1u64 << index;
            *page = (BASE + u64::from(index) * CPU_PAGE) as *mut c_void;
            dirty &= !bit;
            cleared |= bit;
            count += 1;
        }
        if clear {
            self.dirty.fetch_and(!cleared, Ordering::AcqRel);
        }
        Some(count)
    }
}
