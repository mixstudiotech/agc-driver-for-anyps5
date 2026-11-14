use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::ptr;
use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS,
    MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE,
};

/// A pagefile section, as AnyPS5 uses for guest direct memory.
pub struct Section(OwnedHandle);

impl Section {
    pub fn new(bytes: u64) -> Self {
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_READWRITE,
                (bytes >> 32) as u32,
                bytes as u32,
                ptr::null(),
            )
        };
        assert!(
            !handle.is_null(),
            "CreateFileMappingW: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: CreateFileMappingW returned a new, owned handle.
        Self(unsafe { OwnedHandle::from_raw_handle(handle) })
    }

    pub fn map(&self) -> View {
        // Mapping the whole section creates an independent view that keeps the pages alive.
        let view = unsafe { MapViewOfFile(self.0.as_raw_handle(), FILE_MAP_ALL_ACCESS, 0, 0, 0) };
        assert!(
            !view.Value.is_null(),
            "MapViewOfFile: {}",
            std::io::Error::last_os_error()
        );
        View(view)
    }
}

pub struct View(MEMORY_MAPPED_VIEW_ADDRESS);

impl View {
    pub fn pointer(&self) -> *mut u8 {
        self.0.Value.cast()
    }
}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: this object owns one mapped view.
        unsafe {
            UnmapViewOfFile(self.0);
        }
    }
}
