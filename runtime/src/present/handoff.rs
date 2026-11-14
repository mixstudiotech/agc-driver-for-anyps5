//! Shared handles and exact generation/frame metadata passed with the device-worker request.
use super::{canvas::Canvas, d3d12::Footprint};
use std::sync::atomic::{AtomicU64, Ordering};

/// An NT handle this process owns, closed on drop.
#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
#[derive(Debug, Eq, PartialEq)]
pub struct NtHandle(usize);

#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
impl NtHandle {
    /// A duplicate of the NT handle `handle` (a HANDLE value) that the new owner closes.
    #[cfg(all(feature = "wddm", target_os = "windows"))]
    pub fn duplicate(handle: usize) -> crate::Result<Self> {
        use windows_sys::Win32::{
            Foundation::{DuplicateHandle, DUPLICATE_SAME_ACCESS},
            System::Threading::GetCurrentProcess,
        };
        if handle == 0 {
            return Err(crate::Error::invalid("present: no NT handle to hand off"));
        }
        let mut copy = std::ptr::null_mut();
        let duplicated = unsafe {
            DuplicateHandle(
                GetCurrentProcess(),
                handle as *mut std::ffi::c_void,
                GetCurrentProcess(),
                &mut copy,
                0,
                0,
                DUPLICATE_SAME_ACCESS,
            )
        };
        if duplicated == 0 || copy.is_null() {
            return Err(crate::Error::new(
                crate::ErrorKind::System,
                format!(
                    "present: DuplicateHandle failed ({})",
                    std::io::Error::last_os_error()
                ),
            ));
        }
        Ok(Self(copy as usize))
    }

    /// No handle, for targets built without a device in tests.
    pub fn none() -> Self {
        Self(0)
    }

    pub fn raw(&self) -> *mut std::ffi::c_void {
        self.0 as *mut std::ffi::c_void
    }
}

#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
impl Drop for NtHandle {
    fn drop(&mut self) {
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        if self.0 != 0 {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.raw());
            }
        }
    }
}

/// What the worker needs to convert flips for one presenter.
#[derive(Debug)]
pub struct NativeTarget {
    /// The window the presenter shows: the HWND, or the Wayland surface.
    pub window: usize,
    /// Distinct for every target posted in this process; a flip converted for one generation is
    /// only presented while the presenter still shows it.
    pub generation: u64,
    pub canvas: Canvas,
    /// The slots' layout (offset 0, 256-byte row pitch).
    pub footprint: Footprint,
    /// Frame N goes to slot N mod `slots.len()`.
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    pub slots: Vec<NtHandle>,
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    pub ready: NtHandle,
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    pub copied: NtHandle,
    /// The slots' dma-bufs (D159). The compositor reads a slot after the implicit fence of the
    /// conversion that wrote it and gives it back with `wl_buffer.release`: no shared fence.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    pub slots: Vec<std::os::fd::OwnedFd>,
    /// The presenter before this one lost its D3D12 device: the frames it did not copy never
    /// will be, and its slots go without waiting for them.
    pub replaces_lost: bool,
}

/// The exact buffers selected by VideoOut, and the presenter's exact frame/fence value.
#[derive(Clone, Copy, Debug)]
pub struct NativeFrame {
    pub generation: u64,
    pub number: u64,
    pub buffer: Option<super::DisplayBufferDesc>,
    pub plane: Option<super::DisplayBufferDesc>,
}

static GENERATION: AtomicU64 = AtomicU64::new(0);

/// A generation no earlier target used.
pub fn next_generation() -> u64 {
    GENERATION.fetch_add(1, Ordering::Relaxed) + 1
}
