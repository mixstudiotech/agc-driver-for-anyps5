//! OS thread ids, the driver image path, and best-effort snapshots of CPU-readable inputs.

use std::ffi::c_void;
use std::path::PathBuf;

pub(super) struct Platform;

impl Platform {
    /// Copies an input the caller identified without dereferencing potentially GPU-only storage.
    pub fn snapshot(address: u64, count: usize) -> Option<Vec<u8>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let address = usize::try_from(address).ok()?;
        if address == 0 || address.checked_add(count).is_none() || count > isize::MAX as usize {
            return None;
        }
        let mut bytes = Vec::<u8>::new();
        bytes.try_reserve_exact(count).ok()?;
        if !Self::read(address, bytes.as_mut_ptr(), count) {
            return None;
        }
        // SAFETY: the OS filled all `count` bytes in the allocation above.
        unsafe { bytes.set_len(count) };
        Some(bytes)
    }
}

#[cfg(windows)]
#[repr(C)]
struct MemoryRegion {
    base: *mut c_void,
    allocation_base: *mut c_void,
    allocation_protect: u32,
    #[cfg(target_pointer_width = "64")]
    partition: u16,
    bytes: usize,
    state: u32,
    protection: u32,
    kind: u32,
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn GetCurrentProcess() -> *mut c_void;
    fn GetModuleHandleExW(flags: u32, address: *const u16, module: *mut *mut c_void) -> i32;
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn GetModuleFileNameW(module: *mut c_void, path: *mut u16, size: u32) -> u32;
    fn VirtualQuery(address: *const c_void, region: *mut MemoryRegion, size: usize) -> usize;
    fn ReadProcessMemory(
        process: *mut c_void,
        source: *const c_void,
        dest: *mut c_void,
        count: usize,
        read: *mut usize,
    ) -> i32;
}

#[cfg(any(windows, target_os = "linux"))]
extern "C" {
    fn atexit(callback: extern "C" fn()) -> i32;
}

#[cfg(windows)]
impl Platform {
    pub fn thread_id() -> u64 {
        // SAFETY: no preconditions.
        u64::from(unsafe { GetCurrentThreadId() })
    }

    fn read(address: usize, dest: *mut u8, count: usize) -> bool {
        if !Self::readable(address, address + count) {
            return false;
        }
        let mut read = 0;
        // SAFETY: dest has `count` spare bytes. Windows checks the source mapping.
        let success = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const c_void,
                dest.cast(),
                count,
                &mut read,
            )
        };
        success != 0 && read == count
    }

    fn readable(mut address: usize, end: usize) -> bool {
        const MEM_COMMIT: u32 = 0x1000;
        const PAGE_GUARD: u32 = 0x100;
        while address < end {
            let mut region = std::mem::MaybeUninit::<MemoryRegion>::uninit();
            // SAFETY: VirtualQuery inspects the mapping without accessing the page.
            let size = unsafe {
                VirtualQuery(
                    address as *const c_void,
                    region.as_mut_ptr(),
                    size_of::<MemoryRegion>(),
                )
            };
            if size != size_of::<MemoryRegion>() {
                return false;
            }
            // SAFETY: VirtualQuery filled the structure.
            let region = unsafe { region.assume_init() };
            if region.state != MEM_COMMIT
                || region.protection & PAGE_GUARD != 0
                || matches!(region.protection & 0xff, 0 | 0x01 | 0x10)
            {
                return false;
            }
            address = (region.base as usize).saturating_add(region.bytes);
        }
        true
    }

    fn module() -> Option<*mut c_void> {
        const FROM_ADDRESS: u32 = 4;
        const UNCHANGED_REFCOUNT: u32 = 2;
        let mut module = std::ptr::null_mut();
        let address = Self::module as *const u16;
        // SAFETY: the address belongs to this executing image. The flags take no loader reference.
        let found =
            unsafe { GetModuleHandleExW(FROM_ADDRESS | UNCHANGED_REFCOUNT, address, &mut module) };
        (found != 0).then_some(module)
    }

    pub fn module_path() -> Option<PathBuf> {
        use std::os::windows::ffi::OsStringExt;
        let module = Self::module()?;
        let mut path = vec![0u16; 32768];
        // SAFETY: a live image and a writable path buffer.
        let size =
            unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
        (size != 0 && size < path.len())
            .then(|| std::ffi::OsString::from_wide(&path[..size]).into())
    }

    pub fn on_exit(callback: extern "C" fn()) {
        // A DLL's CRT exit callback runs under the loader lock, where waiting for the
        // capture thread would deadlock. The DLL drains via AgcDriverShutdown and at flips.
        if Self::module() == Some(unsafe { GetModuleHandleW(std::ptr::null()) }) {
            // SAFETY: the callback is code in the executable and lives until process exit.
            unsafe { atexit(callback) };
        }
    }
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct IoVec {
    base: *mut c_void,
    bytes: usize,
}

#[cfg(target_os = "linux")]
extern "C" {
    fn gettid() -> i32;
    fn process_vm_readv(
        pid: i32,
        local: *const IoVec,
        local_count: usize,
        remote: *const IoVec,
        remote_count: usize,
        flags: usize,
    ) -> isize;
    fn dladdr(address: *const c_void, info: *mut DlInfo) -> i32;
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct DlInfo {
    filename: *const std::ffi::c_char,
    base: *mut c_void,
    symbol: *const std::ffi::c_char,
    symbol_address: *mut c_void,
}

#[cfg(target_os = "linux")]
impl Platform {
    pub fn thread_id() -> u64 {
        // SAFETY: no preconditions.
        unsafe { gettid() as u64 }
    }

    fn read(address: usize, dest: *mut u8, count: usize) -> bool {
        let local = IoVec {
            base: dest.cast(),
            bytes: count,
        };
        let remote = IoVec {
            base: address as *mut c_void,
            bytes: count,
        };
        // SAFETY: dest has `count` spare bytes and Linux checks the remote range.
        let bytes =
            unsafe { process_vm_readv(std::process::id() as i32, &local, 1, &remote, 1, 0) };
        bytes == count as isize
    }

    pub fn module_path() -> Option<PathBuf> {
        use std::os::unix::ffi::OsStrExt;
        let mut info = std::mem::MaybeUninit::<DlInfo>::uninit();
        // SAFETY: a code address in this module and space for the result.
        if unsafe { dladdr(Self::module_path as *const c_void, info.as_mut_ptr()) } == 0 {
            return None;
        }
        // SAFETY: dladdr returned a filename owned by the loader for the executing image.
        let filename = unsafe { std::ffi::CStr::from_ptr(info.assume_init().filename) };
        Some(std::ffi::OsStr::from_bytes(filename.to_bytes()).into())
    }

    pub fn on_exit(callback: extern "C" fn()) {
        // Register for executables only. A shared library must drain before the host unmaps it.
        let executable = std::env::current_exe().ok();
        let module = Self::module_path().and_then(|path| path.canonicalize().ok());
        if module.is_some() && module == executable {
            // SAFETY: the callback lives in the executable until process exit.
            unsafe { atexit(callback) };
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
impl Platform {
    pub fn thread_id() -> u64 {
        0
    }
    fn read(_address: usize, _dest: *mut u8, _count: usize) -> bool {
        false
    }
    pub fn module_path() -> Option<PathBuf> {
        None
    }
    pub fn on_exit(_callback: extern "C" fn()) {}
}
