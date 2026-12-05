//! libSceAgcDriver in Rust: the guest's `sceAgcDriver*`
//! functions, and the `AgcDriver*` interface AnyPS5's other modules use, in place of the C++
//! libSceAgcDriver.

pub mod abi;
pub mod anyps5;
pub mod device;
pub mod events;
pub mod flips;
pub mod interface;
pub mod memory;
pub mod present;
pub mod profile;
pub mod wake;

use anyps5::Anyps5;
use device::DeviceService;
use events::Registrations;
use flips::{Failure, Flips, Outcome};
use interface::result;
use present::HostHdr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

thread_local! {
    static SHUTDOWN_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What the title told the driver about tessellation: the ring the geometry engine reads the
/// factors from (`sceAgcDriverSetTFRing`) and the off-chip ring's VGT_HS_OFFCHIP_PARAM
/// (`sceAgcDriverSetHsOffchipParam`). On the PS5 the kernel programs the GPU with them; a
/// title's command buffers never do.
pub struct Tessellation {
    base: AtomicU64,
    bytes: AtomicU32,
    offchip: AtomicU32,
    /// Bit 0: the title set the factor ring; bit 1: the off-chip parameter.
    set: AtomicU32,
}

/// The rings as a draw finds them.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TessellationRings {
    /// Address and bytes of the factor ring, once set.
    pub factor: Option<(u64, u32)>,
    /// VGT_HS_OFFCHIP_PARAM as gfx1013 takes it, once set.
    pub offchip: Option<u32>,
}

impl Tessellation {
    const FACTOR: u32 = 1;
    const OFFCHIP: u32 = 2;

    /// What `sceAgcDriverGetTFRing` answers before the title sets a ring.
    fn new() -> Self {
        Self {
            base: AtomicU64::new(0xf_f000_0000),
            bytes: AtomicU32::new(0x2_0000),
            offchip: AtomicU32::new(0),
            set: AtomicU32::new(0),
        }
    }

    pub fn factor_ring(&self) -> (u64, u32) {
        (self.base.load(Ordering::Acquire), self.bytes.load(Ordering::Acquire))
    }

    pub fn set_factor_ring(&self, base: u64, bytes: u32) {
        self.base.store(base, Ordering::Release);
        self.bytes.store(bytes, Ordering::Release);
        if self.set.fetch_or(Self::FACTOR, Ordering::AcqRel) & Self::FACTOR == 0 {
            crate::diag!("[agc] tessellation factor ring at {base:#x}, {bytes} bytes");
        }
    }

    pub fn set_offchip(&self, param: u32) {
        self.offchip.store(param, Ordering::Release);
        if self.set.fetch_or(Self::OFFCHIP, Ordering::AcqRel) & Self::OFFCHIP == 0 {
            crate::diag!("[agc] off-chip tessellation parameter {param:#x}");
        }
    }

    pub fn rings(&self) -> TessellationRings {
        let set = self.set.load(Ordering::Acquire);
        TessellationRings {
            factor: (set & Self::FACTOR != 0).then(|| self.factor_ring()),
            offchip: (set & Self::OFFCHIP != 0).then(|| self.offchip.load(Ordering::Acquire)),
        }
    }
}

/// What the running driver has opened.
pub struct Host {
    pub service: DeviceService,
    pub arena: Arc<Anyps5>,
    /// The device's adapter, for presenters on the same GPU: the LUID's low and high parts on
    /// Windows, the render node's device number (major, minor) on Linux.
    pub adapter: (u32, i32),
}

/// The driver of this process.
pub struct Driver {
    pub flips: Arc<Flips>,
    pub registrations: Arc<Registrations>,
    pub hdr: HostHdr,
    pub tessellation: Tessellation,
    host: OnceLock<std::result::Result<Host, String>>,
}

impl Driver {
    /// A cancelled guest submission during process exit has no error to return to the title.
    /// libc's C++ entry points wait for process termination here. Park in Rust instead of
    /// calling its throwing AwaitExit export across an FFI boundary. Never park the drain thread.
    pub(super) fn await_cancelled_submission(&self, failure: &Failure) {
        if failure.code != result::SHUTDOWN { return; }
        let exiting = self.started().is_some_and(|host| host.arena.exit_started());
        if exiting && !SHUTDOWN_THREAD.with(|thread| thread.get()) {
            loop { std::thread::park(); }
        }
    }

    fn new() -> Self {
        Self {
            flips: Arc::default(),
            registrations: Arc::default(),
            hdr: HostHdr::default(),
            tessellation: Tessellation::new(),
            host: OnceLock::new(),
        }
    }

    /// The driver, created on first use.
    pub fn get() -> &'static Self {
        static DRIVER: OnceLock<Driver> = OnceLock::new();
        DRIVER.get_or_init(Self::new)
    }

    #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn open(&self) -> crate::Result<Host> {
        let arena = Arc::new(Anyps5::resolve()?);
        let adapter = Arc::new(OnceLock::new());
        let opening = (self.flips.clone(), arena.clone(), adapter.clone());
        let service = DeviceService::start(
            move || {
                let (flips, arena, adapter) = opening;
                let engine = crate::agc::abi::agc().target.open(flips, arena)?;
                let _ = adapter.set(engine.adapter());
                Ok(engine)
            },
            self.flips.clone(),
        )?;
        anyps5::GuestArena::set_import_release(&*arena, Some((Self::release_imports, std::ptr::null_mut())));
        anyps5::GuestArena::set_gpu_rinse(&*arena, Some((Self::rinse, std::ptr::null_mut())));
        if !arena.set_failure_report(Self::failure_report, true) {
            crate::diag!("[agc] libc has no failure reports: a process failure leaves the GPU's waits as they are (D149)");
        }
        let adapter = *adapter.get().expect("set before the device opened");
        Ok(Host { service, arena, adapter })
    }

    #[cfg(not(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux"))))]
    fn open(&self) -> crate::Result<Host> {
        Err(crate::Error::unsupported("libSceAgcDriver needs the wddm backend on Windows or the libdrm-amdgpu backend on Linux"))
    }

    /// libc's call before a guest mapping change over imports.
    #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
    unsafe extern "C" fn release_imports(_user: *mut std::ffi::c_void, address: usize, bytes: usize) -> bool {
        Self::get().started().is_some_and(|host| host.service.release(crate::residency::GuestRange::new(address as u64, bytes as u64)))
    }

    /// libc's failure report, on the failing thread before a crash or an abort ends the process
    /// (D149): the device thread submits nothing more and ends the waits of the batches on the
    /// GPU, so that they finish while the process is frozen or torn down instead of running into
    /// the OS's GPU timeout.
    #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
    extern "C" fn failure_report() {
        /// Longer than the device thread's look at its batches, short beside a crash report.
        const LIMIT: std::time::Duration = std::time::Duration::from_millis(500);
        if let Some(host) = Self::get().started() {
            host.service.quiesce(LIMIT);
        }
    }

    /// libkernel's call on the APR thread before publishing a read's completion.
    #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
    unsafe extern "C" fn rinse(_user: *mut std::ffi::c_void, address: usize, bytes: usize) {
        let range = crate::residency::GuestRange::new(address as u64, bytes as u64);
        if let Some(host) = Self::get().started() {
            let may_alias = || anyps5::GuestArena::direct_memory_may_alias(&*host.arena, range.address, range.bytes);
            if !host.service.rinse(range, may_alias) {
                crate::diag!("[agc] APR cache rinse did not complete for {range}");
            }
        }
    }

    /// The opened device, opening it on first use.
    pub fn host(&self) -> Outcome<&Host> {
        self.host
            .get_or_init(|| self.open().map_err(|error| error.message))
            .as_ref()
            .map_err(|message| Failure::new(result::FAILED, format!("libSceAgcDriver could not open the device: {message}")))
    }

    /// The opened device, if it is open.
    pub fn started(&self) -> Option<&Host> {
        self.host.get().and_then(|host| host.as_ref().ok())
    }

    /// Stops device work. VideoOut unregisters its outputs after its presenter has stopped.
    pub fn shutdown(&self) {
        SHUTDOWN_THREAD.with(|thread| thread.set(true));
        let Some(host) = self.started() else {
            return;
        };
        anyps5::GuestArena::set_gpu_rinse(&*host.arena, None);
        #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
        host.arena.set_failure_report(Self::failure_report, false);
        host.service.stop();
        anyps5::GuestArena::set_import_release(&*host.arena, None);
        self.flips.shutdown();
    }
}

