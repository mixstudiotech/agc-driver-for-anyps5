//! What libSceAgcDriver calls in AnyPS5's libc and libkernel: guest memory and
//! event queues. [`Anyps5::resolve`] finds the functions among the loaded modules by export name:
//! the NID of the name for `_nid_postfix` functions, the name itself for `_nid_no_patch` ones.
//! The traits let the driver run against stand-ins in tests.

use super::interface::{GuestGpuRinse, GuestImportRelease, GuestMemoryType, GuestRange, GuestSparseRange};
use std::ffi::c_void;
#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
use std::ptr::NonNull;

/// libc's guest memory, as the driver uses it.
pub trait GuestArena: Send + Sync {
    /// A read-write alias of whole guest pages inside one import window, or why libc refused
    /// (`interface::import`).
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn map_import_alias(&self, guest: u64, bytes: u64) -> Result<NonNull<c_void>, u32>;
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn unmap_import_alias(&self, alias: NonNull<c_void>);
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn import_alias_pages(&self, alias: NonNull<c_void>, pages: &mut [u64]) -> usize;
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn map_backing_alias(&self, guest: u64, bytes: u64) -> crate::Result<NonNull<c_void>>;
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn unmap_backing_alias(&self, alias: NonNull<c_void>);
    /// Makes whole guest pages inside one import window an import and returns the memfd that
    /// backs them (a duplicate the caller owns) and its runs (offset, bytes) in guest order, or
    /// why libc refused (`interface::import`). The import ends with [`Self::forget_import`].
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn import_shared_backing(&self, _guest: u64, _bytes: u64) -> Result<SharedBacking, u32> {
        Err(super::interface::import::NOT_SECTION_MEMORY)
    }
    /// The memfd and runs of `[guest, guest + bytes)` inside an import, without another import.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn shared_backing(&self, _guest: u64, _bytes: u64) -> Option<SharedBacking> {
        None
    }
    /// The registered GPU-visible pieces of a range: stores at most `pieces.len()` and returns how
    /// many there are.
    fn gpu_visible(&self, address: u64, bytes: u64, pieces: &mut [GuestRange]) -> usize;
    /// The protection run containing `address`, including the console's GPU permission bits.
    fn memory_protection(&self, _address: u64) -> Option<(u64, u64, u32)> { None }
    /// The direct-memory types in the range, in address order. Returns the total run count.
    fn memory_types(&self, _address: u64, _bytes: u64, _runs: &mut [GuestMemoryType]) -> usize { 0 }
    /// Whether the range can share physical pages with another guest VA.
    fn direct_memory_may_alias(&self, _address: u64, _bytes: u64) -> bool { true }
    /// Ends the import record of exactly `[address, address + bytes)` (a lost device keeps it).
    fn forget_import(&self, address: u64, bytes: u64);
    /// Changes whenever a guest mapping changes.
    fn generation(&self) -> u64;
    /// Changes only when mappings visible to the GPU change, when libc provides that counter.
    fn gpu_generation(&self) -> u64 { self.generation() }
    /// The write-watched arena: its base and bytes, empty when nothing is write-watched.
    fn arena(&self) -> (u64, u64);
    /// The 4 KiB pages the CPU wrote in the range since the last collect that cleared them, in
    /// address order: stores at most `pages.len()` addresses and returns how many it stored;
    /// `None` when libc cannot watch the range.
    fn collect_writes(&self, address: u64, bytes: u64, pages: &mut [*mut c_void], clear: bool) -> Option<usize>;
    /// Monotonic event counter that advances whenever any previously clean/armed guest range is
    /// invalidated by a CPU write, host write, pin, or mapping change. `None` when the host
    /// libc does not export it (falls back to range polling).
    fn clean_write_generation(&self) -> Option<u64> { None }
    /// Whether `[address, address + bytes)` is wholly covered by armed clean ranges right now.
    fn is_clean(&self, _address: u64, _bytes: u64) -> bool { false }
    /// Installs the driver's side of imports (`None` uninstalls it).
    fn set_import_release(&self, release: Option<(GuestImportRelease, *mut c_void)>);
    /// Installs the APR cache rinse on AnyPS5 builds that report guest memory types.
    fn set_gpu_rinse(&self, _rinse: Option<(GuestGpuRinse, *mut c_void)>) {}
    /// Copies at most `ranges.len()` sparse ranges: their count and generation.
    fn sparse_ranges(&self, ranges: &mut [GuestSparseRange]) -> (usize, u64);
}

/// The memfd behind guest pages (a duplicate its owner closes) and the runs (offset, bytes) of it
/// that hold them, in guest order (D157).
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
pub struct SharedBacking {
    pub file: std::os::fd::OwnedFd,
    pub runs: Vec<(u64, u64)>,
}

/// libkernel's event queues, as the driver uses them.
pub trait EventQueues: Send + Sync {
    /// Adds an event whose trigger stores the 64-bit value it is given in the event's data.
    fn add_data_event(&self, queue: i64, ident: u64, filter: i16, flags: u16, data: i64, udata: *mut c_void) -> i32;
    fn trigger(&self, queue: i64, ident: u64, filter: i16, data: &mut u64) -> i32;
    fn delete(&self, queue: i64, ident: u64, filter: i16) -> i32;
    /// The title is submitting GPU work (libkernel's sleep accounting).
    fn note_gpu_submit(&self) {}
}

/// The graphics-core event filter of `sceAgcDriverAddEqEvent`.
pub const EVFILT_GRAPHICS_CORE: i16 = -14;
pub const EV_ADD: u16 = 0x0001;
pub const EV_CLEAR: u16 = 0x0020;

#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
type MapImportAlias = unsafe extern "C" fn(address: usize, bytes: usize, refused: *mut u32) -> *mut c_void;
#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
type UnmapImportAlias = unsafe extern "C" fn(alias: *mut c_void);
#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
type ImportAliasPages = unsafe extern "C" fn(alias: *const c_void, pages: *mut u64, capacity: usize) -> usize;
#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
type MapBackingAlias = unsafe extern "C" fn(address: usize, bytes: usize, bounds_refused: *mut bool) -> *mut c_void;
/// libc's `GuestArena::SharedBackingRun`.
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SharedBackingRun {
    offset: u64,
    bytes: usize,
}
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
type ImportSharedBacking = unsafe extern "C" fn(address: usize, bytes: usize, file: *mut std::ffi::c_int, runs: *mut SharedBackingRun, capacity: usize, count: *mut usize, refused: *mut u32) -> bool;
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
type SharedBackingRuns = unsafe extern "C" fn(address: usize, bytes: usize, file: *mut std::ffi::c_int, runs: *mut SharedBackingRun, capacity: usize, count: *mut usize) -> bool;
type GpuVisible = unsafe extern "C" fn(address: usize, bytes: usize, pieces: *mut GuestRange, capacity: usize) -> usize;
type QueryMemoryProtection = unsafe extern "sysv64" fn(address: usize, start: *mut usize, end: *mut usize, protection: *mut u32) -> i32;
type ExitStarted = unsafe extern "C" fn() -> bool;
type ForgetImport = unsafe extern "C" fn(address: usize, bytes: usize);
type Generation = unsafe extern "C" fn() -> u64;
#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
type ArenaRange = unsafe extern "C" fn(base: *mut usize, bytes: *mut usize);
#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
type WriteWatched = unsafe extern "C" fn() -> bool;
#[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
type CollectWrites = unsafe extern "C" fn(address: usize, bytes: usize, pages: *mut *mut c_void, count: *mut usize, clear: bool) -> bool;
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
type WatchAvailable = unsafe extern "C" fn() -> bool;
/// Reports `[begin, end)` written since the last collect, for the `context` passed with it.
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
type Written = unsafe extern "C" fn(context: *mut c_void, begin: usize, end: usize);
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
type WatchCollect = unsafe extern "C" fn(address: usize, bytes: usize, written: Written, context: *mut c_void) -> bool;
type CleanWriteGeneration = unsafe extern "C" fn() -> u64;
type IsClean = unsafe extern "C" fn(address: usize, bytes: usize) -> bool;
type SetImportRelease = unsafe extern "C" fn(release: Option<GuestImportRelease>, user: *mut c_void);
type MemoryTypes = unsafe extern "C" fn(address: usize, bytes: usize, runs: *mut GuestMemoryType, capacity: usize) -> usize;
type SetGpuRinse = unsafe extern "C" fn(rinse: Option<GuestGpuRinse>, user: *mut c_void);
type DirectMemoryAliased = unsafe extern "sysv64" fn(address: usize, bytes: usize) -> bool;
type SparseRanges = unsafe extern "C" fn(generation: *mut u64, ranges: *mut GuestSparseRange, capacity: usize) -> usize;
type AddDataEvent = unsafe extern "sysv64" fn(queue: i64, ident: usize, filter: i16, flags: u16, data: isize, udata: *mut c_void) -> i32;
type TriggerEvent = unsafe extern "sysv64" fn(queue: i64, ident: usize, filter: i16, data: *mut c_void) -> i32;
type DeleteEvent = unsafe extern "sysv64" fn(queue: i64, ident: usize, filter: i16) -> i32;
type NoteGpuSubmit = unsafe extern "C" fn();
/// One of libc's failure reports (`FailureReport.hpp`): run on the failing thread before a crash or
/// an abort ends the process.
pub type FailureReport = extern "C" fn();
type SetFailureReport = unsafe extern "C" fn(report: FailureReport);

/// D92 needs both exports: GL2-cached imports rely on APR's completion rinse.
struct GuestCacheExports {
    memory_types: MemoryTypes,
    set_gpu_rinse: SetGpuRinse,
    direct_memory_aliased: Option<DirectMemoryAliased>,
}

/// The functions, as the loaded modules export them.
pub struct Anyps5 {
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    map_import_alias: MapImportAlias,
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    unmap_import_alias: UnmapImportAlias,
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    import_alias_pages: ImportAliasPages,
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    map_backing_alias: MapBackingAlias,
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    unmap_backing_alias: UnmapImportAlias,
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    import_shared_backing: ImportSharedBacking,
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    shared_backing_runs: SharedBackingRuns,
    gpu_visible: GpuVisible,
    query_memory_protection: Option<QueryMemoryProtection>,
    exit_started: Option<ExitStarted>,
    forget_import: ForgetImport,
    generation: Generation,
    gpu_generation: Generation,
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    arena_range: ArenaRange,
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    write_watched: WriteWatched,
    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    collect_writes: CollectWrites,
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    watch_available: WatchAvailable,
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    watch_collect: WatchCollect,
    clean_write_generation: Option<CleanWriteGeneration>,
    is_clean: Option<IsClean>,
    set_import_release: SetImportRelease,
    guest_cache: Option<GuestCacheExports>,
    sparse_ranges: SparseRanges,
    add_data_event: AddDataEvent,
    trigger_event: TriggerEvent,
    delete_event: DeleteEvent,
    note_gpu_submit: NoteGpuSubmit,
    /// libc's `LibcRegisterFailureReport` and `LibcUnregisterFailureReport`, when it has them.
    failure_reports: Option<(SetFailureReport, SetFailureReport)>,
}

impl Anyps5 {
    pub fn exit_started(&self) -> bool {
        // SAFETY: this optional host export only reads libc's monotonic exit flag.
        self.exit_started.is_some_and(|read| unsafe { read() })
    }

    /// Finds every function in the loaded modules; names the ones missing.
    #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
    pub fn resolve() -> crate::Result<Self> {
        let modules = Modules::loaded()?;
        let mut missing = Vec::new();
        let mut find = |name: &'static str| -> *const c_void {
            let found = modules.find(name);
            if found.is_null() {
                missing.push(name);
            }
            found
        };
        let pointers = [
            find("GuestAllocationsGpuVisible_nid_no_patch"),
            find("GuestAllocationsForgetImport_nid_no_patch"),
            find("GuestAllocationsGeneration_nid_postfix"),
            find("GuestAllocationsSetImportRelease_nid_no_patch"),
            find("GuestAllocationsSparseRanges_nid_no_patch"),
            find("EqueueAddDataEvent_nid_postfix"),
            find("EqueueTriggerEvent_nid_postfix"),
            find("EqueueDeleteEvent_nid_postfix"),
            find("KernelNoteGpuSubmit_nid_no_patch"),
        ];
        // How the driver reaches the guest's pages and learns of CPU writes to them: import aliases
        // of section memory and the arena's write watch on Windows; on Linux the memfd runs behind
        // the pages (D157) and the write watch of the guest mappings.
        #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
        let platform = [
            find("GuestArenaMapImportAlias_nid_no_patch"),
            find("GuestArenaUnmapImportAlias_nid_no_patch"),
            find("GuestArenaImportAliasPages_nid_no_patch"),
            find("GuestArenaMapAliasForImport_nid_no_patch"),
            find("GuestArenaUnmapAlias_nid_postfix"),
            find("GuestArenaRange_nid_postfix"),
            find("GuestArenaWriteWatched_nid_postfix"),
            find("GuestArenaCollectWrites_nid_postfix"),
        ];
        #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
        let platform = [
            find("GuestArenaImportSharedBacking_nid_no_patch"),
            find("GuestArenaSharedBackingRuns_nid_postfix"),
            find("GuestWriteWatchAvailable_nid_postfix"),
            find("GuestWriteWatchCollect_nid_postfix"),
        ];
        if !missing.is_empty() {
            return Err(crate::Error::unsupported(format!("libSceAgcDriver: AnyPS5 exports none of {}", missing.join(", "))));
        }
        let gpu_generation = modules.find("GuestAllocationsGpuGeneration_nid_no_patch");
        let query_memory_protection = modules.find("sceKernelQueryMemoryProtection_nid_postfix");
        let exit_started = modules.find("LibcExitStarted_nid_no_patch");
        let gpu_generation = if gpu_generation.is_null() { pointers[2] } else { gpu_generation };
        let memory_types = modules.find("KernelGuestMemoryTypes_nid_no_patch");
        let set_gpu_rinse = modules.find("KernelSetGpuRinse_nid_no_patch");
        let direct_memory_aliased = modules.find("DirectMemoryAliased_nid_postfix");
        let clean_write_generation = modules.find("GuestArenaCleanWriteGeneration_nid_no_patch");
        let is_clean = modules.find("GuestArenaIsClean_nid_no_patch");
        let register_failure_report = modules.find("LibcRegisterFailureReport_nid_no_patch");
        let unregister_failure_report = modules.find("LibcUnregisterFailureReport_nid_no_patch");
        let has_clean_events = !clean_write_generation.is_null() && !is_clean.is_null();
        // Without them every flip asks the write watch about every texture copy (B89).
        crate::diag!("[agc] libc clean-range events: {}", if has_clean_events {
            "yes, a flip with no CPU write since the last one checks no texture copy"
        } else {
            "no, every flip polls the write watch of every texture copy (B89)"
        });
        // SAFETY: each pointer is the function of that name, with the prototype `AgcDriver.h` or
        // libc's and libkernel's headers declare.
        unsafe {
            Ok(Self {
                #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
                map_import_alias: std::mem::transmute::<*const c_void, MapImportAlias>(platform[0]),
                #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
                unmap_import_alias: std::mem::transmute::<*const c_void, UnmapImportAlias>(platform[1]),
                #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
                import_alias_pages: std::mem::transmute::<*const c_void, ImportAliasPages>(platform[2]),
                #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
                map_backing_alias: std::mem::transmute::<*const c_void, MapBackingAlias>(platform[3]),
                #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
                unmap_backing_alias: std::mem::transmute::<*const c_void, UnmapImportAlias>(platform[4]),
                #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
                import_shared_backing: std::mem::transmute::<*const c_void, ImportSharedBacking>(platform[0]),
                #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
                shared_backing_runs: std::mem::transmute::<*const c_void, SharedBackingRuns>(platform[1]),
                gpu_visible: std::mem::transmute::<*const c_void, GpuVisible>(pointers[0]),
                query_memory_protection: (!query_memory_protection.is_null()).then(|| {
                    std::mem::transmute::<*const c_void, QueryMemoryProtection>(query_memory_protection)
                }),
                exit_started: (!exit_started.is_null()).then(|| {
                    std::mem::transmute::<*const c_void, ExitStarted>(exit_started)
                }),
                forget_import: std::mem::transmute::<*const c_void, ForgetImport>(pointers[1]),
                generation: std::mem::transmute::<*const c_void, Generation>(pointers[2]),
                gpu_generation: std::mem::transmute::<*const c_void, Generation>(gpu_generation),
                #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
                arena_range: std::mem::transmute::<*const c_void, ArenaRange>(platform[5]),
                #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
                write_watched: std::mem::transmute::<*const c_void, WriteWatched>(platform[6]),
                #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
                collect_writes: std::mem::transmute::<*const c_void, CollectWrites>(platform[7]),
                #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
                watch_available: std::mem::transmute::<*const c_void, WatchAvailable>(platform[2]),
                #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
                watch_collect: std::mem::transmute::<*const c_void, WatchCollect>(platform[3]),
                clean_write_generation: has_clean_events.then(|| {
                    std::mem::transmute::<*const c_void, CleanWriteGeneration>(clean_write_generation)
                }),
                is_clean: has_clean_events.then(|| {
                    std::mem::transmute::<*const c_void, IsClean>(is_clean)
                }),
                set_import_release: std::mem::transmute::<*const c_void, SetImportRelease>(pointers[3]),
                guest_cache: (!memory_types.is_null() && !set_gpu_rinse.is_null()).then(|| GuestCacheExports {
                    memory_types: std::mem::transmute::<*const c_void, MemoryTypes>(memory_types),
                    set_gpu_rinse: std::mem::transmute::<*const c_void, SetGpuRinse>(set_gpu_rinse),
                    direct_memory_aliased: (!direct_memory_aliased.is_null()).then(|| {
                        std::mem::transmute::<*const c_void, DirectMemoryAliased>(direct_memory_aliased)
                    }),
                }),
                sparse_ranges: std::mem::transmute::<*const c_void, SparseRanges>(pointers[4]),
                add_data_event: std::mem::transmute::<*const c_void, AddDataEvent>(pointers[5]),
                trigger_event: std::mem::transmute::<*const c_void, TriggerEvent>(pointers[6]),
                delete_event: std::mem::transmute::<*const c_void, DeleteEvent>(pointers[7]),
                note_gpu_submit: std::mem::transmute::<*const c_void, NoteGpuSubmit>(pointers[8]),
                failure_reports: (!register_failure_report.is_null() && !unregister_failure_report.is_null()).then(|| {
                    (
                        std::mem::transmute::<*const c_void, SetFailureReport>(register_failure_report),
                        std::mem::transmute::<*const c_void, SetFailureReport>(unregister_failure_report),
                    )
                }),
            })
        }
    }

    /// Makes `report` one of libc's failure reports, or no longer one; false when libc has none.
    pub fn set_failure_report(&self, report: FailureReport, installed: bool) -> bool {
        let Some((register, unregister)) = self.failure_reports else {
            return false;
        };
        // SAFETY: the resolved functions; `report` is a function of this module, which stays loaded.
        unsafe {
            if installed { register(report) } else { unregister(report) }
        }
        true
    }

    /// Calls one of libc's shared backing functions with room for a run a guest page, the most a
    /// range has: a duplicate of the memfd and the runs, `None` when libc refused.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn runs_of(bytes: u64, call: impl FnOnce(*mut std::ffi::c_int, *mut SharedBackingRun, usize, *mut usize) -> bool) -> Option<SharedBacking> {
        use std::os::fd::FromRawFd;
        let mut runs = vec![SharedBackingRun::default(); (bytes / crate::backend::va::GUEST_PAGE_BYTES).max(1) as usize];
        let (mut file, mut count) = (-1, 0);
        if !call(&mut file, runs.as_mut_ptr(), runs.len(), &mut count) || file < 0 {
            return None;
        }
        // SAFETY: libc returns a duplicate descriptor that the caller owns.
        let file = unsafe { std::os::fd::OwnedFd::from_raw_fd(file) };
        Some(SharedBacking { file, runs: runs[..count.min(runs.len())].iter().map(|run| (run.offset, run.bytes as u64)).collect() })
    }
}

impl GuestArena for Anyps5 {
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn import_shared_backing(&self, guest: u64, bytes: u64) -> Result<SharedBacking, u32> {
        let mut refused = super::interface::import::MADE;
        // SAFETY: the resolved function; the outputs have the room passed and outlive the call.
        let shared = Self::runs_of(bytes, |file, runs, capacity, count| unsafe {
            (self.import_shared_backing)(guest as usize, bytes as usize, file, runs, capacity, count, &mut refused)
        });
        shared.ok_or(match refused {
            super::interface::import::MADE => super::interface::import::NOT_GPU_VISIBLE,
            refused => refused,
        })
    }

    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn shared_backing(&self, guest: u64, bytes: u64) -> Option<SharedBacking> {
        // SAFETY: as above.
        Self::runs_of(bytes, |file, runs, capacity, count| unsafe { (self.shared_backing_runs)(guest as usize, bytes as usize, file, runs, capacity, count) })
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn map_import_alias(&self, guest: u64, bytes: u64) -> Result<NonNull<c_void>, u32> {
        let mut refused = super::interface::import::MADE;
        // SAFETY: the resolved function; `refused` outlives the call.
        let alias = unsafe { (self.map_import_alias)(guest as usize, bytes as usize, &mut refused) };
        NonNull::new(alias).ok_or(refused)
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn unmap_import_alias(&self, alias: NonNull<c_void>) {
        // SAFETY: an alias `map_import_alias` returned, unmapped once.
        unsafe { (self.unmap_import_alias)(alias.as_ptr()) }
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn import_alias_pages(&self, alias: NonNull<c_void>, pages: &mut [u64]) -> usize {
        // SAFETY: a live import alias and an output buffer with the declared capacity.
        unsafe { (self.import_alias_pages)(alias.as_ptr(), pages.as_mut_ptr(), pages.len()) }
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn map_backing_alias(&self, guest: u64, bytes: u64) -> crate::Result<NonNull<c_void>> {
        let mut bounds_refused = false;
        // SAFETY: the enclosing import keeps this guest range registered and section-backed.
        let alias = unsafe { (self.map_backing_alias)(guest as usize, bytes as usize, &mut bounds_refused) };
        NonNull::new(alias).ok_or_else(|| crate::Error::invalid(format!("could not retain physical backing for 0x{guest:x}+0x{bytes:x}")))
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn unmap_backing_alias(&self, alias: NonNull<c_void>) {
        // SAFETY: a retained physical alias, released after its KMD allocation is destroyed.
        unsafe { (self.unmap_backing_alias)(alias.as_ptr()) }
    }

    fn gpu_visible(&self, address: u64, bytes: u64, pieces: &mut [GuestRange]) -> usize {
        // SAFETY: `pieces` has room for its length.
        unsafe { (self.gpu_visible)(address as usize, bytes as usize, pieces.as_mut_ptr(), pieces.len()) }
    }

    fn memory_protection(&self, address: u64) -> Option<(u64, u64, u32)> {
        let query = self.query_memory_protection?;
        let (mut start, mut end, mut protection) = (0, 0, 0);
        // SAFETY: the kernel export uses the guest's SysV ABI; these outputs live through it.
        let result = unsafe { query(address as usize, &mut start, &mut end, &mut protection) };
        (result == 0 && start as u64 <= address && end as u64 > address)
            .then_some((start as u64, end as u64, protection))
    }

    fn memory_types(&self, address: u64, bytes: u64, runs: &mut [GuestMemoryType]) -> usize {
        let Some(exports) = &self.guest_cache else { return 0 };
        // SAFETY: `runs` has room for its length.
        unsafe { (exports.memory_types)(address as usize, bytes as usize, runs.as_mut_ptr(), runs.len()) }
    }

    fn direct_memory_may_alias(&self, address: u64, bytes: u64) -> bool {
        self.guest_cache.as_ref().and_then(|exports| exports.direct_memory_aliased).is_none_or(|query| {
            // SAFETY: libkernel's query only uses the address and length to look up mappings.
            unsafe { query(address as usize, bytes as usize) }
        })
    }

    fn forget_import(&self, address: u64, bytes: u64) {
        // SAFETY: the resolved function.
        unsafe { (self.forget_import)(address as usize, bytes as usize) }
    }

    fn generation(&self) -> u64 {
        // SAFETY: the resolved function.
        unsafe { (self.generation)() }
    }

    fn gpu_generation(&self) -> u64 {
        // SAFETY: resolved as the optional GPU counter or the original compatible counter.
        unsafe { (self.gpu_generation)() }
    }

    /// libc watches each guest mapping it registered, wherever it is: the whole address space,
    /// and libc answers range by range.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn arena(&self) -> (u64, u64) {
        // SAFETY: the resolved function.
        if unsafe { (self.watch_available)() } { (0, u64::MAX) } else { (0, 0) }
    }

    /// libc's collect takes every write it reports. When more pages were written than `pages`
    /// holds, the range counts as unwatched, so the caller treats all of it as written.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn collect_writes(&self, address: u64, bytes: u64, pages: &mut [*mut c_void], clear: bool) -> Option<usize> {
        struct Collected<'a> {
            pages: &'a mut [*mut c_void],
            count: usize,
            overflowed: bool,
        }
        unsafe extern "C" fn written(context: *mut c_void, begin: usize, end: usize) {
            // SAFETY: `context` is the `Collected` below, alive for the call that reports.
            let collected = unsafe { &mut *context.cast::<Collected>() };
            let mut page = begin & !(super::memory::WRITE_PAGE as usize - 1);
            while page < end && !collected.overflowed {
                match collected.pages.get_mut(collected.count) {
                    Some(slot) => {
                        *slot = page as *mut c_void;
                        collected.count += 1;
                    }
                    None => collected.overflowed = true,
                }
                page += super::memory::WRITE_PAGE as usize;
            }
        }
        if !clear {
            return None;
        }
        let mut collected = Collected { pages, count: 0, overflowed: false };
        // SAFETY: the resolved function; `collected` outlives the call.
        let watched = unsafe { (self.watch_collect)(address as usize, bytes as usize, written, (&raw mut collected).cast()) };
        (watched && !collected.overflowed).then_some(collected.count)
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn arena(&self) -> (u64, u64) {
        // SAFETY: the resolved functions; the outputs outlive the call.
        unsafe {
            if !(self.write_watched)() {
                return (0, 0);
            }
            let (mut base, mut bytes) = (0usize, 0usize);
            (self.arena_range)(&mut base, &mut bytes);
            (base as u64, bytes as u64)
        }
    }

    #[cfg(not(all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn collect_writes(&self, address: u64, bytes: u64, pages: &mut [*mut c_void], clear: bool) -> Option<usize> {
        let mut count = pages.len();
        // SAFETY: `pages` has room for `count` addresses.
        let walked = unsafe { (self.collect_writes)(address as usize, bytes as usize, pages.as_mut_ptr(), &mut count, clear) };
        walked.then_some(count.min(pages.len()))
    }

    fn clean_write_generation(&self) -> Option<u64> {
        let query = self.clean_write_generation?;
        // SAFETY: the resolved function returns an atomic generation counter.
        Some(unsafe { query() })
    }

    fn is_clean(&self, address: u64, bytes: u64) -> bool {
        let Some(query) = self.is_clean else { return false; };
        // SAFETY: the resolved function inspects clean ranges under libc's mutex.
        unsafe { query(address as usize, bytes as usize) }
    }

    fn set_import_release(&self, release: Option<(GuestImportRelease, *mut c_void)>) {
        let (function, user) = match release {
            Some((function, user)) => (Some(function), user),
            None => (None, std::ptr::null_mut()),
        };
        // SAFETY: the resolved function; the caller keeps `user` valid until it uninstalls it.
        unsafe { (self.set_import_release)(function, user) }
    }

    fn set_gpu_rinse(&self, rinse: Option<(GuestGpuRinse, *mut c_void)>) {
        let Some(exports) = &self.guest_cache else { return };
        let (function, user) = match rinse {
            Some((function, user)) => (Some(function), user),
            None => (None, std::ptr::null_mut()),
        };
        // SAFETY: the resolved function; the driver installs a process-lifetime callback.
        unsafe { (exports.set_gpu_rinse)(function, user) }
    }

    fn sparse_ranges(&self, ranges: &mut [GuestSparseRange]) -> (usize, u64) {
        let mut generation = 0;
        // SAFETY: `ranges` has room for its length.
        let count = unsafe { (self.sparse_ranges)(&mut generation, ranges.as_mut_ptr(), ranges.len()) };
        (count, generation)
    }
}

impl EventQueues for Anyps5 {
    fn add_data_event(&self, queue: i64, ident: u64, filter: i16, flags: u16, data: i64, udata: *mut c_void) -> i32 {
        // SAFETY: the resolved function.
        unsafe { (self.add_data_event)(queue, ident as usize, filter, flags, data as isize, udata) }
    }

    fn trigger(&self, queue: i64, ident: u64, filter: i16, data: &mut u64) -> i32 {
        // SAFETY: the resolved function; `data` outlives the call.
        unsafe { (self.trigger_event)(queue, ident as usize, filter, (data as *mut u64).cast()) }
    }

    fn delete(&self, queue: i64, ident: u64, filter: i16) -> i32 {
        // SAFETY: the resolved function.
        unsafe { (self.delete_event)(queue, ident as usize, filter) }
    }

    fn note_gpu_submit(&self) {
        // SAFETY: the resolved function.
        unsafe { (self.note_gpu_submit)() }
    }
}

// SAFETY: the functions are AnyPS5's thread-safe exports.
unsafe impl Send for Anyps5 {}
// SAFETY: as above.
unsafe impl Sync for Anyps5 {}

/// The objects loaded in this process (`dl_iterate_phdr`), each opened again without loading
/// (`RTLD_NOLOAD`), searched in load order: `dlsym` then reaches libraries AnyPS5 loaded with
/// `RTLD_LOCAL` as well.
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
struct Modules(Vec<*mut c_void>);

#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
impl Modules {
    fn loaded() -> crate::Result<Self> {
        use std::ffi::{c_char, c_int, CStr, CString};
        /// The head of `struct dl_phdr_info`: the load address and the object's path.
        #[repr(C)]
        struct PhdrInfo {
            address: usize,
            name: *const c_char,
        }
        type Each = unsafe extern "C" fn(*mut PhdrInfo, usize, *mut c_void) -> c_int;
        unsafe extern "C" {
            fn dl_iterate_phdr(callback: Each, data: *mut c_void) -> c_int;
            fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        }
        const RTLD_NOW: c_int = 2;
        const RTLD_NOLOAD: c_int = 4;
        unsafe extern "C" fn each(info: *mut PhdrInfo, _size: usize, data: *mut c_void) -> c_int {
            // SAFETY: `data` is the vector below and `info` the loader's record of one object.
            let names = unsafe { &mut *data.cast::<Vec<CString>>() };
            let name = unsafe { (*info).name };
            if !name.is_null() {
                names.push(unsafe { CStr::from_ptr(name) }.to_owned());
            }
            0
        }
        let mut names: Vec<CString> = Vec::new();
        // SAFETY: the callback only appends to `names`, which outlives the call.
        unsafe { dl_iterate_phdr(each, (&raw mut names).cast()) };
        let handles = names
            .iter()
            .filter_map(|name| {
                // The main program's name is empty: dlopen(NULL) opens it.
                let path = if name.as_bytes().is_empty() { std::ptr::null() } else { name.as_ptr() };
                // SAFETY: a NUL-terminated path of an object already loaded, or null.
                let handle = unsafe { dlopen(path, RTLD_NOW | RTLD_NOLOAD) };
                (!handle.is_null()).then_some(handle)
            })
            .collect();
        Ok(Self(handles))
    }

    /// The function `name` exports under (see the module documentation), null when no object does.
    fn find(&self, name: &str) -> *const c_void {
        unsafe extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const std::ffi::c_char) -> *mut c_void;
        }
        let export = match name.strip_suffix("_nid_postfix") {
            Some(stripped) => crate::agc::nid::nid(stripped),
            None => name.to_owned(),
        };
        let export = std::ffi::CString::new(export).expect("export names have no NUL");
        self.0
            .iter()
            // SAFETY: handles of loaded objects and a NUL-terminated name.
            .map(|&handle| unsafe { dlsym(handle, export.as_ptr()) })
            .find(|found| !found.is_null())
            .map_or(std::ptr::null(), |found| found.cast_const())
    }
}

/// The modules loaded in this process, searched in load order.
#[cfg(all(feature = "wddm", target_os = "windows"))]
struct Modules(Vec<windows_sys::Win32::Foundation::HMODULE>);

#[cfg(all(feature = "wddm", target_os = "windows"))]
impl Modules {
    fn loaded() -> crate::Result<Self> {
        use windows_sys::Win32::System::ProcessStatus::K32EnumProcessModules;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut modules = vec![std::ptr::null_mut(); 1024];
        loop {
            let mut needed = 0u32;
            let bytes = (modules.len() * std::mem::size_of::<windows_sys::Win32::Foundation::HMODULE>()) as u32;
            // SAFETY: `modules` has room for `bytes`.
            if unsafe { K32EnumProcessModules(GetCurrentProcess(), modules.as_mut_ptr(), bytes, &mut needed) } == 0 {
                return Err(crate::Error::new(crate::ErrorKind::System, "EnumProcessModules failed"));
            }
            let count = needed as usize / std::mem::size_of::<windows_sys::Win32::Foundation::HMODULE>();
            if count <= modules.len() {
                modules.truncate(count);
                return Ok(Self(modules));
            }
            modules.resize(count, std::ptr::null_mut());
        }
    }

    /// The function `name` exports under (see the module documentation), null when no module does.
    fn find(&self, name: &str) -> *const c_void {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        let export = match name.strip_suffix("_nid_postfix") {
            Some(stripped) => crate::agc::nid::nid(stripped),
            None => name.to_owned(),
        };
        let export = std::ffi::CString::new(export).expect("export names have no NUL");
        self.0
            .iter()
            // SAFETY: loaded module handles and a NUL-terminated name.
            .find_map(|&module| unsafe { GetProcAddress(module, export.as_ptr().cast()) })
            .map_or(std::ptr::null(), |function| function as *const c_void)
    }
}
