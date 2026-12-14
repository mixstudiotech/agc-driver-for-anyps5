//! Linux transport: host-format PM4 on amdgpu's kernel queues through libdrm_amdgpu.
//!
//! The WDDM backend's API for what the device uses. Every [`QueueKind`] has an amdgpu context of
//! its own: graphics on the GFX ring, every compute queue on the compute rings, which the kernel's
//! scheduler spreads them over (the driver's queue alone on the high-priority one, D158).
//! Submissions are queued without waiting and numbered per queue; their IBs are written into the
//! queue's ring of command memory, and the buffers they use stay held until they retire. Each
//! queue has a timeline syncobj, its counterpart of a WDDM monitored fence: a submission signals
//! its serial there, completion is read from it, other queues' submissions wait on it in the
//! kernel's scheduler, and an eventfd can be told when it reaches a serial.
//!
//! Every buffer the driver allocates is a GTT buffer of the file's VM
//! (`AMDGPU_GEM_CREATE_VM_ALWAYS_VALID`, as radv's local buffers): valid for every submission
//! without a buffer list entry, mapped for the CPU, and executable for the GPU, as radv maps every
//! buffer (`radv_amdgpu_bo_va_op`; the command processor's IB fetch faults on a page without it).
//! Guest addresses are GPU addresses (D157): the window of the guest and its mirror ([`va`]) is
//! held in libdrm's VA allocator from the open on, so no driver buffer lands in it, and guest
//! memory is mapped there at the CPU's addresses. Only userptr and imported buffers go into the
//! kernel's buffer lists.
//!
//! A failed submission, an unconfirmed completion or a context the kernel reset quarantines the
//! session: later operations fail with `DeviceLost`, and nothing the GPU may still reference is
//! unmapped or freed before process exit.

mod guest;
mod node;
mod sys;

pub use guest::GuestWindow;

pub use super::{MemoryKind, QueueKind, SubmitLayout};
use super::MAX_GUEST_COMPUTE_QUEUE;
use crate::{
    backend::{host_pm4, va},
    Error, ErrorKind, Result,
};
use node::{DriverVersion, RenderNode, RenderNodes};
use std::{
    any::Any,
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    ffi::{c_int, c_uint, c_void},
    fmt,
    fs::File,
    io,
    mem::{self, size_of, ManuallyDrop},
    os::fd::AsRawFd,
    ptr,
    rc::{Rc, Weak},
    sync::{
        atomic::{fence, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

// The amdgpu kernel driver binds only AMD (PCI vendor 0x1002) devices.
const AMD_PCI_VENDOR_ID: u32 = 0x1002;
const BUFFER_ALIGNMENT: usize = 64 * 1024;
const PAGE_BYTES: usize = 4096;
const IP_INSTANCE: c_uint = 0;
const RING: u32 = 0;
/// How long a CPU wait for a submission lasts before the device counts as lost: past the kernel's
/// own job timeout (`amdgpu.lockup_timeout`, 10 s by default), after which it resets the context.
const FENCE_TIMEOUT: Duration = Duration::from_secs(15);
/// Submissions a queue keeps in flight; past it a submission is refused, not waited for.
const MAX_IN_FLIGHT: usize = 64;
const DEV_INFO_BYTES: usize = 1024;
const HW_IP_INFO_BYTES: usize = 256;
const VERSION_COMPONENT_BITS: u32 = u16::BITS;
const VERSION_COMPONENT_MASK: u64 = u16::MAX as u64;
const VERSION_MAJOR_SHIFT: u32 = VERSION_COMPONENT_BITS * 3;
const VERSION_MINOR_SHIFT: u32 = VERSION_COMPONENT_BITS * 2;
const VERSION_PATCH_SHIFT: u32 = VERSION_COMPONENT_BITS;

#[derive(Clone, Debug)]
pub struct AdapterIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    /// PCI revision ID.
    pub revision: u32,
    /// amdgpu DRM interface version: 16-bit major, minor and patch level, from bit 63 down.
    pub driver_version: u64,
    pub render_node: String,
    /// The render node's device number (major, minor): a presenter opens the same GPU by it.
    pub node: (u32, u32),
    /// `AMDGPU_FAMILY_*`.
    pub family: u32,
    pub chip_revision: u32,
    pub external_revision: u32,
    /// GFX IP block version (major, minor): 11.0 for every gfx11 part.
    pub gfx_ip: (u32, u32),
    /// The GC IP's full version (major, minor, revision) from IP discovery, (0, 0, 0) when the
    /// kernel does not report it: 11.5.1 on the 8060S (gfx1151).
    pub gc_ip: (u32, u32, u32),
    /// GFX rings user space may submit to; bit 0 is ring 0.
    pub gfx_rings: u32,
}

impl AdapterIdentity {
    pub fn driver_string(&self) -> String {
        let v = self.driver_version;
        format!(
            "{}.{}.{}",
            v >> VERSION_MAJOR_SHIFT,
            (v >> VERSION_MINOR_SHIFT) & VERSION_COMPONENT_MASK,
            (v >> VERSION_PATCH_SHIFT) & VERSION_COMPONENT_MASK
        )
    }
}

fn pack_driver_version(version: DriverVersion) -> u64 {
    (u64::from(version.major) << VERSION_MAJOR_SHIFT)
        | (u64::from(version.minor) << VERSION_MINOR_SHIFT)
        | (u64::from(version.patchlevel) << VERSION_PATCH_SHIFT)
}

/// `APS5_AMDGPU_TRACE=1`: every change of the GPU address space and every submission, with the
/// milliseconds since the first of them, to tell what was mapped before a job and what under it.
fn trace(line: impl FnOnce() -> String) {
    static START: std::sync::OnceLock<Option<Instant>> = std::sync::OnceLock::new();
    if let Some(start) = START.get_or_init(|| std::env::var("APS5_AMDGPU_TRACE").is_ok_and(|value| value == "1").then(Instant::now)) {
        crate::diag!("[amdgpu-trace] {:10.3} ms {}", start.elapsed().as_secs_f64() * 1e3, line());
    }
}

fn status(value: c_int, operation: &str) -> Result<()> {
    if value == 0 {
        Ok(())
    } else {
        Err(Error::new(ErrorKind::System, format!("{operation}: {}", os_error(value))))
    }
}

/// libdrm reports failures as negative errno values.
fn os_error(value: c_int) -> io::Error {
    io::Error::from_raw_os_error(value.saturating_neg())
}

/// Zeroed, 8-byte-aligned storage for a kernel info struct that may be larger than the prefix
/// this backend parses.
#[repr(C, align(8))]
struct InfoBuffer<const BYTES: usize>([u8; BYTES]);

impl<const BYTES: usize> InfoBuffer<BYTES> {
    fn zeroed() -> Self {
        Self([0; BYTES])
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.0.as_mut_ptr().cast()
    }

    fn u32_at(&self, offset: usize) -> u32 {
        const FIELD_BYTES: usize = size_of::<u32>();
        let mut field = [0; FIELD_BYTES];
        field.copy_from_slice(&self.0[offset..offset + FIELD_BYTES]);
        u32::from_ne_bytes(field)
    }
}

/// What submitting cost, as the WDDM backend counts it; the fields amdgpu has no counterpart of
/// stay 0.
#[derive(Clone, Copy, Debug, Default)]
pub struct QueueTimings {
    pub submissions: u64,
    pub targets: u64,
    pub target_sets: u64,
    pub retired_targets: u64,
    pub hold_nanos: u128,
    pub poll_nanos: u128,
    pub ib_nanos: u128,
    pub encode_nanos: u128,
    pub kernel_nanos: u128,
    pub mark_nanos: u128,
    pub retire_nanos: u128,
    pub paging_nanos: u128,
    pub warm_gap_nanos: u128,
    pub warm_batches: u64,
    pub parks: u64,
    pub releases: u64,
    pub release_max_nanos: u128,
}

pub struct SegmentUsage {
    pub budget: u64,
    pub usage: u64,
}

/// The device's memory: VRAM (the carve-out on an APU) and GTT.
pub struct VideoMemory {
    pub local: SegmentUsage,
    pub non_local: SegmentUsage,
}

/// The gfx11 NGG attribute ring at the 2 MiB-aligned `address` inside `buffer`.
pub struct AttributeRing {
    pub buffer: Buffer,
    pub address: u64,
}

/// Empty batches keep nothing schedulable on amdgpu (D158); the WDDM backend's interval.
pub const KEEP_ALIVE: Duration = Duration::from_millis(80);

/// The WDDM backend's park kernel (D135): amdgpu needs no keeper, so it is never run here.
pub struct ParkProgram {
    pub code: Buffer,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub wave32: bool,
}

/// A fence a queue can wait for or signal: a timeline syncobj of this device's render node.
pub trait QueueFence {
    fn sync_object(&self) -> u32;
}

/// What the kernel says about the device's contexts: whether one of them saw a GPU reset, whether
/// it caused it, and whether VRAM was lost with it.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DeviceState {
    pub reset: bool,
    pub guilty: bool,
    pub vram_lost: bool,
}

impl DeviceState {
    fn of(flags: u64) -> Self {
        Self {
            reset: flags & sys::AMDGPU_CTX_QUERY2_FLAGS_RESET != 0,
            guilty: flags & sys::AMDGPU_CTX_QUERY2_FLAGS_GUILTY != 0,
            vram_lost: flags & sys::AMDGPU_CTX_QUERY2_FLAGS_VRAMLOST != 0,
        }
    }

    fn merge(self, other: Self) -> Self {
        Self {
            reset: self.reset || other.reset,
            guilty: self.guilty || other.guilty,
            vram_lost: self.vram_lost || other.vram_lost,
        }
    }
}

impl fmt::Display for DeviceState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.reset {
            return f.write_str("no reset");
        }
        write!(
            f,
            "reset{}{}",
            if self.guilty { ", caused by this process" } else { "" },
            if self.vram_lost { ", VRAM lost" } else { "" }
        )
    }
}

struct Session {
    // Closed only after the device handle is deinitialized.
    node: ManuallyDrop<File>,
    identity: AdapterIdentity,
    profile: String,
    device: sys::AmdgpuDeviceHandle,
    /// The guest and mirror window, held in libdrm's VA allocator.
    guest_window: Cell<sys::AmdgpuVaHandle>,
    ib_start_alignment: u32,
    ib_size_alignment: u32,
    poisoned: Cell<bool>,
    live_allocations: Cell<usize>,
    queue_timings: RefCell<QueueTimings>,
    /// The owner of the eventfd completions are reported to ([`Device::notify_completion_on`]).
    completion_event: RefCell<Option<Arc<dyn Any + Send + Sync>>>,
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.poisoned.get() {
            eprintln!(
                "LIBDRM_FAULT_QUARANTINE: {}: contexts, buffers and device handle retained until process exit",
                self.identity.render_node
            );
            return;
        }
        unsafe {
            let window = self.guest_window.replace(ptr::null_mut());
            if !window.is_null() && !self.release("amdgpu_va_range_free(guest window)", sys::amdgpu_va_range_free(window)) {
                return;
            }
            if !self.device.is_null()
                && !self.release("amdgpu_device_deinitialize", sys::amdgpu_device_deinitialize(self.device))
            {
                return;
            }
            // SAFETY: libdrm no longer uses the descriptor, and this is the only place it closes.
            ManuallyDrop::drop(&mut self.node);
        }
    }
}

/// The (major, minor) number of the device `file` opens: glibc's `major` and `minor` of `st_rdev`.
fn device_number(file: &File) -> Result<(u32, u32)> {
    use std::os::unix::fs::MetadataExt;
    let device = file.metadata().map_err(|error| Error::new(ErrorKind::System, format!("fstat of the render node: {error}")))?.rdev();
    Ok((((device >> 8) & 0xfff | (device >> 32) & !0xfff) as u32, (device & 0xff | (device >> 12) & !0xff) as u32))
}

impl Session {
    /// Initializes libdrm_amdgpu on `node` and reads the adapter identity and GFX IB limits.
    fn initialize(node: RenderNode) -> Result<Self> {
        let RenderNode { path, file, version } = node;
        let number = device_number(&file)?;
        let mut s = Session {
            node: ManuallyDrop::new(file),
            identity: AdapterIdentity {
                vendor_id: AMD_PCI_VENDOR_ID,
                device_id: 0,
                revision: 0,
                driver_version: pack_driver_version(version),
                render_node: path,
                node: number,
                family: 0,
                chip_revision: 0,
                external_revision: 0,
                gfx_ip: (0, 0),
                gc_ip: (0, 0, 0),
                gfx_rings: 0,
            },
            profile: String::new(),
            device: ptr::null_mut(),
            guest_window: Cell::new(ptr::null_mut()),
            ib_start_alignment: 0,
            ib_size_alignment: 0,
            poisoned: Cell::new(false),
            live_allocations: Cell::new(0),
            queue_timings: RefCell::new(QueueTimings::default()),
            completion_event: RefCell::new(None),
        };
        let (mut drm_major, mut drm_minor) = (0, 0);
        let mut device = ptr::null_mut();
        status(
            unsafe { sys::amdgpu_device_initialize(s.node.as_raw_fd(), &mut drm_major, &mut drm_minor, &mut device) },
            "amdgpu_device_initialize",
        )?;
        s.device = device;

        let mut info = InfoBuffer::<DEV_INFO_BYTES>::zeroed();
        status(
            unsafe { sys::amdgpu_query_info(s.device, sys::AMDGPU_INFO_DEV_INFO, DEV_INFO_BYTES as c_uint, info.as_mut_ptr()) },
            "amdgpu_query_info(DEV_INFO)",
        )?;
        s.identity.device_id = info.u32_at(sys::DEV_INFO_DEVICE_ID);
        s.identity.chip_revision = info.u32_at(sys::DEV_INFO_CHIP_REV);
        s.identity.external_revision = info.u32_at(sys::DEV_INFO_EXTERNAL_REV);
        s.identity.revision = info.u32_at(sys::DEV_INFO_PCI_REV);
        s.identity.family = info.u32_at(sys::DEV_INFO_FAMILY);

        let mut gfx = InfoBuffer::<HW_IP_INFO_BYTES>::zeroed();
        status(
            unsafe { sys::amdgpu_query_hw_ip_info(s.device, sys::AMDGPU_HW_IP_GFX, IP_INSTANCE, gfx.as_mut_ptr()) },
            "amdgpu_query_hw_ip_info(GFX)",
        )?;
        s.identity.gfx_ip = (gfx.u32_at(sys::HW_IP_VERSION_MAJOR), gfx.u32_at(sys::HW_IP_VERSION_MINOR));
        let discovered = gfx.u32_at(sys::HW_IP_DISCOVERY_VERSION);
        s.identity.gc_ip = ((discovered >> 16) & 0xff, (discovered >> 8) & 0xff, discovered & 0xff);
        s.identity.gfx_rings = gfx.u32_at(sys::HW_IP_AVAILABLE_RINGS);
        s.ib_start_alignment = gfx.u32_at(sys::HW_IP_IB_START_ALIGNMENT);
        s.ib_size_alignment = gfx.u32_at(sys::HW_IP_IB_SIZE_ALIGNMENT);
        let (major, minor, revision) = s.identity.gc_ip;
        s.profile = format!("amdgpu-{:04x}-drm{drm_major}.{drm_minor}-gc{major}.{minor}.{revision}", s.identity.device_id);
        Ok(s)
    }

    /// Holds the guest and mirror window up to `HOST_COPY_END` in libdrm's VA allocator, before
    /// any buffer is allocated, so driver buffers land above it ([`va::RUNTIME_BASE`]). libdrm's
    /// general allocator starts at 4 GiB; the one below serves only 32-bit requests, which the
    /// driver never makes, so guest addresses under 4 GiB stay free without a hold.
    fn hold_guest_window(&self) -> Result<()> {
        const GENERAL_START: u64 = 1 << 32;
        let start = va::GUEST_BASE.max(GENERAL_START);
        let window = self.reserve_range(start, (va::HOST_COPY_END - start) as usize)?;
        self.guest_window.set(window);
        Ok(())
    }

    /// A DRM ioctl on the render node; `drmIoctl` reports failure through `errno`.
    fn ioctl<T>(&self, request: std::ffi::c_ulong, argument: &mut T, operation: &str) -> Result<()> {
        let result = unsafe { sys::drmIoctl(self.node.as_raw_fd(), request, (argument as *mut T).cast()) };
        if result == 0 {
            Ok(())
        } else {
            Err(Error::new(ErrorKind::System, format!("{operation}: {}", io::Error::last_os_error())))
        }
    }

    /// Reserves `[address, address + bytes)` in libdrm's VA allocator.
    fn reserve_range(&self, address: u64, bytes: usize) -> Result<sys::AmdgpuVaHandle> {
        let (mut reserved, mut range) = (0, ptr::null_mut());
        status(
            unsafe {
                sys::amdgpu_va_range_alloc(
                    self.device,
                    sys::AMDGPU_GPU_VA_RANGE_GENERAL,
                    bytes as u64,
                    PAGE_BYTES as u64,
                    address,
                    &mut reserved,
                    &mut range,
                    0,
                )
            },
            "amdgpu_va_range_alloc(at a fixed address)",
        )?;
        if reserved != address {
            unsafe { sys::amdgpu_va_range_free(range) };
            return Err(Error::unsupported(format!("libdrm placed the range at 0x{reserved:x}, not at 0x{address:x}")));
        }
        Ok(range)
    }

    /// Keeps `[address, address + bytes)` from libdrm's other buffers: nothing to do inside the
    /// guest window, which the session holds as a whole; a reservation of its own elsewhere.
    fn reserve_va(&self, address: u64, bytes: usize) -> Result<sys::AmdgpuVaHandle> {
        let inside = address >= va::GUEST_BASE && address.checked_add(bytes as u64).is_some_and(|end| end <= va::HOST_COPY_END);
        if inside && !self.guest_window.get().is_null() {
            return Ok(ptr::null_mut());
        }
        self.reserve_range(address, bytes)
    }

    /// One `GEM_VA` operation: `op` with `bytes` of buffer `handle` from `offset` at `address`, or
    /// with no buffer (handle 0) for a PRT mapping or a clear.
    fn va(&self, op: u32, handle: u32, offset: u64, bytes: u64, address: u64, flags: u64) -> Result<()> {
        let mut request = sys::DrmAmdgpuGemVa {
            handle,
            pad: 0,
            operation: op,
            flags: flags as u32,
            va_address: address,
            offset_in_bo: offset,
            map_size: bytes,
        };
        trace(|| format!("va op {op} 0x{address:x}+0x{bytes:x} handle {handle} offset 0x{offset:x} flags 0x{flags:x}"));
        self.ioctl(sys::DRM_IOCTL_AMDGPU_GEM_VA, &mut request, "GEM_VA")
    }

    /// Maps the buffer `handle` for the CPU at `address` through the render node.
    fn map_fixed(&self, handle: u32, address: *mut u8, bytes: usize) -> Result<()> {
        let mut offset = u64::from(handle);
        self.ioctl(sys::DRM_IOCTL_AMDGPU_GEM_MMAP, &mut offset, "GEM_MMAP")?;
        let placed = unsafe {
            sys::mmap(
                address.cast(),
                bytes,
                sys::PROT_READ | sys::PROT_WRITE,
                sys::MAP_SHARED | sys::MAP_FIXED_NOREPLACE,
                self.node.as_raw_fd(),
                offset as i64,
            )
        };
        if placed as isize == -1 {
            return Err(Error::new(
                ErrorKind::System,
                format!("mmap of a buffer at {address:p}: {}", io::Error::last_os_error()),
            ));
        }
        if placed.cast() != address {
            unsafe { sys::munmap(placed, bytes) };
            return Err(Error::unsupported(format!("mmap placed the buffer at {placed:p}, not at {address:p}")));
        }
        Ok(())
    }

    /// Maps `bytes` of buffer `bo` from `offset` for the GPU at `address`.
    fn map_gpu(&self, bo: sys::AmdgpuBoHandle, offset: u64, bytes: usize, address: u64, flags: u64) -> Result<()> {
        trace(|| format!("va map 0x{address:x}+0x{bytes:x} offset 0x{offset:x} flags 0x{flags:x}"));
        status(
            unsafe { sys::amdgpu_bo_va_op_raw(self.device, bo, offset, bytes as u64, address, flags, sys::AMDGPU_VA_OP_MAP) },
            "amdgpu_bo_va_op_raw(MAP)",
        )
    }

    fn create_timeline(&self) -> Result<u32> {
        let mut create = sys::DrmSyncobjCreate { handle: 0, flags: 0 };
        self.ioctl(sys::DRM_IOCTL_SYNCOBJ_CREATE, &mut create, "SYNCOBJ_CREATE")?;
        Ok(create.handle)
    }

    fn destroy_timeline(&self, handle: u32) {
        let mut destroy = sys::DrmSyncobjCreate { handle, flags: 0 };
        if let Err(error) = self.ioctl(sys::DRM_IOCTL_SYNCOBJ_DESTROY, &mut destroy, "SYNCOBJ_DESTROY") {
            self.poisoned.set(true);
            eprintln!("LIBDRM_CLEANUP_FAILED {}", error.message);
        }
    }

    /// The last point of `timeline` that has signalled.
    fn reached(&self, timeline: u32) -> Result<u64> {
        let (handle, mut point) = (timeline, 0u64);
        let mut query = sys::DrmSyncobjTimelineArray {
            handles: ptr::addr_of!(handle) as u64,
            points: ptr::addr_of_mut!(point) as u64,
            count_handles: 1,
            flags: 0,
        };
        self.ioctl(sys::DRM_IOCTL_SYNCOBJ_QUERY, &mut query, "SYNCOBJ_QUERY")?;
        Ok(point)
    }

    /// Waits up to `timeout` for `point` of `timeline` to signal; false on a timeout.
    fn wait_point(&self, timeline: u32, point: u64, timeout: Duration) -> Result<bool> {
        let mut now = sys::Timespec { tv_sec: 0, tv_nsec: 0 };
        unsafe { sys::clock_gettime(sys::CLOCK_MONOTONIC, &mut now) };
        let deadline = (now.tv_sec as i128 * 1_000_000_000 + now.tv_nsec as i128 + timeout.as_nanos() as i128).min(i64::MAX as i128);
        let (handle, wanted) = (timeline, point);
        let mut wait = sys::DrmSyncobjTimelineWait {
            handles: ptr::addr_of!(handle) as u64,
            points: ptr::addr_of!(wanted) as u64,
            timeout_nsec: deadline as i64,
            count_handles: 1,
            flags: sys::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
            first_signaled: 0,
            pad: 0,
        };
        const ETIME: i32 = 62;
        let result = unsafe {
            sys::drmIoctl(self.node.as_raw_fd(), sys::DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, ptr::addr_of_mut!(wait).cast())
        };
        if result == 0 {
            return Ok(true);
        }
        let error = io::Error::last_os_error();
        if error.raw_os_error() == Some(ETIME) {
            return Ok(false);
        }
        Err(Error::new(ErrorKind::System, format!("SYNCOBJ_TIMELINE_WAIT: {error}")))
    }

    fn healthy(&self) -> Result<()> {
        if self.poisoned.get() {
            Err(Error::new(ErrorKind::DeviceLost, "device faulted; no further GPU/CPU buffer access"))
        } else {
            Ok(())
        }
    }

    /// Quarantines the session with `message`.
    fn poison(&self, message: &str) {
        if !self.poisoned.replace(true) {
            eprintln!("LIBDRM_DEVICE_LOST: {message}");
        }
    }

    /// Reports one teardown step. A failed step may leave GPU-visible state behind, so it
    /// quarantines the session; the failure is printed because Drop cannot return it.
    fn release(&self, operation: &str, result: c_int) -> bool {
        if result == 0 {
            return true;
        }
        self.poisoned.set(true);
        eprintln!("LIBDRM_CLEANUP_FAILED {operation}: {}", os_error(result));
        false
    }

    fn check_ib_alignment(&self, address: u64, bytes: usize) -> Result<()> {
        let start = u64::from(self.ib_start_alignment.max(1));
        let size = self.ib_size_alignment.max(1) as usize;
        if address % start != 0 || bytes % size != 0 {
            return Err(Error::unsupported(format!(
                "IB 0x{address:x}+{bytes} breaks the kernel's IB alignment (start {start}, size {size})"
            )));
        }
        Ok(())
    }
}

/// Who owns an allocation's pages and its CPU mapping.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// A GTT buffer of the file's VM, mapped by libdrm wherever it likes.
    Device,
    /// Host pages wrapped as a userptr object: the CPU mapping is the caller's, the GPU mapping
    /// is at the same address; listed in the submissions that use it.
    Host,
    /// A GTT buffer of the file's VM mapped for the CPU at a fixed address with the render
    /// node's `mmap` and for the GPU at the same address.
    Guest,
    /// Memfd pages imported through udmabuf: the CPU maps the memfd itself, the GPU maps ranges
    /// of the buffer ([`Buffer::map_range`]); listed in the submissions that touch it.
    Imported,
}

/// The last submission of each queue that used something: the queue's timeline and the serial
/// that submission signals there.
#[derive(Default)]
struct QueueUses {
    last: RefCell<Vec<(QueueKind, u32, u64)>>,
}

impl QueueUses {
    fn mark(&self, queue: QueueKind, timeline: u32, serial: u64) {
        let mut last = self.last.borrow_mut();
        match last.iter_mut().find(|(_, known, _)| *known == timeline) {
            Some(entry) => entry.2 = entry.2.max(serial),
            None => last.push((queue, timeline, serial)),
        }
    }

    fn idle(&self, session: &Session) -> bool {
        self.last.borrow().iter().all(|&(_, timeline, serial)| session.reached(timeline).is_ok_and(|point| point >= serial))
    }

    fn idle_on(&self, session: &Session, queue: QueueKind) -> bool {
        self.last.borrow().iter().filter(|&&(kind, _, _)| kind == queue)
            .all(|&(_, timeline, serial)| session.reached(timeline).is_ok_and(|point| point >= serial))
    }

    fn wait(&self, session: &Session) -> Result<()> {
        let last = self.last.borrow().clone();
        for (_, timeline, serial) in last {
            if !session.wait_point(timeline, serial, FENCE_TIMEOUT)? {
                let message = format!("a buffer's submission {serial} did not complete within {FENCE_TIMEOUT:?}");
                session.poison(&message);
                return Err(Error::new(ErrorKind::DeviceLost, message));
            }
        }
        Ok(())
    }
}

struct Allocation {
    session: Rc<Session>,
    bo: sys::AmdgpuBoHandle,
    /// The GEM handle the kernel's buffer lists take.
    handle: u32,
    kind: Kind,
    memory: MemoryKind,
    cpu: *mut u8,
    va_range: sys::AmdgpuVaHandle,
    address: u64,
    mapped: bool,
    size: usize,
    uncached: bool,
    uses: QueueUses,
    /// The target sets this allocation is in; a set's uses are this allocation's uses too.
    sets: RefCell<Vec<Weak<TargetSet>>>,
}

impl Allocation {
    fn new(session: &Rc<Session>, kind: Kind, memory: MemoryKind, size: usize, uncached: bool) -> Self {
        Self {
            session: session.clone(),
            bo: ptr::null_mut(),
            handle: 0,
            kind,
            memory,
            cpu: ptr::null_mut(),
            va_range: ptr::null_mut(),
            address: 0,
            mapped: false,
            size,
            uncached,
            uses: QueueUses::default(),
            sets: RefCell::new(Vec::new()),
        }
    }

    /// `bytes` of the dma-buf `dmabuf` as an allocation of this file, not yet mapped for the GPU:
    /// a list entry in every submission that uses it, so the kernel fences its reservation.
    fn import(session: &Rc<Session>, dmabuf: std::os::fd::RawFd, bytes: usize) -> Result<Self> {
        let mut imported = sys::AmdgpuBoImportResult { buf_handle: ptr::null_mut(), alloc_size: 0 };
        status(
            unsafe { sys::amdgpu_bo_import(session.device, sys::AMDGPU_BO_HANDLE_TYPE_DMA_BUF_FD, dmabuf as u32, &mut imported) },
            "amdgpu_bo_import(dma-buf)",
        )?;
        let mut a = Allocation::new(session, Kind::Imported, MemoryKind::Data, bytes, false);
        a.bo = imported.buf_handle;
        session.live_allocations.set(session.live_allocations.get() + 1);
        status(unsafe { sys::amdgpu_bo_export(a.bo, sys::AMDGPU_BO_HANDLE_TYPE_KMS, &mut a.handle) }, "amdgpu_bo_export(KMS)")?;
        if (imported.alloc_size as usize) < bytes {
            return Err(Error::invalid(format!("the dma-buf holds {} bytes, not {bytes}", imported.alloc_size)));
        }
        Ok(a)
    }

    /// Waits until no queued submission still uses this allocation.
    fn await_gpu(&self) -> Result<()> {
        self.uses.wait(&self.session)?;
        for set in self.sets.borrow().iter().filter_map(Weak::upgrade) {
            set.uses.wait(&self.session)?;
        }
        Ok(())
    }

    /// Whether no queued submission still uses this allocation. Never blocks.
    fn idle(&self) -> bool {
        self.uses.idle(&self.session) && self.sets.borrow().iter().filter_map(Weak::upgrade).all(|set| set.uses.idle(&self.session))
    }

    fn idle_on(&self, queue: QueueKind) -> bool {
        self.uses.idle_on(&self.session, queue)
            && self.sets.borrow().iter().filter_map(Weak::upgrade).all(|set| set.uses.idle_on(&self.session, queue))
    }

    /// Adds `set` to the sets this allocation is in, forgetting those already gone.
    fn join(&self, set: &Weak<TargetSet>) {
        let mut sets = self.sets.borrow_mut();
        sets.retain(|known| known.strong_count() > 0);
        sets.push(set.clone());
    }

    /// Every mapping is executable, as radv maps every buffer (`radv_amdgpu_bo_va_op`): the
    /// command processor's IB fetch faults on a page without it (gfx11, PERMISSION_FAULTS 0x8),
    /// and guest memory holds the title's IBs and shader code.
    fn vm_flags(&self) -> u64 {
        let mut flags = sys::AMDGPU_VM_PAGE_READABLE | sys::AMDGPU_VM_PAGE_WRITEABLE | sys::AMDGPU_VM_PAGE_EXECUTABLE;
        if self.uncached {
            flags |= sys::AMDGPU_VM_MTYPE_UC;
        }
        flags
    }

    /// Whether a submission that uses it must name it in the kernel's buffer list.
    fn listed(&self) -> bool {
        matches!(self.kind, Kind::Host | Kind::Imported)
    }

    /// A GTT buffer of the file's VM, of `memory`'s cache policy, at `address` (anywhere above
    /// the guest window when 0), mapped for the CPU by libdrm unless `cpu_at` names the place.
    fn allocate(session: &Rc<Session>, requested: usize, memory: MemoryKind, cpu_at: Option<*mut u8>, address: u64, uncached: bool) -> Result<Self> {
        session.healthy()?;
        let size = match requested.checked_next_multiple_of(BUFFER_ALIGNMENT) {
            Some(size) if requested != 0 => size,
            _ => return Err(Error::invalid("buffer size is zero or too large")),
        };
        let kind = if cpu_at.is_some() { Kind::Guest } else { Kind::Device };
        let mut a = Allocation::new(session, kind, memory, size, uncached);
        let mut request = sys::AmdgpuBoAllocRequest {
            alloc_size: size as u64,
            phys_alignment: BUFFER_ALIGNMENT as u64,
            preferred_heap: sys::AMDGPU_GEM_DOMAIN_GTT,
            flags: sys::AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED | sys::AMDGPU_GEM_CREATE_VM_ALWAYS_VALID,
        };
        let mut bo = ptr::null_mut();
        status(unsafe { sys::amdgpu_bo_alloc(session.device, &mut request, &mut bo) }, "amdgpu_bo_alloc(GTT, VM_ALWAYS_VALID)")?;
        a.bo = bo;
        session.live_allocations.set(session.live_allocations.get() + 1);
        status(
            unsafe { sys::amdgpu_bo_export(a.bo, sys::AMDGPU_BO_HANDLE_TYPE_KMS, &mut a.handle) },
            "amdgpu_bo_export(KMS)",
        )?;
        match cpu_at {
            Some(at) => {
                session.map_fixed(a.handle, at, size)?;
                a.cpu = at;
            }
            None => {
                let mut cpu = ptr::null_mut();
                status(unsafe { sys::amdgpu_bo_cpu_map(a.bo, &mut cpu) }, "amdgpu_bo_cpu_map")?;
                if cpu.is_null() {
                    return Err(Error::new(ErrorKind::System, "amdgpu_bo_cpu_map returned null"));
                }
                a.cpu = cpu.cast();
            }
        }
        if address != 0 {
            a.va_range = session.reserve_va(address, size)?;
            a.address = address;
        } else {
            let (mut placed, mut va_range) = (0, ptr::null_mut());
            status(
                unsafe {
                    sys::amdgpu_va_range_alloc(
                        session.device,
                        sys::AMDGPU_GPU_VA_RANGE_GENERAL,
                        size as u64,
                        BUFFER_ALIGNMENT as u64,
                        0,
                        &mut placed,
                        &mut va_range,
                        0,
                    )
                },
                "amdgpu_va_range_alloc",
            )?;
            a.va_range = va_range;
            a.address = placed;
        }
        session.map_gpu(a.bo, 0, size, a.address, a.vm_flags())?;
        a.mapped = true;
        Ok(a)
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        let session = &self.session;
        if session.poisoned.get() {
            return;
        }
        if self.kind == Kind::Host {
            if self.mapped {
                let mut unmap = sys::DrmAmdgpuGemVa {
                    handle: self.handle,
                    pad: 0,
                    operation: sys::AMDGPU_VA_OP_UNMAP,
                    flags: self.vm_flags() as u32,
                    va_address: self.address,
                    offset_in_bo: 0,
                    map_size: self.size as u64,
                };
                if let Err(error) = session.ioctl(sys::DRM_IOCTL_AMDGPU_GEM_VA, &mut unmap, "GEM_VA(UNMAP)") {
                    session.poisoned.set(true);
                    eprintln!("LIBDRM_CLEANUP_FAILED {}", error.message);
                    return;
                }
            }
            if !self.va_range.is_null()
                && !session.release("amdgpu_va_range_free", unsafe { sys::amdgpu_va_range_free(self.va_range) })
            {
                return;
            }
            if self.handle != 0 {
                let mut close = sys::DrmGemClose { handle: self.handle, pad: 0 };
                match session.ioctl(sys::DRM_IOCTL_GEM_CLOSE, &mut close, "GEM_CLOSE") {
                    Ok(()) => session.live_allocations.set(session.live_allocations.get() - 1),
                    Err(error) => {
                        session.poisoned.set(true);
                        eprintln!("LIBDRM_CLEANUP_FAILED {}", error.message);
                    }
                }
            }
            return;
        }
        unsafe {
            if self.mapped
                && !session.release(
                    "amdgpu_bo_va_op_raw(UNMAP)",
                    sys::amdgpu_bo_va_op_raw(session.device, self.bo, 0, self.size as u64, self.address, self.vm_flags(), sys::AMDGPU_VA_OP_UNMAP),
                )
            {
                return;
            }
            if !self.va_range.is_null() && !session.release("amdgpu_va_range_free", sys::amdgpu_va_range_free(self.va_range)) {
                return;
            }
            if self.kind == Kind::Guest {
                if !self.cpu.is_null() && sys::munmap(self.cpu.cast(), self.size) != 0 {
                    session.poisoned.set(true);
                    eprintln!("LIBDRM_CLEANUP_FAILED munmap: {}", io::Error::last_os_error());
                    return;
                }
            } else if self.kind == Kind::Device
                && !self.cpu.is_null()
                && !session.release("amdgpu_bo_cpu_unmap", sys::amdgpu_bo_cpu_unmap(self.bo))
            {
                return;
            }
            if !self.bo.is_null() && session.release("amdgpu_bo_free", sys::amdgpu_bo_free(self.bo)) {
                session.live_allocations.set(session.live_allocations.get() - 1);
            }
        }
    }
}

pub struct Buffer {
    allocation: Rc<Allocation>,
}

impl Buffer {
    pub fn address(&self) -> u64 {
        self.allocation.address
    }
    pub fn size(&self) -> usize {
        self.allocation.size
    }
    pub fn kind(&self) -> MemoryKind {
        self.allocation.memory
    }
    pub fn is_executable(&self) -> bool {
        self.allocation.memory.is_executable()
    }
    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        let a = &self.allocation;
        a.session.healthy()?;
        if a.cpu.is_null() {
            return Err(Error::invalid("the buffer has no CPU mapping"));
        }
        if offset > a.size || bytes.len() > a.size - offset {
            return Err(Error::invalid("CPU write outside buffer"));
        }
        for (i, byte) in bytes.iter().enumerate() {
            unsafe { a.cpu.add(offset + i).write_volatile(*byte) };
        }
        fence(Ordering::SeqCst);
        Ok(())
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        let a = &self.allocation;
        a.session.healthy()?;
        if a.cpu.is_null() {
            return Err(Error::invalid("the buffer has no CPU mapping"));
        }
        fence(Ordering::SeqCst);
        Ok((0..a.size).map(|i| unsafe { a.cpu.add(i).read_volatile() }).collect())
    }
    pub fn fill(&mut self, byte: u8) -> Result<()> {
        self.write(0, &vec![byte; self.size()])
    }
    /// Whether no queued submission still uses the buffer. Never blocks.
    pub fn idle(&self) -> bool {
        self.allocation.idle()
    }

    /// Waits until no queued submission still uses the buffer.
    pub fn await_gpu(&self) -> Result<()> {
        self.allocation.await_gpu()
    }

    /// The GEM handle of the buffer on the render node.
    pub(crate) fn handle(&self) -> u32 {
        self.allocation.handle
    }

    /// Whether this is the only reference left to the buffer's memory: no target set and no
    /// submission holds it any more.
    pub fn sole(&self) -> bool {
        Rc::strong_count(&self.allocation) == 1
    }

    /// The CPU mapping and its length.
    pub fn mapping(&self) -> Option<(*mut u8, usize)> {
        (!self.allocation.cpu.is_null()).then(|| (self.allocation.cpu, self.allocation.size))
    }

    /// A second view of a guest buffer ([`Device::allocate_guest`]) at `address`, for the CPU
    /// and the GPU alike: the same pages, as AnyPS5 maps direct memory more than once.
    pub fn alias(&self, address: *mut u8) -> Result<Alias<'_>> {
        let a = &self.allocation;
        a.session.healthy()?;
        if a.kind != Kind::Guest {
            return Err(Error::invalid("only guest buffers have aliases"));
        }
        let mut alias = Alias { buffer: self, address, va_range: ptr::null_mut(), cpu: false, mapped: false };
        a.session.map_fixed(a.handle, address, a.size)?;
        alias.cpu = true;
        alias.va_range = a.session.reserve_va(address as u64, a.size)?;
        a.session.map_gpu(a.bo, 0, a.size, address as u64, a.vm_flags())?;
        alias.mapped = true;
        Ok(alias)
    }

    /// Maps `bytes` of this buffer from `offset` for the GPU at `address`: one view of memfd pages
    /// imported with [`Device::import_memfd`], at the address the CPU maps them. `uncached` maps
    /// it past GL2.
    pub fn map_range(&self, offset: u64, bytes: usize, address: u64, uncached: bool) -> Result<GpuRange<'_>> {
        let a = &self.allocation;
        a.session.healthy()?;
        if a.kind != Kind::Imported {
            return Err(Error::invalid("only imported memfd buffers map ranges"));
        }
        if offset.checked_add(bytes as u64).is_none_or(|end| end > a.size as u64) {
            return Err(Error::invalid("range outside the imported buffer"));
        }
        let mut flags = sys::AMDGPU_VM_PAGE_READABLE | sys::AMDGPU_VM_PAGE_WRITEABLE | sys::AMDGPU_VM_PAGE_EXECUTABLE;
        if uncached {
            flags |= sys::AMDGPU_VM_MTYPE_UC;
        }
        let mut range = GpuRange { buffer: self, offset, bytes, address, flags, va_range: ptr::null_mut(), mapped: false };
        range.va_range = a.session.reserve_va(address, bytes)?;
        a.session.map_gpu(a.bo, offset, bytes, address, flags)?;
        range.mapped = true;
        Ok(range)
    }
}

/// One GPU view of an imported memfd buffer, unmapped on drop.
pub struct GpuRange<'a> {
    buffer: &'a Buffer,
    offset: u64,
    bytes: usize,
    address: u64,
    flags: u64,
    va_range: sys::AmdgpuVaHandle,
    mapped: bool,
}

impl GpuRange<'_> {
    pub fn address(&self) -> u64 {
        self.address
    }
}

impl Drop for GpuRange<'_> {
    fn drop(&mut self) {
        let session = &self.buffer.allocation.session;
        if session.poisoned.get() {
            return;
        }
        if self.mapped
            && !session.release("amdgpu_bo_va_op_raw(UNMAP range)", unsafe {
                sys::amdgpu_bo_va_op_raw(
                    session.device,
                    self.buffer.allocation.bo,
                    self.offset,
                    self.bytes as u64,
                    self.address,
                    self.flags,
                    sys::AMDGPU_VA_OP_UNMAP,
                )
            })
        {
            return;
        }
        if !self.va_range.is_null() {
            session.release("amdgpu_va_range_free(range)", unsafe { sys::amdgpu_va_range_free(self.va_range) });
        }
    }
}

/// A second view of a guest buffer, unmapped for the GPU and the CPU on drop.
pub struct Alias<'a> {
    buffer: &'a Buffer,
    address: *mut u8,
    va_range: sys::AmdgpuVaHandle,
    cpu: bool,
    mapped: bool,
}

impl Alias<'_> {
    pub fn address(&self) -> u64 {
        self.address as u64
    }
}

impl Drop for Alias<'_> {
    fn drop(&mut self) {
        let a = &self.buffer.allocation;
        let session = &a.session;
        if session.poisoned.get() {
            return;
        }
        if self.mapped
            && !session.release("amdgpu_bo_va_op_raw(UNMAP alias)", unsafe {
                sys::amdgpu_bo_va_op_raw(session.device, a.bo, 0, a.size as u64, self.address as u64, a.vm_flags(), sys::AMDGPU_VA_OP_UNMAP)
            })
        {
            return;
        }
        if !self.va_range.is_null()
            && !session.release("amdgpu_va_range_free(alias)", unsafe { sys::amdgpu_va_range_free(self.va_range) })
        {
            return;
        }
        if self.cpu && unsafe { sys::munmap(self.address.cast(), a.size) } != 0 {
            session.poisoned.set(true);
            eprintln!("LIBDRM_CLEANUP_FAILED munmap(alias): {}", io::Error::last_os_error());
        }
    }
}

/// A kernel buffer list, by GEM handle.
struct BoList {
    session: Rc<Session>,
    handle: u32,
}

impl BoList {
    /// The list of the `allocations` the kernel must be told about; `None` when there are none.
    fn of<'a>(session: &Rc<Session>, allocations: impl Iterator<Item = &'a Rc<Allocation>>) -> Result<Option<Self>> {
        let mut handles: Vec<u32> = allocations.filter(|a| a.listed()).map(|a| a.handle).collect();
        if handles.is_empty() {
            return Ok(None);
        }
        handles.sort_unstable();
        handles.dedup();
        let mut entries: Vec<sys::DrmAmdgpuBoListEntry> =
            handles.iter().map(|&bo_handle| sys::DrmAmdgpuBoListEntry { bo_handle, bo_priority: 0 }).collect();
        let mut handle = 0;
        status(
            unsafe { sys::amdgpu_bo_list_create_raw(session.device, entries.len() as u32, entries.as_mut_ptr(), &mut handle) },
            "amdgpu_bo_list_create_raw",
        )?;
        Ok(Some(Self { session: session.clone(), handle }))
    }
}

impl Drop for BoList {
    fn drop(&mut self) {
        if self.handle != 0 && !self.session.poisoned.get() {
            self.session.release("amdgpu_bo_list_destroy_raw", unsafe {
                sys::amdgpu_bo_list_destroy_raw(self.session.device, self.handle)
            });
        }
    }
}

/// Buffers a run of submissions shares ([`Device::share_targets`]): held until every submission
/// that named the set has retired, with one kernel buffer list, made once, for the members the
/// kernel must be told about (userptr and imported buffers).
pub struct TargetSet {
    session: Rc<Session>,
    members: Vec<Rc<Allocation>>,
    list: Option<BoList>,
    uses: QueueUses,
}

impl TargetSet {
    pub fn len(&self) -> usize {
        self.members.len()
    }
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }
}

/// What a submission holds until it retires: kept only for their drop.
enum Held {
    Listed(Vec<Rc<Allocation>>),
    Shared { set: Rc<TargetSet>, extra: Vec<Rc<Allocation>> },
}

impl Held {
    /// The submission that signals `serial` on `timeline` uses what this holds: one mark for a
    /// shared set, whatever its size.
    fn mark(&self, queue: QueueKind, timeline: u32, serial: u64) {
        match self {
            Held::Listed(allocations) => allocations.iter().for_each(|allocation| allocation.uses.mark(queue, timeline, serial)),
            Held::Shared { set, extra } => {
                set.uses.mark(queue, timeline, serial);
                extra.iter().for_each(|allocation| allocation.uses.mark(queue, timeline, serial));
            }
        }
    }
}

struct InFlight {
    serial: u64,
    /// IB memory taken outside the ring.
    _ibs: Vec<Rc<Allocation>>,
    _held: Held,
    _list: Option<BoList>,
}

/// The IB memory of a queue, allocated with it (PLAN.html §9.1, D89): a submission's IBs are
/// written into a free region, so submitting allocates nothing. Regions are taken in submission
/// order and given back when their submission retires.
struct IbRing {
    memory: Allocation,
    /// Regions of the submissions in flight, oldest first: (serial, start, end) in bytes.
    regions: VecDeque<(u64, usize, usize)>,
}

impl IbRing {
    const BYTES: usize = 2 << 20;
    /// Every IB takes whole 256-byte slots of the ring and starts on one (PLAN.html §9.1).
    const ALIGNMENT: usize = host_pm4::IB_ADDRESS_ALIGNMENT as usize;

    fn new(session: &Rc<Session>) -> Result<Self> {
        let memory = Allocation::allocate(session, Self::BYTES, MemoryKind::Commands, None, 0, true)?;
        Ok(Self { memory, regions: VecDeque::new() })
    }

    /// The start of a free region of `bytes`, or `None` while the submissions in flight hold too
    /// much of the ring.
    fn reserve(&self, bytes: usize) -> Option<usize> {
        let bytes = bytes.next_multiple_of(Self::ALIGNMENT);
        let (Some(&(_, oldest, _)), Some(&(_, _, newest))) = (self.regions.front(), self.regions.back()) else {
            return (bytes <= Self::BYTES).then_some(0);
        };
        if newest > oldest {
            if Self::BYTES - newest >= bytes {
                Some(newest)
            } else {
                (oldest > bytes).then_some(0)
            }
        } else {
            (oldest - newest > bytes).then_some(newest)
        }
    }

    fn commit(&mut self, serial: u64, start: usize, end: usize) {
        self.regions.push_back((serial, start, end.next_multiple_of(Self::ALIGNMENT)));
    }

    fn retire(&mut self, completed: u64) {
        while self.regions.front().is_some_and(|&(serial, ..)| serial <= completed) {
            self.regions.pop_front();
        }
    }

    fn address(&self, offset: usize) -> u64 {
        self.memory.address + offset as u64
    }

    /// Writes `words` at `offset`, in a region no submission in flight uses.
    fn write(&self, offset: usize, words: &[u32]) {
        debug_assert!(offset + words.len() * host_pm4::DWORD_BYTES <= Self::BYTES);
        let cpu = self.memory.cpu.cast::<u32>();
        for (index, &word) in words.iter().enumerate() {
            // SAFETY: inside the mapping, in a region `reserve` handed out and the GPU does not read.
            unsafe { cpu.add(offset / host_pm4::DWORD_BYTES + index).write_volatile(word) };
        }
    }
}

/// One queue: its amdgpu context, the submissions in flight on it and the IB memory they use.
struct HwQueue {
    session: Rc<Session>,
    kind: QueueKind,
    context: sys::AmdgpuContextHandle,
    ip_type: c_uint,
    id: u32,
    /// The context has high priority (the driver's queue, D158).
    high: bool,
    /// The queue's timeline syncobj: submission `serial` signals point `serial`.
    timeline: u32,
    /// Points of other timelines the next submission waits for, in the kernel's scheduler.
    waits: Vec<(u32, u64)>,
    submitted: u64,
    completed: u64,
    ring: IbRing,
    in_flight: VecDeque<InFlight>,
}

impl Drop for HwQueue {
    /// Waits for queued work so its IBs and buffers can be released. If completion cannot be
    /// confirmed the device is quarantined and keeps them and the context.
    fn drop(&mut self) {
        if self.submitted > self.completed && !self.session.poisoned.get() {
            let _ = self.wait(self.submitted);
        }
        if self.session.poisoned.get() {
            mem::forget(mem::take(&mut self.in_flight));
            return;
        }
        self.in_flight.clear();
        if !self.context.is_null() {
            self.session.release("amdgpu_cs_ctx_free", unsafe { sys::amdgpu_cs_ctx_free(self.context) });
        }
        if self.timeline != 0 {
            self.session.destroy_timeline(self.timeline);
        }
    }
}

impl HwQueue {
    /// The context of queue `kind`. The driver's queue asks for high priority, which puts it on
    /// the one compute ring no normal context uses (D158): its cache rinses and conversions then
    /// never queue behind a title batch waiting in its IB (a graphics IB can wait for APR, which
    /// needs the rinse). Without CAP_SYS_NICE it gets a normal context and shares the title's rings.
    fn create(session: &Rc<Session>, kind: QueueKind, id: u32) -> Result<Self> {
        session.healthy()?;
        let ring = IbRing::new(session)?;
        let mut context = ptr::null_mut();
        let high = kind == QueueKind::Driver
            && unsafe { sys::amdgpu_cs_ctx_create2(session.device, sys::AMDGPU_CTX_PRIORITY_HIGH, &mut context) } == 0;
        if !high {
            if kind == QueueKind::Driver {
                eprintln!("[amdgpu] the driver's queue has no high-priority context (needs CAP_SYS_NICE): it shares the title's compute rings");
            }
            status(unsafe { sys::amdgpu_cs_ctx_create(session.device, &mut context) }, "amdgpu_cs_ctx_create")?;
        }
        let ip_type = if kind == QueueKind::Graphics { sys::AMDGPU_HW_IP_GFX } else { sys::AMDGPU_HW_IP_COMPUTE };
        let mut queue = Self {
            session: session.clone(),
            kind,
            context,
            ip_type,
            id,
            high,
            timeline: 0,
            waits: Vec::new(),
            submitted: 0,
            completed: 0,
            ring,
            in_flight: VecDeque::new(),
        };
        queue.timeline = session.create_timeline()?;
        Ok(queue)
    }

    /// The newest serial known complete, asking the kernel without retiring anything.
    fn sample(&self) -> u64 {
        self.session.reached(self.timeline).map_or(self.completed, |point| point.min(self.submitted).max(self.completed))
    }

    /// Retires every submission the timeline shows complete. Never blocks.
    fn poll(&mut self) -> u64 {
        let started = Instant::now();
        match self.session.reached(self.timeline) {
            Ok(point) => self.completed = self.completed.max(point.min(self.submitted)),
            Err(error) => self.session.poison(&error.message),
        }
        while self.in_flight.front().is_some_and(|batch| batch.serial <= self.completed) {
            self.in_flight.pop_front();
        }
        self.ring.retire(self.completed);
        self.session.queue_timings.borrow_mut().poll_nanos += started.elapsed().as_nanos();
        self.completed
    }

    fn wait(&mut self, serial: u64) -> Result<()> {
        if serial > self.submitted {
            return Err(Error::invalid(format!("submission {serial} was never queued")));
        }
        if serial > self.completed {
            self.session.healthy()?;
            if !self.session.wait_point(self.timeline, serial, FENCE_TIMEOUT)? {
                let message = format!("submission {serial} did not complete within {FENCE_TIMEOUT:?}");
                self.session.poison(&message);
                return Err(Error::new(ErrorKind::DeviceLost, message));
            }
        }
        self.poll();
        Ok(())
    }

    /// Submits IBs already written: the state-restore IB `preamble` unless it is empty, then
    /// `images`, in the queue's IB memory when they fit (D89). An image that is not a multiple of
    /// 8 dwords runs with NOP filler behind it (radv pads every IB so, `radv_amdgpu_cs_finalize`).
    /// The kernel runs every IB of the job; no IB is marked as a preamble it could skip.
    /// `list` is the kernel buffer list to name (0 for none); `own_list`, a list made for this
    /// submission alone, is kept until it retires.
    fn submit_images(&mut self, preamble: &[u32], images: &[Vec<u32>], held: Held, list: u32, own_list: Option<BoList>) -> Result<u64> {
        self.poll();
        if self.in_flight.len() >= MAX_IN_FLIGHT {
            return Err(Error::new(ErrorKind::System, "GPU queue is full; defer admission without blocking other queues"));
        }
        use std::borrow::Cow;
        fn padded(image: &[u32]) -> Result<Cow<'_, [u32]>> {
            if image.len() % host_pm4::IB_ALIGNMENT_DWORDS == 0 { Ok(Cow::Borrowed(image)) } else { host_pm4::pad(image).map(Cow::Owned) }
        }
        let mut all: Vec<Cow<'_, [u32]>> = Vec::with_capacity(images.len() + 1);
        if !preamble.is_empty() {
            all.push(padded(preamble)?);
        }
        for image in images {
            all.push(padded(image)?);
        }
        if all.is_empty() {
            return Err(Error::invalid("a submission without IBs"));
        }
        if let Some(image) = all.iter().find(|image| image.len() > host_pm4::MAX_IB_DWORDS) {
            return Err(Error::unsupported(format!("an IB of {} dwords is over the IB limit", image.len())));
        }
        let slots = |image: &[u32]| (image.len() * host_pm4::DWORD_BYTES).next_multiple_of(IbRing::ALIGNMENT);
        let total: usize = all.iter().map(|image| slots(image)).sum();
        let mut chunks = Vec::with_capacity(all.len());
        let mut ibs = Vec::new();
        let region = self.ring.reserve(total);
        let mut at = region.unwrap_or(0);
        for image in &all {
            let bytes = image.len() * host_pm4::DWORD_BYTES;
            let address = match region {
                Some(_) => {
                    self.ring.write(at, image);
                    let address = self.ring.address(at);
                    at += slots(image);
                    address
                }
                None => {
                    let ib = Rc::new(Allocation::allocate(&self.session, bytes, MemoryKind::Commands, None, 0, true)?);
                    for (index, &word) in image.iter().enumerate() {
                        unsafe { ib.cpu.cast::<u32>().add(index).write_volatile(word) };
                    }
                    let address = ib.address;
                    ibs.push(ib);
                    address
                }
            };
            self.session.check_ib_alignment(address, bytes)?;
            chunks.push(sys::DrmAmdgpuCsChunkIb {
                pad: 0,
                flags: 0,
                va_start: address,
                ib_bytes: bytes as u32,
                ip_type: self.ip_type,
                ip_instance: IP_INSTANCE,
                ring: RING,
            });
        }
        fence(Ordering::SeqCst);
        let serial = self.submitted.checked_add(1).ok_or_else(|| Error::invalid("submission serial overflow"))?;
        let mut signal = sys::DrmAmdgpuCsChunkSyncobj { handle: self.timeline, flags: 0, point: serial };
        let mut waits: Vec<sys::DrmAmdgpuCsChunkSyncobj> = self
            .waits
            .iter()
            .map(|&(handle, point)| sys::DrmAmdgpuCsChunkSyncobj { handle, flags: sys::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT, point })
            .collect();
        const SYNCOBJ_DWORDS: usize = size_of::<sys::DrmAmdgpuCsChunkSyncobj>() / host_pm4::DWORD_BYTES;
        let mut entries: Vec<sys::DrmAmdgpuCsChunk> = chunks
            .iter_mut()
            .map(|ib| sys::DrmAmdgpuCsChunk {
                chunk_id: sys::AMDGPU_CHUNK_ID_IB,
                length_dw: (size_of::<sys::DrmAmdgpuCsChunkIb>() / host_pm4::DWORD_BYTES) as u32,
                chunk_data: ptr::addr_of_mut!(*ib) as u64,
            })
            .collect();
        entries.push(sys::DrmAmdgpuCsChunk {
            chunk_id: sys::AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL,
            length_dw: SYNCOBJ_DWORDS as u32,
            chunk_data: ptr::addr_of_mut!(signal) as u64,
        });
        if !waits.is_empty() {
            entries.push(sys::DrmAmdgpuCsChunk {
                chunk_id: sys::AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT,
                length_dw: (SYNCOBJ_DWORDS * waits.len()) as u32,
                chunk_data: waits.as_mut_ptr() as u64,
            });
        }
        let list_handle = own_list.as_ref().map_or(list, |list| list.handle);
        let mut sequence = 0;
        let kernel = Instant::now();
        let result = unsafe {
            sys::amdgpu_cs_submit_raw2(
                self.session.device,
                self.context,
                list_handle,
                entries.len() as c_int,
                entries.as_mut_ptr(),
                &mut sequence,
            )
        };
        {
            let mut timings = self.session.queue_timings.borrow_mut();
            timings.kernel_nanos += kernel.elapsed().as_nanos();
            timings.submissions += 1;
        }
        if result != 0 {
            let message = format!("amdgpu_cs_submit_raw2: {}", os_error(result));
            self.session.poison(&message);
            // A failed submission quarantines the device, which then releases nothing.
            mem::forget(held);
            mem::forget(ibs);
            mem::forget(own_list);
            return Err(Error::new(ErrorKind::DeviceLost, message));
        }
        trace(|| {
            let ibs: Vec<String> = chunks.iter().map(|ib| format!("0x{:x}+0x{:x}", ib.va_start, ib.ib_bytes)).collect();
            format!("submit queue {} (ip {}) #{serial} (kernel sequence {sequence}), list {list_handle}, {} waits, IBs {}", self.id, self.ip_type, waits.len(), ibs.join(" "))
        });
        if let Some(start) = region {
            self.ring.commit(serial, start, at);
        }
        self.waits.clear();
        held.mark(self.kind, self.timeline, serial);
        self.in_flight.push_back(InFlight { serial, _ibs: ibs, _held: held, _list: own_list });
        self.submitted = serial;
        Ok(serial)
    }

    fn reset_state(&self) -> Result<DeviceState> {
        let mut flags = 0;
        status(unsafe { sys::amdgpu_cs_query_reset_state2(self.context, &mut flags) }, "amdgpu_cs_query_reset_state2")?;
        Ok(DeviceState::of(flags))
    }
}

pub struct Device {
    session: Rc<Session>,
    graphics: HwQueue,
    compute: Option<HwQueue>,
    compute_queues: BTreeMap<u8, HwQueue>,
    /// [`QueueKind::Driver`], once [`Device::open_driver_queue`] created it.
    driver: Option<HwQueue>,
    next_queue_id: u32,
    last_health_query: Instant,
}

impl Device {
    pub fn enumerate_adapters() -> Result<Vec<AdapterIdentity>> {
        RenderNodes::scan()?.map(|node| Session::initialize(node).map(|session| session.identity.clone())).collect()
    }

    /// Opens the first amdgpu render node, holds the guest window and creates the graphics queue.
    pub fn open() -> Result<Self> {
        let session = Rc::new(Session::initialize(RenderNodes::scan()?.first_amdgpu()?)?);
        if session.identity.gfx_rings & (1 << RING) == 0 {
            return Err(Error::unsupported(format!(
                "{}: amdgpu exposes no GFX ring {RING} to user space",
                session.identity.render_node
            )));
        }
        session.hold_guest_window()?;
        let graphics = HwQueue::create(&session, QueueKind::Graphics, 1)?;
        Ok(Self {
            session,
            graphics,
            compute: None,
            compute_queues: BTreeMap::new(),
            driver: None,
            next_queue_id: 2,
            last_health_query: Instant::now(),
        })
    }

    pub fn identity(&self) -> &AdapterIdentity {
        &self.session.identity
    }
    pub fn profile(&self) -> &str {
        &self.session.profile
    }
    /// The last serial queued on the graphics queue.
    pub fn submitted(&self) -> u64 {
        self.graphics.submitted
    }
    /// The last serial known complete on the graphics queue.
    pub fn completed(&self) -> u64 {
        self.graphics.completed
    }
    /// The last serial known complete on `queue` (0 for a queue that is not open).
    pub fn completed_on(&self, queue: QueueKind) -> u64 {
        self.queue(queue).map_or(0, |queue| queue.completed)
    }
    /// Asks the kernel how far `queue` has got, without retiring anything.
    pub fn sample_completed_on(&self, queue: QueueKind) -> Option<u64> {
        self.queue(queue).map(HwQueue::sample)
    }
    pub fn live_allocations(&self) -> usize {
        self.session.live_allocations.get()
    }
    pub fn is_faulted(&self) -> bool {
        self.session.poisoned.get()
    }

    /// What the kernel says about every context of the device.
    pub fn query_device_state(&self) -> DeviceState {
        self.queues().filter_map(|queue| queue.reset_state().ok()).fold(DeviceState::default(), DeviceState::merge)
    }

    /// The same query as [`Self::query_device_state`].
    pub fn device_state(&self) -> DeviceState {
        self.query_device_state()
    }

    /// Fails, and quarantines the device, once the kernel reset one of its contexts.
    pub fn check_async_health(&mut self) -> Result<()> {
        self.session.healthy()?;
        if self.last_health_query.elapsed() < Duration::from_millis(250) {
            return Ok(());
        }
        self.last_health_query = Instant::now();
        let state = self.query_device_state();
        if state.reset {
            let message = format!("asynchronous GPU execution failed: {state}");
            self.session.poison(&message);
            return Err(Error::new(ErrorKind::DeviceLost, message));
        }
        Ok(())
    }

    fn queues(&self) -> impl Iterator<Item = &HwQueue> {
        std::iter::once(&self.graphics).chain(&self.compute).chain(self.compute_queues.values()).chain(&self.driver)
    }

    fn queue(&self, queue: QueueKind) -> Option<&HwQueue> {
        match queue {
            QueueKind::Graphics => Some(&self.graphics),
            QueueKind::Compute => self.compute.as_ref(),
            QueueKind::ComputeQueue(index) => self.compute_queues.get(&index),
            QueueKind::Driver => self.driver.as_ref(),
            QueueKind::Keeper => None,
        }
    }

    fn hw_queue(&mut self, queue: QueueKind) -> Result<&mut HwQueue> {
        match queue {
            QueueKind::Graphics => Ok(&mut self.graphics),
            QueueKind::Compute => self.compute.as_mut().ok_or_else(|| Error::invalid("the compute queue is not open")),
            QueueKind::ComputeQueue(index) => {
                self.compute_queues.get_mut(&index).ok_or_else(|| Error::invalid("the guest compute queue is not open"))
            }
            QueueKind::Driver => self.driver.as_mut().ok_or_else(|| Error::invalid("the driver's queue is not open")),
            QueueKind::Keeper => Err(Error::unsupported("amdgpu needs no keeper queue")),
        }
    }

    fn new_queue(&mut self, kind: QueueKind) -> Result<HwQueue> {
        let id = self.next_queue_id;
        self.next_queue_id += 1;
        HwQueue::create(&self.session, kind, id)
    }

    /// Opens the first compute queue and returns its identifier.
    pub fn open_compute_queue(&mut self) -> Result<u32> {
        if let Some(queue) = &self.compute {
            return Ok(queue.id);
        }
        let queue = self.new_queue(QueueKind::Compute)?;
        let id = queue.id;
        self.compute = Some(queue);
        Ok(id)
    }

    pub fn open_guest_compute_queue(&mut self, index: u8) -> Result<u32> {
        if index == 0 {
            return self.open_compute_queue();
        }
        if index > MAX_GUEST_COMPUTE_QUEUE {
            return Err(Error::invalid("compute queue index exceeds the guest queue range"));
        }
        if let Some(queue) = self.compute_queues.get(&index) {
            return Ok(queue.id);
        }
        let queue = self.new_queue(QueueKind::ComputeQueue(index))?;
        let id = queue.id;
        self.compute_queues.insert(index, queue);
        Ok(id)
    }

    /// Whether the driver's queue is open with high priority (D158).
    pub fn driver_queue_is_high_priority(&self) -> bool {
        self.driver.as_ref().is_some_and(|queue| queue.high)
    }

    /// Opens [`QueueKind::Driver`], a compute queue of the driver's own, and returns its
    /// identifier. No title submission goes there.
    pub fn open_driver_queue(&mut self) -> Result<u32> {
        if let Some(queue) = &self.driver {
            return Ok(queue.id);
        }
        let queue = self.new_queue(QueueKind::Driver)?;
        let id = queue.id;
        self.driver = Some(queue);
        Ok(id)
    }

    pub fn allocate(&mut self, requested: usize) -> Result<Buffer> {
        self.allocate_kind(requested, MemoryKind::Data)
    }

    /// A buffer for shader code (every buffer is executable here).
    pub fn allocate_executable(&mut self, requested: usize) -> Result<Buffer> {
        self.allocate_kind(requested, MemoryKind::Code)
    }

    /// A buffer of `kind` above the guest window, mapped for the CPU; past GL2 when `kind` says so.
    pub fn allocate_kind(&mut self, requested: usize, kind: MemoryKind) -> Result<Buffer> {
        let allocation = Allocation::allocate(&self.session, requested, kind, None, 0, kind.bypasses_gl2())?;
        Ok(Buffer { allocation: Rc::new(allocation) })
    }

    /// The GPU virtual address range libdrm hands out buffers from (`amdgpu_gpu_va_range_general`).
    pub fn va_range(&self) -> Result<(u64, u64)> {
        let (mut start, mut end) = (0, 0);
        status(
            unsafe { sys::amdgpu_va_range_query(self.session.device, sys::AMDGPU_GPU_VA_RANGE_GENERAL, &mut start, &mut end) },
            "amdgpu_va_range_query",
        )?;
        Ok((start, end))
    }

    /// Host pages as a GPU buffer at their own address: the GPU reads and writes the `bytes` at
    /// `address` through the virtual address the CPU uses. The kernel wraps them as a userptr
    /// object that follows the CPU mapping (anonymous and shared-file pages alike) and walks all
    /// of its pages again for every submission that lists it (D157). The range must be page
    /// aligned and stay mapped while the buffer lives. `uncached` maps it past GL2, so a wait in
    /// an IB sees CPU writes while it polls.
    pub fn import_host(&mut self, address: *mut u8, bytes: usize, uncached: bool) -> Result<Buffer> {
        self.session.healthy()?;
        if bytes == 0 || (address as usize) % PAGE_BYTES != 0 || bytes % PAGE_BYTES != 0 {
            return Err(Error::invalid("host range is empty or not page aligned"));
        }
        let session = &self.session;
        let mut a = Allocation::new(session, Kind::Host, MemoryKind::Data, bytes, uncached);
        a.cpu = address;
        a.address = address as u64;
        let mut userptr = sys::DrmAmdgpuGemUserptr {
            addr: address as u64,
            size: bytes as u64,
            flags: sys::AMDGPU_GEM_USERPTR_VALIDATE | sys::AMDGPU_GEM_USERPTR_REGISTER,
            handle: 0,
        };
        session.ioctl(sys::DRM_IOCTL_AMDGPU_GEM_USERPTR, &mut userptr, "GEM_USERPTR")?;
        a.handle = userptr.handle;
        session.live_allocations.set(session.live_allocations.get() + 1);
        a.va_range = session.reserve_va(address as u64, bytes)?;
        let mut map = sys::DrmAmdgpuGemVa {
            handle: a.handle,
            pad: 0,
            operation: sys::AMDGPU_VA_OP_MAP,
            flags: a.vm_flags() as u32,
            va_address: address as u64,
            offset_in_bo: 0,
            map_size: bytes as u64,
        };
        session.ioctl(sys::DRM_IOCTL_AMDGPU_GEM_VA, &mut map, "GEM_VA(MAP at the host address)")?;
        a.mapped = true;
        Ok(Buffer { allocation: Rc::new(a) })
    }

    /// Memfd pages as one GPU buffer, through udmabuf: `bytes` of `memfd` from `offset` (page
    /// aligned; the memfd sealed with `F_SEAL_SHRINK` and not against writes). The CPU keeps
    /// mapping the memfd wherever and as often as it likes; the GPU maps any range of the buffer
    /// at any address with [`Buffer::map_range`], so every view can have the same address on both
    /// (D157). The pages stay pinned while the buffer lives. Name the buffer in every submission
    /// that touches one of its ranges: one list entry, whatever their number.
    pub fn import_memfd(&mut self, memfd: std::os::fd::RawFd, offset: u64, bytes: usize) -> Result<Buffer> {
        self.session.healthy()?;
        if bytes == 0 || offset % PAGE_BYTES as u64 != 0 || bytes % PAGE_BYTES != 0 {
            return Err(Error::invalid("memfd range is empty or not page aligned"));
        }
        let udmabuf = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/udmabuf")
            .map_err(|error| Error::new(ErrorKind::System, format!("/dev/udmabuf: {error}")))?;
        let mut create = sys::UdmabufCreate { memfd: memfd as u32, flags: sys::UDMABUF_FLAGS_CLOEXEC, offset, size: bytes as u64 };
        let dmabuf = unsafe { sys::drmIoctl(udmabuf.as_raw_fd(), sys::UDMABUF_CREATE, ptr::addr_of_mut!(create).cast()) };
        if dmabuf < 0 {
            return Err(Error::new(ErrorKind::System, format!("UDMABUF_CREATE: {}", io::Error::last_os_error())));
        }
        let imported = Allocation::import(&self.session, dmabuf, bytes);
        unsafe { sys::close(dmabuf) };
        Ok(Buffer { allocation: Rc::new(imported?) })
    }

    /// Memfd ranges as one GPU buffer through udmabuf (D157): the `runs` (offset, bytes) of `memfd`,
    /// in order, page aligned, so the buffer's bytes are the runs one after the other. As
    /// [`Self::import_memfd`] for a range, with any number of runs (udmabuf's `list_limit`, 1024 by
    /// default); AnyPS5's own Vulkan driver imports shared direct memory the same way.
    pub fn import_shared(&mut self, memfd: std::os::fd::RawFd, runs: &[(u64, u64)]) -> Result<Buffer> {
        self.session.healthy()?;
        let bytes: u64 = runs.iter().map(|&(_, bytes)| bytes).sum();
        if runs.is_empty() || runs.iter().any(|&(offset, bytes)| bytes == 0 || offset % PAGE_BYTES as u64 != 0 || bytes % PAGE_BYTES as u64 != 0) {
            return Err(Error::invalid("shared runs are empty or not whole pages"));
        }
        let udmabuf = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/udmabuf")
            .map_err(|error| Error::new(ErrorKind::System, format!("/dev/udmabuf: {error}")))?;
        let header = size_of::<sys::UdmabufCreateList>();
        let item = size_of::<sys::UdmabufCreateItem>();
        let mut storage = vec![0u64; (header + item * runs.len()).div_ceil(8)];
        let base = storage.as_mut_ptr().cast::<u8>();
        // SAFETY: `storage` holds the header and the items, 8-byte aligned.
        unsafe {
            base.cast::<sys::UdmabufCreateList>().write(sys::UdmabufCreateList { flags: sys::UDMABUF_FLAGS_CLOEXEC, count: runs.len() as u32 });
            for (index, &(offset, size)) in runs.iter().enumerate() {
                base.add(header + item * index)
                    .cast::<sys::UdmabufCreateItem>()
                    .write(sys::UdmabufCreateItem { memfd: memfd as u32, pad: 0, offset, size });
            }
        }
        let dmabuf = unsafe { sys::drmIoctl(udmabuf.as_raw_fd(), sys::UDMABUF_CREATE_LIST, base.cast()) };
        if dmabuf < 0 {
            return Err(Error::new(ErrorKind::System, format!("UDMABUF_CREATE_LIST ({} runs): {}", runs.len(), io::Error::last_os_error())));
        }
        let imported = Allocation::import(&self.session, dmabuf, bytes as usize);
        unsafe { sys::close(dmabuf) };
        Ok(Buffer { allocation: Rc::new(imported?) })
    }

    /// A presenter's display slot (D159): its dma-buf, imported and mapped for the GPU where
    /// libdrm places it. Every submission that writes the slot names it, so the kernel fences the
    /// slot's reservation and the compositor's reads wait for that write (implicit sync).
    pub fn import_dma_buf(&mut self, dmabuf: std::os::fd::BorrowedFd<'_>, bytes: usize) -> Result<Buffer> {
        self.session.healthy()?;
        let session = &self.session;
        let bytes = bytes.checked_next_multiple_of(PAGE_BYTES).filter(|&bytes| bytes != 0).ok_or_else(|| Error::invalid("a display slot of no bytes"))?;
        let mut a = Allocation::import(session, dmabuf.as_raw_fd(), bytes)?;
        a.memory = MemoryKind::Device;
        let (mut placed, mut range) = (0, ptr::null_mut());
        status(
            unsafe {
                sys::amdgpu_va_range_alloc(session.device, sys::AMDGPU_GPU_VA_RANGE_GENERAL, bytes as u64, BUFFER_ALIGNMENT as u64, 0, &mut placed, &mut range, 0)
            },
            "amdgpu_va_range_alloc(display slot)",
        )?;
        a.va_range = range;
        a.address = placed;
        session.map_gpu(a.bo, 0, bytes, placed, a.vm_flags())?;
        a.mapped = true;
        Ok(Buffer { allocation: Rc::new(a) })
    }

    /// Guest memory the GPU owns, at one address for the CPU and the GPU: a GTT buffer of this
    /// file's VM, valid for every submission without a buffer list entry, mapped for the CPU at
    /// `address` through the render node and for the GPU at the same address. More views come
    /// from [`Buffer::alias`]; a view of part of it cannot (D157). `uncached` maps the GPU side
    /// past GL2.
    pub fn allocate_guest(&mut self, address: *mut u8, bytes: usize, uncached: bool) -> Result<Buffer> {
        if bytes == 0 || (address as usize) % BUFFER_ALIGNMENT != 0 || bytes % BUFFER_ALIGNMENT != 0 {
            return Err(Error::invalid("guest range is empty or not 64 KiB aligned"));
        }
        let allocation = Allocation::allocate(&self.session, bytes, MemoryKind::Data, Some(address), address as u64, uncached)?;
        Ok(Buffer { allocation: Rc::new(allocation) })
    }

    /// What submitting cost since the last call.
    pub fn take_queue_timings(&self) -> QueueTimings {
        mem::take(&mut *self.session.queue_timings.borrow_mut())
    }

    /// VRAM (the carve-out) and GTT: what the kernel lets the process use, and what is in use.
    pub fn video_memory(&self) -> Result<VideoMemory> {
        let mut info = InfoBuffer::<96>::zeroed();
        status(
            unsafe { sys::amdgpu_query_info(self.session.device, sys::AMDGPU_INFO_MEMORY, 96, info.as_mut_ptr()) },
            "amdgpu_query_info(MEMORY)",
        )?;
        let at = |offset: usize| u64::from(info.u32_at(offset)) | u64::from(info.u32_at(offset + 4)) << 32;
        // Each heap: total, usable, usage, largest allocation; VRAM, CPU-visible VRAM, GTT.
        Ok(VideoMemory {
            local: SegmentUsage { budget: at(8), usage: at(16) },
            non_local: SegmentUsage { budget: at(64 + 8), usage: at(64 + 16) },
        })
    }

    /// An attribute ring above the guest window, with room to start on a 2 MiB boundary.
    pub fn allocate_attribute_ring(&mut self) -> Result<AttributeRing> {
        self.allocate_ge_rings(va::ATTRIBUTE_RING_BYTES as u32)
    }

    pub fn allocate_ge_rings(&mut self, bytes: u32) -> Result<AttributeRing> {
        let buffer = self.allocate_kind((u64::from(bytes) + va::ATTRIBUTE_RING_ALIGNMENT) as usize, MemoryKind::Device)?;
        let address = buffer.address().next_multiple_of(va::ATTRIBUTE_RING_ALIGNMENT);
        Ok(AttributeRing { buffer, address })
    }

    /// The oldest submission of the driver's queue still in flight.
    pub(crate) fn driver_front_serial(&self) -> Option<u64> {
        self.driver.as_ref()?.in_flight.front().map(|batch| batch.serial)
    }

    /// Keeps the owner of the eventfd that completions are reported to.
    pub(crate) fn retain_completion_event<T: Send + Sync + 'static>(&self, event: Arc<T>) {
        let mut retained = self.session.completion_event.borrow_mut();
        assert!(retained.is_none(), "one completion event per device");
        *retained = Some(event);
    }

    /// Has the kernel write the eventfd `event` once `queue` reaches `serial`, without waiting.
    pub(crate) fn notify_completion_on(&self, queue: QueueKind, serial: u64, event: usize) -> Result<()> {
        let queue = self.queue(queue).ok_or_else(|| Error::invalid("cannot notify completion on an unopened queue"))?;
        let mut notify = sys::DrmSyncobjEventfd { handle: queue.timeline, flags: 0, point: serial, fd: event as i32, pad: 0 };
        self.session.ioctl(sys::DRM_IOCTL_SYNCOBJ_EVENTFD, &mut notify, "SYNCOBJ_EVENTFD")
    }

    /// The next submission of `queue` waits, in the kernel's scheduler, for `fence` to reach
    /// `value`.
    pub fn queue_wait(&mut self, queue: QueueKind, fence: &impl QueueFence, value: u64) -> Result<()> {
        self.session.healthy()?;
        self.hw_queue(queue)?.waits.push((fence.sync_object(), value));
        Ok(())
    }

    /// `fence` reaches `value` once everything queued on `queue` so far has completed.
    pub fn queue_signal(&mut self, queue: QueueKind, fence: &impl QueueFence, value: u64) -> Result<()> {
        self.session.healthy()?;
        let target = fence.sync_object();
        let (timeline, submitted) = {
            let queue = self.hw_queue(queue)?;
            (queue.timeline, queue.submitted)
        };
        if submitted == 0 {
            let (handle, point) = (target, value);
            let mut signal = sys::DrmSyncobjTimelineArray {
                handles: ptr::addr_of!(handle) as u64,
                points: ptr::addr_of!(point) as u64,
                count_handles: 1,
                flags: 0,
            };
            return self.session.ioctl(sys::DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL, &mut signal, "SYNCOBJ_TIMELINE_SIGNAL");
        }
        let mut transfer = sys::DrmSyncobjTransfer {
            src_handle: timeline,
            dst_handle: target,
            src_point: submitted,
            dst_point: value,
            flags: 0,
            pad: 0,
        };
        self.session.ioctl(sys::DRM_IOCTL_SYNCOBJ_TRANSFER, &mut transfer, "SYNCOBJ_TRANSFER")
    }

    /// The next submission of `waiter` waits, in the kernel's scheduler, for submission `serial`
    /// of `producer`.
    pub fn wait_for_queue(&mut self, waiter: QueueKind, producer: QueueKind, serial: u64) -> Result<()> {
        self.session.healthy()?;
        let (timeline, submitted, completed) = {
            let producer = self.hw_queue(producer)?;
            (producer.timeline, producer.submitted, producer.completed)
        };
        if serial > submitted {
            return Err(Error::invalid(format!("submission {serial} was never queued")));
        }
        if serial > completed {
            self.hw_queue(waiter)?.waits.push((timeline, serial));
        }
        Ok(())
    }

    /// Nothing to keep warm on amdgpu: a graphics batch waiting in its IB does not keep the
    /// compute queues from running (D158).
    pub fn keep_warm(&mut self, _kind: QueueKind, _fed: Instant) -> Result<()> {
        Ok(())
    }

    /// See [`Self::keep_warm`].
    pub fn feed_warm(&mut self, _now: Instant) -> Result<()> {
        self.session.healthy()
    }

    /// No keeper runs on amdgpu (D158).
    pub fn keep_engine_active(&mut self, _program: ParkProgram) -> Result<()> {
        Ok(())
    }

    /// See [`Self::keep_engine_active`].
    pub fn end_parks(&self) {}

    /// Nothing to do on amdgpu: no paging fence stands between a mapping and the queues.
    pub fn defer_paging(&mut self) {}

    /// Nothing to wait for on amdgpu (see [`Self::defer_paging`]).
    pub fn settle_paging(&mut self) -> Result<()> {
        self.session.healthy()
    }

    /// Queues host-format PM4 as one IB on the graphics queue without waiting and returns its
    /// serial for [`Self::wait`].
    pub fn submit_host(&mut self, words: &[u32], targets: &[&Buffer]) -> Result<u64> {
        self.queue_host(words, targets, SubmitLayout::Single)
    }

    /// [`Self::submit_host`] with a layout.
    pub fn queue_host(&mut self, words: &[u32], targets: &[&Buffer], layout: SubmitLayout) -> Result<u64> {
        self.queue_host_on(QueueKind::Graphics, words, targets, layout)
    }

    /// Queues host-format PM4 on `queue` without waiting and returns its serial. The targets stay
    /// held until the submission retires.
    pub fn queue_host_on(&mut self, queue: QueueKind, words: &[u32], targets: &[&Buffer], layout: SubmitLayout) -> Result<u64> {
        self.session.healthy()?;
        if layout != SubmitLayout::Single {
            return Err(Error::unsupported("chained host streams are not implemented on amdgpu"));
        }
        let image = host_pm4::pad(words)?;
        let held = self.hold(targets)?;
        let list = BoList::of(&self.session, held.iter())?;
        self.hw_queue(queue)?.submit_images(&[], &[image], Held::Listed(held), 0, list)
    }

    /// Queues IBs already written, each a multiple of 8 dwords, on `queue` without waiting and
    /// returns the submission's serial. `targets` are what they use besides the IBs.
    pub fn queue_images(&mut self, queue: QueueKind, images: &[Vec<u32>], targets: &Rc<TargetSet>) -> Result<u64> {
        self.queue_images_after(queue, &[], images, targets)
    }

    /// [`Self::queue_images`] after the state-restore IB `preamble`.
    pub fn queue_images_after(&mut self, queue: QueueKind, preamble: &[u32], images: &[Vec<u32>], targets: &Rc<TargetSet>) -> Result<u64> {
        self.queue_images_after_with_extra(queue, preamble, images, targets, &[])
    }

    /// A shared target set plus buffers only this submission uses.
    pub fn queue_images_after_with_extra(
        &mut self,
        queue: QueueKind,
        preamble: &[u32],
        images: &[Vec<u32>],
        targets: &Rc<TargetSet>,
        extra: &[&Buffer],
    ) -> Result<u64> {
        self.session.healthy()?;
        if !Rc::ptr_eq(&self.session, &targets.session) {
            return Err(Error::invalid("submission targets belong to another device"));
        }
        let extra = self.hold(extra)?;
        let own_list = if extra.iter().any(|a| a.listed()) {
            BoList::of(&self.session, targets.members.iter().chain(&extra))?
        } else {
            None
        };
        // The set's own list lives as long as the set, which the submission holds.
        let shared = targets.list.as_ref().map_or(0, |list| list.handle);
        let set = targets.clone();
        self.hw_queue(queue)?.submit_images(preamble, images, Held::Shared { set, extra }, shared, own_list)
    }

    /// Holds `targets` as one set a run of submissions shares ([`Self::queue_images`]).
    pub fn share_targets(&self, targets: &[&Buffer]) -> Result<Rc<TargetSet>> {
        let members = self.hold(targets)?;
        let list = BoList::of(&self.session, members.iter())?;
        let set = Rc::new(TargetSet { session: self.session.clone(), members, list, uses: QueueUses::default() });
        let weak = Rc::downgrade(&set);
        for member in &set.members {
            member.join(&weak);
        }
        Ok(set)
    }

    pub fn can_queue_host_on(&mut self, queue: QueueKind) -> bool {
        self.hw_queue(queue).is_ok_and(|queue| {
            queue.poll();
            queue.in_flight.len() < MAX_IN_FLIGHT
        })
    }

    /// Waits until graphics submission `serial` has completed, then releases what finished
    /// submissions held.
    pub fn wait(&mut self, serial: u64) -> Result<()> {
        self.graphics.wait(serial)
    }

    /// [`Self::wait`] for a submission on any queue.
    pub fn wait_on(&mut self, queue: QueueKind, serial: u64) -> Result<()> {
        self.hw_queue(queue)?.wait(serial)
    }

    /// Waits until every queue is idle.
    pub fn wait_idle(&mut self) -> Result<()> {
        let serial = self.graphics.submitted;
        self.graphics.wait(serial)?;
        for queue in self.compute.iter_mut().chain(self.compute_queues.values_mut()).chain(&mut self.driver) {
            let serial = queue.submitted;
            queue.wait(serial)?;
        }
        Ok(())
    }

    /// True when every queue had completed its submissions at the last [`Self::poll`].
    pub fn is_idle(&self) -> bool {
        self.queues().all(|queue| queue.completed >= queue.submitted)
    }

    /// Retires every submission the kernel shows complete and returns the graphics queue's
    /// completed serial. Never blocks.
    pub fn poll(&mut self) -> u64 {
        for queue in self.compute.iter_mut().chain(self.compute_queues.values_mut()).chain(&mut self.driver) {
            queue.poll();
        }
        self.graphics.poll()
    }

    fn hold(&self, targets: &[&Buffer]) -> Result<Vec<Rc<Allocation>>> {
        targets
            .iter()
            .map(|target| {
                if Rc::ptr_eq(&self.session, &target.allocation.session) {
                    Ok(target.allocation.clone())
                } else {
                    Err(Error::invalid("submission target belongs to another device"))
                }
            })
            .collect()
    }
}
