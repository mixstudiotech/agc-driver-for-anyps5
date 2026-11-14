//! Raw libdrm and libdrm_amdgpu declarations. Struct layouts are the x86_64 Linux ABI of
//! `xf86drm.h` and `libdrm/amdgpu.h`; libdrm_amdgpu handles are opaque pointers.

use std::ffi::{c_char, c_int, c_uint, c_ulong, c_void};

pub type AmdgpuDeviceHandle = *mut c_void;
pub type AmdgpuContextHandle = *mut c_void;
pub type AmdgpuBoHandle = *mut c_void;
pub type AmdgpuVaHandle = *mut c_void;

pub const AMDGPU_INFO_DEV_INFO: c_uint = 0x16;
pub const AMDGPU_HW_IP_GFX: c_uint = 0;
pub const AMDGPU_HW_IP_COMPUTE: c_uint = 1;
/// `AMDGPU_CTX_QUERY2_FLAGS_*`: the context saw a GPU reset, VRAM was lost, the context caused it.
pub const AMDGPU_CTX_QUERY2_FLAGS_RESET: u64 = 1 << 0;
pub const AMDGPU_CTX_QUERY2_FLAGS_VRAMLOST: u64 = 1 << 1;
pub const AMDGPU_CTX_QUERY2_FLAGS_GUILTY: u64 = 1 << 2;
/// `AMDGPU_CTX_PRIORITY_HIGH`: compute contexts of this priority run on the high-priority ring,
/// `compute_ring[0]` (`amdgpu_gfx_is_high_priority_compute_queue`).
pub const AMDGPU_CTX_PRIORITY_HIGH: u32 = 512;
pub const AMDGPU_GEM_DOMAIN_GTT: u32 = 0x2;
pub const AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED: u64 = 1 << 0;
/// `amdgpu_gpu_va_range_general`; the C enum is passed as a 32-bit integer.
pub const AMDGPU_GPU_VA_RANGE_GENERAL: u32 = 0;
pub const AMDGPU_VM_PAGE_READABLE: u64 = 1 << 1;
pub const AMDGPU_VM_PAGE_WRITEABLE: u64 = 1 << 2;
pub const AMDGPU_VM_PAGE_EXECUTABLE: u64 = 1 << 3;
/// `AMDGPU_VM_MTYPE_UC`: GPU accesses bypass GL2 (gfx11 `gmc_v11_0_map_mtype`).
pub const AMDGPU_VM_MTYPE_UC: u64 = 4 << 5;
pub const AMDGPU_VA_OP_MAP: u32 = 1;
pub const AMDGPU_VA_OP_UNMAP: u32 = 2;
/// Unmaps whatever is mapped in a range.
pub const AMDGPU_VA_OP_CLEAR: u32 = 3;
/// Unmaps whatever overlaps a range, then maps: no page of the range is ever left unmapped.
pub const AMDGPU_VA_OP_REPLACE: u32 = 4;
/// A PRT mapping (no buffer): its pages read zero and drop writes, the PTEs [T=1, V=0].
pub const AMDGPU_VM_PAGE_PRT: u64 = 1 << 4;
pub const AMDGPU_VM_MTYPE_NC: u64 = 1 << 5;
pub const AMDGPU_VM_MTYPE_CC: u64 = 3 << 5;
/// `amdgpu_bo_handle_type_kms`: the GEM handle of the render node's file.
pub const AMDGPU_BO_HANDLE_TYPE_KMS: u32 = 1;
pub const AMDGPU_CHUNK_ID_IB: u32 = 0x01;
pub const AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_WAIT: u32 = 0x08;
pub const AMDGPU_CHUNK_ID_SYNCOBJ_TIMELINE_SIGNAL: u32 = 0x09;
/// The buffer list of one submission, passed with it (`struct drm_amdgpu_bo_list_in`), as PAL
/// passes it unless the kernel is too old.
pub const AMDGPU_CHUNK_ID_BO_HANDLES: u32 = 0x06;
/// `AMDGPU_INFO_MEMORY`: `struct drm_amdgpu_memory_info`, three `struct drm_amdgpu_heap_info`
/// (VRAM, CPU-visible VRAM, GTT) of four u64 each: total, usable, usage, largest allocation.
pub const AMDGPU_INFO_MEMORY: c_uint = 0x19;
/// `DRM_IOWR(0xBF, struct drm_syncobj_create)`.
pub const DRM_IOCTL_SYNCOBJ_CREATE: c_ulong = 0xC008_64BF;
/// `DRM_IOWR(0xC0, struct drm_syncobj_destroy)`.
pub const DRM_IOCTL_SYNCOBJ_DESTROY: c_ulong = 0xC008_64C0;
/// `DRM_IOWR(0xCA, struct drm_syncobj_timeline_wait)` in its first, 40-byte form.
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: c_ulong = 0xC028_64CA;
/// `DRM_IOWR(0xCB, struct drm_syncobj_timeline_array)`.
pub const DRM_IOCTL_SYNCOBJ_QUERY: c_ulong = 0xC018_64CB;
/// `DRM_IOWR(0xCC, struct drm_syncobj_transfer)`.
pub const DRM_IOCTL_SYNCOBJ_TRANSFER: c_ulong = 0xC020_64CC;
/// `DRM_IOWR(0xCD, struct drm_syncobj_timeline_array)`.
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL: c_ulong = 0xC018_64CD;
/// `DRM_IOWR(0xCF, struct drm_syncobj_eventfd)` (Linux 6.6+).
pub const DRM_IOCTL_SYNCOBJ_EVENTFD: c_ulong = 0xC018_64CF;
/// Wait for a fence to be submitted to the point, not only for it to signal.
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;
pub const CLOCK_MONOTONIC: c_int = 1;
pub const AMDGPU_GEM_USERPTR_VALIDATE: u32 = 1 << 2;
pub const AMDGPU_GEM_USERPTR_REGISTER: u32 = 1 << 3;
/// `DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDGPU_GEM_USERPTR, struct drm_amdgpu_gem_userptr)`.
pub const DRM_IOCTL_AMDGPU_GEM_USERPTR: c_ulong = 0xC018_6451;
/// `DRM_IOW(DRM_COMMAND_BASE + DRM_AMDGPU_GEM_VA, struct drm_amdgpu_gem_va)` in its first, 40-byte
/// form; the kernel zero-fills the fields later releases appended.
pub const DRM_IOCTL_AMDGPU_GEM_VA: c_ulong = 0x4028_6448;
/// `DRM_IOW(0x09, struct drm_gem_close)`.
pub const DRM_IOCTL_GEM_CLOSE: c_ulong = 0x4008_6409;
/// `AMDGPU_GEM_CREATE_VM_ALWAYS_VALID`: the buffer belongs to the file's VM and is valid for
/// every submission without a buffer list entry.
pub const AMDGPU_GEM_CREATE_VM_ALWAYS_VALID: u64 = 1 << 6;
/// `DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDGPU_GEM_MMAP, union drm_amdgpu_gem_mmap)`: in, the
/// handle in the low 32 bits; out, the buffer's offset for `mmap` on the render node.
pub const DRM_IOCTL_AMDGPU_GEM_MMAP: c_ulong = 0xC008_6441;
pub const PROT_READ: c_int = 0x1;
pub const PROT_WRITE: c_int = 0x2;
pub const MAP_SHARED: c_int = 0x01;
pub const MAP_FIXED_NOREPLACE: c_int = 0x10_0000;
/// `amdgpu_bo_handle_type_dma_buf_fd`.
pub const AMDGPU_BO_HANDLE_TYPE_DMA_BUF_FD: u32 = 2;
/// `_IOW('u', 0x42, struct udmabuf_create)` on `/dev/udmabuf`: a dma-buf of memfd pages (the
/// memfd sealed against shrinking).
pub const UDMABUF_CREATE: c_ulong = 0x4018_7542;
/// `_IOW('u', 0x43, struct udmabuf_create_list)`: one dma-buf of several memfd ranges, in order.
pub const UDMABUF_CREATE_LIST: c_ulong = 0x4008_7543;
pub const UDMABUF_FLAGS_CLOEXEC: u32 = 0x01;

// Field offsets in `struct drm_amdgpu_info_device` and `struct drm_amdgpu_info_hw_ip`. Both
// structs grow across kernel and libdrm releases, so they are read into oversized buffers and only
// these fixed prefixes are parsed.
pub const DEV_INFO_DEVICE_ID: usize = 0;
pub const DEV_INFO_CHIP_REV: usize = 4;
pub const DEV_INFO_EXTERNAL_REV: usize = 8;
pub const DEV_INFO_PCI_REV: usize = 12;
pub const DEV_INFO_FAMILY: usize = 16;
pub const HW_IP_VERSION_MAJOR: usize = 0;
pub const HW_IP_VERSION_MINOR: usize = 4;
pub const HW_IP_IB_START_ALIGNMENT: usize = 16;
pub const HW_IP_IB_SIZE_ALIGNMENT: usize = 20;
pub const HW_IP_AVAILABLE_RINGS: usize = 24;
/// `ip_discovery_version`: the IP's full version, `IP_VERSION(major, minor, revision)`; the
/// major/minor fields above are the IP block's (11.0 for every gfx11 part).
pub const HW_IP_DISCOVERY_VERSION: usize = 28;

#[repr(C)]
pub struct DrmVersion {
    pub version_major: c_int,
    pub version_minor: c_int,
    pub version_patchlevel: c_int,
    pub name_len: c_int,
    pub name: *mut c_char,
    pub date_len: c_int,
    pub date: *mut c_char,
    pub desc_len: c_int,
    pub desc: *mut c_char,
}

#[repr(C)]
pub struct AmdgpuBoAllocRequest {
    pub alloc_size: u64,
    pub phys_alignment: u64,
    pub preferred_heap: u32,
    pub flags: u64,
}

#[repr(C)]
pub struct DrmAmdgpuGemUserptr {
    pub addr: u64,
    pub size: u64,
    pub flags: u32,
    pub handle: u32,
}

#[repr(C)]
pub struct DrmAmdgpuGemVa {
    pub handle: u32,
    pub pad: u32,
    pub operation: u32,
    pub flags: u32,
    pub va_address: u64,
    pub offset_in_bo: u64,
    pub map_size: u64,
}

#[repr(C)]
pub struct DrmAmdgpuCsChunkSyncobj {
    pub handle: u32,
    pub flags: u32,
    pub point: u64,
}

#[repr(C)]
pub struct DrmSyncobjCreate {
    pub handle: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct DrmSyncobjTimelineWait {
    pub handles: u64,
    pub points: u64,
    /// Absolute, on CLOCK_MONOTONIC.
    pub timeout_nsec: i64,
    pub count_handles: u32,
    pub flags: u32,
    pub first_signaled: u32,
    pub pad: u32,
}

#[repr(C)]
pub struct DrmSyncobjTimelineArray {
    pub handles: u64,
    pub points: u64,
    pub count_handles: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct DrmSyncobjTransfer {
    pub src_handle: u32,
    pub dst_handle: u32,
    pub src_point: u64,
    pub dst_point: u64,
    pub flags: u32,
    pub pad: u32,
}

#[repr(C)]
pub struct DrmSyncobjEventfd {
    pub handle: u32,
    pub flags: u32,
    pub point: u64,
    pub fd: i32,
    pub pad: u32,
}

#[repr(C)]
pub struct Timespec {
    pub tv_sec: i64,
    pub tv_nsec: i64,
}

#[repr(C)]
pub struct DrmAmdgpuBoListIn {
    pub operation: u32,
    pub list_handle: u32,
    pub bo_number: u32,
    pub bo_info_size: u32,
    pub bo_info_ptr: u64,
}

/// The header of `struct udmabuf_create_list`; `count` items of [`UdmabufCreateItem`] follow it.
#[repr(C)]
pub struct UdmabufCreateList {
    pub flags: u32,
    pub count: u32,
}

#[repr(C)]
pub struct UdmabufCreateItem {
    pub memfd: u32,
    pub pad: u32,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
pub struct UdmabufCreate {
    pub memfd: u32,
    pub flags: u32,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
pub struct AmdgpuBoImportResult {
    pub buf_handle: AmdgpuBoHandle,
    pub alloc_size: u64,
}

#[repr(C)]
pub struct DrmGemClose {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
pub struct DrmAmdgpuBoListEntry {
    pub bo_handle: u32,
    pub bo_priority: u32,
}

#[repr(C)]
pub struct DrmAmdgpuCsChunk {
    pub chunk_id: u32,
    pub length_dw: u32,
    pub chunk_data: u64,
}

#[repr(C)]
pub struct DrmAmdgpuCsChunkIb {
    pub pad: u32,
    pub flags: u32,
    pub va_start: u64,
    pub ib_bytes: u32,
    pub ip_type: u32,
    pub ip_instance: u32,
    pub ring: u32,
}

unsafe extern "C" {
    pub fn mmap(address: *mut c_void, length: usize, protection: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    pub fn munmap(address: *mut c_void, length: usize) -> c_int;
    pub fn close(fd: c_int) -> c_int;
    pub fn clock_gettime(clock: c_int, time: *mut Timespec) -> c_int;
}

#[link(name = "drm")]
unsafe extern "C" {
    pub fn drmGetVersion(fd: c_int) -> *mut DrmVersion;
    pub fn drmFreeVersion(version: *mut DrmVersion);
    /// Restarts on EINTR/EAGAIN; returns -1 with `errno` set on failure.
    pub fn drmIoctl(fd: c_int, request: c_ulong, arg: *mut c_void) -> c_int;
}

#[link(name = "drm_amdgpu")]
unsafe extern "C" {
    pub fn amdgpu_device_initialize(
        fd: c_int,
        major_version: *mut u32,
        minor_version: *mut u32,
        device_handle: *mut AmdgpuDeviceHandle,
    ) -> c_int;
    pub fn amdgpu_device_deinitialize(device_handle: AmdgpuDeviceHandle) -> c_int;
    pub fn amdgpu_query_info(
        dev: AmdgpuDeviceHandle,
        info_id: c_uint,
        size: c_uint,
        value: *mut c_void,
    ) -> c_int;
    /// `info` points to a `struct drm_amdgpu_info_hw_ip`.
    pub fn amdgpu_query_hw_ip_info(
        dev: AmdgpuDeviceHandle,
        ip_type: c_uint,
        ip_instance: c_uint,
        info: *mut c_void,
    ) -> c_int;
    pub fn amdgpu_bo_alloc(
        dev: AmdgpuDeviceHandle,
        alloc_buffer: *mut AmdgpuBoAllocRequest,
        buf_handle: *mut AmdgpuBoHandle,
    ) -> c_int;
    pub fn amdgpu_bo_free(buf_handle: AmdgpuBoHandle) -> c_int;
    pub fn amdgpu_bo_cpu_map(buf_handle: AmdgpuBoHandle, cpu: *mut *mut c_void) -> c_int;
    pub fn amdgpu_bo_cpu_unmap(buf_handle: AmdgpuBoHandle) -> c_int;
    pub fn amdgpu_va_range_alloc(
        dev: AmdgpuDeviceHandle,
        va_range_type: u32,
        size: u64,
        va_base_alignment: u64,
        va_base_required: u64,
        va_base_allocated: *mut u64,
        va_range_handle: *mut AmdgpuVaHandle,
        flags: u64,
    ) -> c_int;
    pub fn amdgpu_va_range_free(va_range_handle: AmdgpuVaHandle) -> c_int;
    pub fn amdgpu_bo_va_op_raw(
        dev: AmdgpuDeviceHandle,
        bo: AmdgpuBoHandle,
        offset: u64,
        size: u64,
        addr: u64,
        flags: u64,
        ops: u32,
    ) -> c_int;
    pub fn amdgpu_cs_ctx_create(
        dev: AmdgpuDeviceHandle,
        context: *mut AmdgpuContextHandle,
    ) -> c_int;
    pub fn amdgpu_cs_ctx_free(context: AmdgpuContextHandle) -> c_int;
    pub fn amdgpu_bo_export(buf_handle: AmdgpuBoHandle, kind: u32, shared_handle: *mut u32) -> c_int;
    pub fn amdgpu_bo_import(
        dev: AmdgpuDeviceHandle,
        kind: u32,
        shared_handle: u32,
        output: *mut AmdgpuBoImportResult,
    ) -> c_int;
    pub fn amdgpu_va_range_query(dev: AmdgpuDeviceHandle, kind: u32, start: *mut u64, end: *mut u64) -> c_int;
    pub fn amdgpu_bo_list_create_raw(
        dev: AmdgpuDeviceHandle,
        number_of_buffers: u32,
        buffers: *mut DrmAmdgpuBoListEntry,
        result: *mut u32,
    ) -> c_int;
    pub fn amdgpu_bo_list_destroy_raw(dev: AmdgpuDeviceHandle, bo_list: u32) -> c_int;
    /// `priority` is `AMDGPU_CTX_PRIORITY_*`; above normal it needs CAP_SYS_NICE (or DRM master).
    pub fn amdgpu_cs_ctx_create2(dev: AmdgpuDeviceHandle, priority: u32, context: *mut AmdgpuContextHandle) -> c_int;
    /// `flags` gets `AMDGPU_CTX_QUERY2_FLAGS_*`.
    pub fn amdgpu_cs_query_reset_state2(context: AmdgpuContextHandle, flags: *mut u64) -> c_int;
    pub fn amdgpu_cs_submit_raw2(
        dev: AmdgpuDeviceHandle,
        context: AmdgpuContextHandle,
        bo_list_handle: u32,
        num_chunks: c_int,
        chunks: *mut DrmAmdgpuCsChunk,
        seq_no: *mut u64,
    ) -> c_int;
}
