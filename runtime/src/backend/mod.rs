pub mod guest_layout;
pub mod host_pm4;

#[cfg(all(feature = "wddm", target_os = "windows"))]
pub mod wddm;

#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
pub mod libdrm_amdgpu;

/// The backend of this build, under one name for code and tests that run on either.
#[cfg(all(feature = "wddm", target_os = "windows"))]
pub use wddm as platform;
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
pub use libdrm_amdgpu as platform;

/// Which hardware queue a submission runs on.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QueueKind {
    Graphics,
    Compute,
    ComputeQueue(u8),
    /// The driver's own compute queue: work no title queue owns, such as converting surfaces
    /// into the mirror window, ordered against title submissions by OS-level waits.
    Driver,
    /// The queue that keeps the compute engine active (D135): it runs parks and nothing else.
    Keeper,
}

impl From<crate::residency::Queue> for QueueKind {
    fn from(queue: crate::residency::Queue) -> Self {
        use crate::residency::Queue;
        match queue {
            Queue::Graphics => Self::Graphics,
            Queue::Compute => Self::Compute,
            Queue::ComputeQueue(index) => Self::ComputeQueue(index),
        }
    }
}

/// Guest compute queues beyond the first take indices 1 to [`MAX_GUEST_COMPUTE_QUEUE`].
pub const MAX_GUEST_COMPUTE_QUEUE: u8 = 56;

/// How a host stream is laid out in IBs (FINAL-REPORT §6, Milestone 1: one IB first, then a
/// multi-entry submission with a 0xC-flagged state block, then chained IBs).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubmitLayout {
    /// One IB.
    Single,
    /// IBs of at most `max_dwords` each, linked by INDIRECT_BUFFER CHAIN packets; only the
    /// first is listed in the submission.
    Chained { max_dwords: usize },
}

/// What a buffer is for. The transport derives the buffer's GPU cache policy and protection from
/// it (FINAL-REPORT §2-A P1: per-buffer cache policy instead of GL2-uncached everywhere).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryKind {
    /// Shader code: GPU-executable and GL2-cached.
    Code,
    /// CPU-written data the GPU reads, such as vertices, descriptors and constants: GL2-cached.
    Data,
    /// GPU working memory the CPU does not read back, such as rings and render targets:
    /// GL2-cached.
    Device,
    /// Memory the CPU reads back or polls, such as readback targets, fences and labels: GL2
    /// bypass, so GPU writes reach memory without a cache writeback.
    Readback,
    /// Command buffers: GL2 bypass, so CPU writes reach the command processor without a flush.
    Commands,
}

impl MemoryKind {
    pub fn is_executable(self) -> bool {
        self == MemoryKind::Code
    }

    pub fn bypasses_gl2(self) -> bool {
        matches!(self, MemoryKind::Readback | MemoryKind::Commands)
    }
}

/// GPU virtual address layout of the host device (FINAL-REPORT §1, "GPU VA layout").
pub mod va {
    /// Guest addresses: the same VA range as AnyPS5's guest arena.
    pub const GUEST_BASE: u64 = 0x0000_0001_0000;
    pub const GUEST_END: u64 = 0x00fc_0000_0000;
    /// GPU VA below this is already taken in our process when the device opens: dxgkrnl and the
    /// KMD map the device's fences (the graphics queue's progress fence at 0x11040) and their
    /// own allocations there. On mix (driver 32.0.32015.7029) `[base, GUEST_END)` cannot be
    /// reserved for any base up to 0x35ff_0000 and can from 0x3600_0000.
    pub const OS_LOW_END: u64 = 0x0000_3600_0000;
    /// The reserved guest window starts here: well above the OS range, and where AnyPS5 places
    /// guest memory mapped without an address (GuestArena's DefaultAllocationStart). Guest
    /// memory below it is never same-VA on the GPU.
    pub const GUEST_WINDOW_BASE: u64 = 0x0002_0000_0000;
    /// Read-only guest data below the same-VA window is addressed through this separate window.
    /// Reserve it before allocating runtime memory, whose allocator starts at 2 TiB.
    pub const LOW_GUEST_OFFSET: u64 = 0x0300_0000_0000;
    /// Same-VA imports never cross a boundary of this size in guest address space, so a guest
    /// unmap or remap only touches the imports of the windows it covers.
    pub const IMPORT_WINDOW_BYTES: u64 = 8 << 20;
    /// The guest page size (PS5_PAGE_SIZE): imports start and end on guest pages.
    pub const GUEST_PAGE_BYTES: u64 = 16 << 10;
    /// The mirror window: every guest import is mapped a second time at guest VA + 2^40,
    /// where tiled surfaces are addressed in the host's layout. A page the driver converts into
    /// maps driver memory there instead.
    pub const HOST_COPY_OFFSET: u64 = 1 << 40;
    pub const HOST_COPY_BASE: u64 = 0x0100_0000_0000;
    pub const HOST_COPY_END: u64 = 0x0200_0000_0000;
    /// The mirror's offset from guest addresses: [`HOST_COPY_OFFSET`].
    pub const MIRROR_OFFSET: u64 = HOST_COPY_OFFSET;
    /// The granule in which a mirror page maps the guest alias or driver memory: the GPU page.
    pub const MIRROR_PAGE_BYTES: u64 = 4096;
    /// Runtime-owned memory: IBs, translated code, rings, readback and interchange buffers.
    pub const RUNTIME_BASE: u64 = 0x0200_0000_0000;
    /// The last GPU VA the KMD hands out on the verified profile (the driver-private va_end).
    pub const VA_END: u64 = 0x7fff_ffff_ffff;
    /// The attribute ring: 2 shader engines x 1408 KiB, on a 2 MiB boundary (FINAL-REPORT §2-A).
    pub const ATTRIBUTE_RING_BYTES: u64 = 2 * 1408 * 1024;
    pub const ATTRIBUTE_RING_ALIGNMENT: u64 = 2 << 20;

    // The windows are ordered, the host copy of every guest address lands in its window, and
    // everything fits under the KMD's va_end.
    const _: () = assert!(GUEST_BASE < GUEST_END && GUEST_END <= HOST_COPY_BASE);
    const _: () = assert!(GUEST_BASE < OS_LOW_END && OS_LOW_END < GUEST_WINDOW_BASE);
    const _: () = assert!(GUEST_WINDOW_BASE < GUEST_END);
    const _: () = assert!(GUEST_WINDOW_BASE % IMPORT_WINDOW_BYTES == 0);
    const _: () = assert!(GUEST_END % IMPORT_WINDOW_BYTES == 0);
    const _: () = assert!(IMPORT_WINDOW_BYTES % GUEST_PAGE_BYTES == 0);
    const _: () = assert!(HOST_COPY_BASE <= GUEST_BASE + HOST_COPY_OFFSET);
    const _: () = assert!(GUEST_END + HOST_COPY_OFFSET <= HOST_COPY_END);
    const _: () = assert!(HOST_COPY_END <= RUNTIME_BASE && RUNTIME_BASE < VA_END);

    /// The last usable GPU VA for a KMD reporting `virtual_address_bits` (0 when unknown), never
    /// above the profile's va_end.
    pub fn va_end(virtual_address_bits: u32) -> u64 {
        match virtual_address_bits {
            1..=63 => ((1u64 << virtual_address_bits) - 1).min(VA_END),
            _ => VA_END,
        }
    }

    /// The mirror address of guest address `guest`.
    pub const fn mirror(guest: u64) -> u64 {
        guest + MIRROR_OFFSET
    }

    const _: () = assert!(MIRROR_OFFSET % MIRROR_PAGE_BYTES == 0 && GUEST_PAGE_BYTES % MIRROR_PAGE_BYTES == 0);
}
