mod diagnostics;
mod topology;
pub use topology::GpuTopology;
mod fence;
mod guest;
mod interop;
mod private;
mod sparse;

pub use self::diagnostics::{DeviceState, ExecutionState, PageFault};
pub use self::guest::{GuestWindow, ReadOnlyWindow, GUEST_PAGE_BYTES, IMPORT_WINDOW_BYTES};
pub use self::interop::{OpenedFence, QueueFence, SharedFence, SharedResourceData};
pub use self::private::SharedRecords;
pub use super::MemoryKind;
pub use crate::residency::ImportCache;

use self::{
    fence::{KmtFenceWait, MonitoredFence},
    private::{AmdPrivateAbi, CachePolicy, IbEntry},
};
use crate::{
    backend::{
        host_pm4,
        va,
    },
    Error, ErrorKind, Result,
};
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    mem::size_of,
    ops::Range,
    ptr,
    rc::{Rc, Weak},
    sync::{Arc, atomic::{fence, Ordering}},
    time::{Duration, Instant},
};
use windows_sys::{Wdk::Graphics::Direct3D::*, Win32::Foundation::LUID};

/// D3DDDIGPUVIRTUALADDRESS_RESERVATION_TYPE (d3dukmdt.h): unmapped addresses fault, or read zero.
const D3DDDIGPUVA_RESERVE_NO_ACCESS: i32 = 0;
const D3DDDIGPUVA_RESERVE_ZERO: i32 = 1;

// Public flags: Windows SDK d3dukmdt.h / d3dkmthk.h.
const CONTEXT_HW_QUEUE_SUPPORTED: u32 = 0x10;
/// D3DDDI_CREATEHWQUEUEFLAGS.DisableGpuTimeout: the OS does not treat the queue's work as hung
/// for running past the GPU timeout (TdrDelay, 2 s by default).
const HW_QUEUE_DISABLE_GPU_TIMEOUT: u32 = 0x01;
const CREATE_ALLOCATION_RESOURCE: u32 = 0x01;
const CREATE_ALLOCATION_NON_SECURE: u32 = 0x04;
const GPU_VA_ALLOW_WRITE: u64 = 0x01;
// D3DDDIGPUVIRTUALADDRESS_PROTECTION_TYPE.Execute: required for shader instruction fetch.
const GPU_VA_ALLOW_EXECUTE: u64 = 0x02;
// D3DDDI_MAKERESIDENT_FLAGS.MustSucceed: residency may not fail for budget reasons.
const MAKE_RESIDENT_MUST_SUCCEED: u32 = 0x02;
const GPU_PAGE_BYTES: usize = 4096;
const ADAPTER_NODE_LIMIT: u32 = 256;
const FENCE_TIMEOUT: Duration = Duration::from_secs(5);
/// A paging operation: the OS pins and zeroes what a first import of several GiB needs, for far
/// longer than a GPU fence takes. radv waits for VM updates without a limit; a hung GPU is
/// caught by the queues' own wait.
const PAGING_TIMEOUT: Duration = Duration::from_secs(60);
/// Submissions that may be in flight on a queue before a new one first waits for the oldest.
const MAX_IN_FLIGHT: usize = 64;
/// Retired IBs a queue keeps for reuse; any beyond this are released.
const MAX_POOLED_IBS: usize = 256;
/// What a chained IB needs after its commands: worst-case NOP padding plus the CHAIN packet.
const CHAIN_OVERHEAD_DWORDS: usize = host_pm4::IB_ALIGNMENT_DWORDS - 1 + 4;
/// ReserveGpuVirtualAddress takes a 64 KiB-aligned base and size.
const RESERVATION_ALIGNMENT: u64 = 64 * 1024;
/// Pinned host imports are split into allocations of at most 128 MiB, as AMD's UMD does.
const HOST_IMPORT_MAX_BYTES: usize = 128 << 20;
/// D3DDDICB_DESTROYALLOCATION2FLAGS (d3dukmdt.h): AssumeNotInUse, SynchronousDestroy.
const DESTROY_ASSUME_NOT_IN_USE: u32 = 0x01;
const DESTROY_SYNCHRONOUS: u32 = 0x02;
/// A release that took this long in the kernel is reported, the first few times (B118).
const SLOW_RELEASE: Duration = Duration::from_millis(20);
const SLOW_RELEASE_REPORTS: u32 = 32;
const VERSION_COMPONENT_BITS: u32 = u16::BITS;
const VERSION_COMPONENT_MASK: u64 = u16::MAX as u64;
const VERSION_MAJOR_SHIFT: u32 = VERSION_COMPONENT_BITS * 3;
const VERSION_MINOR_SHIFT: u32 = VERSION_COMPONENT_BITS * 2;

#[derive(Clone, Debug)]
pub struct AdapterIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub revision: u32,
    pub driver_version: u64,
    pub luid_low: u32,
    pub luid_high: i32,
}

impl AdapterIdentity {
    pub fn driver_string(&self) -> String {
        let v = self.driver_version;
        format!(
            "{}.{}.{}.{}",
            v >> VERSION_MAJOR_SHIFT,
            (v >> VERSION_MINOR_SHIFT) & VERSION_COMPONENT_MASK,
            (v >> VERSION_COMPONENT_BITS) & VERSION_COMPONENT_MASK,
            v & VERSION_COMPONENT_MASK
        )
    }
}

/// One engine node of the adapter, from NODEMETADATA.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NodeInfo {
    pub ordinal: u32,
    pub engine_type: i32,
    pub name: String,
}

struct Adapter(u32);
impl Drop for Adapter {
    fn drop(&mut self) {
        if self.0 != 0 {
            unsafe {
                D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER { hAdapter: self.0 });
            }
        }
    }
}

struct Kmt;
impl Kmt {
    fn status(value: i32, operation: &str) -> Result<()> {
        if value < 0 {
            Err(Error::new(
                ErrorKind::System,
                format!("{operation}: NTSTATUS=0x{:08x}", value as u32),
            ))
        } else {
            Ok(())
        }
    }

    fn query<T>(adapter: u32, kind: KMTQUERYADAPTERINFOTYPE, data: &mut T) -> Result<()> {
        let mut q = D3DKMT_QUERYADAPTERINFO {
            hAdapter: adapter,
            Type: kind,
            pPrivateDriverData: (data as *mut T).cast(),
            PrivateDriverDataSize: size_of::<T>() as u32,
        };
        Kmt::status(
            unsafe { D3DKMTQueryAdapterInfo(&mut q) },
            "QueryAdapterInfo",
        )
    }
}

struct AdapterInventory;
impl AdapterInventory {
    fn adapters(&self) -> Result<Vec<(Adapter, AdapterIdentity)>> {
        let mut e = D3DKMT_ENUMADAPTERS2::default();
        Kmt::status(
            unsafe { D3DKMTEnumAdapters2(&mut e) },
            "EnumAdapters2(count)",
        )?;
        if e.NumAdapters > ADAPTER_NODE_LIMIT {
            return Err(Error::invalid("unreasonable adapter count"));
        }
        let mut entries = vec![D3DKMT_ADAPTERINFO::default(); e.NumAdapters as usize];
        e.pAdapters = entries.as_mut_ptr();
        Kmt::status(unsafe { D3DKMTEnumAdapters2(&mut e) }, "EnumAdapters2")?;
        let opened: Vec<_> = entries
            .into_iter()
            .take(e.NumAdapters as usize)
            .map(|info| (Adapter(info.hAdapter), info.AdapterLuid))
            .collect();
        let mut result = Vec::new();
        for (adapter, luid) in opened {
            let mut ids = D3DKMT_QUERY_DEVICE_IDS::default();
            if Kmt::query(adapter.0, KMTQAITYPE_PHYSICALADAPTERDEVICEIDS, &mut ids).is_err() {
                continue;
            }
            let mut version = D3DKMT_KMD_DRIVER_VERSION::default();
            Kmt::query(adapter.0, KMTQAITYPE_KMD_DRIVER_VERSION, &mut version)?;
            result.push((
                adapter,
                AdapterIdentity {
                    vendor_id: ids.DeviceIds.VendorID,
                    device_id: ids.DeviceIds.DeviceID,
                    revision: ids.DeviceIds.RevisionID,
                    driver_version: version.DriverVersion as u64,
                    luid_low: luid.LowPart,
                    luid_high: luid.HighPart,
                },
            ));
        }
        Ok(result)
    }
}

pub use super::{QueueKind, SubmitLayout};
use super::MAX_GUEST_COMPUTE_QUEUE;
/// Queues [`QueueUses`] keeps a last use for: graphics, the guest compute queues, the keeper and the
/// driver's.
const QUEUE_SLOTS: usize = 4 + MAX_GUEST_COMPUTE_QUEUE as usize;
const _: () = assert!(QUEUE_SLOTS <= u64::BITS as usize);

impl QueueKind {
    fn index(self) -> usize {
        match self {
            QueueKind::Graphics => 0,
            QueueKind::Compute => 1,
            QueueKind::ComputeQueue(index) => 1 + usize::from(index),
            QueueKind::Keeper => QUEUE_SLOTS - 2,
            QueueKind::Driver => QUEUE_SLOTS - 1,
        }
    }
}

/// One IB of a planned submission: the stream dwords it carries and its entry flags.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Segment {
    words: Range<usize>,
    flags: u32,
}

/// Splits a stream into IB segments at packet boundaries outside COND_EXEC ranges.
fn plan_segments(words: &[u32], layout: SubmitLayout) -> Result<Vec<Segment>> {
    let main = |words: Range<usize>| Segment {
        words,
        flags: IbEntry::MAIN,
    };
    match layout {
        SubmitLayout::Single => Ok(vec![main(0..words.len())]),
        SubmitLayout::Chained { max_dwords } => {
            if max_dwords <= CHAIN_OVERHEAD_DWORDS || max_dwords > host_pm4::MAX_IB_DWORDS {
                return Err(Error::invalid(format!(
                    "chained IBs of {max_dwords} dwords leave no room for commands"
                )));
            }
            let limit = max_dwords - CHAIN_OVERHEAD_DWORDS;
            let points = host_pm4::split_points(words)?;
            let mut segments = Vec::new();
            let mut start = 0;
            for pair in points.windows(2) {
                let (piece, end) = (pair[0], pair[1]);
                if end - piece > limit {
                    return Err(Error::invalid(format!(
                        "a {}-dword packet or COND_EXEC range does not fit a chained IB of {max_dwords} dwords",
                        end - piece
                    )));
                }
                if end - start > limit {
                    segments.push(main(start..piece));
                    start = piece;
                }
            }
            segments.push(main(start..words.len()));
            Ok(segments)
        }
    }
}

/// The dwords of each IB: its commands and NOP padding, plus, when chained, a CHAIN packet to the
/// next IB (at `addresses[i + 1]`) on every IB but the last. Every image is a multiple of 8
/// dwords.
fn ib_images(
    words: &[u32],
    segments: &[Segment],
    addresses: &[u64],
    chained: bool,
) -> Result<Vec<Vec<u32>>> {
    let mut images = Vec::with_capacity(segments.len());
    let mut next: Option<(u64, usize)> = None;
    for (segment, &address) in segments.iter().zip(addresses).rev() {
        let commands = &words[segment.words.clone()];
        let image = match next.filter(|_| chained) {
            Some((next_address, next_dwords)) => {
                let alignment = host_pm4::IB_ALIGNMENT_DWORDS;
                let gap = (alignment - (commands.len() + 4) % alignment) % alignment;
                let mut image = commands.to_vec();
                image.extend(host_pm4::nop_fill(gap));
                image.extend(host_pm4::chain_packet(next_address, next_dwords)?);
                image
            }
            None => host_pm4::pad(commands)?,
        };
        next = Some((address, image.len()));
        images.push(image);
    }
    images.reverse();
    Ok(images)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QueueTimings {
    pub submissions: u64,
    pub targets: u64,
    /// Target sets built ([`Device::share_targets`]); their members count in `targets`.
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
    /// The longest time between two looks at the warm queues ([`Device::feed_warm`]), and the
    /// empty batches they got (B106).
    pub warm_gap_nanos: u128,
    pub warm_batches: u64,
    /// Parks the keeper queued (D135).
    pub parks: u64,
    /// Allocations released, and the longest time the kernel calls of one took (B118).
    pub releases: u64,
    pub release_max_nanos: u128,
}

/// How long the kernel calls that released an allocation took (B118): one that waits for the
/// device's submitted work holds the thread that released the allocation for as long.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReleaseTiming {
    pub unlock: Duration,
    pub free_va: Duration,
    pub destroy: Duration,
}

impl ReleaseTiming {
    pub fn total(&self) -> Duration {
        self.unlock + self.free_va + self.destroy
    }
}

struct Session {
    adapter: Adapter,
    identity: AdapterIdentity,
    device: u32,
    paging: u32,
    paging_fence: MonitoredFence,
    fence_timeout: Duration,
    va_end: u64,
    nodes: Vec<NodeInfo>,
    poisoned: Cell<bool>,
    live_allocations: Cell<usize>,
    queue_timings: RefCell<QueueTimings>,
    /// Kept through KMT device destruction, or leaked with a quarantined device whose pending
    /// asynchronous notifications may still signal it.
    completion_event: RefCell<Option<Arc<dyn Send + Sync>>>,
    /// The word the keeper's parks wait for, CPU-mapped, and the newest park's ticket (D135).
    park: Cell<Option<(std::ptr::NonNull<u32>, u32)>>,
    /// The paging fence value every hardware queue waits for, on the GPU, before its next batch
    /// ([`Device::defer_paging`]): mappings made since are in effect for that batch, and no CPU
    /// thread waited for them, as PAL's queues wait for their mapping fence (D153).
    paging_horizon: Cell<u64>,
    /// What releasing the last allocation cost, and how many slow releases were reported (B118).
    last_release: Cell<ReleaseTiming>,
    slow_releases: Cell<u32>,
    /// Whether DestroyAllocation2 is told the allocation is not in use (B118, D154).
    destroy_assumes_idle: Cell<bool>,
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.poisoned.get() {
            eprintln!("WDDM_FAULT_QUARANTINE: handles and allocations retained until process exit");
            self.adapter.0 = 0;
            std::mem::forget(self.completion_event.get_mut().take());
            return;
        }
        unsafe {
            if self.paging != 0 {
                D3DKMTDestroyPagingQueue(&mut D3DDDI_DESTROYPAGINGQUEUE {
                    hPagingQueue: self.paging,
                });
            }
            if self.device != 0 {
                D3DKMTDestroyDevice(&D3DKMT_DESTROYDEVICE {
                    hDevice: self.device,
                });
            }
        }
    }
}

impl Session {
    fn healthy(&self) -> Result<()> {
        if self.poisoned.get() {
            Err(Error::new(
                ErrorKind::DeviceLost,
                "device faulted; no further GPU/CPU buffer access",
            ))
        } else {
            Ok(())
        }
    }

    /// Ends the keeper's parks (D135): the kernel waits for the device's submitted work when memory
    /// is freed, and a park would hold that for its whole time limit. The keeper parks again at its
    /// next look ([`Device::feed_warm`]).
    fn end_parks(&self) {
        if let Some((word, ticket)) = self.park.get() {
            // SAFETY: the word stays mapped while `park` names it (the keeper clears it first).
            unsafe { std::sync::atomic::AtomicU32::from_ptr(word.as_ptr()) }.store(ticket, Ordering::SeqCst);
        }
    }

    /// The flags DestroyAllocation2 gets: with `destroy_assumes_idle`, the allocation is not in use
    /// and a resource goes at once, as PAL's `DestroyAllocationRequest` asks.
    fn destroy_flags(&self, resource: bool) -> u32 {
        if !self.destroy_assumes_idle.get() {
            return 0;
        }
        DESTROY_ASSUME_NOT_IN_USE | if resource { DESTROY_SYNCHRONOUS } else { 0 }
    }

    /// Records what releasing an allocation of `bytes` cost in the kernel, and reports a slow one.
    fn released(&self, bytes: usize, timing: ReleaseTiming) {
        self.last_release.set(timing);
        let total = timing.total();
        {
            let mut timings = self.queue_timings.borrow_mut();
            timings.releases += 1;
            timings.release_max_nanos = timings.release_max_nanos.max(total.as_nanos());
        }
        if total >= SLOW_RELEASE && self.slow_releases.get() < SLOW_RELEASE_REPORTS {
            self.slow_releases.set(self.slow_releases.get() + 1);
            crate::diag!(
                "[wddm] releasing an allocation of {bytes} bytes took {total:?} in the kernel: Unlock2 {:?}, FreeGpuVirtualAddress {:?}, DestroyAllocation2 {:?}",
                timing.unlock,
                timing.free_va,
                timing.destroy
            );
        }
    }

    /// Quarantines the device: nothing the GPU may still use is released, every later operation
    /// fails, and the KMD's view of the device is recorded once.
    fn poison(&self, reason: &str) {
        if self.poisoned.replace(true) {
            return;
        }
        let state = DeviceState::query(self.device);
        crate::diag_flushed!("WDDM_DEVICE_STATE reason=\"{reason}\" {state}");
    }

    /// Waits for a fence value. Unless completion is confirmed the device is poisoned.
    fn wait(&self, monitored: &MonitoredFence, target: u64) -> Result<()> {
        self.reach(monitored, target, self.fence_timeout)
    }

    /// Waits for the paging fence to reach `target`, as [`Self::wait`] with the paging limit.
    fn wait_paging(&self, target: u64) -> Result<()> {
        self.reach(&self.paging_fence, target, PAGING_TIMEOUT)
    }

    fn reach(&self, monitored: &MonitoredFence, target: u64, timeout: Duration) -> Result<()> {
        let waiter = KmtFenceWait {
            device: self.device,
            fence: monitored,
        };
        match waiter.reach(target, timeout) {
            Ok(()) => {
                fence(Ordering::SeqCst);
                Ok(())
            }
            Err(error) => {
                self.poison(&error.message);
                Err(error)
            }
        }
    }
}

/// A GPU VA range reserved at a fixed base. Allocations mapped inside it keep it reserved, and
/// it owns their GPU VA: freeing it unmaps them.
struct Reservation {
    session: Rc<Session>,
    base: u64,
    size: u64,
    freed: Cell<bool>,
}

impl Reservation {
    fn new(session: &Rc<Session>, base: u64, size: u64) -> Self {
        Self {
            session: session.clone(),
            base,
            size,
            freed: Cell::new(false),
        }
    }

    /// Frees the whole range now, unmapping whatever is still mapped inside it. A failure
    /// quarantines the device.
    fn free_now(&self) -> Result<()> {
        if self.freed.replace(true) || self.session.device == 0 {
            return Ok(());
        }
        self.session.healthy()?;
        let result = unsafe {
            D3DKMTFreeGpuVirtualAddress(&D3DKMT_FREEGPUVIRTUALADDRESS {
                hAdapter: self.session.adapter.0,
                BaseAddress: self.base,
                Size: self.size,
            })
        };
        if result < 0 {
            let message = format!(
                "FreeGpuVirtualAddress(reservation 0x{:x}+0x{:x}) NTSTATUS=0x{:08x}",
                self.base, self.size, result as u32
            );
            self.session.poison(&message);
            return Err(Error::new(ErrorKind::System, message));
        }
        Ok(())
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.session.poisoned.get() {
            let _ = self.free_now();
        }
    }
}

/// A GPU VA window reserved at a fixed base (FINAL-REPORT §2-C), for mappings at chosen addresses
/// such as the guest window at the guest's own VAs.
pub struct VaReservation {
    inner: Rc<Reservation>,
}

impl VaReservation {
    pub fn base(&self) -> u64 {
        self.inner.base
    }
    pub fn size(&self) -> u64 {
        self.inner.size
    }
    pub fn contains(&self, address: u64, bytes: u64) -> bool {
        address >= self.inner.base
            && bytes <= self.inner.size
            && address - self.inner.base <= self.inner.size - bytes
    }
}

/// The last submission on each queue (by [`QueueKind::index`]) that used something.
struct QueueUses {
    last: [Cell<Option<(MonitoredFence, u64)>>; QUEUE_SLOTS],
    /// The queues with an entry in `last`, one bit each.
    active: Cell<u64>,
}

impl QueueUses {
    fn new() -> Self {
        Self {
            last: std::array::from_fn(|_| Cell::new(None)),
            active: Cell::new(0),
        }
    }

    fn mark(&self, queue: QueueKind, fence: MonitoredFence, serial: u64) {
        let index = queue.index();
        self.last[index].set(Some((fence, serial)));
        self.active.set(self.active.get() | (1u64 << index));
    }

    /// Forgets a use once its submission has retired, so no fence of a destroyed queue is read.
    fn retire(&self, queue: QueueKind, completed: u64) {
        let index = queue.index();
        if self.last[index].get().is_some_and(|(_, serial)| serial <= completed) {
            self.last[index].set(None);
            self.active.set(self.active.get() & !(1u64 << index));
        }
    }

    fn wait(&self, session: &Session) -> Result<()> {
        let mut active = self.active.get();
        while active != 0 {
            let index = active.trailing_zeros() as usize;
            active &= active - 1;
            if let Some((fence, serial)) = self.last[index].get() {
                session.wait(&fence, serial)?;
            }
        }
        Ok(())
    }

    fn idle(&self) -> bool {
        let mut active = self.active.get();
        while active != 0 {
            let index = active.trailing_zeros() as usize;
            active &= active - 1;
            if self.last[index].get().is_some_and(|(fence, serial)| fence.current().is_none_or(|done| done < serial)) {
                return false;
            }
        }
        true
    }

    fn idle_on(&self, queue: QueueKind) -> bool {
        self.last[queue.index()].get().is_none_or(|(fence, serial)| fence.current().is_some_and(|done| done >= serial))
    }
}

/// Buffers a run of submissions all use, held and tracked as one, so that what a submission costs
/// does not grow with the memory the title has resident. radv does the same with one global BO
/// list that only changes when allocations do (`radv_amdgpu_global_bo_list_add`); WDDM takes no
/// list at submission, so here the set is only the buffers' lifetime and fence bookkeeping.
pub struct TargetSet {
    session: Rc<Session>,
    members: Vec<Rc<Allocation>>,
    uses: QueueUses,
}

impl TargetSet {
    fn new(session: Rc<Session>, members: Vec<Rc<Allocation>>) -> Rc<Self> {
        let set = Rc::new(Self {
            session,
            members,
            uses: QueueUses::new(),
        });
        let weak = Rc::downgrade(&set);
        for member in &set.members {
            member.join(&weak);
        }
        set
    }
}

/// Budget and usage of one memory segment group for this process.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SegmentUsage {
    pub budget: u64,
    pub usage: u64,
}

/// D3DKMTQueryVideoMemoryInfo for the local (carve-out) and non-local (system) segment groups.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VideoMemory {
    pub local: SegmentUsage,
    pub non_local: SegmentUsage,
}

struct Allocation {
    session: Rc<Session>,
    handle: u32,
    resource: u32,
    address: u64,
    size: usize,
    cpu: *mut u8,
    /// Whether `cpu` is a Lock2 mapping. A host import's CPU view is the caller's own memory.
    locked: bool,
    /// Whether the GPU mapping carries the Execute protection.
    execute: bool,
    /// What the buffer is for, which chose its cache policy.
    #[cfg(feature = "capture")]
    kind: MemoryKind,
    uses: QueueUses,
    /// The target sets this allocation is in; a set's uses are this allocation's uses too.
    sets: RefCell<Vec<Weak<TargetSet>>>,
    reservation: Option<Rc<Reservation>>,
}

impl Allocation {
    fn new(session: &Rc<Session>, kind: MemoryKind) -> Self {
        Self {
            session: session.clone(),
            handle: 0,
            resource: 0,
            address: 0,
            size: 0,
            cpu: ptr::null_mut(),
            locked: false,
            execute: kind.is_executable(),
            #[cfg(feature = "capture")]
            kind,
            uses: QueueUses::new(),
            sets: RefCell::new(Vec::new()),
            reservation: None,
        }
    }

    /// Waits until no queued submission still uses this allocation.
    fn await_gpu(&self) -> Result<()> {
        self.uses.wait(&self.session)?;
        for set in self.sets.borrow().iter().filter_map(Weak::upgrade) {
            set.uses.wait(&self.session)?;
        }
        Ok(())
    }

    fn idle(&self) -> bool {
        self.uses.idle() && self.sets.borrow().iter().filter_map(Weak::upgrade).all(|set| set.uses.idle())
    }

    fn idle_on(&self, queue: QueueKind) -> bool {
        self.uses.idle_on(queue) && self.sets.borrow().iter().filter_map(Weak::upgrade).all(|set| set.uses.idle_on(queue))
    }

    /// Adds `set` to the sets this allocation is in, forgetting those already gone: a set outlives
    /// every submission that used it.
    fn join(&self, set: &Weak<TargetSet>) {
        let mut sets = self.sets.borrow_mut();
        sets.retain(|old| old.strong_count() != 0);
        sets.push(set.clone());
    }

    fn write(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.session.healthy()?;
        if self.cpu.is_null() {
            return Err(Error::invalid("buffer has no CPU mapping"));
        }
        if offset > self.size || bytes.len() > self.size - offset {
            return Err(Error::invalid("CPU write outside buffer"));
        }
        self.await_gpu()?;
        for (i, byte) in bytes.iter().enumerate() {
            unsafe {
                self.cpu.add(offset + i).write_volatile(*byte);
            }
        }
        fence(Ordering::SeqCst);
        Ok(())
    }

    fn write_words(&self, words: &[u32]) -> Result<()> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.write(0, &bytes)
    }

    fn read(&self) -> Result<Vec<u8>> {
        self.session.healthy()?;
        if self.cpu.is_null() {
            return Err(Error::invalid("buffer has no CPU mapping"));
        }
        self.await_gpu()?;
        fence(Ordering::SeqCst);
        Ok((0..self.size)
            .map(|i| unsafe { self.cpu.add(i).read_volatile() })
            .collect())
    }

    /// What dropping the allocation releases, in this order.
    fn release(&self) -> Release {
        Release {
            unlock: self.locked && !self.cpu.is_null(),
            // A mapping inside a reservation is not a VA range of its own (FreeGpuVirtualAddress
            // refuses it with STATUS_INVALID_PARAMETER); destroying the allocation unmaps it.
            free_va: self.address != 0 && self.reservation.is_none(),
            destroy: self.handle != 0,
        }
    }
}

/// The OS objects an [`Allocation`] releases when dropped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Release {
    unlock: bool,
    free_va: bool,
    destroy: bool,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if self.session.poisoned.get() {
            return;
        }
        self.session.end_parks();
        let release = self.release();
        let mut timing = ReleaseTiming::default();
        unsafe {
            if release.unlock {
                let started = Instant::now();
                let result = D3DKMTUnlock2(&D3DKMT_UNLOCK2 {
                    hDevice: self.session.device,
                    hAllocation: self.handle,
                });
                timing.unlock = started.elapsed();
                if result < 0 {
                    self.session
                        .poison(&format!("cleanup Unlock2 NTSTATUS=0x{:08x}", result as u32));
                    return;
                }
            }
            if release.free_va {
                let started = Instant::now();
                let result = D3DKMTFreeGpuVirtualAddress(&D3DKMT_FREEGPUVIRTUALADDRESS {
                    hAdapter: self.session.adapter.0,
                    BaseAddress: self.address,
                    Size: self.size as u64,
                });
                timing.free_va = started.elapsed();
                if result < 0 {
                    self.session.poison(&format!(
                        "cleanup FreeGpuVirtualAddress NTSTATUS=0x{:08x}",
                        result as u32
                    ));
                    return;
                }
            }
            if release.destroy {
                let started = Instant::now();
                let result = D3DKMTDestroyAllocation2(&D3DKMT_DESTROYALLOCATION2 {
                    hDevice: self.session.device,
                    hResource: self.resource,
                    phAllocationList: if self.resource == 0 {
                        &self.handle
                    } else {
                        ptr::null()
                    },
                    AllocationCount: u32::from(self.resource == 0),
                    Flags: D3DDDICB_DESTROYALLOCATION2FLAGS {
                        Anonymous: D3DDDICB_DESTROYALLOCATION2FLAGS_0 {
                            Value: self.session.destroy_flags(self.resource != 0),
                        },
                    },
                });
                timing.destroy = started.elapsed();
                if result < 0 {
                    self.session.poison(&format!(
                        "cleanup DestroyAllocation2 NTSTATUS=0x{:08x}",
                        result as u32
                    ));
                    return;
                }
                self.session
                    .live_allocations
                    .set(self.session.live_allocations.get() - 1);
            }
        }
        self.session.released(self.size, timing);
    }
}

/// A GPU buffer, usually with a CPU mapping. While a queued submission uses it its memory stays
/// allocated even if the `Buffer` is dropped, and CPU access ([`Buffer::read`],
/// [`Buffer::write`], [`Buffer::fill`]) first waits for those submissions to complete.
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
    /// What the buffer was allocated for (a host import is [`MemoryKind::Data`]).
    #[cfg(feature = "capture")]
    pub fn kind(&self) -> MemoryKind {
        self.allocation.kind
    }
    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<()> {
        self.allocation.write(offset, bytes)
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        self.allocation.read()
    }
    pub fn fill(&mut self, byte: u8) -> Result<()> {
        self.write(0, &vec![byte; self.size()])
    }
    /// The persistent CPU mapping and its size, for writers on other threads that own a part
    /// of the buffer no submission has reached yet.
    pub fn mapping(&self) -> Option<(*mut u8, usize)> {
        (!self.allocation.cpu.is_null()).then(|| (self.allocation.cpu, self.allocation.size))
    }
}

/// The gfx11 NGG attribute ring at the 2 MiB-aligned `address` inside `buffer`.
pub struct AttributeRing {
    pub buffer: Buffer,
    pub address: u64,
}

/// What a submission keeps allocated until it retires, besides its IBs.
enum Held {
    /// Buffers only this submission lists.
    Listed(Vec<Rc<Allocation>>),
    /// A set many submissions share.
    Shared { set: Rc<TargetSet>, extra: Vec<Rc<Allocation>> },
}

impl Held {
    fn mark(&self, queue: QueueKind, fence: MonitoredFence, serial: u64) {
        match self {
            Self::Listed(allocations) => allocations.iter().for_each(|allocation| allocation.uses.mark(queue, fence, serial)),
            Self::Shared { set, extra } => {
                set.uses.mark(queue, fence, serial);
                extra.iter().for_each(|allocation| allocation.uses.mark(queue, fence, serial));
            }
        }
    }

    /// Forgets the uses of a retired submission and returns how many records that took.
    fn retire(&self, queue: QueueKind, completed: u64) -> u64 {
        match self {
            Self::Listed(allocations) => {
                allocations.iter().for_each(|allocation| allocation.uses.retire(queue, completed));
                allocations.len() as u64
            }
            Self::Shared { set, extra } => {
                set.uses.retire(queue, completed);
                extra.iter().for_each(|allocation| allocation.uses.retire(queue, completed));
                1 + extra.len() as u64
            }
        }
    }
}

/// A queued submission and everything it uses: its IBs and the target buffers.
struct InFlight {
    serial: u64,
    ibs: Vec<Rc<Allocation>>,
    held: Held,
}

/// Creates, maps, makes resident (MustSucceed) and CPU-maps one device allocation.
fn allocate_raw(
    session: &Rc<Session>,
    requested: usize,
    kind: MemoryKind,
) -> Result<Allocation> {
    allocate_raw_at(session, requested, kind, 0)
}

/// [`allocate_raw`] at the GPU address `base`, which must be free (anywhere in the runtime window
/// when it is 0).
fn allocate_raw_at(
    session: &Rc<Session>,
    requested: usize,
    kind: MemoryKind,
    base: u64,
) -> Result<Allocation> {
    session.healthy()?;
    if requested == 0 || requested > u32::MAX as usize - (AmdPrivateAbi::BUFFER_ALIGNMENT - 1) {
        return Err(Error::invalid("buffer size is zero or too large"));
    }
    let size =
        (requested + AmdPrivateAbi::BUFFER_ALIGNMENT - 1) & !(AmdPrivateAbi::BUFFER_ALIGNMENT - 1);
    let policy = if kind.bypasses_gl2() {
        CachePolicy::GL2_BYPASS
    } else {
        CachePolicy::GL2_CACHED
    };
    let (private_data, records) = AmdPrivateAbi.allocation_with(size as u32, policy);
    allocate_records_at(session, size, kind, base, &private_data, records)
}

/// Creates the allocation of `size` bytes that `private_data` and `records` describe, maps it at
/// `base` (anywhere in the runtime window when it is 0), makes it resident (MustSucceed) and
/// CPU-maps it.
fn allocate_records_at(
    session: &Rc<Session>,
    size: usize,
    kind: MemoryKind,
    base: u64,
    private_data: &[u8],
    mut records: impl AsMut<[u8]>,
) -> Result<Allocation> {
    let records = records.as_mut();
    let mut a = Allocation::new(session, kind);
    a.size = size;
    let mut info = D3DDDI_ALLOCATIONINFO2 {
        pPrivateDriverData: records.as_mut_ptr().cast(),
        PrivateDriverDataSize: records.len() as u32,
        VidPnSourceId: u32::MAX,
        ..Default::default()
    };
    info.Anonymous2.Priority = D3DDDI_ALLOCATIONPRIORITY_NORMAL;
    create_allocation(session, &mut a, private_data, &mut info)?;
    map_and_make_resident(session, &mut a, base)?;
    let mut lock = D3DKMT_LOCK2 {
        hDevice: session.device,
        hAllocation: a.handle,
        ..Default::default()
    };
    Kmt::status(unsafe { D3DKMTLock2(&mut lock) }, "Lock2")?;
    a.cpu = lock.pData.cast();
    a.locked = true;
    if a.cpu.is_null() {
        return Err(Error::new(ErrorKind::System, "Lock2 returned null"));
    }
    Ok(a)
}

/// Checks a fixed mapping of `bytes` at `address`: aligned, inside `reservation`, and on this
/// device.
fn check_fixed(
    session: &Rc<Session>,
    reservation: &VaReservation,
    address: u64,
    bytes: usize,
    alignment: u64,
) -> Result<()> {
    if !Rc::ptr_eq(session, &reservation.inner.session) {
        return Err(Error::invalid(
            "the VA reservation belongs to another device",
        ));
    }
    if address % alignment != 0 || !reservation.contains(address, bytes as u64) {
        return Err(Error::invalid(format!(
            "0x{address:x}+0x{bytes:x} is not {alignment}-byte aligned inside the reservation 0x{:x}+0x{:x}",
            reservation.base(),
            reservation.size()
        )));
    }
    Ok(())
}

fn create_allocation(
    session: &Rc<Session>,
    a: &mut Allocation,
    private_data: &[u8],
    info: &mut D3DDDI_ALLOCATIONINFO2,
) -> Result<()> {
    let mut request = D3DKMT_CREATEALLOCATION {
        hDevice: session.device,
        PrivateDriverDataSize: private_data.len() as u32,
        NumAllocations: 1,
        ..Default::default()
    };
    request.Anonymous1.pPrivateDriverData = private_data.as_ptr().cast();
    request.Anonymous2.pAllocationInfo2 = info;
    request.Flags._bitfield = CREATE_ALLOCATION_RESOURCE | CREATE_ALLOCATION_NON_SECURE;
    Kmt::status(
        unsafe { D3DKMTCreateAllocation2(&mut request) },
        "CreateAllocation2(AMD-v9)",
    )?;
    a.handle = info.hAllocation;
    a.resource = request.hResource;
    session
        .live_allocations
        .set(session.live_allocations.get() + 1);
    Ok(())
}

/// Makes `a` resident and maps it (at `base_address`, or anywhere in the runtime window when it
/// is 0), waiting for both paging operations.
fn map_and_make_resident(
    session: &Rc<Session>,
    a: &mut Allocation,
    base_address: u64,
) -> Result<()> {
    let paging = map_and_queue_resident(session, a, base_address)?;
    session.wait_paging(paging)
}

/// As [`map_and_make_resident`], but only queues the paging work: returns the paging fence value
/// a later wait covers it with. Paging runs in order, so waiting for the last one is enough.
///
/// Residency is queued first. An allocation mapped while it is not resident has invalid page
/// table entries until it is; at a fixed address inside a reservation those take the place of
/// what the reservation had there (the zero page of [`Device::reserve_va_zero`]), and work that
/// reads the address in between faults the device. Mapped when resident, the entries go from one
/// valid state to the other, as radv's sparse binds do with `AMDGPU_VA_OP_REPLACE`.
fn map_and_queue_resident(
    session: &Rc<Session>,
    a: &mut Allocation,
    base_address: u64,
) -> Result<u64> {
    let mut resident = D3DDDI_MAKERESIDENT {
        hPagingQueue: session.paging,
        NumAllocations: 1,
        AllocationList: &a.handle,
        ..Default::default()
    };
    resident.Flags.Anonymous.Value = MAKE_RESIDENT_MUST_SUCCEED;
    Kmt::status(unsafe { D3DKMTMakeResident(&mut resident) }, "MakeResident")?;
    let mut map = D3DDDI_MAPGPUVIRTUALADDRESS {
        hPagingQueue: session.paging,
        hAllocation: a.handle,
        SizeInPages: (a.size / GPU_PAGE_BYTES) as u64,
        ..Default::default()
    };
    if base_address != 0 {
        map.BaseAddress = base_address;
    } else {
        map.MinimumAddress = va::RUNTIME_BASE;
        map.MaximumAddress = session.va_end;
    }
    map.Protection.Anonymous.Value = if a.execute {
        GPU_VA_ALLOW_WRITE | GPU_VA_ALLOW_EXECUTE
    } else {
        GPU_VA_ALLOW_WRITE
    };
    Kmt::status(
        unsafe { D3DKMTMapGpuVirtualAddress(&mut map) },
        "MapGpuVirtualAddress",
    )?;
    a.address = map.VirtualAddress;
    if base_address != 0 && a.address != base_address {
        return Err(Error::new(
            ErrorKind::Unsupported,
            format!(
                "MapGpuVirtualAddress placed 0x{:x} instead of the requested 0x{base_address:x}",
                a.address
            ),
        ));
    }
    Ok(resident.PagingFenceValue.max(map.PagingFenceValue))
}

/// The IB memory of a hardware queue, allocated with the queue (PLAN.html §9.1, D89): a
/// submission's IBs are written into a free region of it, so submitting allocates nothing. An
/// allocation queues a paging operation, and the GPU cannot run it while a graphics batch waits in
/// its IB (graphics IBs are not preemptible in the middle, D60); when that batch waits for work the
/// stalled submission carries, neither ever ends. Regions are taken in submission order and given
/// back when their submission retires.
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
        let memory = allocate_raw(session, Self::BYTES, MemoryKind::Commands)?;
        Ok(Self { memory, regions: VecDeque::new() })
    }

    /// The start of a free region of `bytes`, or `None` while the submissions in flight hold too
    /// much of the ring.
    fn reserve(&self, bytes: usize) -> Option<usize> {
        let bytes = bytes.next_multiple_of(Self::ALIGNMENT);
        let (Some(&(_, oldest, _)), Some(&(_, _, newest))) = (self.regions.front(), self.regions.back()) else {
            return (bytes <= Self::BYTES).then_some(0);
        };
        // Regions are never empty and a wrap leaves a gap before `oldest`, so the two never meet.
        if newest > oldest {
            // [oldest, newest) is in use: room after it, else from the start up to `oldest`.
            if Self::BYTES - newest >= bytes {
                Some(newest)
            } else {
                (oldest > bytes).then_some(0)
            }
        } else {
            // Wrapped: in use [oldest, end) and [0, newest).
            (oldest - newest > bytes).then_some(newest)
        }
    }

    /// The region [`start`, `end`) carries the IBs of submission `serial`.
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

/// One hardware queue: its context and KMD queue, the queue's progress fence, the submissions in
/// flight on it and the IB memory they use.
struct HwQueue {
    session: Rc<Session>,
    kind: QueueKind,
    context: u32,
    handle: u32,
    id: u32,
    progress_fence: MonitoredFence,
    progress_fence_gpu_va: u64,
    submitted: u64,
    completed: u64,
    /// The queue's IB memory; IBs that do not fit come from `free_ibs`.
    ring: Option<IbRing>,
    free_ibs: Vec<Rc<Allocation>>,
    in_flight: VecDeque<InFlight>,
    /// The paging fence value this queue has already been made to wait for on the GPU
    /// ([`Session::paging_horizon`]).
    paging_waited: u64,
}

impl Drop for HwQueue {
    /// Waits for queued work so its IBs and buffers can be released. If completion cannot be
    /// confirmed the device is quarantined and keeps them, the queue and its context.
    fn drop(&mut self) {
        if self.submitted > self.completed && !self.session.poisoned.get() {
            let _ = self.wait(self.submitted);
        }
        if self.session.poisoned.get() {
            return;
        }
        self.in_flight.clear();
        self.free_ibs.clear();
        unsafe {
            if self.handle != 0 {
                D3DKMTDestroyHwQueue(&D3DKMT_DESTROYHWQUEUE {
                    hHwQueue: self.handle,
                });
            }
            if self.context != 0 {
                D3DKMTDestroyContext(&D3DKMT_DESTROYCONTEXT {
                    hContext: self.context,
                });
            }
        }
    }
}

impl HwQueue {
    fn new(session: &Rc<Session>, kind: QueueKind) -> Self {
        Self {
            session: session.clone(),
            kind,
            context: 0,
            handle: 0,
            id: 0,
            progress_fence: MonitoredFence::NONE,
            progress_fence_gpu_va: 0,
            submitted: 0,
            completed: 0,
            ring: None,
            free_ibs: Vec::new(),
            in_flight: VecDeque::new(),
            paging_waited: 0,
        }
    }

    /// Makes this queue wait, on the GPU, for the paging work [`Device::defer_paging`] left to
    /// the queues, before the batch about to go: one wait a queue for each change of the
    /// horizon, none once the paging fence is past it (D153).
    fn wait_for_paging(&mut self) -> Result<()> {
        let horizon = self.session.paging_horizon.get();
        if horizon <= self.paging_waited {
            return Ok(());
        }
        if self.session.paging_fence.current().is_none_or(|done| done < horizon) {
            let object = self.session.paging_fence.object;
            let wait = D3DKMT_SUBMITWAITFORSYNCOBJECTSTOHWQUEUE {
                hHwQueue: self.handle,
                ObjectCount: 1,
                ObjectHandleArray: &object,
                FenceValueArray: &horizon,
            };
            if let Err(error) = Kmt::status(
                unsafe { D3DKMTSubmitWaitForSyncObjectsToHwQueue(&wait) },
                "SubmitWaitForSyncObjectsToHwQueue(paging fence)",
            ) {
                self.session.poison(&error.message);
                return Err(error);
            }
        }
        self.paging_waited = horizon;
        Ok(())
    }

    /// Creates the context (AMD private record v9 for graphics, lfrb's compute record for
    /// compute) and the hardware queue on `node`, with DisableGpuTimeout on every queue: what
    /// PAL does for a client with long-running submissions (`longRunningSubmissions` makes
    /// `DisableGpuTimeoutForNode` true for every node; amdvlk's own default covers the compute and
    /// SDMA nodes only). The console has no GPU timeout: queues wait in their IBs for labels other
    /// queues write and batches run as long as their work takes. Under the OS timeout such a
    /// wait or batch past 2 s was taken for a hang, the process's queues stopped and the GPU was
    /// reset (TBDR: compute waits in tbdr-rust-20261117-c8881d, a 3.3 s graphics batch in
    /// tbdr-rust-20261119-e819d9).
    fn create(session: &Rc<Session>, kind: QueueKind, node: u32) -> Result<Self> {
        let mut queue = Self::new(session, kind);
        let mut context_data = match kind {
            QueueKind::Graphics => AmdPrivateAbi.context(),
            QueueKind::Compute | QueueKind::ComputeQueue(_) | QueueKind::Driver | QueueKind::Keeper => AmdPrivateAbi.compute_context(),
        };
        let mut context = D3DKMT_CREATECONTEXTVIRTUAL {
            hDevice: session.device,
            NodeOrdinal: node,
            EngineAffinity: 1,
            pPrivateDriverData: context_data.as_mut_ptr().cast(),
            PrivateDriverDataSize: context_data.len() as u32,
            ClientHint: D3DKMT_CLIENTHINT_VULKAN,
            ..Default::default()
        };
        context.Flags.Anonymous.Value = CONTEXT_HW_QUEUE_SUPPORTED;
        Kmt::status(
            unsafe { D3DKMTCreateContextVirtual(&raw mut context) },
            "CreateContextVirtual(AMD-v9)",
        )?;
        queue.context = context.hContext;
        let mut queue_data = AmdPrivateAbi.queue();
        let mut create = D3DKMT_CREATEHWQUEUE {
            hHwContext: queue.context,
            pPrivateDriverData: queue_data.as_mut_ptr().cast(),
            PrivateDriverDataSize: queue_data.len() as u32,
            ..Default::default()
        };
        create.Flags.Anonymous.Value = HW_QUEUE_DISABLE_GPU_TIMEOUT;
        Kmt::status(
            unsafe { D3DKMTCreateHwQueue(&mut create) },
            "CreateHwQueue(AMD-v9)",
        )?;
        queue.handle = create.hHwQueue;
        queue.id = AmdPrivateAbi::queue_id(&queue_data);
        queue.progress_fence = MonitoredFence {
            object: create.hHwQueueProgressFence,
            value: create
                .HwQueueProgressFenceCPUVirtualAddress
                .cast_const()
                .cast(),
        };
        queue.progress_fence_gpu_va = create.HwQueueProgressFenceGPUVirtualAddress;
        queue.ring = Some(IbRing::new(session)?);
        Ok(queue)
    }

    fn wait(&mut self, serial: u64) -> Result<()> {
        if serial > self.submitted {
            return Err(Error::invalid(format!(
                "submission {serial} was never queued"
            )));
        }
        if serial > self.completed {
            self.session.healthy()?;
            self.session.wait(&self.progress_fence, serial)?;
            self.completed = serial;
        }
        self.poll();
        Ok(())
    }

    fn poll(&mut self) -> u64 {
        if let Some(value) = self.progress_fence.current() {
            self.completed = self.completed.max(value.min(self.submitted));
        }
        let retire_started = std::time::Instant::now();
        let mut retired = 0;
        while self
            .in_flight
            .front()
            .is_some_and(|f| f.serial <= self.completed)
        {
            let done = self.in_flight.pop_front().expect("checked above");
            retired += done.held.retire(self.kind, self.completed);
            for ib in done.ibs {
                ib.uses.retire(self.kind, self.completed);
                if self.free_ibs.len() < MAX_POOLED_IBS {
                    self.free_ibs.push(ib);
                }
            }
            // Targets whose `Buffer` the caller already dropped are released here.
            drop(done.held);
        }
        if let Some(ring) = &mut self.ring {
            ring.retire(self.completed);
        }
        let mut timings = self.session.queue_timings.borrow_mut();
        timings.retire_nanos += retire_started.elapsed().as_nanos();
        timings.retired_targets += retired;
        self.completed
    }

    /// The smallest pooled IB of at least `bytes`, or a new one.
    fn take_ib(&mut self, bytes: usize) -> Result<Rc<Allocation>> {
        let best = self
            .free_ibs
            .iter()
            .enumerate()
            .filter(|(_, ib)| ib.size >= bytes)
            .min_by_key(|(_, ib)| ib.size)
            .map(|(index, _)| index);
        match best {
            Some(index) => Ok(self.free_ibs.swap_remove(index)),
            None => Ok(Rc::new(allocate_raw(
                &self.session,
                bytes,
                MemoryKind::Commands,
            )?)),
        }
    }

    /// Submits a stream.
    fn submit(&mut self, words: &[u32], held: Held, layout: SubmitLayout) -> Result<u64> {
        let segments = plan_segments(words, layout)?;
        self.poll();
        if self.in_flight.len() >= MAX_IN_FLIGHT { return Err(Error::new(ErrorKind::System, "GPU queue is full; defer admission without blocking other queues")); }
        let chained = matches!(layout, SubmitLayout::Chained { .. });
        let listed = if chained { 1 } else { segments.len() };
        // In the queue's IB memory when the stream fits (D89).
        let sizes: Vec<usize> = segments
            .iter()
            .map(|segment| ((segment.words.len() + CHAIN_OVERHEAD_DWORDS) * host_pm4::DWORD_BYTES).next_multiple_of(IbRing::ALIGNMENT))
            .collect();
        let total = sizes.iter().sum();
        if let Some(start) = self.ring.as_ref().and_then(|ring| ring.reserve(total)) {
            let ring = self.ring.as_ref().expect("reserved above");
            let starts: Vec<usize> = sizes.iter().scan(start, |at, size| Some(std::mem::replace(at, *at + size))).collect();
            let addresses: Vec<u64> = starts.iter().map(|&at| ring.address(at)).collect();
            let images = ib_images(words, &segments, &addresses, chained)?;
            for (image, &at) in images.iter().zip(&starts) {
                ring.write(at, image);
            }
            fence(Ordering::SeqCst);
            let entries = segments
                .iter()
                .zip(&images)
                .zip(&addresses)
                .take(listed)
                .map(|((segment, image), &address)| IbEntry { address, bytes: image.len() * host_pm4::DWORD_BYTES, flags: segment.flags })
                .collect();
            let serial = self.submit_ibs(entries, Vec::new(), held)?;
            self.ring.as_mut().expect("reserved above").commit(serial, start, start + total);
            return Ok(serial);
        }
        let mut ibs = Vec::with_capacity(segments.len());
        for segment in &segments {
            let dwords = segment.words.len() + CHAIN_OVERHEAD_DWORDS;
            ibs.push(self.take_ib(dwords * host_pm4::DWORD_BYTES)?);
        }
        let addresses: Vec<u64> = ibs.iter().map(|ib| ib.address).collect();
        let images = ib_images(words, &segments, &addresses, chained)?;
        for (ib, image) in ibs.iter().zip(&images) {
            ib.write_words(image)?;
        }
        let entries: Vec<IbEntry> = segments
            .iter()
            .zip(&images)
            .zip(&addresses)
            .take(listed)
            .map(|((segment, image), &address)| IbEntry {
                address,
                bytes: image.len() * host_pm4::DWORD_BYTES,
                flags: segment.flags,
            })
            .collect();
        self.submit_ibs(entries, ibs, held)
    }

    /// Submits IBs already written, each a multiple of 8 dwords: `images` in order, after the
    /// state-restore IB `preamble` unless it is empty, as PAL's universal queues give the KMD their
    /// queue-context preamble (IB flags 0xC: preamble, not itself preemptible). Graphics images
    /// are not preemptible in the middle either: mid-buffer preemption needs a context save
    /// area in the IB records, and without one the queue did not resume.
    fn submit_images(&mut self, preamble: &[u32], images: &[Vec<u32>], held: Held) -> Result<u64> {
        AmdPrivateAbi.validate_ib_count(images.len() + usize::from(!preamble.is_empty()))?;
        let polled = std::time::Instant::now();
        self.poll();
        self.session.queue_timings.borrow_mut().poll_nanos += polled.elapsed().as_nanos();
        if self.in_flight.len() >= MAX_IN_FLIGHT {
            return Err(Error::new(ErrorKind::System, "GPU queue is full; defer admission without blocking other queues"));
        }
        let prepared = std::time::Instant::now();
        let mut ibs = Vec::with_capacity(images.len() + 1);
        let mut entries = Vec::with_capacity(images.len() + 1);
        // Graphics batches are not preemptible in the middle without a context save area.
        let main = if self.kind == QueueKind::Graphics { IbEntry::MAIN_NO_PREEMPTION } else { IbEntry::MAIN };
        // In the queue's IB memory when the batch fits (D89).
        let preamble = if preamble.is_empty() { Vec::new() } else { host_pm4::pad(preamble)? };
        // Each IB in its own slots: a stub's eight dwords take one.
        let slots = |image: &Vec<u32>| (image.len() * host_pm4::DWORD_BYTES).next_multiple_of(IbRing::ALIGNMENT);
        let total = std::iter::once(&preamble).chain(images).map(slots).sum::<usize>();
        let fits = images.iter().all(|image| image.len() <= host_pm4::MAX_IB_DWORDS && image.len() % host_pm4::IB_ALIGNMENT_DWORDS == 0);
        if let Some(start) = self.ring.as_ref().filter(|_| fits).and_then(|ring| ring.reserve(total)) {
            let ring = self.ring.as_ref().expect("reserved above");
            let mut at = start;
            for (index, image) in std::iter::once(&preamble).filter(|image| !image.is_empty()).chain(images).enumerate() {
                ring.write(at, image);
                let flags = if index == 0 && !preamble.is_empty() { IbEntry::PREAMBLE } else { main };
                entries.push(IbEntry { address: ring.address(at), bytes: image.len() * host_pm4::DWORD_BYTES, flags });
                at += slots(image);
            }
            fence(Ordering::SeqCst);
            self.session.queue_timings.borrow_mut().ib_nanos += prepared.elapsed().as_nanos();
            let serial = self.submit_ibs(entries, ibs, held)?;
            self.ring.as_mut().expect("reserved above").commit(serial, start, at);
            return Ok(serial);
        }
        if !preamble.is_empty() {
            let ib = self.take_ib(preamble.len() * host_pm4::DWORD_BYTES)?;
            ib.write_words(&preamble)?;
            entries.push(IbEntry { address: ib.address, bytes: preamble.len() * host_pm4::DWORD_BYTES, flags: IbEntry::PREAMBLE });
            ibs.push(ib);
        }
        for image in images {
            if image.len() > host_pm4::MAX_IB_DWORDS {
                let segments = plan_segments(image, SubmitLayout::Chained { max_dwords: host_pm4::MAX_IB_DWORDS })?;
                let mut parts = Vec::with_capacity(segments.len());
                for segment in &segments { parts.push(self.take_ib((segment.words.len() + CHAIN_OVERHEAD_DWORDS) * host_pm4::DWORD_BYTES)?); }
                let addresses: Vec<u64> = parts.iter().map(|ib| ib.address).collect();
                let encoded = ib_images(image, &segments, &addresses, true)?;
                for (ib, words) in parts.iter().zip(&encoded) { ib.write_words(words)?; }
                entries.push(IbEntry { address: addresses[0], bytes: encoded[0].len() * host_pm4::DWORD_BYTES, flags: main });
                ibs.extend(parts);
                continue;
            }
            let ib = self.take_ib(image.len() * host_pm4::DWORD_BYTES)?;
            ib.write_words(image)?;
            entries.push(IbEntry { address: ib.address, bytes: image.len() * host_pm4::DWORD_BYTES, flags: main });
            ibs.push(ib);
        }
        self.session.queue_timings.borrow_mut().ib_nanos += prepared.elapsed().as_nanos();
        self.submit_ibs(entries, ibs, held)
    }

    /// Hands `entries` (the IBs in `ibs`) to the KMD.
    fn submit_ibs(&mut self, entries: Vec<IbEntry>, ibs: Vec<Rc<Allocation>>, held: Held) -> Result<u64> {
        self.wait_for_paging()?;
        let encoded = std::time::Instant::now();
        let mut private_data = AmdPrivateAbi.submission_entries(&entries)?;
        let serial = self
            .submitted
            .checked_add(1)
            .ok_or_else(|| Error::invalid("submission serial overflow"))?;
        let request = D3DKMT_SUBMITCOMMANDTOHWQUEUE {
            hHwQueue: self.handle,
            HwQueueProgressFenceId: serial,
            CommandBuffer: entries[0].address,
            CommandLength: entries[0].bytes as u32,
            pPrivateDriverData: private_data.as_mut_ptr().cast(),
            PrivateDriverDataSize: private_data.len() as u32,
            ..Default::default()
        };
        self.session.queue_timings.borrow_mut().encode_nanos += encoded.elapsed().as_nanos();
        let submitted = std::time::Instant::now();
        let status = Kmt::status(
            unsafe { D3DKMTSubmitCommandToHwQueue(&request) },
            "SubmitCommandToHwQueue(AMD-v9)",
        );
        {
            let mut timings = self.session.queue_timings.borrow_mut();
            timings.kernel_nanos += submitted.elapsed().as_nanos();
            timings.submissions += 1;
        }
        let marked = std::time::Instant::now();
        // The IBs and targets stay held either way: a failed submission quarantines the device,
        // which then releases nothing.
        if status.is_ok() {
            for ib in &ibs {
                ib.uses.mark(self.kind, self.progress_fence, serial);
            }
            held.mark(self.kind, self.progress_fence, serial);
        }
        self.session.queue_timings.borrow_mut().mark_nanos += marked.elapsed().as_nanos();
        self.in_flight.push_back(InFlight { serial, ibs, held });
        if let Err(error) = status {
            self.session.poison(&error.message);
            return Err(error);
        }
        self.submitted = serial;
        Ok(serial)
    }
}

pub struct Device {
    session: Rc<Session>,
    graphics: HwQueue,
    compute: Option<HwQueue>,
    compute_queues: std::collections::BTreeMap<u8, HwQueue>,
    /// [`QueueKind::Driver`], once [`Device::open_driver_queue`] created it.
    driver: Option<HwQueue>,
    last_health_query: std::time::Instant,
    /// The newest paging fence value imports have queued and nothing has waited for yet.
    pending_paging: u64,
    /// The hardware queues kept schedulable with empty batches ([`Device::feed_warm`]).
    warm: Vec<WarmQueue>,
    /// What an empty batch holds: nothing.
    warm_targets: Option<Rc<TargetSet>>,
    /// When the warm queues were last looked at.
    last_feed: Option<std::time::Instant>,
    /// The queue that keeps the compute engine active, once [`Device::keep_engine_active`] ran.
    keeper: Option<Keeper>,
}

/// A hardware queue the device keeps schedulable (D90, D91).
struct WarmQueue {
    kind: QueueKind,
    /// When work last went to the queue.
    fed: std::time::Instant,
    /// The serial of its empty batch while that batch runs.
    pending: Option<u64>,
}

/// Idle time after which a warm queue gets an empty batch: mix kept a queue schedulable after
/// 200 ms idle and not after 1 s (D90).
pub const KEEP_ALIVE: Duration = Duration::from_millis(80);
/// The image of an empty batch: one IB granule of NOPs.
const WARM_BATCH: [u32; 8] = [crate::gpu::agc::NOP_PAD; 8];
/// The park kernel as the host runs it (D135): its code and resource registers.
pub struct ParkProgram {
    pub code: Buffer,
    pub rsrc1: u32,
    pub rsrc2: u32,
    /// Waves of 32 lanes rather than 64.
    pub wave32: bool,
}

/// The queue that keeps the compute engine active (D135). On mix a graphics batch that waits in
/// its IB for a compute queue waits until the OS resets the GPU when no compute queue at all had
/// work for about a second (B106), and the driver's own submissions can stop that long in the
/// kernel, where no empty batch can be sent. The keeper always has two parks queued: one wave of
/// the park kernel each, waiting for a word the CPU writes or for a time limit. The running park
/// and the one behind it cover any stop shorter than the limit, and no park outlives the process.
/// The kernel waits for the device's submitted work when memory is freed, so freeing memory ends
/// the parks first ([`Session::end_parks`]); the keeper parks again at its next look.
struct Keeper {
    host: crate::agc::cmd::HostGeneration,
    queue: HwQueue,
    program: ParkProgram,
    word: Buffer,
    /// What a park holds: the program's code and the word.
    targets: Rc<TargetSet>,
    /// The newest park's ticket: a park ends once the word reaches its ticket.
    ticket: u32,
}

impl Keeper {
    /// Parks queued at a time: the one running and the one behind it.
    const PARKS: u64 = 2;
    /// How long a park lasts unless the CPU ends it first: longer than the driver's submissions
    /// stopped when a trace started (0.9 s, B106).
    const LIMIT: Duration = Duration::from_millis(1500);
    /// How often the CP reads the done word: as the guest's waits poll.
    const POLL: u32 = 10;

    /// One park: the program, the word, its ticket and the time limit as user data, one wave, and
    /// a CP wait for the done word the wave writes as it ends. The next park starts after that
    /// wait: dispatches of a queue overlap unless the CP waits, and two parks running together
    /// cover no more than one. A CS_PARTIAL_FLUSH would also order them, but the MEC serves no other
    /// queue of its pipe while it flushes: compute batches of other queues stalled for a second
    /// (run 20261124-213922); during a WAIT_REG_MEM they do not (run 20261124-125346).
    fn image(&self, ticket: u32) -> Result<Vec<u32>> {
        use crate::gpu::regs as host;
        const COMPUTE_SHADER_EN: u32 = 1;
        const CS_W32_EN: u32 = 1 << 15;
        let program = &self.program;
        let code = program.code.address();
        let word = self.word.address();
        let limit = (Self::LIMIT.as_nanos() / 10) as u32;
        let mut stream = crate::gpu::packets::PacketStream::for_host(self.host, true);
        stream.set(host::COMPUTE_PGM_LO, (code >> 8) as u32)?;
        stream.set(host::COMPUTE_PGM_HI, (code >> 40) as u32 & 0xff)?;
        stream.set(host::COMPUTE_PGM_RSRC1, program.rsrc1)?;
        stream.set(host::COMPUTE_PGM_RSRC2, program.rsrc2)?;
        stream.set(host::COMPUTE_PGM_RSRC3, 0)?;
        stream.set(host::COMPUTE_TMPRING_SIZE, 0)?;
        stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
        stream.set_run(host::COMPUTE_START, &[0, 0, 0])?;
        stream.set_run(host::COMPUTE_NUM_THREAD, &[1, 1, 1])?;
        stream.set_run(host::COMPUTE_USER_DATA, &[word as u32, (word >> 32) as u32, ticket, limit])?;
        let initiator = COMPUTE_SHADER_EN | if program.wave32 { CS_W32_EN } else { 0 };
        stream.raw_packet(crate::amd::defs::pkt3::DISPATCH_DIRECT, crate::gpu::packets::SHADER_TYPE_COMPUTE, &[1, 1, 1, initiator])?;
        stream.wait_memory_at_least(word + 4, ticket, Self::POLL)?;
        stream.pad_to(host_pm4::IB_ALIGNMENT_DWORDS, 0);
        Ok(stream.into_words())
    }
}

impl Drop for Device {
    /// Ends the keeper's parks, and stops naming their word before it goes.
    fn drop(&mut self) {
        self.session.end_parks();
        self.session.park.set(None);
    }
}

/// How often a wait for the paging fence looks at it, feeding the warm queues between looks.
const PAGING_POLL: Duration = Duration::from_millis(1);

impl Device {
    pub fn enumerate_adapters() -> Result<Vec<AdapterIdentity>> {
        Ok(AdapterInventory
            .adapters()?
            .into_iter()
            .map(|(_, id)| id)
            .collect())
    }

    pub fn open() -> Result<Self> {
        let requested = std::env::var_os("APS5_WDDM_DEVICE_ID").map(|value| value.into_string()
            .map_err(|_| Error::invalid("APS5_WDDM_DEVICE_ID must contain a hexadecimal PCI device ID"))).transpose()?;
        let device_id = requested.as_deref().map(|text| {
            let text = text.trim();
            u32::from_str_radix(text.strip_prefix("0x").unwrap_or(text), 16)
                .map_err(|_| Error::invalid("APS5_WDDM_DEVICE_ID must be a hexadecimal PCI device ID"))
        }).transpose()?.unwrap_or(AmdPrivateAbi::DEVICE_ID);
        Self::open_for_device(device_id)
    }

    pub fn open_for_device(device_id: u32) -> Result<Self> {
        let (adapter, identity) = AdapterInventory
            .adapters()?
            .into_iter()
            .find(|(_, id)| {
                id.device_id == device_id
                    && AmdPrivateAbi::supports_adapter(id.vendor_id, id.device_id, id.revision)
                    && AmdPrivateAbi::accepts_driver_for(id.device_id, id.driver_version)
            })
            .ok_or_else(|| {
                Error::unsupported(format!(
                    "no supported AMD v9 adapter matches PCI device {device_id:04x} (set {} to try another kernel driver)",
                    AmdPrivateAbi::UNVERIFIED_DRIVER_SWITCH
                ))
            })?;
        if !AmdPrivateAbi::verified_driver_for(identity.device_id, identity.driver_version) {
            crate::diag!(
                "[wddm] kernel driver {} was not verified for PCI {:04x}:{:04x} revision {:02x}: using it unchecked",
                identity.driver_string(),
                identity.vendor_id, identity.device_id, identity.revision
            );
        }
        crate::diag!("[wddm] opening {:04x}:{:04x} revision {:02x}, driver {}, LUID {:08x}:{:08x}",
            identity.vendor_id, identity.device_id, identity.revision, identity.driver_string(),
            identity.luid_high, identity.luid_low);
        let mut caps = D3DKMT_QUERY_GPUMMU_CAPS::default();
        let virtual_address_bits =
            if Kmt::query(adapter.0, KMTQAITYPE_QUERY_GPUMMU_CAPS, &mut caps).is_ok() {
                caps.Caps.VirtualAddressBitCount
            } else {
                0
            };
        let mut s = Session {
            adapter,
            identity,
            device: 0,
            paging: 0,
            paging_fence: MonitoredFence::NONE,
            fence_timeout: FENCE_TIMEOUT,
            va_end: va::va_end(virtual_address_bits),
            nodes: Vec::new(),
            poisoned: Cell::new(false),
            live_allocations: Cell::new(0),
            queue_timings: RefCell::new(QueueTimings::default()),
            completion_event: RefCell::new(None),
            park: Cell::new(None),
            paging_horizon: Cell::new(0),
            last_release: Cell::new(ReleaseTiming::default()),
            slow_releases: Cell::new(0),
            destroy_assumes_idle: Cell::new(true),
        };
        let mut create = D3DKMT_CREATEDEVICE::default();
        create.Anonymous.hAdapter = s.adapter.0;
        Kmt::status(unsafe { D3DKMTCreateDevice(&mut create) }, "CreateDevice")?;
        s.device = create.hDevice;
        let mut paging = D3DKMT_CREATEPAGINGQUEUE {
            hDevice: s.device,
            ..Default::default()
        };
        Kmt::status(
            unsafe { D3DKMTCreatePagingQueue(&mut paging) },
            "CreatePagingQueue",
        )?;
        s.paging = paging.hPagingQueue;
        s.paging_fence = MonitoredFence {
            object: paging.hSyncObject,
            value: paging.FenceValueCPUVirtualAddress.cast_const().cast(),
        };
        s.nodes = Self::query_nodes(&s)?;
        let node = s
            .nodes
            .iter()
            .find(|n| n.engine_type == DXGK_ENGINE_TYPE_3D)
            .map(|n| n.ordinal)
            .ok_or_else(|| Error::unsupported("no graphics node"))?;
        let session = Rc::new(s);
        let graphics = HwQueue::create(&session, QueueKind::Graphics, node)?;
        Ok(Self {
            session,
            graphics,
            compute: None,
            compute_queues: std::collections::BTreeMap::new(),
            driver: None,
            last_health_query: std::time::Instant::now(),
            pending_paging: 0,
            warm: Vec::new(),
            warm_targets: None,
            last_feed: None,
            keeper: None,
        })
    }

    fn query_nodes(s: &Session) -> Result<Vec<NodeInfo>> {
        let mut statistics = D3DKMT_QUERYSTATISTICS {
            Type: D3DKMT_QUERYSTATISTICS_ADAPTER,
            AdapterLuid: LUID {
                LowPart: s.identity.luid_low,
                HighPart: s.identity.luid_high,
            },
            ..Default::default()
        };
        Kmt::status(
            unsafe { D3DKMTQueryStatistics(&raw mut statistics) },
            "QueryStatistics",
        )?;
        let count = unsafe { statistics.QueryResult.AdapterInformation.NodeCount };
        let mut nodes = Vec::new();
        for ordinal in 0..count.min(ADAPTER_NODE_LIMIT) {
            let mut metadata = D3DKMT_NODEMETADATA {
                NodeOrdinalAndAdapterIndex: ordinal,
                ..Default::default()
            };
            if Kmt::query(s.adapter.0, KMTQAITYPE_NODEMETADATA, &mut metadata).is_ok() {
                let data = metadata.NodeData;
                let name = { data.FriendlyName };
                let end = name.iter().position(|&c| c == 0).unwrap_or(name.len());
                nodes.push(NodeInfo {
                    ordinal,
                    engine_type: data.EngineType,
                    name: String::from_utf16_lossy(&name[..end]),
                });
            }
        }
        Ok(nodes)
    }

    pub fn identity(&self) -> &AdapterIdentity {
        &self.session.identity
    }

    pub fn topology(&self) -> Result<GpuTopology> {
        GpuTopology::query(self.session.adapter.0, &self.session.identity)
    }
    /// The last serial known complete on the graphics queue.
    pub fn completed(&self) -> u64 {
        self.graphics.completed
    }
    /// The last serial known complete on `queue` (0 for a compute queue that is not open).
    pub fn completed_on(&self, queue: QueueKind) -> u64 {
        match queue {
            QueueKind::Graphics => self.graphics.completed,
            QueueKind::Compute => self.compute.as_ref().map_or(0, |queue| queue.completed),
            QueueKind::ComputeQueue(index) => self.compute_queues.get(&index).map_or(0, |queue| queue.completed),
            QueueKind::Driver => self.driver.as_ref().map_or(0, |queue| queue.completed),
            QueueKind::Keeper => self.keeper.as_ref().map_or(0, |keeper| keeper.queue.completed),
        }
    }

    /// Samples the mapped monitored fence once without polling, retiring or calling KMT.
    /// Unlike completed_on(), this is a fresh GPU/kernel-written value.
    pub fn sample_completed_on(&self, queue: QueueKind) -> Option<u64> {
        let queue = match queue {
            QueueKind::Graphics => &self.graphics,
            QueueKind::Compute => self.compute.as_ref()?,
            QueueKind::ComputeQueue(index) => self.compute_queues.get(&index)?,
            QueueKind::Driver => self.driver.as_ref()?,
            QueueKind::Keeper => &self.keeper.as_ref()?.queue,
        };
        queue.progress_fence.current()
    }

    /// Arranges one CPU event signal when this hardware queue reaches `serial`, without waiting.
    /// The caller retains `event` through device teardown and deduplicates serial registrations.
    pub(crate) fn notify_completion_on(&self, queue: QueueKind, serial: u64, event: usize) -> Result<()> {
        let queue = match queue {
            QueueKind::Graphics => Some(&self.graphics),
            QueueKind::Compute => self.compute.as_ref(),
            QueueKind::ComputeQueue(index) => self.compute_queues.get(&index),
            QueueKind::Driver => self.driver.as_ref(),
            QueueKind::Keeper => self.keeper.as_ref().map(|keeper| &keeper.queue),
        }.ok_or_else(|| Error::invalid("cannot notify completion on an unopened hardware queue"))?;
        KmtFenceWait { device: self.session.device, fence: &queue.progress_fence }.notify(serial, event as _)
    }

    pub(crate) fn driver_front_serial(&self) -> Option<u64> {
        self.driver.as_ref()?.in_flight.front().map(|batch| batch.serial)
    }

    /// Installs the single shared notification event's owner before any asynchronous waits.
    pub(crate) fn retain_completion_event<T: Send + Sync + 'static>(&self, event: Arc<T>) {
        let mut retained = self.session.completion_event.borrow_mut();
        assert!(retained.is_none(), "one completion event per device");
        *retained = Some(event);
    }

    pub fn live_allocations(&self) -> usize {
        self.session.live_allocations.get()
    }
    pub fn is_faulted(&self) -> bool {
        self.session.poisoned.get()
    }

    /// Asks the KMD for the device's execution state, then its page-fault state (faulted VA,
    /// error code, pipeline stage, flags), one D3DKMTGetDeviceState call each. Works on a
    /// quarantined device too.
    pub fn query_device_state(&self) -> DeviceState {
        DeviceState::query(self.session.device)
    }

    /// The same query as [`Self::query_device_state`].
    pub fn device_state(&self) -> DeviceState {
        self.query_device_state()
    }

    /// Opens a hardware queue on the adapter's compute node ("Compute 0", node 2 on the 8060S)
    /// and returns its KMD queue identifier.
    pub fn open_compute_queue(&mut self) -> Result<u32> {
        if let Some(queue) = &self.compute {
            return Ok(queue.id);
        }
        self.session.healthy()?;
        let node = self
            .session
            .nodes
            .iter()
            .find(|n| n.name.to_ascii_lowercase().contains("compute"))
            .map(|n| n.ordinal)
            .ok_or_else(|| Error::unsupported("the adapter reports no compute node"))?;
        let queue = HwQueue::create(&self.session, QueueKind::Compute, node)?;
        let id = queue.id;
        self.compute = Some(queue);
        Ok(id)
    }

    pub fn open_guest_compute_queue(&mut self, index: u8) -> Result<u32> {
        if index == 0 { return self.open_compute_queue(); }
        if index > MAX_GUEST_COMPUTE_QUEUE { return Err(Error::invalid("compute queue index exceeds the guest queue range")); }
        if let Some(queue) = self.compute_queues.get(&index) { return Ok(queue.id); }
        self.session.healthy()?;
        let node = self.compute_node()?;
        let queue = HwQueue::create(&self.session, QueueKind::ComputeQueue(index), node)?;
        let id = queue.id;
        self.compute_queues.insert(index, queue);
        Ok(id)
    }

    /// Opens [`QueueKind::Driver`], a hardware queue of the driver's own on the compute node, and
    /// returns its KMD queue identifier. No title submission goes there.
    pub fn open_driver_queue(&mut self) -> Result<u32> {
        if let Some(queue) = &self.driver {
            return Ok(queue.id);
        }
        self.session.healthy()?;
        let node = self.compute_node()?;
        let queue = HwQueue::create(&self.session, QueueKind::Driver, node)?;
        let id = queue.id;
        self.driver = Some(queue);
        Ok(id)
    }

    fn compute_node(&self) -> Result<u32> {
        self.session
            .nodes
            .iter()
            .find(|n| n.name.to_ascii_lowercase().contains("compute"))
            .map(|n| n.ordinal)
            .ok_or_else(|| Error::unsupported("the adapter reports no compute node"))
    }

    pub fn check_async_health(&mut self) -> Result<()> {
        self.session.healthy()?;
        if self.last_health_query.elapsed() < std::time::Duration::from_millis(250) { return Ok(()); }
        self.last_health_query = std::time::Instant::now();
        let state = self.query_device_state();
        if state.execution.is_some_and(|state| state != ExecutionState::Active) {
            self.session.poison(&format!("asynchronous GPU execution failed: {state}"));
            return Err(Error::new(ErrorKind::DeviceLost, format!("asynchronous GPU execution failed: {state}")));
        }
        Ok(())
    }

    /// A buffer whose GPU mapping permits instruction fetch, for shader code. The AMD private
    /// allocation records are those of a cached data buffer; executability is the OS GPU-VA
    /// protection (`Execute`), which the KMD turns into executable page-table entries.
    pub fn allocate_executable(&mut self, requested: usize) -> Result<Buffer> {
        self.allocate_kind(requested, MemoryKind::Code)
    }

    /// This process's video-memory budget and usage in the local and non-local segment groups.
    pub fn video_memory(&self) -> Result<VideoMemory> {
        let query = |group: D3DKMT_MEMORY_SEGMENT_GROUP| -> Result<SegmentUsage> {
            let mut info = D3DKMT_QUERYVIDEOMEMORYINFO {
                hProcess: ptr::null_mut(),
                hAdapter: self.session.adapter.0,
                MemorySegmentGroup: group,
                ..Default::default()
            };
            Kmt::status(
                unsafe { D3DKMTQueryVideoMemoryInfo(&mut info) },
                "QueryVideoMemoryInfo",
            )?;
            Ok(SegmentUsage {
                budget: info.Budget,
                usage: info.CurrentUsage,
            })
        };
        Ok(VideoMemory {
            local: query(D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL)?,
            non_local: query(D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL)?,
        })
    }

    /// A buffer of `kind` anywhere in the runtime VA window.
    pub fn allocate_kind(&mut self, requested: usize, kind: MemoryKind) -> Result<Buffer> {
        Ok(Buffer {
            allocation: Rc::new(allocate_raw(
                &self.session,
                requested,
                kind,
            )?),
        })
    }

    /// A buffer of `kind` at the GPU address `address`, which nothing may hold yet: where a
    /// frame snapshot's driver memory was (PLAN.html §15.4). The driver itself never chooses
    /// addresses for its memory.
    #[cfg(feature = "capture")]
    pub fn allocate_kind_at(&mut self, address: u64, requested: usize, kind: MemoryKind) -> Result<Buffer> {
        if address == 0 || address % GPU_PAGE_BYTES as u64 != 0 {
            return Err(Error::invalid(format!("0x{address:x} is not a page-aligned GPU address")));
        }
        Ok(Buffer { allocation: Rc::new(allocate_raw_at(&self.session, requested, kind, address)?) })
    }

    /// Device memory in the local heap (PAL's `GpuHeapLocal`), at `address` (anywhere in the
    /// runtime window when it is 0) and mapped for the CPU, the last-level cache on when `mall`:
    /// the frame player puts a snapshot's memory there to measure what the place of guest memory
    /// costs (B103, B104). The driver itself never allocates from the local heap.
    #[cfg(feature = "capture")]
    pub fn allocate_local(&mut self, requested: usize, address: u64, mall: bool) -> Result<Buffer> {
        self.session.healthy()?;
        if requested == 0 || requested > u32::MAX as usize - (AmdPrivateAbi::BUFFER_ALIGNMENT - 1) || address % GPU_PAGE_BYTES as u64 != 0 {
            return Err(Error::invalid("local memory of no size, too large, or at an address off a page"));
        }
        let size = requested.next_multiple_of(AmdPrivateAbi::BUFFER_ALIGNMENT);
        let policy = CachePolicy { mtype: CachePolicy::GL2_CACHED.mtype, mall_policy: if mall { 0 } else { CachePolicy::GL2_CACHED.mall_policy } };
        let (private_data, records) = AmdPrivateAbi.local_allocation_with(size as u32, policy);
        Ok(Buffer { allocation: Rc::new(allocate_records_at(&self.session, size, MemoryKind::Data, address, &private_data, records)?) })
    }

    /// An attribute ring in the runtime window, GL2-cached, with room to start on a 2 MiB
    /// boundary.
    pub fn allocate_attribute_ring(&mut self) -> Result<AttributeRing> {
        self.allocate_ge_rings(va::ATTRIBUTE_RING_BYTES as u32)
    }

    pub fn allocate_ge_rings(&mut self, bytes: u32) -> Result<AttributeRing> {
        let buffer = self.allocate_kind(
            (u64::from(bytes) + va::ATTRIBUTE_RING_ALIGNMENT) as usize,
            MemoryKind::Device,
        )?;
        let address = buffer
            .address()
            .next_multiple_of(va::ATTRIBUTE_RING_ALIGNMENT);
        Ok(AttributeRing { buffer, address })
    }

    /// Reserves the GPU VA window `[base, base + size)` (64 KiB aligned) with the adapter, so
    /// later mappings can be placed at fixed addresses inside it and nothing else lands there.
    pub fn reserve_va(&mut self, base: u64, size: u64) -> Result<VaReservation> {
        self.reserve_va_with(base, size, D3DDDIGPUVA_RESERVE_NO_ACCESS)
    }

    /// As [`Self::reserve_va`], except that every address the reservation leaves unmapped reads
    /// zero and drops writes instead of faulting the device (`D3DDDIGPUVA_RESERVE_ZERO`, what
    /// tiled resources map their null tiles to).
    pub fn reserve_va_zero(&mut self, base: u64, size: u64) -> Result<VaReservation> {
        self.reserve_va_with(base, size, D3DDDIGPUVA_RESERVE_ZERO)
    }

    fn reserve_va_with(&mut self, base: u64, size: u64, kind: i32) -> Result<VaReservation> {
        self.session.healthy()?;
        let end = base.checked_add(size);
        if base == 0
            || size == 0
            || base % RESERVATION_ALIGNMENT != 0
            || size % RESERVATION_ALIGNMENT != 0
            || end.is_none_or(|end| end - 1 > self.session.va_end)
        {
            return Err(Error::invalid(format!(
                "VA window 0x{base:x}+0x{size:x} is not 64 KiB aligned below va_end 0x{:x}",
                self.session.va_end
            )));
        }
        let mut reserve = D3DDDI_RESERVEGPUVIRTUALADDRESS {
            BaseAddress: base,
            Size: size,
            ..Default::default()
        };
        // Mapping the zero page is a paging operation: such a reservation names the paging
        // queue, and its fence is waited for below.
        if kind == D3DDDIGPUVA_RESERVE_ZERO {
            reserve.Anonymous1.hPagingQueue = self.session.paging;
        } else {
            reserve.Anonymous1.hAdapter = self.session.adapter.0;
        }
        reserve.Anonymous2.ReservationType = kind;
        Kmt::status(
            unsafe { D3DKMTReserveGpuVirtualAddress(&mut reserve) },
            "ReserveGpuVirtualAddress",
        )?;
        let reservation = VaReservation {
            inner: Rc::new(Reservation::new(
                &self.session,
                reserve.VirtualAddress,
                size,
            )),
        };
        if reserve.VirtualAddress != base {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!(
                    "ReserveGpuVirtualAddress placed 0x{:x} instead of 0x{base:x}",
                    reserve.VirtualAddress
                ),
            ));
        }
        let paging = unsafe { reserve.Anonymous4.PagingFenceValue };
        if paging != 0 {
            self.session.wait_paging(paging)?;
        }
        Ok(reservation)
    }

    /// Imports `bytes` of host memory at `memory` as a pinned AMD allocation (lfrb's
    /// host-pointer records) mapped at the fixed GPU address `address` inside `reservation`, and
    /// makes it resident. `memory` and `address` are page aligned and `bytes` is a whole number
    /// of pages, at most 128 MiB. The allocation uses the GL2 policy `cache`. The CPU view of
    /// the returned buffer is `memory` itself.
    ///
    /// # Safety
    ///
    /// `memory` must stay committed, readable and writable, and must not be freed or
    /// re-protected while the buffer or any submission that uses it lives.
    pub unsafe fn import_host_memory_with(
        &mut self,
        memory: *mut u8,
        bytes: usize,
        address: u64,
        reservation: &VaReservation,
        cache: ImportCache,
    ) -> Result<Buffer> {
        self.session.healthy()?;
        let page = AmdPrivateAbi::HOST_ALIGNMENT;
        if memory.is_null()
            || memory as usize % page != 0
            || bytes == 0
            || bytes % page != 0
            || bytes > HOST_IMPORT_MAX_BYTES
        {
            return Err(Error::invalid(format!(
                "host import of 0x{bytes:x} bytes at {memory:p} is not whole pages of at most 128 MiB"
            )));
        }
        check_fixed(&self.session, reservation, address, bytes, page as u64)?;
        let policy = match cache {
            ImportCache::Bypass => CachePolicy::GL2_BYPASS,
            ImportCache::Cached => CachePolicy::GL2_CACHED,
            ImportCache::Noncoherent => CachePolicy::GL2_NONCOHERENT,
            ImportCache::Coherent => CachePolicy::GL2_COHERENT,
        };
        let (private_data, mut records) = AmdPrivateAbi.host_allocation_with_policy(bytes as u32, address, policy);
        let mut a = Allocation::new(&self.session, MemoryKind::Data);
        a.size = bytes;
        a.reservation = Some(reservation.inner.clone());
        let mut info = D3DDDI_ALLOCATIONINFO2 {
            pPrivateDriverData: records.as_mut_ptr().cast(),
            PrivateDriverDataSize: records.len() as u32,
            VidPnSourceId: u32::MAX,
            ..Default::default()
        };
        info.Anonymous1.pSystemMem = memory.cast_const().cast();
        info.Anonymous2.Priority = D3DDDI_ALLOCATIONPRIORITY_NORMAL;
        create_allocation(&self.session, &mut a, &private_data, &mut info)?;
        let paging = map_and_queue_resident(&self.session, &mut a, address)?;
        self.pending_paging = self.pending_paging.max(paging);
        a.cpu = memory;
        Ok(Buffer {
            allocation: Rc::new(a),
        })
    }

    /// Leaves the paging work queued since the last call to the GPU: every hardware queue waits
    /// for it on the GPU before its next batch, and this thread does not wait at all. PAL makes
    /// a queue wait for its mapping fence the same way after a remap (`Transport::WaitQueue`,
    /// D153). Mappings only GPU work reads need nothing more; what the CPU does next with memory
    /// a mapping change let go of (destroying it, unmapping its alias) still needs
    /// [`Self::settle_paging`].
    pub fn defer_paging(&mut self) {
        let target = std::mem::take(&mut self.pending_paging);
        if target > self.session.paging_horizon.get() {
            self.session.paging_horizon.set(target);
        }
    }

    /// Waits for the paging work imports queued since the last call. The wait looks at the
    /// fence and feeds the warm queues between looks (B106); without a CPU-visible fence value,
    /// and past the deadline, it blocks on the fence, which quarantines the device on a timeout.
    pub fn settle_paging(&mut self) -> Result<()> {
        let target = std::mem::take(&mut self.pending_paging);
        if target == 0 {
            return Ok(());
        }
        let started = std::time::Instant::now();
        crate::gpu::agc::service_trace(format_args!("wait for paging fence {target}"));
        let settled = loop {
            match self.session.paging_fence.current() {
                Some(value) if value >= target => {
                    fence(Ordering::SeqCst);
                    break Ok(());
                }
                Some(_) if started.elapsed() < PAGING_TIMEOUT => {
                    if let Err(error) = self.feed_warm(std::time::Instant::now()) {
                        break Err(error);
                    }
                    std::thread::sleep(PAGING_POLL);
                }
                _ => break self.session.wait_paging(target),
            }
        };
        self.session.queue_timings.borrow_mut().paging_nanos += started.elapsed().as_nanos();
        crate::gpu::agc::service_trace(format_args!("paging fence {target} after {:?}", started.elapsed()));
        settled
    }

    /// Keeps hardware queue `kind` schedulable from now on: when it has had no work for
    /// [`KEEP_ALIVE`], [`Self::feed_warm`] gives it an empty batch. `fed` is when work last went
    /// there (long ago for a queue that has never run, so it gets one at the next look).
    pub fn keep_warm(&mut self, kind: QueueKind, fed: std::time::Instant) -> Result<()> {
        if self.warm_targets.is_none() {
            self.warm_targets = Some(self.share_targets(&[])?);
        }
        if !self.warm.iter().any(|warm| warm.kind == kind) {
            self.warm.push(WarmQueue { kind, fed, pending: None });
        }
        Ok(())
    }

    /// Gives every warm queue idle for [`KEEP_ALIVE`] an empty batch, one at a time, while its
    /// previous one is done (D90, D91). The device thread calls it at each poll, and the device
    /// Ends the keeper's parks now (D135), as freeing memory does: a failing process feeds the
    /// keeper no more (D149).
    pub fn end_parks(&self) {
        self.session.end_parks();
    }

    /// itself wherever it may wait long (between imports, waiting for paging), so that no step
    /// leaves a queue to go cold (B106). An empty batch uses no memory: it waits for no paging.
    pub fn feed_warm(&mut self, now: std::time::Instant) -> Result<()> {
        if let Some(last) = self.last_feed.replace(now) {
            let gap = now.saturating_duration_since(last).as_nanos();
            let mut timings = self.session.queue_timings.borrow_mut();
            timings.warm_gap_nanos = timings.warm_gap_nanos.max(gap);
        }
        if self.session.healthy().is_err() {
            return Ok(());
        }
        self.keep_parks()?;
        let Some(targets) = self.warm_targets.clone() else { return Ok(()) };
        self.poll();
        for index in 0..self.warm.len() {
            let (kind, fed, pending) = (self.warm[index].kind, self.warm[index].fed, self.warm[index].pending);
            if pending.is_some_and(|serial| self.completed_on(kind) < serial)
                || now.saturating_duration_since(fed) < KEEP_ALIVE
                || !self.hw_queue(kind).is_ok_and(|queue| queue.in_flight.len() < MAX_IN_FLIGHT)
            {
                continue;
            }
            let held = Held::Shared { set: targets.clone(), extra: Vec::new() };
            let serial = self.hw_queue(kind)?.submit_images(&[], &[WARM_BATCH.to_vec()], held)?;
            self.session.queue_timings.borrow_mut().warm_batches += 1;
            let warm = &mut self.warm[index];
            warm.pending = Some(serial);
            warm.fed = now;
        }
        Ok(())
    }

    /// Keeps the compute engine active from now on with `program` (D135): a queue of its own runs
    /// parks, two at a time, topped up at every look at the warm queues ([`Self::feed_warm`]).
    pub fn keep_engine_active(&mut self, program: ParkProgram) -> Result<()> {
        self.session.healthy()?;
        if self.keeper.is_some() {
            return Err(Error::invalid("the compute engine is kept active already"));
        }
        let node = self.compute_node()?;
        let queue = HwQueue::create(&self.session, QueueKind::Keeper, node)?;
        let mut word = self.allocate_kind(4096, MemoryKind::Readback)?;
        word.fill(0)?;
        let (base, _) = word.mapping().ok_or_else(|| Error::invalid("the keeper's word is not CPU-mapped"))?;
        let base = std::ptr::NonNull::new(base.cast::<u32>()).ok_or_else(|| Error::invalid("the keeper's word is not CPU-mapped"))?;
        let targets = self.share_targets(&[&program.code, &word])?;
        let host = crate::agc::cmd::HostGeneration::for_isa(crate::gpu::target::host_target(self.identity()));
        self.keeper = Some(Keeper { host, queue, program, word, targets, ticket: 0 });
        // The word stays named until the device drops, which ends the parks first.
        self.session.park.set(Some((base, 0)));
        self.keep_parks()
    }

    /// Tops the keeper up to [`Keeper::PARKS`] parks.
    fn keep_parks(&mut self) -> Result<()> {
        let Some(keeper) = &mut self.keeper else { return Ok(()) };
        keeper.queue.poll();
        while keeper.queue.submitted - keeper.queue.completed < Keeper::PARKS {
            let ticket = keeper.ticket.wrapping_add(1);
            let image = keeper.image(ticket)?;
            let held = Held::Shared { set: keeper.targets.clone(), extra: Vec::new() };
            keeper.queue.submit_images(&[], &[image], held)?;
            keeper.ticket = ticket;
            // Freeing memory sets the word to the newest ticket, which ends every park.
            if let Some((word, _)) = self.session.park.get() {
                self.session.park.set(Some((word, ticket)));
            }
            self.session.queue_timings.borrow_mut().parks += 1;
        }
        Ok(())
    }

    /// Work went to `queue`: a warm queue needs no empty batch for a while.
    fn fed(&mut self, queue: QueueKind) {
        if let Some(warm) = self.warm.iter_mut().find(|warm| warm.kind == queue) {
            warm.fed = std::time::Instant::now();
        }
    }

    pub fn take_queue_timings(&self) -> QueueTimings { std::mem::take(&mut *self.session.queue_timings.borrow_mut()) }

    /// What releasing this device's last allocation cost in the kernel (B118).
    pub fn last_release(&self) -> ReleaseTiming {
        self.session.last_release.get()
    }

    /// Whether DestroyAllocation2 is told that the allocation is not in use (B118, D154); on by
    /// default. No queued submission uses an allocation when the backend releases it: a
    /// submission keeps what it uses until it retires. Without the flag the kernel waits for all
    /// of the device's submitted work before it releases a host import, a graphics batch waiting
    /// in its IB for the thread that releases included; off only to show that wait.
    pub fn destroy_assuming_idle(&self, on: bool) {
        self.session.destroy_assumes_idle.set(on);
    }

    /// Queues host-format PM4 as one IB on the graphics queue without waiting and
    /// returns its serial; see [`Self::queue_host`]. Track completion with [`Self::wait`] or
    /// [`Self::poll`]; CPU access to the targets also waits for it.
    pub fn submit_host(&mut self, words: &[u32], targets: &[&Buffer]) -> Result<u64> {
        self.queue_host(words, targets, SubmitLayout::Single)
    }

    /// Queues host-format PM4 on the graphics queue without waiting and returns its serial for
    /// [`Self::wait`]. The targets stay allocated until the submission retires. A failed submission or an
    /// unconfirmed completion quarantines the device.
    pub fn queue_host(
        &mut self,
        words: &[u32],
        targets: &[&Buffer],
        layout: SubmitLayout,
    ) -> Result<u64> {
        self.queue_host_on(QueueKind::Graphics, words, targets, layout)
    }

    /// [`Self::queue_host`] on either queue.
    pub fn queue_host_on(
        &mut self,
        queue: QueueKind,
        words: &[u32],
        targets: &[&Buffer],
        layout: SubmitLayout,
    ) -> Result<u64> {
        self.session.healthy()?;
        self.settle_paging()?;
        let held = self.hold(targets)?;
        let serial = self.hw_queue(queue)?.submit(words, Held::Listed(held), layout)?;
        self.fed(queue);
        Ok(serial)
    }

    /// Queues IBs already written, each a multiple of 8 dwords, on `queue` without waiting and
    /// returns the submission's serial. `targets` are what they use besides the IBs.
    pub fn queue_images(&mut self, queue: QueueKind, images: &[Vec<u32>], targets: &Rc<TargetSet>) -> Result<u64> {
        self.queue_images_after(queue, &[], images, targets)
    }

    /// [`Self::queue_images`] after the state-restore IB `preamble` (see `HwQueue::submit_images`).
    pub fn queue_images_after(&mut self, queue: QueueKind, preamble: &[u32], images: &[Vec<u32>], targets: &Rc<TargetSet>) -> Result<u64> {
        self.queue_images_after_with_extra(queue, preamble, images, targets, &[])
    }

    /// A stable resident set plus private allocations used only by this submission. The extras
    /// get their own fence uses and are retained without rebuilding or walking the shared set.
    pub fn queue_images_after_with_extra(&mut self, queue: QueueKind, preamble: &[u32], images: &[Vec<u32>], targets: &Rc<TargetSet>, extra: &[&Buffer]) -> Result<u64> {
        AmdPrivateAbi.validate_ib_count(images.len() + usize::from(!preamble.is_empty()))?;
        self.session.healthy()?;
        self.settle_paging()?;
        if !Rc::ptr_eq(&self.session, &targets.session) {
            return Err(Error::invalid("submission targets belong to another device"));
        }
        let extra = self.hold(extra)?;
        let serial = self.hw_queue(queue)?.submit_images(preamble, images, Held::Shared { set: targets.clone(), extra })?;
        self.fed(queue);
        Ok(serial)
    }

    /// Holds `targets` as one set a run of submissions shares ([`Self::queue_images`]). Dropping
    /// it lets a buffer go once the submissions that used it have retired.
    pub fn share_targets(&self, targets: &[&Buffer]) -> Result<Rc<TargetSet>> {
        let members = self.hold(targets)?;
        let started = std::time::Instant::now();
        let set = TargetSet::new(self.session.clone(), members);
        let mut timings = self.session.queue_timings.borrow_mut();
        timings.hold_nanos += started.elapsed().as_nanos();
        timings.target_sets += 1;
        Ok(set)
    }

    fn hw_queue(&mut self, queue: QueueKind) -> Result<&mut HwQueue> {
        match queue {
            QueueKind::Graphics => Ok(&mut self.graphics),
            QueueKind::Compute => self
                .compute
                .as_mut()
                .ok_or_else(|| Error::invalid("the compute queue is not open")),
            QueueKind::ComputeQueue(index) => self.compute_queues.get_mut(&index).ok_or_else(|| Error::invalid("the guest compute queue is not open")),
            QueueKind::Driver => self.driver.as_mut().ok_or_else(|| Error::invalid("the driver's queue is not open")),
            QueueKind::Keeper => self.keeper.as_mut().map(|keeper| &mut keeper.queue).ok_or_else(|| Error::invalid("the keeper is not running")),
        }
    }

    pub fn can_queue_host_on(&mut self, queue: QueueKind) -> bool {
        self.poll();
        self.hw_queue(queue).is_ok_and(|queue| queue.in_flight.len() < MAX_IN_FLIGHT)
    }

    /// Waits until graphics submission `serial` has completed, then releases what finished
    /// submissions held.
    pub fn wait(&mut self, serial: u64) -> Result<()> {
        self.graphics.wait(serial)
    }

    /// [`Self::wait`] for a submission on either queue.
    pub fn wait_on(&mut self, queue: QueueKind, serial: u64) -> Result<()> {
        self.hw_queue(queue)?.wait(serial)
    }

    /// Waits until every queue is idle.
    pub fn wait_idle(&mut self) -> Result<()> {
        let serial = self.graphics.submitted;
        self.graphics.wait(serial)?;
        if let Some(compute) = &mut self.compute {
            let serial = compute.submitted;
            compute.wait(serial)?;
        }
        for compute in self.compute_queues.values_mut() { compute.wait(compute.submitted)?; }
        if let Some(driver) = &mut self.driver {
            let serial = driver.submitted;
            driver.wait(serial)?;
        }
        Ok(())
    }

    /// True when every queue had completed its submissions at the last [`Self::poll`].
    pub fn is_idle(&self) -> bool {
        let optional = self.compute.iter().chain(&self.driver);
        std::iter::once(&self.graphics).chain(optional).chain(self.compute_queues.values()).all(|queue| queue.completed >= queue.submitted)
    }

    /// Retires every submission the progress fences show complete and returns the graphics
    /// queue's completed serial. Never blocks.
    pub fn poll(&mut self) -> u64 {
        for compute in self.compute_queues.values_mut() { compute.poll(); }
        if let Some(compute) = &mut self.compute {
            compute.poll();
        }
        if let Some(driver) = &mut self.driver {
            driver.poll();
        }
        if let Some(keeper) = &mut self.keeper {
            keeper.queue.poll();
        }
        self.graphics.poll()
    }

    fn hold(&self, targets: &[&Buffer]) -> Result<Vec<Rc<Allocation>>> {
        let started = std::time::Instant::now();
        let held = targets
            .iter()
            .map(|target| {
                if Rc::ptr_eq(&self.session, &target.allocation.session) {
                    Ok(target.allocation.clone())
                } else {
                    Err(Error::invalid(
                        "submission target belongs to another device",
                    ))
                }
            })
            .collect();
        let mut timings = self.session.queue_timings.borrow_mut();
        timings.hold_nanos += started.elapsed().as_nanos();
        timings.targets += targets.len() as u64;
        held
    }
}

impl Device {
}
