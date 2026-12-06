//! The amdgpu device and guest window behind [`GuestResidency`] (D157): the residency itself is
//! the one the WDDM device uses; only where a backing's pages come from differs. On Linux they
//! are runs of AnyPS5's memfd ([`SharedRuns`]), imported through udmabuf.

use super::{import_budget, GuestResidency, ImportCache, LocalMemory, Queue, ResidencyDevice, ResidencyOptions, ResidencyWindow};
use crate::{
    backend::libdrm_amdgpu::{Buffer, Device, GuestWindow, QueueKind, TargetSet},
    Error, Result,
};
use std::{
    cell::Cell,
    ffi::c_void,
    os::fd::{AsRawFd, OwnedFd},
    ptr::NonNull,
    rc::Rc,
    sync::atomic::{AtomicBool, Ordering},
};

/// Set while a residency's guest window exists in this process.
static GUEST_WINDOW: AtomicBool = AtomicBool::new(false);

/// What the guest memory hands the window for a backing ([`super::GuestMemory::map_backing`]): a
/// memfd (a duplicate) and its runs (offset, bytes) in guest order. The window closes the memfd
/// once it has imported the pages, which the import then holds: a backing keeps no descriptor.
pub struct SharedRuns {
    pub file: Cell<Option<OwnedFd>>,
    pub runs: Vec<(u64, u64)>,
}

/// The guest GPU VA window and its mirror at guest VA + 2^40.
pub struct LinuxWindow {
    window: GuestWindow,
}

impl LinuxWindow {
    pub fn guest_window(&self) -> &GuestWindow {
        &self.window
    }
}

impl Drop for LinuxWindow {
    fn drop(&mut self) {
        GUEST_WINDOW.store(false, Ordering::Release);
    }
}

impl GuestResidency<LinuxWindow> {
    /// The open sequence (§9.2): the guest window and the mirror window, and the import budget.
    /// One guest window per process.
    pub fn open(device: &mut Device, options: &ResidencyOptions) -> Result<Self> {
        if GUEST_WINDOW.swap(true, Ordering::AcqRel) {
            return Err(Error::invalid("a guest window is already reserved in this process"));
        }
        let opened = (|| {
            let mut window = device.reserve_guest_window(options.window_base, options.window_end)?;
            window.reserve_mirror(device)?;
            // Imports pin the memfd's pages in system memory (udmabuf), so the default budget is
            // half of GTT, not of the carve-out. APS5_IMPORT_BUDGET_MIB overrides it.
            let system = device.video_memory()?.non_local.budget;
            let requested = std::env::var("APS5_IMPORT_BUDGET_MIB")
                .ok()
                .and_then(|value| value.trim().parse::<u64>().ok())
                .map_or(options.import_budget, |mib| mib << 20);
            let budget = import_budget(requested, system);
            crate::diag!("[agc-rust] residency: import budget {} MiB (GTT {} MiB)", budget >> 20, system >> 20);
            Ok(GuestResidency::new(LinuxWindow { window }, budget))
        })();
        if opened.is_err() {
            GUEST_WINDOW.store(false, Ordering::Release);
        }
        opened
    }
}

impl ResidencyDevice for Device {
    fn completed(&mut self, queue: Queue) -> u64 {
        self.poll();
        self.completed_on(QueueKind::from(queue))
    }

    fn wait_idle(&mut self) -> Result<()> {
        Device::wait_idle(self)
    }

    fn is_lost(&self) -> bool {
        self.is_faulted()
    }

    fn local_memory(&self) -> Result<LocalMemory> {
        let local = self.video_memory()?.local;
        Ok(LocalMemory { usage: local.usage, budget: local.budget })
    }
}

impl ResidencyWindow for LinuxWindow {
    type Device = Device;
    type Import = Buffer;
    type Targets = Rc<TargetSet>;

    fn share_targets(&self, device: &Device, targets: &[&Buffer]) -> Result<Rc<TargetSet>> {
        device.share_targets(targets)
    }

    fn sparse_zero(&mut self, device: &mut Device, range: super::GuestRange) -> Result<()> {
        self.window.sparse_zero(device, range.address, range.bytes)
    }

    fn base(&self) -> u64 {
        self.window.base()
    }

    fn end(&self) -> u64 {
        self.window.end()
    }

    /// `alias` is a [`SharedRuns`] the guest memory made for this backing.
    unsafe fn import_backing(&mut self, device: &mut Device, id: u64, guest: u64, bytes: u64, alias: NonNull<c_void>, cache: ImportCache) -> Result<()> {
        // SAFETY: on Linux the guest memory's backing aliases are `SharedRuns`, alive until
        // `unmap_backing`, which comes after `release_backing`.
        let shared = unsafe { alias.cast::<SharedRuns>().as_ref() };
        let file = shared.file.take().ok_or_else(|| Error::invalid(format!("backing {id}: its memfd was imported already")))?;
        self.window.import_backing(device, id, guest, bytes, file.as_raw_fd(), &shared.runs, cache)
    }

    fn bind_backing(&mut self, device: &mut Device, guest: u64, bytes: u64, id: u64, offset: u64) -> Result<()> {
        self.window.bind_backing(device, guest, bytes, id, offset)
    }

    fn release_bindings(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        self.window.release_bindings(device, guest, bytes)
    }

    fn release_bindings_zero(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        self.window.release_bindings_zero(device, guest, bytes)
    }

    fn split_binding(&mut self, at: u64) {
        self.window.split_binding(at);
    }

    fn binding_backings(&self, guest: u64, bytes: u64) -> Vec<u64> {
        self.window.binding_backings(guest, bytes)
    }

    fn bindings_idle(&self, guest: u64, bytes: u64) -> bool {
        self.window.bindings_idle(guest, bytes)
    }

    fn release_backing(&mut self, device: &mut Device, id: u64) -> Result<()> {
        self.window.release_backing(device, id)
    }

    fn backing_at(&self, id: u64) -> Option<&Buffer> {
        self.window.backing(id)
    }

    fn mirror_detach(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        self.window.detach_mirror(device, guest, bytes).map(|_| ())
    }

    fn mirror_attach(&mut self, device: &mut Device, guest: u64) -> Result<()> {
        self.window.attach_mirror(device, guest).map(|_| ())
    }

    fn mirror_idle(&self, guest: u64) -> bool {
        self.window.mirror_idle(guest)
    }

    fn mirror_can_invalidate(&self, guest: u64, bytes: u64) -> bool { self.window.can_invalidate_mirror(guest, bytes) }

    fn mirror_invalidate(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<u64> {
        self.window.invalidate_mirror(device, guest, bytes)
    }

    fn mirror_memory(&self, guest: u64) -> Option<&Buffer> {
        self.window.mirror_memory(guest)
    }

    fn mirror_targets(&self, guest: u64, bytes: u64) -> Option<Vec<&Buffer>> {
        self.window.mirror_targets(guest, bytes)
    }
}
