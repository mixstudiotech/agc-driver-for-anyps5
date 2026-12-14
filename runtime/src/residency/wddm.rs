//! The WDDM device and guest window behind [`GuestResidency`].

use super::{
    import_budget, GuestResidency, ImportCache, LocalMemory, Queue, ResidencyDevice, ResidencyOptions,
    ResidencyWindow,
};
use crate::{
    backend::wddm::{Buffer, Device, GuestWindow, QueueKind, TargetSet, VaReservation},
    Error, ErrorKind, Result,
};
use std::{
    ffi::c_void,
    ptr::NonNull,
    rc::Rc,
    sync::atomic::{AtomicBool, Ordering},
};

/// Set while a residency's guest window is reserved in this process. A D3D12 device created
/// before it would take the window's addresses (S1-r3), so v5 `presenter_create` checks it.
static GUEST_WINDOW: AtomicBool = AtomicBool::new(false);

/// Whether a guest window is reserved in this process: from [`GuestResidency::open`] until the
/// residency is closed or dropped.
pub fn guest_window_reserved() -> bool {
    GUEST_WINDOW.load(Ordering::Acquire)
}

/// The guest GPU VA window and its mirror at guest VA + 2^40.
pub struct WddmWindow {
    window: GuestWindow,
}

impl WddmWindow {
    /// The backend's guest window, with the imports this residency made in it.
    pub fn guest_window(&self) -> &GuestWindow {
        &self.window
    }

    /// `[va::HOST_COPY_BASE, va::HOST_COPY_END)`: the mirror window, where every import is
    /// mapped again at guest VA + 2^40.
    pub fn host_copy(&self) -> &VaReservation {
        self.window.mirror_reservation().expect("the residency's guest window reserves its mirror")
    }
}

impl Drop for WddmWindow {
    fn drop(&mut self) {
        GUEST_WINDOW.store(false, Ordering::Release);
    }
}

impl GuestResidency<WddmWindow> {
    /// The open sequence (§9.2): reserves the guest window and the mirror window, and sets the
    /// import budget. Call it right after [`Device::open`], before the device opens further
    /// queues, rings or pools and before any D3D12 device exists in the process. One guest window
    /// per process.
    pub fn open(device: &mut Device, options: &ResidencyOptions) -> Result<Self> {
        if GUEST_WINDOW.swap(true, Ordering::AcqRel) {
            return Err(Error::invalid(
                "a guest window is already reserved in this process",
            ));
        }
        let opened = open_windows(device, options);
        if opened.is_err() {
            GUEST_WINDOW.store(false, Ordering::Release);
        }
        opened
    }
}

fn open_windows(
    device: &mut Device,
    options: &ResidencyOptions,
) -> Result<GuestResidency<WddmWindow>> {
    // Guest memory no import maps faults the device, as on PS5; the partially resident (PRT)
    // ranges the guest registers read zero through Zero PTEs ([`GuestResidency::sparse_reserve`]).
    let mut window = device
        .reserve_guest_window(options.window_base, options.window_end)
        .map_err(|error| match error.kind {
            ErrorKind::System => Error::new(
                ErrorKind::System,
                format!(
                    "{error}; was a D3D12 device created before the guest window was reserved?"
                ),
            ),
            _ => error,
        })?;
    // Mirror addresses no import or driver memory maps read zero rather than faulting the
    // device (for example, an image descriptor computed at run time).
    window.reserve_mirror(device)?;
    let local = device.video_memory()?.local.budget;
    // APS5_IMPORT_BUDGET_MIB overrides the default (half of the local segment budget): imports
    // pin guest system memory, not the GPU's carve-out, and a budget below what a frame touches
    // releases and re-imports guest memory every frame, waiting for the GPU each time.
    let requested = std::env::var("APS5_IMPORT_BUDGET_MIB")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .map_or(options.import_budget, |mib| mib << 20);
    let budget = import_budget(requested, local);
    crate::diag!(
        "[agc-rust] residency: import budget {} MiB (local segment budget {} MiB)",
        budget >> 20,
        local >> 20
    );
    Ok(GuestResidency::new(WddmWindow { window }, budget))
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

    fn settle_paging(&mut self) -> Result<()> {
        Device::settle_paging(self)
    }

    fn defer_paging(&mut self) -> Result<()> {
        Device::defer_paging(self);
        Ok(())
    }

    fn local_memory(&self) -> Result<LocalMemory> {
        let local = self.video_memory()?.local;
        Ok(LocalMemory {
            usage: local.usage,
            budget: local.budget,
        })
    }
}

/// `done`, after the device has looked at its warm queues: a window operation is a kernel call,
/// and a scene's first frame makes hundreds of them in one device-thread step (B106).
fn fed(done: Result<()>, device: &mut Device) -> Result<()> {
    done?;
    device.feed_warm(std::time::Instant::now())
}

impl ResidencyWindow for WddmWindow {
    type Device = Device;
    type Import = Buffer;
    type Targets = Rc<TargetSet>;

    fn share_targets(&self, device: &Device, targets: &[&Buffer]) -> Result<Rc<TargetSet>> {
        device.share_targets(targets)
    }

    fn sparse_zero(&mut self, device: &mut Device, range: super::GuestRange) -> Result<()> {
        fed(self.window.sparse_zero(device, range.address, range.bytes), device)
    }

    fn base(&self) -> u64 {
        self.window.base()
    }

    fn end(&self) -> u64 {
        self.window.end()
    }

    unsafe fn import_backing(
        &mut self,
        device: &mut Device,
        id: u64,
        guest: u64,
        bytes: u64,
        alias: NonNull<c_void>,
        cache: ImportCache,
    ) -> Result<()> {
        // SAFETY: the caller's contract is `GuestWindow::import_backing`'s.
        let imported = unsafe {
            self.window
                .import_backing(device, id, guest, bytes, alias.as_ptr().cast(), cache)
        };
        fed(imported, device)
    }

    fn bind_backing(&mut self, device: &mut Device, guest: u64, bytes: u64, id: u64, offset: u64) -> Result<()> {
        fed(self.window.bind_backing(device, guest, bytes, id, offset), device)
    }

    fn release_bindings(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        fed(self.window.release_bindings(device, guest, bytes), device)
    }

    fn release_bindings_zero(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        fed(self.window.release_bindings_zero(device, guest, bytes), device)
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
        fed(self.window.release_backing(device, id), device)
    }

    fn backing_at(&self, id: u64) -> Option<&Buffer> {
        self.window.backing(id)
    }

    fn mirror_detach(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<()> {
        fed(self.window.detach_mirror(device, guest, bytes).map(|_| ()), device)
    }

    fn mirror_attach(&mut self, device: &mut Device, guest: u64) -> Result<()> {
        fed(self.window.attach_mirror(device, guest).map(|_| ()), device)
    }

    fn mirror_idle(&self, guest: u64) -> bool { self.window.mirror_idle(guest) }

    fn mirror_can_invalidate(&self, guest: u64, bytes: u64) -> bool { self.window.can_invalidate_mirror(guest, bytes) }

    fn mirror_invalidate(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<u64> {
        self.window.invalidate_mirror(device, guest, bytes)
    }

    fn mirror_can_invalidate_pages(&self, guest: u64, bytes: u64) -> bool { self.window.can_invalidate_mirror_pages(guest, bytes) }

    fn mirror_invalidate_pages(&mut self, device: &mut Device, guest: u64, bytes: u64) -> Result<u64> {
        self.window.invalidate_mirror_pages(device, guest, bytes)
    }

    fn mirror_physical_bytes(&self) -> Option<u64> { Some(self.window.mirror_physical_bytes()) }
    fn mirror_allocation_bytes(&self, bytes: u64) -> u64 { GuestWindow::mirror_allocation_bytes(bytes) }
    fn reap_mirror_memory(&mut self, device: &mut Device) -> Result<()> { self.window.reap_mirror_memory(device) }

    fn mirror_memory(&self, guest: u64) -> Option<&Buffer> {
        self.window.mirror_memory(guest)
    }

    fn mirror_targets(&self, guest: u64, bytes: u64) -> Option<Vec<&Buffer>> {
        self.window.mirror_targets(guest, bytes)
    }
}
