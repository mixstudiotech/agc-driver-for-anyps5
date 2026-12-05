//! Native GPU presentation of VideoOut's window. Pixel conversion and overlay snapshots run
//! on the device worker; this thread owns only the presenter: the shared D3D12 slots and swap
//! chain on Windows, the compositor's buffers on Linux.

use super::anyps5::Anyps5;
use super::flips::{Failure, Outcome};
use super::interface::{result, DisplayBuffer, HostDisplayHdr, HostHdrStatus, PresentationWindow};
use crate::present::DisplayBufferDesc;
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::Arc;

/// The state of the host display's HDR, updated by VideoOut and read by the title's queries.
/// Updates are rare, so each publishes a new snapshot; an old one is leaked, not freed, because a
/// reader may still be copying it.
pub struct HostHdr {
    status: AtomicPtr<HostHdrStatus>,
}

impl Default for HostHdr {
    fn default() -> Self {
        Self { status: AtomicPtr::new(Box::into_raw(Box::default())) }
    }
}

impl HostHdr {
    pub fn status(&self) -> HostHdrStatus {
        // SAFETY: snapshots are never freed.
        unsafe { *self.status.load(Ordering::Acquire) }
    }

    fn update(&self, change: impl Fn(HostHdrStatus) -> HostHdrStatus) {
        let mut current = self.status.load(Ordering::Acquire);
        loop {
            // SAFETY: snapshots are never freed.
            let before = unsafe { *current };
            let after = change(before);
            if after == before {
                return;
            }
            let next = Box::into_raw(Box::new(after));
            match self.status.compare_exchange(current, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(now) => {
                    // SAFETY: the snapshot just made, never published.
                    drop(unsafe { Box::from_raw(next) });
                    current = now;
                }
            }
        }
    }

    fn published(mut status: HostHdrStatus, display: HostDisplayHdr, surface_hdr10: bool) -> HostHdrStatus {
        let display_changed = status.display != display;
        let available = display.hdr && surface_hdr10 && std::env::var_os("APS5_FORCE_SDR").is_none();
        let availability_changed = available != status.available;
        status.display = display;
        status.surface_hdr10 = surface_hdr10;
        status.available = available;
        if display_changed {
            status.display_generation += 1;
        }
        if availability_changed || (available && display_changed) {
            status.generation += 1;
        }
        status
    }

    pub fn set_display(&self, display: HostDisplayHdr) {
        self.update(|status| Self::published(status, display, status.surface_hdr10));
    }

    pub fn set_surface_hdr10(&self, offered: bool) {
        self.update(|status| Self::published(status, status.display, offered));
    }

    pub fn note_tone_map_peak(&self, nits: f32) {
        self.update(|status| HostHdrStatus { reported_tone_map_peak: nits, ..status });
    }
}

impl From<&DisplayBuffer> for DisplayBufferDesc {
    fn from(buffer: &DisplayBuffer) -> Self {
        Self {
            address: buffer.address,
            pixel_format: buffer.pixel_format,
            width: buffer.width,
            height: buffer.height,
            tiling_mode: buffer.tiling_mode,
            pitch_in_pixel: buffer.pitch_in_pixel,
            dcc_address: buffer.dcc_address,
            dcc_clear_color: buffer.dcc_clear_color,
            alignment: buffer.alignment,
        }
    }
}


/// Where VideoOut's presenter thread is in the driver (B118): a display buffer is let go only when
/// its frame's presentation returns, so a stall report says which step the presenter is in and
/// since when, and a step that took long is reported when it ends.
pub mod progress {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum Step {
        /// Not in the driver: VideoOut's own work between frames, or waiting for a flip.
        Outside,
        Build,
        FrameWait,
        SlotWait,
        Convert,
        Present,
    }

    impl Step {
        const ALL: [Step; 6] = [Step::Outside, Step::Build, Step::FrameWait, Step::SlotWait, Step::Convert, Step::Present];

        pub fn name(self) -> &'static str {
            match self {
                Step::Outside => "outside the driver (VideoOut)",
                Step::Build => "building the D3D12 presenter",
                Step::FrameWait => "the swap chain's frame wait",
                Step::SlotWait => "the check that D3D12 has copied the interchange slot (F_copy)",
                Step::Convert => "the native conversion on the device thread",
                Step::Present => "the D3D12 copy and Present1",
            }
        }
    }

    /// A step that took this long is reported when it ends, the first few times.
    const SLOW_STEP: Duration = Duration::from_millis(250);
    const SLOW_REPORTS: u32 = 32;

    static STEP: AtomicU32 = AtomicU32::new(0);
    static SINCE_MICROS: AtomicU64 = AtomicU64::new(0);
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static SLOW: AtomicU32 = AtomicU32::new(0);

    fn micros() -> u64 {
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_micros() as u64
    }

    /// The presenter goes on to `step`. Only the presenter thread calls it.
    pub fn enter(step: Step) {
        let now = micros();
        let left = Step::ALL[STEP.load(Ordering::Relaxed) as usize];
        let took = Duration::from_micros(now.saturating_sub(SINCE_MICROS.load(Ordering::Relaxed)));
        if left != Step::Outside && took >= SLOW_STEP && SLOW.fetch_add(1, Ordering::Relaxed) < SLOW_REPORTS {
            crate::diag!("[agc] present: frame {} spent {took:?} in {}", FRAMES.load(Ordering::Relaxed) + 1, left.name());
        }
        SINCE_MICROS.store(now, Ordering::Relaxed);
        STEP.store(Step::ALL.iter().position(|&known| known == step).unwrap_or(0) as u32, Ordering::Release);
    }

    pub fn presented() {
        FRAMES.fetch_add(1, Ordering::Relaxed);
    }

    /// The presenter's step, how long it has been in it, and the frames it presented.
    pub fn current() -> (Step, Duration, u64) {
        let step = Step::ALL[STEP.load(Ordering::Acquire) as usize];
        let since = Duration::from_micros(micros().saturating_sub(SINCE_MICROS.load(Ordering::Relaxed)));
        (step, since, FRAMES.load(Ordering::Relaxed))
    }

    /// Back outside the driver when the presentation call returns, however it returns.
    pub struct Outside;

    impl Drop for Outside {
        fn drop(&mut self) {
            enter(Step::Outside);
        }
    }
}

/// A frame selected by VideoOut while its main-buffer reuse reservation is still held.
pub struct Frame<'a> {
    pub buffer: Option<&'a DisplayBuffer>,
    pub plane: Option<&'a DisplayBuffer>,
    pub width: u32,
    pub height: u32,
}

pub struct Presentation;

impl Presentation {
    pub fn attach(window: &PresentationWindow, adapter: (u32, i32), _arena: Arc<Anyps5>) -> Outcome<()> {
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        { native_window::attach(window, adapter) }
        #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
        { linux_window::attach(window, adapter) }
        #[cfg(not(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux"))))]
        { let _ = (window, adapter); Err(Failure::new(result::FAILED, "native presentation needs WDDM or amdgpu")) }
    }

    pub fn release(context: *mut c_void) -> bool {
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        { native_window::release(context) }
        #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
        { linux_window::release(context) }
        #[cfg(not(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux"))))]
        { let _ = context; false }
    }

    pub fn capture_overlay(buffer: Option<&DisplayBuffer>) -> Outcome<()> {
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        { native_window::capture_overlay(buffer) }
        #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
        { linux_window::capture_overlay(buffer) }
        #[cfg(not(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux"))))]
        { let _ = buffer; Err(Failure::new(result::FAILED, "native presentation needs WDDM or amdgpu")) }
    }

    /// Presents `frame`; `release` gives its display buffer back to the title as soon as nothing
    /// reads it any more (D155). The caller releases it after a return that did not.
    pub fn present(window: &PresentationWindow, frame: &Frame, release: &mut dyn FnMut()) -> Outcome<bool> {
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        { native_window::present(window, frame, release) }
        #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
        { linux_window::present(window, frame, release) }
        #[cfg(not(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux"))))]
        { let _ = (window, frame, release); Err(Failure::new(result::FAILED, "native presentation needs WDDM or amdgpu")) }
    }
}

/// VideoOut's window on Linux. Only headless presentation so far: flips complete and nothing is
/// shown, for runs that look at the device alone (`APS5_RUST_PRESENT=headless`).
#[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
mod linux_window {
    use super::*;
    use std::cell::RefCell;

    thread_local! { static ATTACHED: RefCell<Option<*mut c_void>> = const { RefCell::new(None) }; }

    pub(super) fn attach(window: &PresentationWindow, _adapter: (u32, i32)) -> Outcome<()> {
        if window.context.is_null() {
            return Err(Failure::new(result::INVALID, "attach needs a window"));
        }
        if std::env::var("APS5_RUST_PRESENT").as_deref() != Ok("headless") {
            return Err(Failure::new(result::FAILED, "on Linux only headless presentation exists so far: APS5_RUST_PRESENT=headless"));
        }
        crate::diag!("[agc] presenting through headless (CPU pixel reads/conversion/upload=0)");
        ATTACHED.with(|slot| *slot.borrow_mut() = Some(window.context));
        Ok(())
    }

    pub(super) fn release(context: *mut c_void) -> bool {
        ATTACHED.with(|slot| {
            let mut slot = slot.borrow_mut();
            if *slot == Some(context) { *slot = None; true } else { false }
        })
    }

    pub(super) fn capture_overlay(_buffer: Option<&DisplayBuffer>) -> Outcome<()> {
        Ok(())
    }

    pub(super) fn present(window: &PresentationWindow, _frame: &Frame, _release: &mut dyn FnMut()) -> Outcome<bool> {
        ATTACHED.with(|slot| match *slot.borrow() {
            Some(context) if context == window.context => Ok(true),
            _ => Err(Failure::new(result::INVALID, "presentation came from a different window/thread")),
        })
    }
}

#[cfg(all(feature = "wddm", target_os = "windows"))]
mod native_window {
    use super::*;
    use crate::agc::driver::Driver;
    use crate::present::{Canvas, handoff::{self, NativeFrame, NativeTarget, NtHandle}};
    use crate::present::d3d12::{Adapter, D3d12Presenter, Output, PresenterConfig, SlotSource, SyncMode};
    use std::{cell::RefCell, time::Duration};

    struct Attached {
        context: *mut c_void,
        window: usize,
        adapter: (u32, i32),
        headless: bool,
        sync: SyncMode,
        debug: bool,
        presenter: Option<D3d12Presenter>,
        target: Option<NativeTarget>,
        generation: u64,
        canvas: Option<Canvas>,
        serial: u64,
        dump: Option<(std::path::PathBuf, Vec<u64>)>,
        /// Why the last presenter's D3D12 device was lost; the next one replaces it.
        lost: Option<String>,
        /// Frames not shown because D3D12 still held their interchange slot (D155).
        skipped: u64,
    }

    impl Attached {
        /// The presenter's D3D12 device is gone (`reason`): a display reset or a Remote Desktop
        /// reconnect removes it, while the native device stays. The next frame builds the swap
        /// chain, the slots and the fences again as a new generation (the C driver's
        /// `agc_present_d3d12_recover`); a native device that is gone fails its request instead.
        fn lose(&mut self, reason: String) {
            crate::diag!("[agc] the D3D12 presenter was lost ({reason}); it is built again");
            self.presenter = None;
            self.canvas = None;
            self.lost = Some(reason);
        }

        /// Frame `number` failed with `error`: dropped when the D3D12 device is gone, the error
        /// otherwise.
        fn dropped(&mut self, number: u64, error: crate::Error) -> Outcome<bool> {
            if error.kind != crate::ErrorKind::DeviceLost {
                return Err(Failure::from(error));
            }
            crate::diag!("[agc] frame {number} is dropped");
            self.lose(error.message);
            Ok(false)
        }
    }

    thread_local! { static ATTACHED: RefCell<Option<Attached>> = const { RefCell::new(None) }; }

    pub(super) fn attach(window: &PresentationWindow, adapter: (u32, i32)) -> Outcome<()> {
        if window.context.is_null() || window.native_window == 0 { return Err(Failure::new(result::INVALID, "attach needs a native window")); }
        let headless = match std::env::var("APS5_RUST_PRESENT").unwrap_or_default().as_str() {
            "" | "auto" | "d3d12" => false,
            "headless" => true,
            _ => return Err(Failure::new(result::INVALID, "APS5_RUST_PRESENT must be d3d12 or headless; CPU presentation was removed")),
        };
        let sync = match std::env::var("ANYPS5_PRESENT_MODE").unwrap_or_default().as_str() {
            "" | "fifo" | "fifo_latest_ready" => SyncMode::Fifo,
            "mailbox" => SyncMode::Mailbox,
            "immediate" => SyncMode::Immediate,
            _ => return Err(Failure::new(result::INVALID, "invalid ANYPS5_PRESENT_MODE")),
        };
        let debug = std::env::var("APS5_RUST_PRESENT_DEBUG").is_ok_and(|value| value == "1");
        let dump = std::env::var_os("APS5_AGC_DISPLAY_DUMP").map(|directory| {
            let frames = std::env::var("APS5_AGC_DISPLAY_DUMP_AT").unwrap_or_default().split(',').filter_map(|number| number.trim().parse().ok()).collect();
            (std::path::PathBuf::from(directory), frames)
        });
        crate::diag!("[agc] presenting through {} (CPU pixel reads/conversion/upload=0)", if headless { "headless" } else { "native GPU + D3D12 shared slots" });
        ATTACHED.with(|slot| *slot.borrow_mut() = Some(Attached { context: window.context, window: window.native_window, adapter, headless, sync, debug, presenter: None, target: None, generation: 0, canvas: None, serial: 0, dump, lost: None, skipped: 0 }));
        Ok(())
    }

    pub(super) fn release(context: *mut c_void) -> bool {
        ATTACHED.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.as_ref().is_some_and(|attached| attached.context == context) { *slot = None; true } else { false }
        })
    }

    pub(super) fn capture_overlay(buffer: Option<&DisplayBuffer>) -> Outcome<()> {
        ATTACHED.with(|slot| {
            let slot = slot.borrow();
            let attached = slot.as_ref().ok_or_else(|| Failure::new(result::INVALID, "overlay capture needs the attached presenter thread"))?;
            if attached.headless { return Ok(()) }
            Driver::get().host()?.service.capture_overlay(buffer.map(DisplayBufferDesc::from)).map_err(Failure::from)
        })
    }

    pub(super) fn present(window: &PresentationWindow, frame: &Frame, release: &mut dyn FnMut()) -> Outcome<bool> {
        ATTACHED.with(|slot| {
            let mut slot = slot.borrow_mut();
            let attached = slot.as_mut().filter(|attached| attached.context == window.context && attached.window == window.native_window)
                .ok_or_else(|| Failure::new(result::INVALID, "presentation came from a different window/thread"))?;
            if attached.headless { return Ok(true) }
            let _outside = super::progress::Outside;
            let image = frame.buffer.or(frame.plane).map_or((frame.width, frame.height), |buffer| (buffer.width, buffer.height));
            let (mut width, mut height) = (frame.width, frame.height);
            if let Some(drawable) = window.drawable_size {
                unsafe { drawable(window.context, &mut width, &mut height); }
            }
            if width == 0 || height == 0 { return Ok(false) }
            let canvas = Canvas::fit(image.0, image.1, width, height).map_err(Failure::from)?;
            // A D3D12 device removed since the last frame is replaced before this one.
            if let Some(reason) = attached.presenter.as_ref().and_then(D3d12Presenter::removed_reason) {
                attached.lose(format!("the D3D12 device was removed: {reason}"));
            }
            if attached.canvas != Some(canvas) {
                super::progress::enter(super::progress::Step::Build);
                if let Some(previous) = attached.presenter.take() { previous.wait_copied(previous.frames()).map_err(Failure::from)?; drop(previous); }
                let mut config = PresenterConfig::new(canvas.width, canvas.height);
                config.sync = attached.sync; config.debug_layer = attached.debug; config.readback = attached.dump.is_some();
                let presenter = match D3d12Presenter::create(Adapter::Luid(attached.adapter.0, attached.adapter.1), Output::Window(attached.window as *mut c_void), SlotSource::Native, config) {
                    Ok(presenter) => presenter,
                    Err(error) => {
                        let message = match &attached.lost {
                            Some(lost) => format!("the D3D12 presenter could not be built again after {lost}: {}", error.message),
                            None => error.message,
                        };
                        return Err(Failure::from(crate::Error::new(error.kind, message)));
                    }
                };
                attached.generation = handoff::next_generation();
                attached.target = Some(NativeTarget {
                    window: attached.window, generation: attached.generation, canvas, footprint: presenter.footprint(),
                    slots: presenter.slot_handles().into_iter().map(|handle| NtHandle::duplicate(handle as usize)).collect::<crate::Result<Vec<_>>>().map_err(Failure::from)?,
                    ready: NtHandle::duplicate(presenter.ready_fence_handle() as usize).map_err(Failure::from)?,
                    copied: NtHandle::duplicate(presenter.copy_fence_handle() as usize).map_err(Failure::from)?,
                    replaces_lost: attached.lost.take().is_some(),
                });
                crate::diag!("[agc] native display generation {}: canvas {}x{}, main {:?}, overlay {:?}, slots {}", attached.generation, canvas.width, canvas.height, frame.buffer.map(|buffer| (buffer.width, buffer.height)), frame.plane.map(|buffer| (buffer.width, buffer.height)), config.slots);
                attached.presenter = Some(presenter); attached.canvas = Some(canvas);
            }
            let presenter = attached.presenter.as_mut().expect("created above");
            // D155: the display buffer is read first, by the native conversion on the Driver
            // queue alone, and given back at once. Nothing before that waits for the 3D engine,
            // where a graphics batch may be waiting in its IB for this very buffer: a frame whose
            // interchange slot D3D12 still holds is not shown.
            let number = presenter.frames() + 1;
            super::progress::enter(super::progress::Step::SlotWait);
            match presenter.slot_free(number) {
                Ok(true) => {}
                Ok(false) => {
                    attached.skipped += 1;
                    if attached.skipped <= 8 || attached.skipped % 1000 == 0 {
                        crate::diag!("[agc] present: frame {number} not shown, D3D12 still holds its interchange slot ({} so far)", attached.skipped);
                    }
                    return Ok(false);
                }
                Err(error) => return attached.dropped(number, error),
            }
            super::progress::enter(super::progress::Step::Convert);
            Driver::get().host()?.service.present(attached.target.take(), NativeFrame { generation: attached.generation, number, buffer: frame.buffer.map(DisplayBufferDesc::from), plane: frame.plane.map(DisplayBufferDesc::from) }).map_err(Failure::from)?;
            // The native device's work on the slot ended with the request above: nothing reads
            // the display buffer any more.
            release();
            super::progress::enter(super::progress::Step::FrameWait);
            let shown = presenter.wait_for_frame(Duration::from_millis(100)).map_err(Failure::from)?;
            super::progress::enter(super::progress::Step::Present);
            if let Err(error) = presenter.queue(number, shown) {
                return attached.dropped(number, error);
            }
            if !shown {
                return Ok(false);
            }
            // Dumps count frames actually shown. Minimized windows and busy interchange
            // slots must not consume the requested first-frame capture numbers.
            attached.serial += 1;
            super::progress::presented();
            if let Some((directory, frames)) = &attached.dump {
                if frames.contains(&attached.serial) {
                    let pixels = presenter.read_back(number).map_err(Failure::from)?;
                    let footprint = presenter.footprint();
                    std::fs::create_dir_all(directory).and_then(|()| std::fs::write(directory.join(format!("display-{}.bgra", attached.serial)), pixels))
                        .map_err(|error| Failure::new(result::FAILED, error.to_string()))?;
                    let metadata = format!("{{\"width\":{},\"height\":{},\"row_pitch\":{},\"cpu_converted\":false}}", footprint.width, footprint.height, footprint.row_pitch);
                    std::fs::write(directory.join(format!("display-{}.json", attached.serial)), metadata).map_err(|error| Failure::new(result::FAILED, error.to_string()))?;
                }
            }
            Ok(true)
        })
    }
}
