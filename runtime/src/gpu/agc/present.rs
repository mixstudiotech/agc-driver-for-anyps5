//! Native GPU display conversion. No guest pixels are mapped or read by the CPU.

use crate::backend::{QueueKind, SubmitLayout};
#[cfg(all(feature = "wddm", target_os = "windows"))]
use crate::backend::wddm::{OpenedFence, QueueFence};
use crate::present::{Canvas, DisplayBufferDesc, KernelLayout};
use crate::present::d3d12::{Footprint, FrameSchedule};
use crate::present::handoff::{NativeFrame, NativeTarget};
use crate::present::kernels::display_convert::{self, CanvasTarget, ConvertParams, PlaneDraw};
use crate::{Buffer, Device, Error, Result};
use crate::backend::MemoryKind;
use crate::gpu::agc::surface::{Rendered, TargetDcc};
use crate::residency::GuestRange;
use shader::{ShaderArtifact, TargetIsa};
use std::rc::Rc;

/// What the display conversion reads: a host-layout surface at its mirror address, or guest
/// memory in the guest's display layout.
pub struct DisplaySource {
    pub desc: DisplayBufferDesc,
    pub address: u64,
    pub layout: KernelLayout,
    /// Bytes the source spans from `address`.
    pub bytes: u64,
    /// The source is the guest memory itself, not a host render surface.
    pub in_guest: bool,
    /// A source the colour block compresses: how the kernel reads it.
    pub image: Option<DisplayImage>,
}

/// A display source the host's colour block renders with DCC (D112), as the conversion kernel
/// loads it: through the texture unit, which reads the metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisplayImage {
    /// The gfx11 image descriptor (Mesa `ac_build_texture_descriptor` and
    /// `ac_set_mutable_tex_desc_fields`): a 2D image of one level at the surface's mirror
    /// address, its channels unsigned integers of the stored widths, with the DCC metadata at
    /// its guest address.
    pub descriptor: [u32; 8],
    /// The metadata the descriptor names.
    pub metadata: GuestRange,
}

impl DisplayImage {
    /// The image of the display buffer at guest `base` that `rendered` and its `dcc` describe;
    /// `ten_bit` texels are 2:10:10:10, others 8:8:8:8. `None` where the host has no number
    /// for the format.
    pub fn new(base: u64, rendered: &Rendered, dcc: TargetDcc, ten_bit: bool) -> Option<Self> {
        // GFX10_FORMAT_8_8_8_8_UINT and GFX10_FORMAT_2_10_10_10_UINT (Mesa `gfx10-rsrc.json`).
        let format = u32::from(shader::descriptors::gfx11_format(if ten_bit { 54 } else { 60 })?);
        const TYPE_2D: u32 = 9;
        /// DST_SEL_X to DST_SEL_W: the channels as they are stored.
        const CHANNELS: u32 = 4 | 5 << 3 | 6 << 6 | 7 << 9;
        const PERF_MOD: u32 = 4 << 20;
        let host = &rendered.host;
        // The colour block takes the pipe/bank XOR from the low bits of the base, and so does
        // the texture unit.
        let address = crate::backend::va::mirror(base) | u64::from(host.pipe_bank_xor & 0xff) << 8;
        let (width, height) = (host.width.checked_sub(1)?, host.height.checked_sub(1)?);
        let descriptor = [
            (address >> 8) as u32,
            (address >> 40) as u32 & 0xff | format << 20 | (width & 3) << 30,
            width >> 2 | height << 14,
            CHANNELS | host.swizzle_mode << 20 | TYPE_2D << 28,
            0,
            PERF_MOD,
            u32::from(dcc.max_uncompressed) << 15
                | u32::from(dcc.max_compressed) << 17
                | u32::from(dcc.pipe_aligned) << 19
                | shader::descriptors::COMPRESSION_EN
                | ((dcc.metadata >> 8) as u32 & 0xff) << 24,
            (dcc.metadata >> 16) as u32,
        ];
        // A key byte for every 256 bytes of the surface, in 4 KiB blocks of metadata.
        let metadata = GuestRange::new(dcc.metadata, rendered.bytes.div_ceil(256).next_multiple_of(4096));
        Some(Self { descriptor, metadata })
    }
}

#[cfg(all(test, feature = "wddm", target_os = "windows"))]
#[path = "../../../tests/unit/gpu/agc/present.rs"]
mod tests;
#[cfg(all(test, feature = "wddm", target_os = "windows"))]
#[path = "../../../tests/unit/gpu/agc/shader_isa.rs"]
mod shader_isa_tests;

struct Interchange {
    generation: u64,
    canvas: Canvas,
    footprint: Footprint,
    slots: Vec<Rc<Buffer>>,
    #[cfg(all(feature = "wddm", target_os = "windows"))]
    ready: OpenedFence,
    #[cfg(all(feature = "wddm", target_os = "windows"))]
    copied: OpenedFence,
    frame: u64,
}

struct Overlay {
    desc: DisplayBufferDesc,
    footprint: Footprint,
    pixels: Rc<Buffer>,
}

/// Converts resident display sources into the presenter's interchange slots on the driver queue.
pub struct NativeDisplay {
    artifact: ShaderArtifact,
    compute_masks: [u32; 8],
    code: Buffer,
    params: Buffer,
    param_slot: usize,
    param_serials: [u64; Self::PARAM_SLOTS],
    target: Option<Interchange>,
    overlay: Option<Overlay>,
}

impl NativeDisplay {
    const PARAM_SLOTS: usize = 4;
    const PARAM_SLOT_BYTES: usize = 512;

    pub fn new(device: &mut Device, isa: TargetIsa) -> Result<Self> {
        let compute_masks = crate::gpu::target::GpuProperties::query(device)?.compute_masks;
        let artifact = display_convert::host_artifact(isa, 32)?;
        let mut code = device.allocate_executable(artifact.code.len() * 4)?;
        let bytes: Vec<u8> = artifact.code.iter().flat_map(|word| word.to_le_bytes()).collect();
        code.write(0, &bytes)?;
        let params = device.allocate_kind(Self::PARAM_SLOTS * Self::PARAM_SLOT_BYTES, MemoryKind::Commands)?;
        device.open_driver_queue()?;
        Ok(Self {
            artifact,
            compute_masks,
            code,
            params,
            param_slot: 0,
            param_serials: [0; Self::PARAM_SLOTS],
            target: None,
            overlay: None,
        })
    }

    /// `params` reading `source` the way it has to be read.
    fn through(source: &DisplaySource, params: ConvertParams) -> ConvertParams {
        match &source.image {
            Some(image) => params.through_image(image.descriptor),
            None => params,
        }
    }

    #[cfg(all(feature = "wddm", target_os = "windows"))]
    fn configure(&mut self, device: &mut Device, target: NativeTarget) -> Result<()> {
        // This device's own work on the previous slots ended with each `present`.
        if let Some(previous) = self.target.as_ref().filter(|_| !target.replaces_lost) {
            if previous.copied.current().unwrap_or(0) < previous.frame {
                return Err(Error::invalid("present: the previous generation still owns an interchange slot"));
            }
        }
        FrameSchedule::new(target.slots.len())?;
        let slots = target.slots.iter().map(|handle| device.open_shared_buffer_sized(handle.raw(), MemoryKind::Device, target.footprint.required_bytes()).map(Rc::new)).collect::<Result<Vec<_>>>()?;
        let ready = device.open_shared_fence(target.ready.raw())?;
        let copied = device.open_shared_fence(target.copied.raw())?;
        self.target = Some(Interchange { generation: target.generation, canvas: target.canvas, footprint: target.footprint, slots, ready, copied, frame: 0 });
        Ok(())
    }

    /// The presenter's slots are dma-bufs it gives the compositor (D159): a conversion names its
    /// slot, so the kernel fences the slot's reservation and the compositor reads it after that
    /// fence. The presenter asks for frame N only once the compositor has released slot N mod S,
    /// so nothing here waits for a slot.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn configure(&mut self, device: &mut Device, target: NativeTarget) -> Result<()> {
        use std::os::fd::AsFd;
        FrameSchedule::new(target.slots.len())?;
        let bytes = target.footprint.required_bytes() as usize;
        let slots = target.slots.iter().map(|slot| device.import_dma_buf(slot.as_fd(), bytes).map(Rc::new)).collect::<Result<Vec<_>>>()?;
        self.target = Some(Interchange { generation: target.generation, canvas: target.canvas, footprint: target.footprint, slots, frame: 0 });
        Ok(())
    }

    /// Queues the conversion on the driver's own queue. The source was written back before
    /// its flip request reached the host (the flip's release on the guest's queue), so nothing here
    /// waits behind guest work: a guest queue waiting in its IB for a label never holds the
    /// device thread, which may have to submit the label's writer.
    fn dispatch(&mut self, device: &mut Device, parameters: &[ConvertParams], targets: &[&Buffer]) -> Result<u64> {
        let slot = self.param_slot;
        self.param_slot = (self.param_slot + 1) % Self::PARAM_SLOTS;
        let prev = self.param_serials[slot];
        if prev != 0 && device.completed_on(QueueKind::Driver) < prev {
            device.wait_on(QueueKind::Driver, prev)?;
        }
        let slot_offset = slot * Self::PARAM_SLOT_BYTES;
        for (index, block) in parameters.iter().enumerate() {
            self.params.write(slot_offset + index * 256, &block.bytes())?;
        }
        let passes: Vec<_> = parameters.iter().enumerate().map(|(index, params)| (self.params.address() + (slot_offset + index * 256) as u64, params.groups())).collect();
        let words = crate::present::native::conversion_passes_with_masks(&self.artifact, self.code.address(), &passes, true, &self.compute_masks)?;
        let mut resident = targets.to_vec();
        resident.extend([&self.code, &self.params]);
        while !device.can_queue_host_on(QueueKind::Driver) {
            let oldest = device.completed_on(QueueKind::Driver) + 1;
            device.wait_on(QueueKind::Driver, oldest)?;
        }
        let serial = device.queue_host_on(QueueKind::Driver, &words, &resident, SubmitLayout::Single)?;
        self.param_serials[slot] = serial;
        Ok(serial)
    }

    /// Queues overlay capture on `QueueKind::Driver` without blocking the device worker thread.
    /// The caller must wait for the returned serial before completing the overlay's reuse ticket.
    pub fn capture_overlay_async(&mut self, device: &mut Device, source: Option<DisplaySource>, targets: &[&Buffer]) -> Result<Option<u64>> {
        let Some(source) = source else { self.overlay = None; return Ok(None) };
        let canvas = Canvas::exact(source.desc.width, source.desc.height)?;
        let footprint = Footprint::bgra8(canvas.width, canvas.height)?;
        let pixels = match self.overlay.take().filter(|previous| previous.footprint == footprint) {
            Some(previous) => previous.pixels,
            None => Rc::new(device.allocate_kind(footprint.required_bytes() as usize, MemoryKind::Device)?),
        };
        let params = Self::through(&source, ConvertParams::new(&source.layout, source.address, pixels.address(), footprint.row_pitch, &canvas, None)?);
        let mut resident = targets.to_vec();
        resident.push(&pixels);
        let serial = self.dispatch(device, &[params], &resident)?;
        self.overlay = Some(Overlay { desc: source.desc, footprint, pixels });
        Ok(Some(serial))
    }

    /// VideoOut calls this before completing the overlay's reuse ticket. The copy is immutable
    /// until the same presenter thread captures the next overlay, after the previous main read.
    pub fn capture_overlay(&mut self, device: &mut Device, source: Option<DisplaySource>, targets: &[&Buffer]) -> Result<()> {
        if let Some(serial) = self.capture_overlay_async(device, source, targets)? {
            device.wait_on(QueueKind::Driver, serial)?;
        }
        Ok(())
    }

    /// Queues display conversion and signals `F_ready` on `QueueKind::Driver` without blocking
    /// the device worker thread. The caller must wait for the returned serial before running the
    /// source reuse callback.
    pub fn present_async(&mut self, device: &mut Device, target: Option<NativeTarget>, frame: NativeFrame, main: Option<DisplaySource>, sources: &[&Buffer]) -> Result<u64> {
        if let Some(target) = target { self.configure(device, target)?; }
        let current = self.target.as_ref().ok_or_else(|| Error::invalid("present: no shared target"))?;
        if current.generation != frame.generation || frame.number != current.frame + 1 {
            return Err(Error::invalid("present: mismatched generation or frame number"));
        }
        let schedule = FrameSchedule::new(current.slots.len())?;
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        if let Some(copied) = schedule.reuse_wait(frame.number) { device.queue_wait(QueueKind::Driver, &current.copied, copied)?; }
        let output = current.slots[schedule.slot(frame.number)].clone();
        let (mut canvas, footprint) = (current.canvas, current.footprint);
        if let Some(source) = &main {
            canvas = crate::present::Canvas::fit(source.desc.width, source.desc.height, canvas.width, canvas.height)?;
        }
        let linear = KernelLayout { pitch: canvas.width, log2_block_width: 0, log2_block_height: 0, log2_block_bytes: 2, xor: 0, masks: [0; 16], mode: 0 };
        let mut parameters = vec![match &main {
            Some(source) => Self::through(source, ConvertParams::new(&source.layout, source.address, output.address(), footprint.row_pitch, &canvas, None)?),
            None => ConvertParams::new(&linear, 0, output.address(), footprint.row_pitch, &canvas, Some(display_convert::BAR_PIXEL))?,
        }];
        let mut resident = sources.to_vec();
        resident.push(&output);
        let overlay_pixels;
        if let Some(plane) = frame.plane {
            let overlay = self.overlay.as_ref().filter(|overlay| overlay.desc == plane).ok_or_else(|| Error::invalid("present: the selected overlay has no captured GPU image"))?;
            let layout = KernelLayout { pitch: overlay.footprint.row_pitch as u32 / 4, ..linear };
            let target = CanvasTarget { destination: output.address(), row_pitch: footprint.row_pitch, canvas };
            let draw = PlaneDraw { rect: canvas.plane_rect(plane.width, plane.height)?, width: plane.width, height: plane.height, blend: true };
            parameters.push(ConvertParams::plane(&layout, overlay.pixels.address(), &target, &draw, None)?);
            overlay_pixels = overlay.pixels.clone();
            resident.push(&overlay_pixels);
        }
        let serial = self.dispatch(device, &parameters, &resident)?;
        let current = self.target.as_mut().expect("configured above");
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        device.queue_signal(QueueKind::Driver, &current.ready, frame.number)?;
        current.frame = frame.number;
        Ok(serial)
    }

    pub fn present(&mut self, device: &mut Device, target: Option<NativeTarget>, frame: NativeFrame, main: Option<DisplaySource>, sources: &[&Buffer]) -> Result<()> {
        let serial = self.present_async(device, target, frame, main, sources)?;
        // Only this submission: queued guest work still advances normally between requests.
        // The source reuse callback must not run before all native source reads have completed.
        device.wait_on(QueueKind::Driver, serial)?;
        Ok(())
    }
}
