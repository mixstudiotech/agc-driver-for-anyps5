//! Render-target layout fields belonging to one recording or indirect table.

use super::{Rendered, RenderedImages, TargetDcc};
use crate::agc::ShaderRegister;
use crate::amd::defs::{gfx10, gfx115, host_map::SurfaceMode};
use crate::amd::surface::{
    formats::TexelFormat,
    tiling::{split_pipe_bank_xor, Addressing, MsaaFootprint, SurfaceDesc, SurfaceLayout},
};
use crate::backend::va;
use crate::ir::RegisterBank;
use crate::Result;

/// The target registers a run of register writes wrote: a bit a register, for each colour slot
/// and then for depth.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Touched([u16; TargetNotes::COLOR_SLOTS + 1]);

impl Touched {
    const DEPTH: usize = TargetNotes::COLOR_SLOTS;

    pub(crate) fn is_empty(self) -> bool {
        self.0 == [0; TargetNotes::COLOR_SLOTS + 1]
    }
}

/// Only the register words needed to describe the allocations. Offsets are guest context
/// dwords and repeated writes to a register take the last value in the call.
///
/// A record call that writes target registers costs what it writes: a slot is laid out again
/// only when its registers changed since it last registered an image, or the registry no longer
/// holds that image. A title that appends a target's registers a few at a time (Ghost of Yotei)
/// or re-sends them before every draw then pays a comparison and a registry lookup a call.
///
/// Only a call that writes all of a target's registers describes it. A title that filters its
/// writes (the SDK's `FilteredStateBuffer`, Ghost of Yotei) sends the registers that differ from
/// what the state buffer it records into last sent, and the thread may have recorded into another
/// one in between: the registers a call leaves out are then not the ones noted here. What the
/// notes add to a call is a guess, which the registry keeps only where it has no whole
/// description ([`RenderedImages::note_guess`]).
#[derive(Clone, Default)]
pub(crate) struct TargetNotes {
    colors: [ColorRegisters; Self::COLOR_SLOTS],
    depth: DepthRegisters,
}

impl TargetNotes {
    pub(crate) fn relevant(offset: u32) -> bool {
        let color = offset.wrapping_sub(Self::COLOR_BASE);
        (color < Self::COLOR_SLOTS as u32 * Self::COLOR_STRIDE
            && matches!(color % Self::COLOR_STRIDE, 0 | Self::COLOR_INFO | Self::COLOR_ATTRIB | Self::COLOR_DCC_CONTROL | Self::COLOR_DCC_BASE))
            || [Self::COLOR_BASE_HI, Self::COLOR_ATTRIB2, Self::COLOR_ATTRIB3, Self::COLOR_DCC_BASE_HI]
                .into_iter().any(|base| offset.wrapping_sub(base) < Self::COLOR_SLOTS as u32)
            || matches!(offset, Self::Z_INFO | Self::STENCIL_INFO | Self::Z_READ | Self::Z_READ_HI
                | Self::Z_WRITE | Self::Z_WRITE_HI | Self::STENCIL_READ | Self::STENCIL_READ_HI
                | Self::STENCIL_WRITE | Self::STENCIL_WRITE_HI | Self::DEPTH_SIZE | Self::DEPTH_VIEW)
    }
    const COLOR_SLOTS: usize = 8;
    const COLOR_BASE: u32 = Self::cx(gfx10::CB_COLOR0_BASE::OFFSET);
    const COLOR_STRIDE: u32 = Self::cx(gfx10::CB_COLOR1_BASE::OFFSET) - Self::COLOR_BASE;
    const COLOR_INFO: u32 = Self::cx(gfx10::CB_COLOR0_INFO::OFFSET) - Self::COLOR_BASE;
    const COLOR_ATTRIB: u32 = Self::cx(gfx10::CB_COLOR0_ATTRIB::OFFSET) - Self::COLOR_BASE;
    const COLOR_BASE_HI: u32 = Self::cx(gfx10::CB_COLOR0_BASE_EXT::OFFSET);
    const COLOR_ATTRIB2: u32 = Self::cx(gfx10::CB_COLOR0_ATTRIB2::OFFSET);
    const COLOR_ATTRIB3: u32 = Self::cx(gfx10::CB_COLOR0_ATTRIB3::OFFSET);
    // The DCC the host's colour block keeps for the target (D112).
    const COLOR_DCC_CONTROL: u32 = Self::cx(gfx10::CB_COLOR0_DCC_CONTROL::OFFSET) - Self::COLOR_BASE;
    const COLOR_DCC_BASE: u32 = Self::cx(gfx10::CB_COLOR0_DCC_BASE::OFFSET) - Self::COLOR_BASE;
    const COLOR_DCC_BASE_HI: u32 = Self::cx(gfx10::CB_COLOR0_DCC_BASE_EXT::OFFSET);
    const Z_INFO: u32 = Self::cx(gfx10::DB_Z_INFO::OFFSET);
    const STENCIL_INFO: u32 = Self::cx(gfx10::DB_STENCIL_INFO::OFFSET);
    const Z_READ: u32 = Self::cx(gfx10::DB_Z_READ_BASE::OFFSET);
    const Z_READ_HI: u32 = Self::cx(gfx10::DB_Z_READ_BASE_HI::OFFSET);
    const Z_WRITE: u32 = Self::cx(gfx10::DB_Z_WRITE_BASE::OFFSET);
    const Z_WRITE_HI: u32 = Self::cx(gfx10::DB_Z_WRITE_BASE_HI::OFFSET);
    const STENCIL_READ: u32 = Self::cx(gfx10::DB_STENCIL_READ_BASE::OFFSET);
    const STENCIL_READ_HI: u32 = Self::cx(gfx10::DB_STENCIL_READ_BASE_HI::OFFSET);
    const STENCIL_WRITE: u32 = Self::cx(gfx10::DB_STENCIL_WRITE_BASE::OFFSET);
    const STENCIL_WRITE_HI: u32 = Self::cx(gfx10::DB_STENCIL_WRITE_BASE_HI::OFFSET);
    const DEPTH_SIZE: u32 = Self::cx(gfx10::DB_DEPTH_SIZE_XY::OFFSET);
    const DEPTH_VIEW: u32 = Self::cx(gfx10::DB_DEPTH_VIEW::OFFSET);

    const fn cx(offset: u32) -> u32 {
        offset / 4 - RegisterBank::Context.base()
    }

    /// Takes the writes in and says which registers they were.
    pub(crate) fn extend(&mut self, pairs: impl Iterator<Item = ShaderRegister>) -> Touched {
        let mut touched = Touched::default();
        for ShaderRegister { offset, value } in pairs {
            self.set(offset, value, &mut touched);
        }
        touched
    }

    /// Registers the targets of the slots `touched` has registers of, once a slot's registers
    /// are all there: as whole descriptions where `touched` has them all, else as guesses.
    pub(crate) fn note_rendered(&mut self, images: &RenderedImages, touched: Touched) {
        for (color, &written) in self.colors.iter_mut().zip(&touched.0) {
            if written != 0 {
                color.note(images, written);
            }
        }
        let written = touched.0[Touched::DEPTH];
        if written != 0 {
            self.depth.note(images, written);
        }
    }

    fn set(&mut self, offset: u32, value: u32, touched: &mut Touched) {
        let color = offset.wrapping_sub(Self::COLOR_BASE);
        let array_slot = |start| {
            let index = offset.wrapping_sub(start);
            (index < Self::COLOR_SLOTS as u32).then_some(index as usize)
        };
        let (slot, field, register) = if color < Self::COLOR_SLOTS as u32 * Self::COLOR_STRIDE {
            let index = (color / Self::COLOR_STRIDE) as usize;
            let slot = &mut self.colors[index].state;
            let (field, register) = match color % Self::COLOR_STRIDE {
                0 => (&mut slot.address.low, ColorState::BASE),
                Self::COLOR_INFO => (&mut slot.info, ColorState::INFO),
                Self::COLOR_ATTRIB => (&mut slot.attrib, ColorState::ATTRIB),
                Self::COLOR_DCC_CONTROL => (&mut slot.dcc_control, ColorState::DCC_CONTROL),
                Self::COLOR_DCC_BASE => (&mut slot.dcc.low, ColorState::DCC_BASE),
                _ => return,
            };
            (index, field, register)
        } else if let Some(slot) = array_slot(Self::COLOR_BASE_HI) {
            (slot, &mut self.colors[slot].state.address.high, ColorState::BASE_HI)
        } else if let Some(slot) = array_slot(Self::COLOR_ATTRIB2) {
            (slot, &mut self.colors[slot].state.attrib2, ColorState::ATTRIB2)
        } else if let Some(slot) = array_slot(Self::COLOR_ATTRIB3) {
            (slot, &mut self.colors[slot].state.attrib3, ColorState::ATTRIB3)
        } else if let Some(slot) = array_slot(Self::COLOR_DCC_BASE_HI) {
            (slot, &mut self.colors[slot].state.dcc.high, ColorState::DCC_BASE_HI)
        } else {
            let depth = &mut self.depth;
            let (field, register) = match offset {
                Self::Z_INFO => (&mut depth.state.z_info, DepthRegisters::Z_INFO),
                Self::STENCIL_INFO => (&mut depth.state.stencil_info, DepthRegisters::STENCIL_INFO),
                Self::Z_READ => (&mut depth.state.z_read.low, DepthRegisters::Z_READ & DepthRegisters::LOW),
                Self::Z_READ_HI => (&mut depth.state.z_read.high, DepthRegisters::Z_READ & DepthRegisters::HIGH),
                Self::Z_WRITE => (&mut depth.state.z_write.low, DepthRegisters::Z_WRITE & DepthRegisters::LOW),
                Self::Z_WRITE_HI => (&mut depth.state.z_write.high, DepthRegisters::Z_WRITE & DepthRegisters::HIGH),
                Self::STENCIL_READ => (&mut depth.state.stencil_read.low, DepthRegisters::STENCIL_READ & DepthRegisters::LOW),
                Self::STENCIL_READ_HI => (&mut depth.state.stencil_read.high, DepthRegisters::STENCIL_READ & DepthRegisters::HIGH),
                Self::STENCIL_WRITE => (&mut depth.state.stencil_write.low, DepthRegisters::STENCIL_WRITE & DepthRegisters::LOW),
                Self::STENCIL_WRITE_HI => (&mut depth.state.stencil_write.high, DepthRegisters::STENCIL_WRITE & DepthRegisters::HIGH),
                Self::DEPTH_SIZE => (&mut depth.state.size, DepthRegisters::SIZE),
                Self::DEPTH_VIEW => (&mut depth.view, DepthRegisters::VIEW),
                _ => return,
            };
            (Touched::DEPTH, field, register)
        };
        *field = Some(value);
        touched.0[slot] |= register;
    }
}

/// An image a slot registered, by its guest base.
type Registered = Option<(u64, Rendered)>;

/// What a slot registered, with the registers it had then and which of the images it described
/// whole.
#[derive(Clone, Copy)]
struct Noted<S, const N: usize> {
    state: S,
    images: [Registered; N],
    whole: [bool; N],
}

impl<S: PartialEq, const N: usize> Noted<S, N> {
    /// Whether the slot still has the registers `state` and the registry every image, and no
    /// image that was a guess then has a `whole` description now.
    fn holds(&self, state: &S, registry: &RenderedImages, whole: [bool; N]) -> bool {
        self.state == *state
            && self.whole.iter().zip(whole).all(|(&was, now)| was || !now)
            && self.images.iter().flatten().all(|&(base, image)| registry.get(base) == Some(image))
    }
}

#[derive(Clone, Copy, Default, Eq, PartialEq)]
struct BaseRegisters {
    low: Option<u32>,
    high: Option<u32>,
}

impl BaseRegisters {
    /// Both halves must be present. Input is in the guest window, before the mirror hook.
    fn address(&self) -> Option<u64> {
        let high = gfx10::DB_Z_READ_BASE_HI::BASE_HI.get(self.high?);
        let address = (u64::from(self.low?) << 8) | (u64::from(high) << 40);
        (address != 0 && address < va::HOST_COPY_OFFSET).then_some(address)
    }
}

/// The registers of a colour slot that describe its target.
#[derive(Clone, Copy, Default, Eq, PartialEq)]
struct ColorState {
    address: BaseRegisters,
    info: Option<u32>,
    attrib: Option<u32>,
    attrib2: Option<u32>,
    attrib3: Option<u32>,
    dcc: BaseRegisters,
    dcc_control: Option<u32>,
}

#[derive(Clone, Default)]
struct ColorRegisters {
    state: ColorState,
    noted: Option<Noted<ColorState, 1>>,
}

impl ColorRegisters {
    /// Registers the target once its registers are all there; `written` are the registers the
    /// call wrote.
    fn note(&mut self, images: &RenderedImages, written: u16) {
        let whole = [self.state.described_by(written)];
        if self.noted.as_ref().is_some_and(|noted| noted.holds(&self.state, images, whole)) {
            return;
        }
        if let Some(registered) = self.state.note(images, whole[0]) {
            self.noted = Some(Noted { state: self.state, images: [registered], whole });
        }
    }
}

impl ColorState {
    // The registers of a slot, a bit each ([`Touched`]).
    const BASE: u16 = 1 << 0;
    const BASE_HI: u16 = 1 << 1;
    const INFO: u16 = 1 << 2;
    const ATTRIB: u16 = 1 << 3;
    const ATTRIB2: u16 = 1 << 4;
    const ATTRIB3: u16 = 1 << 5;
    const DCC_CONTROL: u16 = 1 << 6;
    const DCC_BASE: u16 = 1 << 7;
    const DCC_BASE_HI: u16 = 1 << 8;
    /// The registers the surface comes from, and those the DCC of a target that has it does.
    const SURFACE: u16 = Self::BASE | Self::BASE_HI | Self::INFO | Self::ATTRIB | Self::ATTRIB2 | Self::ATTRIB3;
    const DCC: u16 = Self::DCC_CONTROL | Self::DCC_BASE | Self::DCC_BASE_HI;

    /// Whether a call that wrote the registers `written` described the target by itself.
    fn described_by(&self, written: u16) -> bool {
        let dcc = self.info.is_some_and(|info| gfx10::CB_COLOR0_INFO::DCC_ENABLE.get(info) != 0);
        let needed = Self::SURFACE | if dcc { Self::DCC } else { 0 };
        written & needed == needed
    }

    /// The target's DCC, when CB_COLORn_INFO turns it on and the registers that describe it
    /// are there.
    fn dcc(&self, info: u32, shape: u32) -> Option<TargetDcc> {
        use gfx10::CB_COLOR0_DCC_CONTROL as control;
        if gfx10::CB_COLOR0_INFO::DCC_ENABLE.get(info) == 0 {
            return None;
        }
        let fields = self.dcc_control?;
        // The low bits of the address are the PS5's pipe/bank XOR, which the host's layout
        // does not have (`fields::cb_color_dcc_base`).
        let low = crate::gpu::agc::fields::cb_color_dcc_base(self.dcc.low?);
        let high = gfx10::CB_COLOR0_DCC_BASE_EXT::BASE_256B.get(self.dcc.high?);
        let metadata = (u64::from(low) << 8) | (u64::from(high) << 40);
        (metadata != 0).then(|| TargetDcc {
            metadata,
            max_uncompressed: control::MAX_UNCOMPRESSED_BLOCK_SIZE.get(fields) as u8,
            max_compressed: control::MAX_COMPRESSED_BLOCK_SIZE.get(fields) as u8,
            pipe_aligned: gfx10::CB_COLOR0_ATTRIB3::DCC_PIPE_ALIGNED.get(shape) != 0,
        })
    }

    /// Registers the target these registers describe, as a `whole` description or a guess:
    /// `None` while some are missing, else what the registry holds for it (nothing for a target
    /// the host cannot place).
    fn note(&self, images: &RenderedImages, whole: bool) -> Option<Registered> {
        use gfx10::{
            CB_COLOR0_ATTRIB as attrib, CB_COLOR0_ATTRIB2 as extent, CB_COLOR0_ATTRIB3 as shape,
        };
        let (address, info, attrib, extent, shape) = (self.address.address()?, self.info?, self.attrib?, self.attrib2?, self.attrib3?);
        if gfx10::CB_COLOR0_INFO::FORMAT.get(info) == 0 {
            return Some(None);
        }
        if attrib::NUM_SAMPLES.get(attrib) != attrib::NUM_FRAGMENTS.get(attrib) {
            return Some(None);
        }
        let fragments = 1 << attrib::NUM_FRAGMENTS.get(attrib);
        let Ok(format) = TexelFormat::from_color_info(info) else { return Some(None) };
        let (block_width, block_height) = format.block_extent();
        let volume = shape::RESOURCE_TYPE.get(shape) == 2;
        let slices = shape::MIP0_DEPTH.get(shape) + 1;
        let guest = SurfaceDesc {
            swizzle_mode: shape::COLOR_SW_MODE.get(shape),
            width: (extent::MIP0_WIDTH.get(extent) + 1).div_ceil(block_width),
            height: (extent::MIP0_HEIGHT.get(extent) + 1).div_ceil(block_height),
            depth: if volume { slices } else { 1 },
            layers: if volume { 1 } else { slices },
            mip_levels: extent::MAX_MIP.get(extent) + 1,
            bytes_per_element: format.bytes_per_element(),
            fragments: if fragments > 1 { fragments } else { 0 },
            pitch_elements: 0,
            volume,
            pipe_bank_xor: 0,
        };
        let host = gfx115::CB_COLOR0_ATTRIB3::COLOR_SW_MODE.get(SurfaceMode::Color.apply(shape));
        Some(BoundTarget::note(images, address, guest, host, self.dcc(info, shape), false, whole))
    }
}

/// The registers of the depth target that describe its planes, but the view.
#[derive(Clone, Copy, Default, Eq, PartialEq)]
struct DepthState {
    z_info: Option<u32>,
    stencil_info: Option<u32>,
    z_read: BaseRegisters,
    z_write: BaseRegisters,
    stencil_read: BaseRegisters,
    stencil_write: BaseRegisters,
    size: Option<u32>,
}

#[derive(Clone, Default)]
struct DepthRegisters {
    state: DepthState,
    /// DB_DEPTH_VIEW: the highest layer a binding can touch, which is all the registers say
    /// about how many layers the planes have.
    view: Option<u32>,
    /// What the planes registered, and the layers the view reached then.
    noted: Option<(Noted<DepthState, 4>, u32)>,
}

impl DepthRegisters {
    // The depth registers, a bit each ([`Touched`]); a base is its low and high halves.
    const Z_INFO: u16 = 1 << 0;
    const STENCIL_INFO: u16 = 1 << 1;
    const SIZE: u16 = 1 << 2;
    const VIEW: u16 = 1 << 3;
    const Z_READ: u16 = 3 << 4;
    const Z_WRITE: u16 = 3 << 6;
    const STENCIL_READ: u16 = 3 << 8;
    const STENCIL_WRITE: u16 = 3 << 10;
    const LOW: u16 = 0x550;
    const HIGH: u16 = 0xaa0;

    /// Which planes a call that wrote the registers `written` described by itself: the depth
    /// read and write surfaces, then the stencil ones. A plane comes from its base, the extent,
    /// the view and DB_Z_INFO, a stencil plane from DB_STENCIL_INFO too.
    fn described_by(written: u16) -> [bool; 4] {
        let depth = Self::Z_INFO | Self::SIZE | Self::VIEW;
        let stencil = depth | Self::STENCIL_INFO;
        [Self::Z_READ | depth, Self::Z_WRITE | depth, Self::STENCIL_READ | stencil, Self::STENCIL_WRITE | stencil]
            .map(|needed| written & needed == needed)
    }

    /// Registers the planes once the registers are all there; `written` are the registers the
    /// call wrote.
    fn note(&mut self, images: &RenderedImages, written: u16) {
        use gfx10::DB_DEPTH_VIEW as view;
        let Some(view) = self.view else { return };
        // The depth view gives the highest layer this binding can touch.
        let layers = (view::SLICE_MAX.get(view) | (view::SLICE_MAX_HI.get(view) << view::SLICE_MAX.width)) + 1;
        let whole = Self::described_by(written);
        if self.noted.as_ref().is_some_and(|(noted, reached)| layers <= *reached && noted.holds(&self.state, images, whole)) {
            return;
        }
        if let Some(registered) = self.state.note(images, layers, whole) {
            self.noted = Some((Noted { state: self.state, images: registered, whole }, layers));
        }
    }
}

impl DepthState {
    /// Registers the planes these registers describe, with `layers` layers at least, each as a
    /// whole description or a guess ([`DepthRegisters::described_by`]): `None` while some
    /// registers are missing.
    fn note(&self, images: &RenderedImages, layers: u32, whole: [bool; 4]) -> Option<[Registered; 4]> {
        use gfx10::{DB_DEPTH_SIZE_XY as size, DB_Z_INFO as z};
        let (size, z_info) = (self.size?, self.z_info?);
        let fragments = 1 << z::NUM_SAMPLES.get(z_info);
        let footprint = SurfaceDesc {
            fragments: if fragments > 1 { fragments } else { 0 },
            width: size::X_MAX.get(size) + 1,
            height: size::Y_MAX.get(size) + 1,
            depth: 1,
            layers,
            mip_levels: z::MAXMIP.get(z_info) + 1,
            ..SurfaceDesc::default()
        };
        let mut registered = [None; 4];
        let format = z::FORMAT.get(z_info);
        if format != 0 {
            let guest = SurfaceDesc {
                swizzle_mode: z::SW_MODE.get(z_info),
                bytes_per_element: if format == 1 { 2 } else { 4 },
                ..footprint
            };
            let host = gfx115::DB_Z_INFO::SW_MODE.get(SurfaceMode::Depth.apply(z_info));
            [registered[0], registered[1]] = Self::note_plane(images, (&self.z_read, &self.z_write), guest, host, [whole[0], whole[1]]);
        }
        if let Some(info) = self.stencil_info.filter(|&info| gfx10::DB_STENCIL_INFO::FORMAT.get(info) != 0) {
            let guest = SurfaceDesc {
                swizzle_mode: gfx10::DB_STENCIL_INFO::SW_MODE.get(info),
                bytes_per_element: 1,
                ..footprint
            };
            let host = gfx115::DB_STENCIL_INFO::SW_MODE.get(SurfaceMode::Stencil.apply(info));
            [registered[2], registered[3]] = Self::note_plane(images, (&self.stencil_read, &self.stencil_write), guest, host, [whole[2], whole[3]]);
        }
        Some(registered)
    }

    /// Notes the plane's read and write surfaces.
    fn note_plane(
        images: &RenderedImages,
        (read, write): (&BaseRegisters, &BaseRegisters),
        guest: SurfaceDesc,
        host: u32,
        whole: [bool; 2],
    ) -> [Registered; 2] {
        let (read, write) = (read.address(), write.address());
        [
            read.filter(|read| Some(*read) != write).and_then(|read| BoundTarget::note(images, read, guest, host, None, true, whole[0])),
            write.and_then(|write| BoundTarget::note(images, write, guest, host, None, true, whole[1])),
        ]
    }
}

/// Allocation layouts before and after translating the target's context registers.
struct BoundTarget {
    base: u64,
    host_base: u64,
    guest: SurfaceLayout,
    host: SurfaceLayout,
}

impl BoundTarget {
    fn decode(address: u64, guest: SurfaceDesc, host_mode: u32, addressing: Addressing) -> Result<Self> {
        let (base, pipe_bank_xor) = split_pipe_bank_xor(guest.swizzle_mode, address);
        let guest = SurfaceDesc {
            pipe_bank_xor,
            ..guest
        };
        let (host_base, pipe_bank_xor) = addressing.split_base(host_mode, address);
        let host = SurfaceDesc {
            swizzle_mode: host_mode,
            pipe_bank_xor,
            ..guest
        };
        Ok(Self {
            base,
            host_base,
            guest: SurfaceLayout::new(&guest)?,
            host: SurfaceLayout::with_addressing(&host, addressing)?,
        })
    }

    /// Registers the surface at `address`, with the DCC of a colour target that has it, as a
    /// `whole` description or a guess, and gives what the registry holds for it afterwards.
    ///
    /// `layers_reached` says `guest.layers` is only as far as a binding's view reaches (a depth
    /// plane's registers do not say how many layers it has): a registered image of the same
    /// layout with more layers then stays. A shadow atlas bound a slice at a time would
    /// otherwise change its extent with every binding.
    fn note(images: &RenderedImages, address: u64, guest: SurfaceDesc, host_mode: u32, dcc: Option<TargetDcc>, layers_reached: bool, whole: bool) -> Registered {
        let (host_mode, dcc) = if images.addressing == Addressing::Gfx12 {
            let ty = if guest.volume { 10 } else { 9 };
            let mode = shader::descriptors::HostDescriptors::Gfx12.host_swizzle_mode(ty, guest.swizzle_mode as u8);
            (u32::from(mode), None)
        } else {
            (host_mode, dcc)
        };
        let (host_base, host_xor) = images.addressing.split_base(host_mode, address);
        if layers_reached {
            let wanted = SurfaceDesc { swizzle_mode: host_mode, pipe_bank_xor: host_xor, ..guest };
            if let Some(held) = images.get(host_base).filter(|held| {
                held.dcc == dcc && held.host.layers >= wanted.layers && SurfaceDesc { layers: wanted.layers, ..held.host } == wanted
            }) {
                return Self::register(images, host_base, held, whole);
            }
        }
        if guest.fragments > 1 {
            let (base, pipe_bank_xor) = split_pipe_bank_xor(guest.swizzle_mode, address);
            let guest = SurfaceDesc { pipe_bank_xor, ..guest };
            let host = SurfaceDesc { swizzle_mode: host_mode, pipe_bank_xor: host_xor, ..guest };
            let (Ok(source), Ok(target)) = (MsaaFootprint::new(&guest, Addressing::Guest),
                MsaaFootprint::new(&host, images.addressing)) else { return None; };
            if base == 0 || base != host_base || source.slice_bytes != target.slice_bytes {
                images.report_placement();
                return None;
            }
            return Self::register(images, base, Rendered { host, bytes: source.bytes, dcc }, whole);
        }
        let Ok(target) = Self::decode(address, guest, host_mode, images.addressing) else { return None };
        if target.base == 0
            || target.base != target.host_base
            || !target.guest.same_placement(&target.host)
        {
            images.report_placement();
            return None;
        }
        let image = Rendered {
            host: *target.host.desc(),
            bytes: target.guest.size_bytes(),
            dcc,
        };
        Self::register(images, target.base, image, whole)
    }

    /// `image` at `base` as a whole description, which the registry takes, or as a guess, which
    /// it takes where it has no whole one.
    fn register(images: &RenderedImages, base: u64, image: Rendered, whole: bool) -> Registered {
        if whole {
            images.note(base, image);
            Some((base, image))
        } else {
            images.note_guess(base, image).map(|held| (base, held))
        }
    }
}
