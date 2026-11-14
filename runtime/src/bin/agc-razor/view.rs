//! The PS5's encodings of the colour and depth target registers the host's PM4 carries, for
//! `--view`: the inverse of the record-time translations (`gpu::agc::fields`, pm4-defs'
//! `host_map::SurfaceMode` and `MirrorAddress`) for the registers Razor reads of a target.
//!
//! What the translation dropped stays unknown: CB_COLORn_INFO's ENDIAN, fast clear, CMASK and
//! FMASK fields are zero; its DCC_ENABLE, which gfx11 keeps in FDCC_CONTROL, comes from the
//! FDCC_CONTROL the same table or state sets when there is one; a colour swizzle mode the host
//! has from two PS5 modes (the Z and S modes D81 draws as D) reads as the D mode. DB_Z_INFO and
//! DB_STENCIL_INFO have the PS5's fields: the host's depth mode, 64KB_Z_X, is the PS5's, and
//! ITERATE_256, which the host sets, is a PS5 field too. The memory of a target is already in the
//! PS5's layout (D81), so only the registers change.

use agcdrv::amd::defs::host_map::SurfaceMode;
use agcdrv::amd::defs::{gfx10 as guest, gfx115 as host};

/// A context register as dwords from 0xa000.
const fn context(offset: u32) -> u32 {
    offset / 4 - 0xa000
}

/// The registers of colour slot `n` are those of slot 0 plus `n` times this.
const SLOT_STRIDE: u32 = context(guest::CB_COLOR1_BASE::OFFSET) - context(guest::CB_COLOR0_BASE::OFFSET);
const SLOTS: u32 = 8;
const COLOR_BASE: u32 = context(guest::CB_COLOR0_BASE::OFFSET);
const COLOR_INFO: u32 = context(guest::CB_COLOR0_INFO::OFFSET) - COLOR_BASE;
const COLOR_ATTRIB: u32 = context(guest::CB_COLOR0_ATTRIB::OFFSET) - COLOR_BASE;
/// gfx11's CB_COLORn_FDCC_CONTROL, where the PS5 has CB_COLORn_DCC_CONTROL.
const COLOR_DCC_CONTROL: u32 = context(guest::CB_COLOR0_DCC_CONTROL::OFFSET) - COLOR_BASE;
const BASE_EXT: u32 = context(guest::CB_COLOR0_BASE_EXT::OFFSET);
const DCC_BASE_EXT: u32 = context(guest::CB_COLOR0_DCC_BASE_EXT::OFFSET);
const ATTRIB3: u32 = context(guest::CB_COLOR0_ATTRIB3::OFFSET);
const DB_RENDER_CONTROL: u32 = context(guest::DB_RENDER_CONTROL::OFFSET);
/// DB_Z_READ_BASE_HI to DB_HTILE_DATA_BASE_HI.
const DEPTH_ADDRESSES_HI: std::ops::RangeInclusive<u32> = context(guest::DB_Z_READ_BASE_HI::OFFSET)..=context(guest::DB_HTILE_DATA_BASE_HI::OFFSET);
const CB_COLOR_CONTROL: u32 = context(guest::CB_COLOR_CONTROL::OFFSET);
/// The bit `MirrorAddress` ORs into the high part of a target address: guest + 2^40.
const MIRROR_BIT: u32 = 1;
/// FDCC_CONTROL's FDCC_ENABLE.
const FDCC_ENABLE: u32 = 1 << 22;

/// Context registers as Razor should read them.
pub struct TargetRegisters {
    /// The PS5 colour swizzle mode of each host mode, for 2D and 3D surfaces.
    color_modes: [[u8; 32]; 2],
}

impl TargetRegisters {
    pub fn new() -> Self {
        let mut color_modes = [[0u8; 32]; 2];
        for (map, resource_type) in color_modes.iter_mut().zip([1, 2]) {
            // Of the PS5 modes the host draws as a mode, the mode itself when it is one of them,
            // else the first.
            let mut inverse = [None; 32];
            for guest_mode in 0..32u32 {
                let shape = guest::CB_COLOR0_ATTRIB3::COLOR_SW_MODE.put(guest_mode) | guest::CB_COLOR0_ATTRIB3::RESOURCE_TYPE.put(resource_type);
                let host_mode = host::CB_COLOR0_ATTRIB3::COLOR_SW_MODE.get(SurfaceMode::Color.apply(shape)) as usize;
                if inverse[host_mode].is_none() || guest_mode as usize == host_mode {
                    inverse[host_mode] = Some(guest_mode as u8);
                }
            }
            *map = std::array::from_fn(|mode| inverse[mode].unwrap_or(mode as u8));
        }
        Self { color_modes }
    }

    /// The colour slot and the register in it, of a context register.
    fn slot(register: u32) -> Option<(u32, u32)> {
        let place = register.checked_sub(COLOR_BASE)?;
        (place < SLOTS * SLOT_STRIDE).then(|| (place / SLOT_STRIDE, place % SLOT_STRIDE))
    }

    /// The colour slot whose FDCC_CONTROL `register` is.
    pub fn fdcc_slot(register: u32) -> Option<u32> {
        Self::slot(register).filter(|&(_, at)| at == COLOR_DCC_CONTROL).map(|(slot, _)| slot)
    }

    /// The colour slot whose CB_COLORn_INFO `register` is.
    pub fn info_slot(register: u32) -> Option<u32> {
        Self::slot(register).filter(|&(_, at)| at == COLOR_INFO).map(|(slot, _)| slot)
    }

    /// The FDCC_CONTROL of colour slot `slot`.
    pub fn fdcc_register(slot: u32) -> u32 {
        COLOR_BASE + slot * SLOT_STRIDE + COLOR_DCC_CONTROL
    }

    /// The PS5 value of context register `register` the host wrote as `value`, or `None` when it
    /// is the same. `dcc` is whether the slot's FDCC_CONTROL enables DCC, when known.
    pub fn guest(&self, register: u32, value: u32, dcc: Option<bool>) -> Option<u32> {
        let guest = match register {
            _ if Self::slot(register).is_some_and(|(_, at)| at == COLOR_INFO) => Self::color_info(value, dcc.unwrap_or(false)),
            _ if Self::slot(register).is_some_and(|(_, at)| at == COLOR_ATTRIB) => Self::color_attrib(value),
            _ if Self::slot(register).is_some_and(|(_, at)| at == COLOR_DCC_CONTROL) => (value & 0x3fc) | ((value >> 10) & 1) << 20,
            _ if (BASE_EXT..BASE_EXT + SLOTS).contains(&register) || (DCC_BASE_EXT..DCC_BASE_EXT + SLOTS).contains(&register) => value & !MIRROR_BIT,
            _ if (ATTRIB3..ATTRIB3 + SLOTS).contains(&register) => self.color_attrib3(value),
            DB_RENDER_CONTROL => (value & 0x1fff) | ((value >> 14) & 1) << 13,
            _ if DEPTH_ADDRESSES_HI.contains(&register) => value & !MIRROR_BIT,
            CB_COLOR_CONTROL => {
                // DCC_DECOMPRESS is 3 on gfx11 and 6 on the PS5; the other modes the host has
                // are the PS5's.
                let mode = match (value >> 4) & 7 {
                    3 => 6,
                    mode => mode,
                };
                (value & 0x00ff_0009) | mode << 4
            }
            _ => return None,
        };
        (guest != value).then_some(guest)
    }

    /// CB_COLORn_INFO: FORMAT [4:0] back to [6:2]; LINEAR_GENERAL, NUMBER_TYPE, COMP_SWAP and the
    /// blend and rounding bits keep their place; DCC_ENABLE from FDCC_CONTROL.
    fn color_info(host: u32, dcc: bool) -> u32 {
        guest::CB_COLOR0_INFO::FORMAT.put(host & 0x1f) | (host & (1 << 7 | 7 << 8 | 3 << 11 | 0xf << 15 | 0x3f << 20)) | guest::CB_COLOR0_INFO::DCC_ENABLE.put(u32::from(dcc))
    }

    /// CB_COLORn_ATTRIB: NUM_FRAGMENTS [1:0] back to [16:15], and NUM_SAMPLES as many;
    /// FORCE_DST_ALPHA_1 [2] to [17], LIMIT_COLOR_FETCH_TO_256B_MAX [4] to [19].
    fn color_attrib(host: u32) -> u32 {
        let fragments = host & 3;
        guest::CB_COLOR0_ATTRIB::NUM_FRAGMENTS.put(fragments) | guest::CB_COLOR0_ATTRIB::NUM_SAMPLES.put(fragments) | ((host >> 2) & 1) << 17 | ((host >> 4) & 1) << 19
    }

    /// CB_COLORn_ATTRIB3: the PS5 swizzle mode, and RESOURCE_LEVEL 1, which every gfx10 surface
    /// has and gfx11 does not; the fields the translation kept stay.
    fn color_attrib3(&self, host: u32) -> u32 {
        use guest::CB_COLOR0_ATTRIB3 as g;
        let map = &self.color_modes[usize::from(g::RESOURCE_TYPE.get(host) == 2)];
        let mode = map[host::CB_COLOR0_ATTRIB3::COLOR_SW_MODE.get(host) as usize];
        let keep = g::MIP0_DEPTH.mask() | g::META_LINEAR.mask() | g::RESOURCE_TYPE.mask() | g::DCC_PIPE_ALIGNED.mask();
        (host & keep) | g::COLOR_SW_MODE.put(u32::from(mode)) | g::RESOURCE_LEVEL.put(1)
    }

    /// Whether an FDCC_CONTROL value enables DCC.
    pub fn dcc_enabled(fdcc: u32) -> bool {
        fdcc & FDCC_ENABLE != 0
    }
}
