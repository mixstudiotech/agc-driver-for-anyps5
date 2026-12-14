//! Guest context fields which are split or combined on gfx12.
//! The CP merges only the bits owned by a write. A filtered StateBuffer can omit
//! either half, and a recording thread need not know what ran before its buffer.

use super::regs::{Converted, RegisterConverter};
use crate::agc::ShaderRegister;
use crate::amd::defs::{gfx10 as src, gfx12 as dst};
use crate::ir::RegisterBank::Context;

const fn cx(byte: u32) -> u32 {
    byte / 4 - Context.base()
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ContextFields {
    Plain,
    Hull,
    View(usize),
    Extent(usize),
    Attrib(usize),
    Depth,
    Stencil(u32),
    Eqaa,
    Aa,
    PsInput,
}

impl ContextFields {
    // 8 VIEW2, 8 ATTRIB3, DEPTH_VIEW1, 4 stencil registers AA_CONFIG and PS_INPUT_ENA.
    pub const COUNT: usize = 23;
    pub const HULL: u32 = cx(src::VGT_LS_HS_CONFIG::OFFSET);
    const VIEW: u32 = cx(src::CB_COLOR0_VIEW::OFFSET);
    const STRIDE: u32 = cx(src::CB_COLOR1_VIEW::OFFSET) - Self::VIEW;
    const EXTENT: u32 = cx(src::CB_COLOR0_ATTRIB2::OFFSET);
    const ATTRIB: u32 = cx(src::CB_COLOR0_ATTRIB3::OFFSET);
    const DEPTH: u32 = cx(src::DB_DEPTH_VIEW::OFFSET);
    const FRONT: u32 = cx(src::DB_STENCILREFMASK::OFFSET);
    const BACK: u32 = cx(src::DB_STENCILREFMASK_BF::OFFSET);
    const EQAA: u32 = cx(src::DB_EQAA::OFFSET);
    const PS_INPUT: u32 = cx(src::SPI_PS_INPUT_ENA::OFFSET);
    const AA: u32 = cx(src::PA_SC_AA_CONFIG::OFFSET);

    pub fn of(offset: u32) -> Self {
        match ShaderRegister::register_offset(offset) {
            Self::HULL => Self::Hull,
            Self::DEPTH => Self::Depth,
            Self::FRONT => Self::Stencil(0),
            Self::BACK => Self::Stencil(8),
            Self::EQAA => Self::Eqaa,
            Self::AA => Self::Aa,
            Self::PS_INPUT => Self::PsInput,
            off if off.wrapping_sub(Self::EXTENT) < 8 => {
                Self::Extent((off - Self::EXTENT) as usize)
            }
            off if off.wrapping_sub(Self::ATTRIB) < 8 => {
                Self::Attrib((off - Self::ATTRIB) as usize)
            }
            off if off.wrapping_sub(Self::VIEW) < 8 * Self::STRIDE
                && (off - Self::VIEW) % Self::STRIDE == 0 =>
            {
                Self::View(((off - Self::VIEW) / Self::STRIDE) as usize)
            }
            _ => Self::Plain,
        }
    }

    pub fn register(slot: usize) -> u32 {
        let stride = dst::CB_COLOR1_VIEW2::OFFSET - dst::CB_COLOR0_VIEW2::OFFSET;
        cx(match slot {
            0..=7 => dst::CB_COLOR0_VIEW2::OFFSET + slot as u32 * stride,
            8..=15 => dst::CB_COLOR0_ATTRIB3::OFFSET + (slot as u32 - 8) * stride,
            16 => dst::DB_DEPTH_VIEW1::OFFSET,
            17 => dst::DB_STENCIL_REF::OFFSET,
            18 => dst::DB_STENCIL_READ_MASK::OFFSET,
            19 => dst::DB_STENCIL_WRITE_MASK::OFFSET,
            20 => dst::DB_STENCIL_OPVAL::OFFSET,
            21 => dst::PA_SC_AA_CONFIG::OFFSET,
            22 => dst::SPI_PS_INPUT_ENA::OFFSET,
            _ => unreachable!(),
        })
    }

    /// Bits controlled by the guest. Once all contributors are present the
    /// host can use SET_CONTEXT_REG with the remaining bits at their defaults
    /// (including CB SPECULATIVE_READ=0). Partial updates require RMW.
    pub fn owned(slot: usize) -> u32 {
        use dst::{CB_COLOR0_ATTRIB3 as a, DB_DEPTH_VIEW1 as d, PA_SC_AA_CONFIG as aa};
        match slot {
            0..=7 => dst::CB_COLOR0_VIEW2::MIP_LEVEL.mask(),
            8..=15 => a::MAX_MIP.mask() | Self::ATTRIB_MASK,
            16 => d::Z_READ_ONLY.mask() | d::STENCIL_READ_ONLY.mask() | d::MIPID.mask(),
            17..=20 => 0xffff,
            21 => aa::PS_ITER_SAMPLES.mask() | Self::AA_MASK,
            22 => Self::INPUT_MASK | Self::COVERAGE_MASK,
            _ => unreachable!(),
        }
    }

    const ATTRIB_MASK: u32 = dst::CB_COLOR0_ATTRIB3::MIP0_DEPTH.mask()
        | dst::CB_COLOR0_ATTRIB3::COLOR_SW_MODE.mask()
        | dst::CB_COLOR0_ATTRIB3::RESOURCE_TYPE.mask();
    // Both generations encode all sixteen input enables in the low half.
    // Only gfx12 takes the coverage selector from this register (PAL
    // GraphicsPipeline::spiPsInputEna and RADV radv_shader.c).
    const INPUT_MASK: u32 = 0xffff;
    const COVERAGE_MASK: u32 = dst::SPI_PS_INPUT_ENA::COVERAGE_TO_SHADER_SELECT.mask();
    const AA_MASK: u32 = dst::PA_SC_AA_CONFIG::MSAA_NUM_SAMPLES.mask()
        | dst::PA_SC_AA_CONFIG::AA_MASK_CENTROID_DTMN.mask()
        | dst::PA_SC_AA_CONFIG::MSAA_EXPOSED_SAMPLES.mask()
        | dst::PA_SC_AA_CONFIG::DETAIL_TO_EXPOSED_MODE.mask();

    /// The first packet unambiguously identifies the extra packets of a direct
    /// context write. No other direct builder emits these single-register SETs.
    pub fn compound(words: &[u32]) -> Option<Self> {
        use crate::amd::defs::{cp_gfx12::pfp::CONTEXT_REG_RMW as Rmw, pkt3};
        let op = (words[0] >> 8) & 0xff;
        if words.len() == 4 && op == Rmw::OPCODE && words[1] == Self::register(17) {
            return Some(Self::Stencil(0));
        }
        // EQAA also emits an AA RMW, but owns only PS_ITER_SAMPLES.
        if words.len() == 4 && op == Rmw::OPCODE && words[1] == Self::register(21) && words[2] == Self::AA_MASK {
            return Some(Self::Aa);
        }
        if words.len() != 3 || op != pkt3::SET_CONTEXT_REG {
            return None;
        }
        let dword = words[1];
        if dword == cx(dst::VGT_LS_HS_CONFIG::OFFSET) {
            return Some(Self::Hull);
        }
        let stride = cx(dst::CB_COLOR1_VIEW::OFFSET) - cx(dst::CB_COLOR0_VIEW::OFFSET);
        let mrt = |reg| {
            let delta = dword.wrapping_sub(cx(reg));
            (delta < stride * 8 && delta % stride == 0).then_some((delta / stride) as usize)
        };
        if dword == cx(dst::DB_DEPTH_VIEW::OFFSET) {
            Some(Self::Depth)
        } else if dword == cx(dst::DB_EQAA::OFFSET) {
            Some(Self::Eqaa)
        } else {
            mrt(dst::CB_COLOR0_VIEW::OFFSET)
                .map(Self::View)
                .or_else(|| mrt(dst::CB_COLOR0_ATTRIB2::OFFSET).map(Self::Extent))
        }
    }

    /// A full SET or LOAD would overwrite bits owned by a different guest register.
    pub fn replaces_primary(self) -> bool {
        matches!(self, Self::Stencil(_) | Self::Aa | Self::PsInput | Self::Attrib(_))
    }

    pub fn dwords(self) -> u32 {
        match self {
            Self::Plain => 3,
            Self::Hull | Self::View(_) | Self::Depth => 6,
            Self::Stencil(_) => 16,
            Self::Aa => 8,
            Self::PsInput | Self::Attrib(_) => 4,
            _ => 7,
        }
    }

    pub fn emit(self, word: u32, primary: u32, mut write: impl FnMut(usize, u32, u32)) {
        use dst::{CB_COLOR0_ATTRIB3 as a, PA_SC_AA_CONFIG as aa};
        match self {
            Self::Plain | Self::Hull => {}
            Self::View(i) => write(
                i,
                dst::CB_COLOR0_VIEW2::MIP_LEVEL.mask(),
                src::CB_COLOR0_VIEW::MIP_LEVEL.get(word),
            ),
            Self::Extent(i) => write(
                i + 8,
                a::MAX_MIP.mask(),
                a::MAX_MIP.put(src::CB_COLOR0_ATTRIB2::MAX_MIP.get(word)),
            ),
            Self::Attrib(i) => write(i + 8, Self::ATTRIB_MASK, primary),
            Self::Depth => {
                write(16, Self::owned(16), word & 0x3f00_0000);
            }
            Self::Stencil(shift) => {
                for byte in 0..4 {
                    write(
                        17 + byte,
                        0xff << shift,
                        ((word >> (byte * 8)) & 0xff) << shift,
                    );
                }
            }
            Self::Eqaa => write(
                21,
                aa::PS_ITER_SAMPLES.mask(),
                aa::PS_ITER_SAMPLES.put(src::DB_EQAA::PS_ITER_SAMPLES.get(word)),
            ),
            Self::Aa => {
                let select = src::PA_SC_AA_CONFIG::COVERAGE_TO_SHADER_SELECT.get(word);
                write(21, Self::AA_MASK, primary);
                write(22, Self::COVERAGE_MASK, dst::SPI_PS_INPUT_ENA::COVERAGE_TO_SHADER_SELECT.put(select));
            }
            Self::PsInput => write(22, Self::INPUT_MASK, word),
        }
    }

    pub fn merge(
        self,
        converter: &RegisterConverter<'_>,
        pair: ShaderRegister,
        write: impl FnMut(usize, u32, u32),
    ) {
        let primary = if matches!(self, Self::Aa | Self::Attrib(_)) {
            match converter.convert(Context, pair.offset, pair.value) {
                Ok(Converted::Write { value, .. }) => value,
                _ => return,
            }
        } else {
            0
        };
        self.emit(pair.value, primary, write);
    }
}

/// A masked contribution to a context register. Compose updates in guest order
/// before choosing the PM4 encoding. A full SET zeros host-only policy bits.
#[derive(Clone, Copy, Default)]
pub(crate) struct ContextUpdate {
    pub mask: u32,
    pub data: u32,
}

impl ContextUpdate {
    pub fn apply(self, old: u32) -> u32 {
        (old & !self.mask) | (self.data & self.mask)
    }

    pub fn overlay(&mut self, later: Self) {
        self.data = later.apply(self.data);
        self.mask |= later.mask;
    }

    pub fn write(self, out: &mut [u32], register: u32, full: bool, predicate: u32) -> usize {
        use crate::agc::header;
        use crate::amd::defs::{cp_gfx12::pfp::CONTEXT_REG_RMW as Rmw, pkt3};
        let (opcode, n) = if full {
            (pkt3::SET_CONTEXT_REG, 3)
        } else {
            (Rmw::OPCODE, Rmw::WORDS)
        };
        out[0] = header(opcode, n, 0).expect("context companion header") | predicate;
        out[1] = register;
        if !full {
            out[2] = self.mask;
        }
        out[n as usize - 1] = self.data & self.mask;
        n as usize
    }
}

/// PAL Gfx12::GraphicsPipeline combines two independent stage interfaces.
/// StateBuffer appends can supply them in either order. Use the existing packet
/// only for that same LOAD, never state from the recording thread or a prior IB.
pub(crate) struct StageLink;

impl StageLink {
    pub const VS: u32 = cx(src::SPI_VS_OUT_CONFIG::OFFSET);
    pub const PS: u32 = cx(src::SPI_PS_IN_CONTROL::OFFSET);
    pub const PS_MASK: u32 = dst::SPI_SHADER_GS_OUT_CONFIG_PS::NUM_INTERP.mask();

    pub fn exports(vs: u32) -> u32 {
        use dst::SPI_SHADER_GS_OUT_CONFIG_PS as out;
        out::VS_EXPORT_COUNT.put(src::SPI_VS_OUT_CONFIG::VS_EXPORT_COUNT.get(vs))
            | out::NO_PC_EXPORT.put(src::SPI_VS_OUT_CONFIG::NO_PC_EXPORT.get(vs))
    }

    pub fn inputs(ps: u32) -> u32 {
        dst::SPI_SHADER_GS_OUT_CONFIG_PS::NUM_INTERP.put(src::SPI_PS_IN_CONTROL::NUM_INTERP.get(ps))
    }

    pub fn last(pairs: &[ShaderRegister], offset: u32) -> Option<u32> {
        pairs
            .iter()
            .rev()
            .find(|p| ShaderRegister::register_offset(p.offset) == offset)
            .map(|p| p.value)
    }

    pub fn combined(pairs: &[ShaderRegister], previous: Option<u32>) -> Option<u32> {
        let vs = Self::last(pairs, Self::VS).map(Self::exports);
        let ps = Self::last(pairs, Self::PS).map(Self::inputs);
        if vs.is_none() && ps.is_none() {
            return previous;
        }
        let old = previous.unwrap_or(0);
        Some(vs.unwrap_or(old & !Self::PS_MASK) | ps.unwrap_or(old & Self::PS_MASK))
    }

    /// PAL Gfx12::UniversalCmdBuffer programs patch control points in the IA.
    /// A zero field is the SDK reset, not a request to switch to patch topology.
    pub fn patch_primitive(hull: u32) -> Option<u32> {
        use dst::VGT_PRIMITIVE_TYPE as ia;
        let count = src::VGT_LS_HS_CONFIG::HS_NUM_INPUT_CP.get(hull);
        (count != 0).then(|| {
            ia::PRIM_TYPE.put(9)
                | ia::NUM_INPUT_CP.put(count)
                | ia::PRIMS_PER_SUBGROUP.put(256 / count)
        })
    }

    pub const PRIMITIVE: u32 =
        dst::VGT_PRIMITIVE_TYPE::OFFSET / 4 - crate::ir::RegisterBank::UserConfig.base();
}
