//! Guest V#, T# and S# converted to the host's form (gfx11 or gfx12) where instructions use
//! them, computing [`crate::descriptors::HostDescriptors`]' conversions with SALU instructions
//! and the runtime's table ([`crate::descriptors::lut`]). Each conversion writes a slot the
//! translation reserves for the whole program; within a block a slot is reused until the guest
//! writes the descriptor's registers. SCC is kept.
//!
//! With [`crate::ShaderInterface::converted_images`] a T# is first looked up in the report
//! table's converted part ([`crate::image_reports`], D130): for an image the runtime knows the
//! host form is there, and the program neither computes it nor checks whether the image is
//! known. Only an image the table does not hold is converted here, and reported.

use super::image_reports::{self, Report};
use super::{unsupported, waitcnt, Ctx, LOCAL_LABEL_BASE};
use crate::descriptors::{
    HostDescriptors, COMPRESSION_EN, DCC_WORD6_FIELDS, DCC_XOR_BITS, DIRECT_D, GFX12_FORMAT_SHIFT,
    LUT_BUFFER_FORMATS, LUT_IMAGE_FORMATS, TAIL_LAST_SHIFT, TAIL_SLOTS, XOR_SHIFT,
};
use crate::ir::opcodes::flag;
use crate::ir::{
    memops, Fields, Instruction, InstructionFamily as F, Operand, RegFile, RegRange,
    ResourceBinding, ResourceKind, ShaderIr, Smem,
};
use crate::CompileError;

const SOP1_MOV_B32: u16 = 0x03;
const SOP1_FF1_I32_B32: u16 = 0x13;
const SOP1_BITSET0_B32: u16 = 0x1b;
const SOP2_ADD_U32: u16 = 0x00;
const SOP2_SUB_U32: u16 = 0x01;
const SOP2_MIN_U32: u16 = 0x07;
const SOP2_MAX_U32: u16 = 0x09;
const SOP2_CSELECT_B32: u16 = 0x0a;
const SOP2_AND_B32: u16 = 0x0e;
const SOP2_OR_B32: u16 = 0x10;
const SOP2_ANDN2_B32: u16 = 0x14;
const SOP2_LSHL_B32: u16 = 0x1e;
const SOP2_LSHR_B32: u16 = 0x20;
const SOP2_BFE_U32: u16 = 0x27;
const SOPC_BITCMP1_B32: u16 = 0x0d;
const SOPC_CMP_LG_U32: u16 = 0x07;
const SOPC_CMP_LT_U32: u16 = 0x0a;
const SOPP_NOP: u16 = 0x00;
const SOPP_CBRANCH_SCC0: u16 = 0x04;
const SOPP_WAITCNT: u16 = 0x0c;
const SMEM_LOAD_DWORD: u16 = 0x00;

/// Where a T# conversion's tail-slot part ends ([`Seq::tail_slot`]), by the pc of the
/// instruction converted for: apart from the labels of other expansions ([`LOCAL_LABEL_BASE`]
/// with the pc, the clear fill's `0xf400_0000` and the reports' `0xf800_0000`).
const TAIL_SLOT_LABEL: u32 = LOCAL_LABEL_BASE + 0x0c00_0000;

/// SGPRs reserved for converted descriptors and the table address.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DescriptorSlots {
    /// SGPR pair the prologue loads with the table address.
    pub table: u8,
    pub vsharp: u8,
    pub tsharp: u8,
    pub ssharp: u8,
    pub address: u64,
    /// T#s keep the title's DCC metadata ([`crate::ShaderInterface::native_dcc`]).
    pub native_dcc: bool,
}

/// A slot the program's resource bindings never need, left unreserved.
pub(crate) const NO_SLOT: u8 = u8::MAX;

/// The guest descriptor each slot holds in the current block (its first SGPR).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DescriptorCache {
    vsharp: Option<(u8, Option<u64>)>,
    tsharp: Option<(u8, bool)>,
    ssharp: Option<u8>,
}

impl DescriptorCache {
    /// Forgets the slot of `kind`, used for another conversion ([`super::in_place`]).
    pub fn forget(&mut self, kind: ResourceKind) {
        match kind {
            ResourceKind::ImageDescriptor => self.tsharp = None,
            ResourceKind::BufferDescriptor => self.vsharp = None,
            ResourceKind::SamplerDescriptor => self.ssharp = None,
            ResourceKind::ScalarMemoryPair => {}
        }
    }

    /// Forgets slots whose guest registers `inst` writes.
    pub fn invalidate(&mut self, inst: &Instruction, wave64: bool) {
        if self.vsharp.is_none() && self.tsharp.is_none() && self.ssharp.is_none() {
            return;
        }
        let defs = inst.defs(wave64);
        let writes = |first: u8, count: u8| {
            defs.iter()
                .any(|r| (0..count).any(|k| r.contains(RegFile::Scalar, u16::from(first + k))))
        };
        if self.vsharp.is_some_and(|(s, _)| writes(s, 4)) {
            self.vsharp = None;
        }
        if self
            .tsharp
            .is_some_and(|(s, r128)| writes(s, if r128 { 4 } else { 8 }))
        {
            self.tsharp = None;
        }
        if self.ssharp.is_some_and(|s| writes(s, 4)) {
            self.ssharp = None;
        }
    }
}

/// Emits one conversion sequence.
struct Seq<'c, 'r> {
    ctx: &'c mut Ctx<'r>,
    origin: Instruction,
}

impl Seq<'_, '_> {
    fn op(&mut self, family: F, opcode: u16, fields: Fields) -> Result<(), CompileError> {
        self.ctx.lower_gfx1013(&self.origin, family, opcode, fields)
    }

    fn sop2(
        &mut self,
        opcode: u16,
        sdst: u8,
        src0: Operand,
        src1: Operand,
    ) -> Result<(), CompileError> {
        let fields = Fields::Sop2 {
            sdst: Operand::Sgpr(sdst),
            src0,
            src1,
        };
        self.op(F::Sop2, opcode, fields)
    }

    fn mov(&mut self, sdst: u8, src0: Operand) -> Result<(), CompileError> {
        let fields = Fields::Sop1 {
            sdst: Operand::Sgpr(sdst),
            src0,
        };
        self.op(F::Sop1, SOP1_MOV_B32, fields)
    }

    /// `s_load_dword sdst, table, index offset:offset`.
    fn table_load(
        &mut self,
        sdst: u8,
        table: u8,
        index: u8,
        offset: u32,
    ) -> Result<(), CompileError> {
        let fields = Fields::Smem(Smem {
            sdata: Operand::Sgpr(sdst),
            sbase: table,
            offset: offset as i32,
            soffset: Operand::Sgpr(index),
            glc: false,
            dlc: false,
            dwords: 1,
            buffer: false,
        });
        self.op(F::Smem, SMEM_LOAD_DWORD, fields)
    }

    fn wait_for_loads(&mut self) -> Result<(), CompileError> {
        let fields = Fields::Sopp {
            simm16: waitcnt::encode_gfx10(waitcnt::GFX10_VMCNT_MAX, waitcnt::GFX10_EXPCNT_MAX, 0),
        };
        self.op(F::Sopp, SOPP_WAITCNT, fields)
    }

    fn keep_scc<T>(
        &mut self,
        saved: u8,
        body: impl FnOnce(&mut Self) -> Result<T, CompileError>,
    ) -> Result<T, CompileError> {
        self.sop2(
            SOP2_CSELECT_B32,
            saved,
            Operand::InlineInt(1),
            Operand::InlineInt(0),
        )?;
        let value = body(self)?;
        let restore = Fields::Sopc {
            src0: Operand::Sgpr(saved),
            src1: Operand::InlineInt(0),
        };
        self.op(F::Sopc, SOPC_CMP_LG_U32, restore)?;
        Ok(value)
    }
}

fn lit(value: u32) -> Operand {
    Operand::constant(value)
}

/// The guest descriptor a conversion reads: `dwords` SGPRs from `source`; an `r128` T#'s
/// words 4 to 7 read as zero.
#[derive(Clone, Copy)]
struct GuestDescriptor {
    source: u8,
    dwords: u8,
}

impl GuestDescriptor {
    fn dword(&self, k: u8) -> Operand {
        if k < self.dwords {
            Operand::Sgpr(self.source + k)
        } else {
            Operand::InlineInt(0)
        }
    }
}

/// The eight transient SGPRs of a T# conversion.
struct TsharpTemps {
    fmt_index: u8,
    mode_index: u8,
    /// The table's format and swizzle-mode entries.
    format: u8,
    mode: u8,
    min_lod: u8,
    field: u8,
    tmp: u8,
    /// SCC while the conversion runs.
    saved: u8,
}

impl From<u8> for TsharpTemps {
    fn from(first: u8) -> Self {
        let [fmt_index, mode_index, format, mode, min_lod, field, tmp, saved] =
            std::array::from_fn(|k| first + k as u8);
        Self { fmt_index, mode_index, format, mode, min_lod, field, tmp, saved }
    }
}

impl Seq<'_, '_> {
    /// `sdst = (src >> offset) & ((1 << width) - 1)`.
    fn bfe(&mut self, sdst: u8, src: Operand, offset: u32, width: u32) -> Result<(), CompileError> {
        self.sop2(SOP2_BFE_U32, sdst, src, lit(offset | (width << 16)))
    }

    /// `t |= value`.
    fn or_into(&mut self, t: u8, value: u8) -> Result<(), CompileError> {
        self.sop2(SOP2_OR_B32, t, Operand::Sgpr(t), Operand::Sgpr(value))
    }

    /// `t |= ((src >> offset) & ((1 << width) - 1)) << to`, through `field`.
    fn move_field(
        &mut self,
        t: u8,
        field: u8,
        src: Operand,
        (offset, width): (u32, u32),
        to: u32,
    ) -> Result<(), CompileError> {
        self.bfe(field, src, offset, width)?;
        self.sop2(SOP2_LSHL_B32, field, Operand::Sgpr(field), lit(to))?;
        self.or_into(t, field)
    }

    /// `t &= SCC ? keep : !0` after `s_bitcmp1_b32 mode, bit`: the T# word4 pitch, kept or
    /// cleared as the table's mode entry says.
    fn clear_pitch_if(&mut self, t: u8, temps: &TsharpTemps) -> Result<(), CompileError> {
        let s_ = Operand::Sgpr;
        let test = Fields::Sopc {
            src0: s_(temps.mode),
            src1: lit(1),
        };
        self.op(F::Sopc, SOPC_BITCMP1_B32, test)?;
        self.sop2(SOP2_CSELECT_B32, temps.tmp, lit(0xffff_c000), Operand::InlineInt(-1))?;
        self.sop2(SOP2_AND_B32, t + 4, s_(t + 4), s_(temps.tmp))
    }

    /// The table's part common to both layouts, once its loads have landed: the guest's XOR
    /// cleared from the address, the host FORMAT (in place in `temps.format`) into word1,
    /// SW_MODE into word3, the host copy's redirect (address bit 40) into word1, and the pitch
    /// cleared for the copies that have none.
    fn tsharp_mode(&mut self, t: u8, temps: &TsharpTemps, g0: Operand) -> Result<(), CompileError> {
        let s_ = Operand::Sgpr;
        self.bfe(temps.tmp, s_(temps.mode), XOR_SHIFT, 8)?;
        self.sop2(SOP2_ANDN2_B32, t, g0, s_(temps.tmp))?;
        self.or_into(t + 1, temps.format)?;
        self.sop2(SOP2_AND_B32, temps.tmp, s_(temps.mode), lit(0x01f0_0000))?;
        self.or_into(t + 3, temps.tmp)?;
        self.sop2(SOP2_AND_B32, temps.tmp, s_(temps.mode), lit(1))?;
        self.or_into(t + 1, temps.tmp)?;
        self.clear_pitch_if(t, temps)
    }

    /// [`crate::descriptors::convert_tsharp`], after the table loads; with `native_dcc`,
    /// [`crate::descriptors::convert_tsharp_native_dcc`].
    fn gfx11_tsharp(
        &mut self,
        t: u8,
        temps: &TsharpTemps,
        guest: &GuestDescriptor,
        native_dcc: bool,
        tail: bool,
    ) -> Result<(), CompileError> {
        let g = |k| guest.dword(k);
        let s_ = Operand::Sgpr;
        let (format, mode, min_lod, max_mip, tmp) =
            (temps.format, temps.mode, temps.min_lod, temps.field, temps.tmp);
        // An r128 T# has no metadata.
        let dcc = native_dcc && guest.dwords == 8;
        self.bfe(min_lod, g(1), 8, 12)?;
        self.bfe(max_mip, g(5), 4, 4)?;
        self.sop2(SOP2_AND_B32, t + 1, g(1), lit(0xc000_00ff))?;
        self.sop2(SOP2_LSHL_B32, max_mip, s_(max_mip), lit(16))?;
        self.or_into(t + 1, max_mip)?;
        self.sop2(SOP2_AND_B32, t + 2, g(2), lit(0x0fff_cfff))?;
        self.sop2(SOP2_AND_B32, t + 5, g(5), lit(0x04ff_ff0f))?;
        self.sop2(SOP2_LSHL_B32, tmp, s_(min_lod), lit(27))?;
        self.or_into(t + 5, tmp)?;
        self.sop2(SOP2_LSHR_B32, t + 6, s_(min_lod), lit(5))?;
        if dcc {
            // COMPRESSION_EN: word6's DCC fields and word7, the metadata address's high bits.
            let test = Fields::Sopc {
                src0: g(6),
                src1: lit(COMPRESSION_EN.trailing_zeros()),
            };
            self.op(F::Sopc, SOPC_BITCMP1_B32, test)?;
            self.sop2(SOP2_CSELECT_B32, t + 7, g(7), Operand::InlineInt(0))?;
            self.sop2(SOP2_CSELECT_B32, max_mip, lit(DCC_WORD6_FIELDS), Operand::InlineInt(0))?;
            self.sop2(SOP2_AND_B32, max_mip, g(6), s_(max_mip))?;
            self.or_into(t + 6, max_mip)?;
        } else {
            self.mov(t + 7, Operand::InlineInt(0))?;
        }
        self.sop2(SOP2_AND_B32, t + 3, g(3), lit(0xfe0f_ffff))?;
        self.mov(t + 4, g(4))?;
        self.wait_for_loads()?;
        if dcc {
            // The guest's XOR below the metadata's 4 KiB alignment comes off its address.
            self.bfe(tmp, s_(mode), XOR_SHIFT, DCC_XOR_BITS)?;
            self.sop2(SOP2_LSHL_B32, tmp, s_(tmp), lit(24))?;
            self.sop2(SOP2_ANDN2_B32, t + 6, s_(t + 6), s_(tmp))?;
        }
        // A thin plain-D surface of large elements is sampled in place: no redirect, no pitch
        // to clear.
        self.sop2(SOP2_AND_B32, tmp, s_(mode), s_(format))?;
        let direct = Fields::Sopc {
            src0: s_(tmp),
            src1: lit(DIRECT_D.trailing_zeros()),
        };
        self.op(F::Sopc, SOPC_BITCMP1_B32, direct)?;
        self.sop2(SOP2_CSELECT_B32, tmp, lit(!3u32), Operand::InlineInt(-1))?;
        self.sop2(SOP2_AND_B32, mode, s_(mode), s_(tmp))?;
        self.sop2(SOP2_ANDN2_B32, format, s_(format), lit(DIRECT_D))?;
        self.tsharp_mode(t, temps, g(0))?;
        // The tail-slot part has labels of its own: only the pass that counts emits it.
        if tail {
            self.tail_slot(t, temps, g(0))
        } else {
            Ok(())
        }
    }

    /// `SCC` of `opcode` on `src0` and `src1`.
    fn sopc(&mut self, opcode: u16, src0: Operand, src1: Operand) -> Result<(), CompileError> {
        self.op(F::Sopc, opcode, Fields::Sopc { src0, src1 })
    }

    /// A branch with `opcode` to the local label `label`.
    fn branch(&mut self, opcode: u16, label: u32) -> Result<(), CompileError> {
        self.op(F::Sopp, opcode, Fields::Sopp { simm16: 0 })?;
        self.ctx.out.last_mut().expect("just pushed").branch_target = Some(label);
        Ok(())
    }

    /// `field = field == 0 ? 0 : (((field + 1) << level) - 1) & 0x3fff`, through `tmp`: a T#
    /// extent field (the extent less one) shifted up by `level`, an extent of 1 kept.
    fn extent_up(&mut self, field: u8, tmp: u8, level: u8) -> Result<(), CompileError> {
        let s_ = Operand::Sgpr;
        self.sop2(SOP2_ADD_U32, tmp, s_(field), lit(1))?;
        self.sop2(SOP2_LSHL_B32, tmp, s_(tmp), s_(level))?;
        self.sop2(SOP2_SUB_U32, tmp, s_(tmp), lit(1))?;
        self.sop2(SOP2_AND_B32, tmp, s_(tmp), lit(0x3fff))?;
        self.sopc(SOPC_CMP_LG_U32, s_(field), lit(0))?;
        self.sop2(SOP2_CSELECT_B32, field, s_(tmp), lit(0))
    }

    /// [`crate::descriptors::TailSlot`], after the rest of the gfx11 conversion: a view whose
    /// address names a slot of a mip tail becomes the slot's level of a chain in the tail. Any
    /// other T# leaves at the first branch, or at the second if its mode has an XOR that is set.
    fn tail_slot(&mut self, t: u8, temps: &TsharpTemps, g0: Operand) -> Result<(), CompileError> {
        let s_ = Operand::Sgpr;
        let (low, level, width, height, tmp) =
            (temps.fmt_index, temps.mode_index, temps.format, temps.min_lod, temps.field);
        let done = TAIL_SLOT_LABEL + self.origin.pc;
        self.bfe(low, s_(temps.mode), XOR_SHIFT, 8)?;
        self.sop2(SOP2_AND_B32, low, g0, s_(low))?;
        self.branch(SOPP_CBRANCH_SCC0, done)?;
        self.sopc(SOPC_BITCMP1_B32, s_(temps.mode), lit(TAIL_SLOTS.trailing_zeros()))?;
        self.branch(SOPP_CBRANCH_SCC0, done)?;
        let cold = self.ctx.enter_region(flag::COLD);
        // The slot: the offset's 256-byte units below 8, from there on 4 more than its log2.
        let ff1 = Fields::Sop1 { sdst: s_(level), src0: s_(low) };
        self.op(F::Sop1, SOP1_FF1_I32_B32, ff1)?;
        self.sop2(SOP2_ADD_U32, level, s_(level), lit(4))?;
        self.sopc(SOPC_CMP_LT_U32, s_(low), lit(8))?;
        self.sop2(SOP2_CSELECT_B32, level, s_(low), s_(level))?;
        // The level: the tail's first level is in its last slot.
        self.bfe(tmp, s_(temps.mode), TAIL_LAST_SHIFT, 4)?;
        self.sop2(SOP2_SUB_U32, level, s_(tmp), s_(level))?;
        self.sop2(SOP2_AND_B32, level, s_(level), lit(15))?;
        // WIDTH (word1 31:30, word2 11:0) and HEIGHT (word2 27:14) of the made-up chain.
        self.sop2(SOP2_LSHR_B32, width, s_(t + 1), lit(30))?;
        self.sop2(SOP2_AND_B32, tmp, s_(t + 2), lit(0xfff))?;
        self.sop2(SOP2_LSHL_B32, tmp, s_(tmp), lit(2))?;
        self.or_into(width, tmp)?;
        self.extent_up(width, tmp, level)?;
        self.bfe(height, s_(t + 2), 14, 14)?;
        self.extent_up(height, tmp, level)?;
        self.sop2(SOP2_LSHR_B32, tmp, s_(width), lit(2))?;
        self.sop2(SOP2_LSHL_B32, height, s_(height), lit(14))?;
        self.sop2(SOP2_OR_B32, t + 2, s_(tmp), s_(height))?;
        // word1: WIDTH's low bits, and MAX_MIP: a chain of one level has no tail.
        self.sop2(SOP2_AND_B32, t + 1, s_(t + 1), lit(0x3ff0_ffff))?;
        self.sop2(SOP2_LSHL_B32, width, s_(width), lit(30))?;
        self.or_into(t + 1, width)?;
        self.sop2(SOP2_MAX_U32, tmp, s_(level), lit(1))?;
        self.sop2(SOP2_LSHL_B32, tmp, s_(tmp), lit(16))?;
        self.or_into(t + 1, tmp)?;
        // word3: BASE_LEVEL and LAST_LEVEL.
        self.sop2(SOP2_AND_B32, t + 3, s_(t + 3), lit(0xfff0_0fff))?;
        self.sop2(SOP2_LSHL_B32, tmp, s_(level), lit(12))?;
        self.or_into(t + 3, tmp)?;
        self.sop2(SOP2_LSHL_B32, tmp, s_(level), lit(16))?;
        self.or_into(t + 3, tmp)?;
        self.ctx.leave_region(cold);
        // The ways out meet on a NOP: what follows belongs to the report or the instruction.
        self.op(F::Sopp, SOPP_NOP, Fields::Sopp { simm16: 0 })?;
        self.ctx.out.last_mut().expect("just pushed").pc = done;
        Ok(())
    }

    /// [`HostDescriptors::tsharp`] for gfx12, after the table loads: the guest fields move
    /// while the loads are in flight.
    fn gfx12_tsharp(
        &mut self,
        t: u8,
        temps: &TsharpTemps,
        guest: &GuestDescriptor,
    ) -> Result<(), CompileError> {
        let g = |k| guest.dword(k);
        let s_ = Operand::Sgpr;
        let (min_lod, field) = (temps.min_lod, temps.field);
        self.bfe(min_lod, g(1), 8, 12)?;
        // word1: BASE_ADDRESS_HI and WIDTH_LO stay; MAX_MIP from word5, BASE_LEVEL from word3.
        self.sop2(SOP2_AND_B32, t + 1, g(1), lit(0xc000_00ff))?;
        self.move_field(t + 1, field, g(5), (4, 4), 12)?;
        self.move_field(t + 1, field, g(3), (12, 4), 25)?;
        self.sop2(SOP2_AND_B32, t + 2, g(2), lit(0x0fff_cfff))?;
        // word3: DST_SEL, BC_SWIZZLE and TYPE stay; LAST_LEVEL moves down a bit.
        self.sop2(SOP2_AND_B32, t + 3, g(3), lit(0xfe00_0fff))?;
        self.move_field(t + 3, field, g(3), (16, 4), 15)?;
        self.sop2(SOP2_AND_B32, t + 4, g(4), lit(0x1fff_3fff))?;
        // word5: MIN_LOD_WARN moves down three bits, PERF_MOD and CORNER_SAMPLES stay, UAV3D is
        // a nonzero ARRAY_PITCH, then MIN_LOD bits 5:0; word6 holds MIN_LOD bits 11:6.
        self.bfe(t + 5, g(5), 8, 12)?;
        self.sop2(SOP2_LSHL_B32, t + 5, s_(t + 5), lit(5))?;
        self.sop2(SOP2_AND_B32, field, g(5), lit(0x00f0_0000))?;
        self.or_into(t + 5, field)?;
        self.sop2(SOP2_AND_B32, field, g(5), lit(0xf))?;
        self.sop2(SOP2_MIN_U32, field, s_(field), lit(1))?;
        self.sop2(SOP2_LSHL_B32, field, s_(field), lit(4))?;
        self.or_into(t + 5, field)?;
        self.sop2(SOP2_LSHL_B32, field, s_(min_lod), lit(26))?;
        self.or_into(t + 5, field)?;
        self.sop2(SOP2_LSHR_B32, t + 6, s_(min_lod), lit(6))?;
        self.mov(t + 7, Operand::InlineInt(0))?;
        self.wait_for_loads()?;
        self.sop2(SOP2_LSHR_B32, temps.format, s_(temps.format), lit(GFX12_FORMAT_SHIFT))?;
        self.tsharp_mode(t, temps, g(0))
    }

    /// The body of [`Ctx::found_tsharp`]: the lookup, with the host form in the eight SGPRs
    /// from `entry` at the label `hit`; past it, on a rarely run path, the conversion of an
    /// image the table does not hold into those SGPRs and its report. `lut`: the SGPR pair
    /// with the conversion table's address, to load first when `load_lut`.
    #[allow(clippy::too_many_arguments)]
    fn found(
        &mut self,
        entry: u8,
        temps: &TsharpTemps,
        guest: &GuestDescriptor,
        report: &Report,
        slots: &DescriptorSlots,
        (lut, load_lut): (u8, bool),
        (second, hit): (u32, u32),
    ) -> Result<(), CompileError> {
        let (s_, g) = (Operand::Sgpr, |k| guest.dword(k));
        let layout = self.ctx.host_descriptors(&self.origin)?;
        self.sop2(SOP2_CSELECT_B32, temps.saved, Operand::InlineInt(1), Operand::InlineInt(0))?;
        report.find(self.ctx, &self.origin, entry, second, hit)?;
        let cold = self.ctx.enter_region(flag::COLD);
        if load_lut {
            self.mov(lut, Operand::constant(slots.address as u32))?;
            self.mov(lut + 1, Operand::constant((slots.address >> 32) as u32))?;
        }
        self.sop2(SOP2_LSHR_B32, temps.fmt_index, g(1), lit(18))?;
        self.sop2(SOP2_AND_B32, temps.fmt_index, s_(temps.fmt_index), lit(0x7fc))?;
        self.sop2(SOP2_LSHR_B32, temps.mode_index, g(3), lit(18))?;
        self.sop2(SOP2_AND_B32, temps.mode_index, s_(temps.mode_index), lit(0x3ffc))?;
        self.table_load(temps.format, lut, temps.fmt_index, LUT_IMAGE_FORMATS)?;
        self.table_load(temps.mode, lut, temps.mode_index, layout.swizzle_modes())?;
        match layout {
            HostDescriptors::Gfx11 => self.gfx11_tsharp(entry, temps, guest, slots.native_dcc, true)?,
            HostDescriptors::Gfx12 => self.gfx12_tsharp(entry, temps, guest)?,
        }
        report.missed(self.ctx, &self.origin, hit)?;
        self.ctx.leave_region(cold);
        // Every way out comes here: the guest's SCC is back.
        self.sopc(SOPC_CMP_LG_U32, s_(temps.saved), Operand::InlineInt(0))?;
        self.ctx.out.last_mut().expect("just pushed").pc = hit;
        Ok(())
    }

    /// [`crate::descriptors::convert_ssharp`].
    fn gfx11_ssharp(&mut self, t: u8, tmp: u8, guest: &GuestDescriptor) -> Result<(), CompileError> {
        let g = |k| guest.dword(k);
        self.sop2(SOP2_LSHL_B32, tmp, g(3), lit(18))?;
        self.sop2(SOP2_AND_B32, tmp, Operand::Sgpr(tmp), lit(0x3ffc_0000))?;
        self.sop2(SOP2_AND_B32, t + 3, g(3), lit(0xc000_0000))?;
        self.or_into(t + 3, tmp)?;
        self.mov(t + 2, g(2))?;
        let clear = Fields::Sop1 {
            sdst: Operand::Sgpr(t + 2),
            src0: lit(28),
        };
        self.op(F::Sop1, SOP1_BITSET0_B32, clear)?;
        self.mov(t, g(0))?;
        self.mov(t + 1, g(1))
    }

    /// [`HostDescriptors::ssharp`] for gfx12: MIN_LOD and MAX_LOD widen, PERF_MIP splits over
    /// words 2 and 3, BORDER_COLOR_PTR moves to bits 29:18.
    fn gfx12_ssharp(&mut self, t: u8, tmp: u8, guest: &GuestDescriptor) -> Result<(), CompileError> {
        let g = |k| guest.dword(k);
        let s_ = Operand::Sgpr;
        self.mov(t, g(0))?;
        self.bfe(t + 2, g(1), 24, 4)?;
        self.sop2(SOP2_LSHR_B32, t + 3, s_(t + 2), lit(2))?;
        self.sop2(SOP2_LSHL_B32, t + 2, s_(t + 2), lit(30))?;
        self.sop2(SOP2_AND_B32, tmp, g(2), lit(0x2fff_ffff))?;
        self.or_into(t + 2, tmp)?;
        self.sop2(SOP2_LSHL_B32, tmp, g(3), lit(18))?;
        self.sop2(SOP2_AND_B32, tmp, s_(tmp), lit(0x3ffc_0000))?;
        self.or_into(t + 3, tmp)?;
        self.sop2(SOP2_AND_B32, tmp, g(3), lit(0xc000_0000))?;
        self.or_into(t + 3, tmp)?;
        self.sop2(SOP2_AND_B32, t + 1, g(1), lit(0xf000_0fff))?;
        self.move_field(t + 1, tmp, g(1), (12, 12), 13)
    }
}

impl Ctx<'_> {
    fn descriptor_slots(&self, inst: &Instruction) -> Result<DescriptorSlots, CompileError> {
        self.descriptors
            .ok_or_else(|| unsupported(inst, self.target, "descriptor conversion is not set up"))
    }

    /// `slot` of `slots`, unless the program's bindings left it unreserved.
    fn slot(
        &self,
        inst: &Instruction,
        slot: u8,
        slots: &DescriptorSlots,
    ) -> Result<u8, CompileError> {
        if slot == NO_SLOT || (slot != slots.ssharp && slots.table == NO_SLOT) {
            return Err(unsupported(
                inst,
                self.target,
                "a descriptor the program's resource bindings do not list needs conversion",
            ));
        }
        Ok(slot)
    }

    /// Whether `slot` is converted in a spilled block ([`Ctx::spill_block`]): the program kept no
    /// slot for it because its SGPRs leave no room.
    fn spilled(&self, slot: u8) -> bool {
        slot == NO_SLOT && self.spill.is_some()
    }

    /// The table address into the SGPR pair at `table`, for a conversion in a spilled block.
    fn load_table(
        &mut self,
        inst: &Instruction,
        table: u8,
        address: u64,
    ) -> Result<(), CompileError> {
        let mut seq = Seq {
            ctx: self,
            origin: inst.clone(),
        };
        seq.mov(table, Operand::constant(address as u32))?;
        seq.mov(table + 1, Operand::constant((address >> 32) as u32))
    }

    /// Transient SGPRs for a conversion into a reserved slot: above the program's SGPRs, or a
    /// spilled block when they leave no room ([`Ctx::transient_sgprs`]).
    fn conversion_temps(&mut self, inst: &Instruction, count: u8) -> Result<u8, CompileError> {
        self.transient_sgprs(inst, count)
    }

    fn check_source(&self, inst: &Instruction, first: u8, count: u8) -> Result<(), CompileError> {
        if u16::from(first) + u16::from(count) > crate::ir::SGPR_LIMIT {
            return Err(unsupported(
                inst,
                self.target,
                "descriptor outside the SGPRs",
            ));
        }
        Ok(())
    }

    /// The host form of the V# at `source`: gfx11 and gfx12 read the same one.
    pub(super) fn converted_vsharp(
        &mut self,
        inst: &Instruction,
        source: u8,
    ) -> Result<u8, CompileError> {
        let slots = self.descriptor_slots(inst)?;
        let spilled = self.spilled(slots.vsharp);
        let inline = self.inline_vsharp(inst, source);
        let key = (source, inline.map(|words| u64::from(words[0]) | (u64::from(words[1] & 0xffff) << 32)));
        if !spilled {
            self.slot(inst, slots.vsharp, &slots)?;
            if self.descriptor_cache.vsharp == Some(key) {
                return Ok(slots.vsharp);
            }
        }
        self.check_source(inst, source, 4)?;
        if let Some(words) = inline {
            let target = if spilled { self.spill_block(inst, 4)? } else { slots.vsharp };
            let mut seq = Seq { ctx: self, origin: inst.clone() };
            for (k, word) in words.into_iter().enumerate() {
                seq.mov(target + k as u8, Operand::constant(word))?;
            }
            if !spilled { self.descriptor_cache.vsharp = Some(key); }
            return Ok(target);
        }
        // A spilled block: the V#, 4 temporaries, the table pair.
        let (t, temps, table) = if spilled {
            let block = self.spill_block(inst, 10)?;
            self.load_table(inst, block + 8, slots.address)?;
            (block, block + 4, block + 8)
        } else {
            (slots.vsharp, self.conversion_temps(inst, 4)?, slots.table)
        };
        let (index, swizzle, format, saved) = (temps, temps + 1, temps + 2, temps + 3);
        let g = |k: u8| Operand::Sgpr(source + k);
        let region = self.enter_region(flag::FOLD);
        let mut seq = Seq {
            ctx: self,
            origin: inst.clone(),
        };
        let converted = seq.keep_scc(saved, |s| {
            s.sop2(SOP2_LSHR_B32, index, g(3), lit(10))?;
            s.sop2(SOP2_AND_B32, index, Operand::Sgpr(index), lit(0x1fc))?;
            s.table_load(format, table, index, LUT_BUFFER_FORMATS)?;
            s.sop2(SOP2_AND_B32, t + 3, g(3), lit(0xf0e0_0fff))?;
            s.sop2(SOP2_LSHR_B32, swizzle, g(1), lit(1))?;
            s.sop2(
                SOP2_AND_B32,
                swizzle,
                Operand::Sgpr(swizzle),
                lit(0x4000_0000),
            )?;
            s.sop2(SOP2_AND_B32, t + 1, g(1), lit(0x3fff_ffff))?;
            s.sop2(
                SOP2_OR_B32,
                t + 1,
                Operand::Sgpr(t + 1),
                Operand::Sgpr(swizzle),
            )?;
            s.mov(t, g(0))?;
            s.mov(t + 2, g(2))?;
            s.wait_for_loads()?;
            s.sop2(
                SOP2_OR_B32,
                t + 3,
                Operand::Sgpr(t + 3),
                Operand::Sgpr(format),
            )
        });
        self.leave_region(region);
        converted?;
        if !spilled {
            self.descriptor_cache.vsharp = Some(key);
        }
        Ok(t)
    }

    /// Only a complete linear V# read into the runtime's immutable captured shader bytes.
    /// The guest's PC and descriptor registers remain guest addresses, including when the
    /// same registers are later used by a store or observed by computed control flow.
    fn inline_vsharp(&self, inst: &Instruction, source: u8) -> Option<[u32; 4]> {
        use crate::ir::{DescriptorAccess, DescriptorSource};
        let data = self.inline_data?;
        let used = self.descriptor_uses.iter().find(|used| used.pc == inst.pc
            && used.kind == ResourceKind::BufferDescriptor && used.base_sgpr == source
            && used.access == DescriptorAccess::Loaded)?;
        let DescriptorSource::Inline { words } = &used.source else { return None; };
        let guest: [u32; 4] = words.as_slice().try_into().ok()?;
        data.buffer_descriptor(guest)
    }

    /// The host form (always 8 dwords) of the T# at `source`, 4 dwords with `r128`.
    /// A new conversion reports the guest T# when the runtime has supplied a report table.
    pub(super) fn converted_tsharp(
        &mut self,
        inst: &Instruction,
        source: u8,
        r128: bool,
    ) -> Result<u8, CompileError> {
        let slots = self.descriptor_slots(inst)?;
        let spilled = self.spilled(slots.tsharp);
        if !spilled {
            self.slot(inst, slots.tsharp, &slots)?;
            if self.descriptor_cache.tsharp == Some((source, r128)) {
                return Ok(slots.tsharp);
            }
        }
        self.check_source(inst, source, if r128 { 4 } else { 8 })?;
        if let Some(table) = self.image_reports.filter(|_| self.converted_images) {
            if let Some(found) = self.found_tsharp(inst, source, r128, table, &slots, spilled)? {
                if !spilled {
                    self.descriptor_cache.tsharp = Some((source, r128));
                }
                return Ok(found);
            }
        }
        // Prefer loading the known bucket alongside the conversion's LUT entries. A narrow
        // spilled wave reuses the conversion's temporaries afterwards instead: retaining six
        // more borrowed SGPRs could leave no lanes for the sampler or address expansion.
        let wanted = self.image_reports;
        let deferred = wanted.is_some() && !self.wave64 && self.spill.is_some();
        let mut extra = if wanted.is_some() && !deferred { image_reports::SGPRS } else { 0 };
        // A spilled block: the T#, 8 temporaries, the table pair.
        let (t, temps, table, spare) = if spilled {
            let block = match self.spill_block(inst, 18 + extra) {
                Err(_) if extra != 0 => {
                    extra = 0;
                    self.spill_block(inst, 18)?
                }
                block => block?,
            };
            self.load_table(inst, block + 16, slots.address)?;
            (block, block + 8, block + 16, block + 18)
        } else {
            let temps = match self.conversion_temps(inst, 8 + extra) {
                Err(_) if extra != 0 => {
                    extra = 0;
                    self.conversion_temps(inst, 8)?
                }
                temps => temps?,
            };
            (slots.tsharp, temps, slots.table, temps + 8)
        };
        let layout = self.host_descriptors(inst)?;
        let deferred = extra == 0;
        let report_sgprs = if deferred { temps } else { spare };
        let report = wanted.map(|table| Report::new(self, table, source, r128, report_sgprs)).transpose()?;
        let temps = TsharpTemps::from(temps);
        let guest = GuestDescriptor { source, dwords: if r128 { 4 } else { 8 } };
        let s_ = Operand::Sgpr;
        let region = self.enter_region(flag::FOLD);
        let mut seq = Seq {
            ctx: self,
            origin: inst.clone(),
        };
        let converted = seq.keep_scc(temps.saved, |s| {
            let g = |k| guest.dword(k);
            // Diagnostics (`descriptor_passes`): the gfx11 conversion runs again before the one
            // that counts, from the same guest words into the same slot.
            if matches!(layout, HostDescriptors::Gfx11) {
                for _ in 1..s.ctx.descriptor_passes {
                    s.sop2(SOP2_LSHR_B32, temps.fmt_index, g(1), lit(18))?;
                    s.sop2(SOP2_AND_B32, temps.fmt_index, s_(temps.fmt_index), lit(0x7fc))?;
                    s.sop2(SOP2_LSHR_B32, temps.mode_index, g(3), lit(18))?;
                    s.sop2(SOP2_AND_B32, temps.mode_index, s_(temps.mode_index), lit(0x3ffc))?;
                    s.table_load(temps.format, table, temps.fmt_index, LUT_IMAGE_FORMATS)?;
                    s.table_load(temps.mode, table, temps.mode_index, layout.swizzle_modes())?;
                    s.gfx11_tsharp(t, &temps, &guest, slots.native_dcc, false)?;
                }
            }
            if let Some(report) = &report.filter(|_| !deferred) {
                report.begin(s.ctx, &s.origin)?;
            }
            s.sop2(SOP2_LSHR_B32, temps.fmt_index, g(1), lit(18))?;
            s.sop2(SOP2_AND_B32, temps.fmt_index, s_(temps.fmt_index), lit(0x7fc))?;
            s.sop2(SOP2_LSHR_B32, temps.mode_index, g(3), lit(18))?;
            s.sop2(SOP2_AND_B32, temps.mode_index, s_(temps.mode_index), lit(0x3ffc))?;
            s.table_load(temps.format, table, temps.fmt_index, LUT_IMAGE_FORMATS)?;
            s.table_load(temps.mode, table, temps.mode_index, layout.swizzle_modes())?;
            match layout {
                HostDescriptors::Gfx11 => s.gfx11_tsharp(t, &temps, &guest, slots.native_dcc, true)?,
                HostDescriptors::Gfx12 => s.gfx12_tsharp(t, &temps, &guest)?,
            }
            match &report {
                Some(report) => {
                    if deferred {
                        report.begin(s.ctx, &s.origin)?;
                        s.wait_for_loads()?;
                    }
                    report.finish(s.ctx, &s.origin)
                }
                None => Ok(()),
            }
        });
        self.leave_region(region);
        converted?;
        if !spilled {
            self.descriptor_cache.tsharp = Some((source, r128));
        }
        Ok(t)
    }

    /// The host form of the T# at `source` as the report table's converted part has it
    /// ([`crate::image_reports`], D130), in the first eight of the sixteen SGPRs an entry is
    /// loaded into: the T#'s slot and the transient SGPRs that follow it (the slot is the
    /// last reservation of a program that looks T#s up), or a spilled block.
    /// An image the table does not hold is converted into them and reported. `None` when the
    /// program cannot spare the SGPRs: the T# is then converted as without the table.
    fn found_tsharp(
        &mut self,
        inst: &Instruction,
        source: u8,
        r128: bool,
        table: u64,
        slots: &DescriptorSlots,
        spilled: bool,
    ) -> Result<Option<u8>, CompileError> {
        // Beside the entry: the report's SGPRs, which the lookup hashes in, and SCC.
        let beside = image_reports::SGPRS + 1;
        let (entry, report_sgprs) = if spilled {
            match self.spill_block(inst, 16 + beside) {
                Ok(block) => (block, block + 16),
                Err(_) => return Ok(None),
            }
        } else {
            // The entry's guest half and what goes beside it, right behind the slot.
            match self.regs.scratch_sgprs(8 + beside) {
                Some(temps) if temps == slots.tsharp + 8 => (slots.tsharp, temps + 8),
                _ => return Ok(None),
            }
        };
        let report = Report::new(self, table, source, r128, report_sgprs)?;
        let guest = GuestDescriptor { source, dwords: if r128 { 4 } else { 8 } };
        // The conversion of an unknown image works in the entry's guest half.
        let temps = TsharpTemps { saved: report_sgprs + image_reports::SGPRS, ..TsharpTemps::from(entry + 8) };
        // Its table's address goes where the report keeps EXEC only later.
        let lut = if spilled { (report.pair(), true) } else { (slots.table, false) };
        let labels = (self.fresh_label(), self.fresh_label());
        let region = self.enter_region(flag::FOLD);
        let mut seq = Seq {
            ctx: self,
            origin: inst.clone(),
        };
        let found = seq.found(entry, &temps, &guest, &report, slots, lut, labels);
        self.leave_region(region);
        found?;
        Ok(Some(entry))
    }

    /// The host's descriptor layout: set whenever descriptors are converted.
    fn host_descriptors(&self, inst: &Instruction) -> Result<HostDescriptors, CompileError> {
        HostDescriptors::for_target(self.target).ok_or_else(|| {
            unsupported(inst, self.target, "the target reads guest descriptors as they are")
        })
    }

    /// The host form of the S# at `source`. Its BORDER_COLOR_PTR moves to bits 29:18, which
    /// also clears the lane bits of PS5 `_a` samples (`img::ADJUST`).
    pub(super) fn converted_ssharp(
        &mut self,
        inst: &Instruction,
        source: u8,
    ) -> Result<u8, CompileError> {
        let slots = self.descriptor_slots(inst)?;
        let spilled = self.spilled(slots.ssharp);
        if !spilled {
            self.slot(inst, slots.ssharp, &slots)?;
            if self.descriptor_cache.ssharp == Some(source) {
                return Ok(slots.ssharp);
            }
        }
        self.check_source(inst, source, 4)?;
        let layout = self.host_descriptors(inst)?;
        // A spilled block: the S# and 2 temporaries.
        let (t, temps) = if spilled {
            let block = self.spill_block(inst, 6)?;
            (block, block + 4)
        } else {
            (slots.ssharp, self.conversion_temps(inst, 2)?)
        };
        let (tmp, saved) = (temps, temps + 1);
        let guest = GuestDescriptor { source, dwords: 4 };
        let region = self.enter_region(flag::FOLD);
        let mut seq = Seq {
            ctx: self,
            origin: inst.clone(),
        };
        let converted = seq.keep_scc(saved, |s| match layout {
            HostDescriptors::Gfx11 => s.gfx11_ssharp(t, tmp, &guest),
            HostDescriptors::Gfx12 => s.gfx12_ssharp(t, tmp, &guest),
        });
        self.leave_region(region);
        converted?;
        if !spilled {
            self.descriptor_cache.ssharp = Some(source);
        }
        Ok(t)
    }

    /// The prologue's part: the table address into its SGPR pair.
    pub(super) fn load_descriptor_table(
        &mut self,
        origin: &Instruction,
    ) -> Result<(), CompileError> {
        let Some(slots) = self.descriptors.filter(|slots| slots.table != NO_SLOT) else {
            return Ok(());
        };
        let mut seq = Seq {
            ctx: self,
            origin: origin.clone(),
        };
        seq.mov(slots.table, Operand::constant(slots.address as u32))?;
        seq.mov(
            slots.table + 1,
            Operand::constant((slots.address >> 32) as u32),
        )
    }
}

/// User-SGPR descriptors the program uses only as descriptors of one kind: never written,
/// never read as data or by a BVH intersection (which reads the guest T#). The runtime can
/// convert these before the dispatch or draw. A V# may also feed `s_buffer_load`, which reads
/// fields the conversion keeps.
pub(super) fn pure_user_descriptors(ir: &ShaderIr, wave64: bool) -> Vec<ResourceBinding> {
    let user = u16::from(ir.metadata.user_sgpr_count);
    ir.metadata
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.kind,
                ResourceKind::BufferDescriptor
                    | ResourceKind::ImageDescriptor
                    | ResourceKind::SamplerDescriptor
            ) && u16::from(b.base_sgpr) + u16::from(b.dword_count) <= user
        })
        .filter(|b| only_used_as(ir, b, wave64))
        .cloned()
        .collect()
}

fn only_used_as(ir: &ShaderIr, binding: &ResourceBinding, wave64: bool) -> bool {
    let (base, dwords) = (binding.base_sgpr, binding.dword_count);
    let touches = |r: &RegRange| {
        (0..dwords).any(|k| r.contains(RegFile::Scalar, u16::from(base) + u16::from(k)))
    };
    let exact = |r: &RegRange| {
        r.file == RegFile::Scalar && r.first == u16::from(base) && r.count == u16::from(dwords)
    };
    ir.instructions.iter().all(|inst| {
        let mut written = false;
        inst.each_def(wave64, |r| written |= touches(&r));
        if written {
            return false;
        }
        let descriptor = match (&inst.fields, binding.kind) {
            (Fields::Mubuf(b) | Fields::Mtbuf(b), ResourceKind::BufferDescriptor) => {
                b.srsrc == base
            }
            (Fields::Smem(s), ResourceKind::BufferDescriptor) => s.buffer && s.sbase == base,
            (Fields::Mimg(m), ResourceKind::ImageDescriptor) => {
                let bvh = memops::image(inst.opcode)
                    .is_some_and(|info| info.flags & memops::img::BVH != 0);
                m.srsrc == base && !bvh && dwords == if m.r128 { 4 } else { 8 }
            }
            (Fields::Mimg(m), ResourceKind::SamplerDescriptor) => m.uses_sampler && m.ssamp == base,
            _ => false,
        };
        let mut as_descriptor = true;
        inst.each_use(wave64, |r| {
            if touches(&r) {
                as_descriptor &= descriptor && exact(&r);
            }
        });
        as_descriptor
    })
}
