//! Float atomics the buffer and global units of a target lost, as compare-and-swap loops on the
//! unit's integer compare-and-swap with the guest's addressing, cache policy and descriptor:
//!
//! - gfx12 removed the f32 compare-and-swap (`buffer_atomic_fcmpswap`,
//!   `{flat,global}_atomic_fcmpswap`);
//! - gfx11 and gfx12 removed the f64 forms `*_atomic_fcmpswap_x2`, `*_atomic_fmin_x2` and
//!   `*_atomic_fmax_x2`.
//!
//! As for LDS (`lds`) and images (`image_atomic`): the value is read with an atomic OR of 0,
//! each lane computes what the lost operation stores and stores it where memory still holds what
//! was read, and the lanes another wave overtook retry with what the compare-and-swap found. A
//! float compare-and-swap that finds a different value (as a float: -0 matches +0, NaN matches
//! nothing) ends without storing. Min and max select as `image_atomic` does for f32: input
//! denormals order as zeros where MODE flushes f64 inputs, -0 below +0, quiet NaNs lose to
//! numbers, a signaling NaN wins quieted (the guest's over memory's), and the selected value's
//! own bits are stored. The result is the memory value as last read. EXEC, VCC and SCC are kept.

use super::emit::Emit;
use super::{retarget, unsupported, Ctx, LOCAL_LABEL_BASE};
use crate::ir::memops;
use crate::ir::opcodes::{flag, Xlat};
use crate::ir::{Fields, FlatSegment, Instruction, InstructionFamily as F, Operand};
use crate::CompileError;

/// gfx1013 opcodes, the same in the buffer and the global unit.
const ATOMIC_CMPSWAP: u16 = 0x31;
const ATOMIC_OR: u16 = 0x3a;
const ATOMIC_FCMPSWAP: u16 = 0x3e;
const ATOMIC_CMPSWAP_X2: u16 = 0x51;
const ATOMIC_OR_X2: u16 = 0x5a;
const ATOMIC_FCMPSWAP_X2: u16 = 0x5e;
const ATOMIC_FMIN_X2: u16 = 0x5f;
const ATOMIC_FMAX_X2: u16 = 0x60;

const SOP2_AND_B32: u16 = 0x0e;
const SOP2_CSELECT_B32: u16 = 0x0a;
const SOP2_CSELECT_B64: u16 = 0x0b;
const SOPK_GETREG_B32: u16 = 0x12;
const SOPP_CBRANCH_EXECZ: u16 = 0x08;
const SOPP_CBRANCH_EXECNZ: u16 = 0x09;
const VOPC_CMP_EQ_F32: u16 = 0x02;
const VOPC_CMP_EQ_F64: u16 = 0x22;
const VOPC_CMP_CLASS_F64: u16 = 0xa8;
const VOPC_CMP_EQ_U32: u16 = 0xc2;
const VOPC_CMP_GT_U32: u16 = 0xc4;
const VOPC_CMP_LT_U64: u16 = 0xe1;
const VOPC_CMP_EQ_U64: u16 = 0xe2;
const VOPC_CMP_GT_U64: u16 = 0xe4;
const VOP2_CNDMASK_B32: u16 = 0x01;
const VOP2_ASHRREV_I32: u16 = 0x18;
const VOP2_AND_B32: u16 = 0x1b;
const VOP2_OR_B32: u16 = 0x1c;
const VOP2_XOR_B32: u16 = 0x1d;

/// MODE bits 7:6, the f64 (and f16) denormal controls: bit 6 keeps input denormals.
const HWREG_MODE_F64_DENORM: u16 = 1 | (6 << 6) | (1 << 11);
/// `v_cmp_class` masks.
const CLASS_SIGNALING_NAN: i8 = 1;
const CLASS_NAN: i8 = 3;
/// In an f64's high dword: the lowest exponent bit (below it a zero or a denormal), the quiet
/// bit of a NaN.
const F64_HI_MIN_NORMAL: u32 = 0x0010_0000;
const F64_HI_QUIET: u32 = 0x0008_0000;

/// A float atomic the target lost.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FloatAtomic {
    /// Data `{src, cmp}`: `src` stored where memory equals `cmp` as a float (`wide`: f64).
    CompareSwap { wide: bool },
    /// f64 min (`max`: max) of memory and the data.
    MinMax { max: bool },
}

impl FloatAtomic {
    /// The float atomic a gfx1013 buffer or global opcode names; the caller asks only for the
    /// opcodes the target lacks.
    pub(super) fn named(opcode: u16) -> Option<Self> {
        match opcode {
            ATOMIC_FCMPSWAP => Some(Self::CompareSwap { wide: false }),
            ATOMIC_FCMPSWAP_X2 => Some(Self::CompareSwap { wide: true }),
            ATOMIC_FMIN_X2 => Some(Self::MinMax { max: false }),
            ATOMIC_FMAX_X2 => Some(Self::MinMax { max: true }),
            _ => None,
        }
    }

    /// Dwords of one value.
    fn dwords(self) -> u8 {
        match self {
            Self::CompareSwap { wide: false } => 1,
            _ => 2,
        }
    }
}

/// The guest's buffer or global atomic as the target's instruction (addressing, cache policy,
/// converted descriptor), on other data.
struct Access {
    template: Instruction,
}

impl Access {
    /// The target's form of the gfx1013 integer atomic `opcode` on `dwords` of data at `data`,
    /// returning what memory held into `data`'s first dwords.
    fn atomic(&self, ctx: &Ctx<'_>, opcode: u16, data: u8, dwords: u8) -> Result<Instruction, CompileError> {
        let info = match self.template.family {
            F::Mubuf => memops::mubuf(opcode),
            _ => memops::flat(opcode),
        };
        let Some(Xlat::Op(op)) = info.map(|info| info.translate(ctx.target)) else {
            return Err(unsupported(&self.template, ctx.target, "no integer atomic to emulate a float one"));
        };
        let mut inst = retarget(&self.template, op);
        if matches!(opcode, ATOMIC_CMPSWAP | ATOMIC_CMPSWAP_X2) {
            inst.flags |= flag::CMPSWAP;
        } else {
            inst.flags &= !flag::CMPSWAP;
        }
        match &mut inst.fields {
            Fields::Mubuf(b) => {
                b.vdata = data;
                b.data_dwords = dwords;
                b.glc = true;
            }
            Fields::Flat(f) => {
                f.vdata = data;
                f.vdst = data;
                f.data_dwords = dwords;
                f.glc = true;
            }
            _ => return Err(unsupported(&self.template, ctx.target, "a float atomic outside the buffer and global units")),
        }
        Ok(inst)
    }
}

/// Lowers `origin`, a float atomic the target lacks; `template` is it on the target with its
/// descriptor converted (any opcode: each access picks its own).
pub(super) fn lower(
    ctx: &mut Ctx<'_>,
    origin: &Instruction,
    template: Instruction,
    atomic: FloatAtomic,
) -> Result<(), CompileError> {
    let (data, result, returns) = match origin.fields {
        Fields::Mubuf(b) if !b.tfe && !b.lds => (b.vdata, b.vdata, b.glc),
        Fields::Flat(f) if f.segment != FlatSegment::Scratch && !f.lds => (f.vdata, f.vdst, f.glc),
        _ => return Err(unsupported(origin, ctx.target, "float atomic emulation needs a buffer or global atomic without TFE or LDS")),
    };
    let d = atomic.dwords();
    let min_max = matches!(atomic, FloatAtomic::MinMax { .. });
    // s: EXEC (2), VCC (2), SCC; for min and max the MODE field and the flush mask (2).
    let s = ctx.transient_sgprs(origin, if min_max { 8 } else { 5 })?;
    // v: the compare-and-swap's data {new, expected}, whose first half it returns into; memory
    // as last read; for min and max the data's ordering key (2), a class mask and a temporary.
    let v = ctx.regs.scratch_vgprs(if min_max { 10 } else { 3 * d })?;
    let (pair, old) = (v, v + 2 * d);
    let access = Access { template };
    let loop_label = LOCAL_LABEL_BASE + origin.pc + 1;
    let done_label = LOCAL_LABEL_BASE + origin.pc + 3;
    let mut e = Emit::new(ctx, origin);
    e.save(s)?;
    for k in 0..d {
        e.vmov(pair + k, Operand::InlineInt(0))?;
    }
    let or = if d == 2 { ATOMIC_OR_X2 } else { ATOMIC_OR };
    let read = access.atomic(e.ctx, or, pair, d)?;
    e.ctx.push(read);
    e.wait_for_memory()?;
    for k in 0..d {
        e.vmov(old + k, Operand::Vgpr(pair + k))?;
    }
    let order = match atomic {
        FloatAtomic::MinMax { max } => {
            let order = Order { mask: s + 6, key: v + 6, class: v + 8, temp: v + 9 };
            order.flush_mask(&mut e, s + 5)?;
            order.key(&mut e, data, order.key)?;
            Some((order, max))
        }
        FloatAtomic::CompareSwap { .. } => None,
    };
    e.label(loop_label)?;
    match (atomic, order) {
        (FloatAtomic::CompareSwap { wide }, _) => {
            // Lanes whose value differs from cmp as a float are done: no store.
            let compare = if wide { VOPC_CMP_EQ_F64 } else { VOPC_CMP_EQ_F32 };
            e.compare(compare, Operand::Vgpr(old), data + d)?;
            e.exec_and(Operand::VccLo)?;
            e.branch(SOPP_CBRANCH_EXECZ, done_label)?;
            for k in 0..d {
                e.vmov(pair + k, Operand::Vgpr(data + k))?;
            }
        }
        (FloatAtomic::MinMax { .. }, Some((order, max))) => {
            // The key of memory's value takes the expected half, which is set below.
            order.key(&mut e, old, pair + 2)?;
            order.select(&mut e, max, pair, data, old)?;
        }
        (FloatAtomic::MinMax { .. }, None) => unreachable!("min and max have an order"),
    }
    for k in 0..d {
        e.vmov(pair + d + k, Operand::Vgpr(old + k))?;
    }
    let cmpswap = if d == 2 { ATOMIC_CMPSWAP_X2 } else { ATOMIC_CMPSWAP };
    let swap = access.atomic(e.ctx, cmpswap, pair, 2 * d)?;
    e.ctx.push(swap);
    e.wait_for_memory()?;
    // Lanes whose memory still held what they read are done; the others retry with what the
    // compare-and-swap found.
    let equal = if d == 2 { VOPC_CMP_EQ_U64 } else { VOPC_CMP_EQ_U32 };
    e.compare(equal, Operand::Vgpr(pair), old)?;
    for k in 0..d {
        e.vmov(old + k, Operand::Vgpr(pair + k))?;
    }
    e.exec_andn2(Operand::VccLo)?;
    e.branch(SOPP_CBRANCH_EXECNZ, loop_label)?;
    e.label(done_label)?;
    e.restore(s)?;
    if returns {
        for k in 0..d {
            e.vmov(result + k, Operand::Vgpr(old + k))?;
        }
    }
    Ok(())
}

/// The f64 ordering of min and max (see the module documentation), in an integer key: the
/// value's bits with the sign bit set when positive and all bits inverted when negative, an
/// input denormal flushed to a zero of its sign first.
#[derive(Clone, Copy)]
struct Order {
    /// SGPRs: all lanes set where MODE flushes f64 input denormals, none otherwise.
    mask: u8,
    /// VGPRs: the key of the guest's data.
    key: u8,
    /// VGPRs: a `v_cmp_class` mask, and a temporary.
    class: u8,
    temp: u8,
}

impl Order {
    /// [`Self::mask`] from MODE, with `field` an SGPR to read it into.
    fn flush_mask(self, e: &mut Emit<'_, '_>, field: u8) -> Result<(), CompileError> {
        let read = Fields::Sopk { sdst: Operand::Sgpr(field), simm16: HWREG_MODE_F64_DENORM, imm32: None };
        e.op(F::Sopk, SOPK_GETREG_B32, read)?;
        let input = Fields::Sop2 { sdst: Operand::Sgpr(field), src0: Operand::InlineInt(1), src1: Operand::Sgpr(field) };
        e.op(F::Sop2, SOP2_AND_B32, input)?;
        let select = e.mask_op(SOP2_CSELECT_B64, SOP2_CSELECT_B32);
        let mask = Fields::Sop2 { sdst: Operand::Sgpr(self.mask), src0: Operand::InlineInt(0), src1: Operand::InlineInt(-1) };
        e.op(F::Sop2, select, mask)
    }

    /// The key of the f64 at `value` into `key` (two VGPRs). Uses VCC, the class VGPR and the
    /// temporary.
    fn key(self, e: &mut Emit<'_, '_>, value: u8, key: u8) -> Result<(), CompileError> {
        let (lo, hi) = (value, value + 1);
        e.vop2(VOP2_AND_B32, key + 1, Operand::Literal(0x7fff_ffff), hi)?;
        e.vop2(VOP2_AND_B32, self.temp, Operand::Literal(0x8000_0000), hi)?;
        e.compare(VOPC_CMP_GT_U32, Operand::Literal(F64_HI_MIN_NORMAL), key + 1)?;
        e.mask_and(Operand::VccLo, Operand::Sgpr(self.mask))?;
        e.vop2(VOP2_CNDMASK_B32, key + 1, Operand::Vgpr(hi), self.temp)?;
        e.vmov(self.class, Operand::InlineInt(0))?;
        e.vop2(VOP2_CNDMASK_B32, key, Operand::Vgpr(lo), self.class)?;
        e.vop2(VOP2_ASHRREV_I32, self.temp, Operand::InlineInt(31), key + 1)?;
        e.vop2(VOP2_XOR_B32, key, Operand::Vgpr(self.temp), key)?;
        e.vop2(VOP2_OR_B32, self.temp, Operand::Literal(0x8000_0000), self.temp)?;
        e.vop2(VOP2_XOR_B32, key + 1, Operand::Vgpr(self.temp), key + 1)
    }

    /// Into `new` (two VGPRs) the min or max of the guest's `data` and memory's `old`, with
    /// `new + 2` holding the key of `old`.
    fn select(self, e: &mut Emit<'_, '_>, max: bool, new: u8, data: u8, old: u8) -> Result<(), CompileError> {
        let wins = if max { VOPC_CMP_GT_U64 } else { VOPC_CMP_LT_U64 };
        e.compare(wins, Operand::Vgpr(self.key), new + 2)?;
        self.choose(e, new, data, old)?;
        // Quiet NaNs lose to numbers: memory's to the data, then the data's to memory.
        e.vmov(self.class, Operand::InlineInt(CLASS_NAN))?;
        e.compare(VOPC_CMP_CLASS_F64, Operand::Vgpr(old), self.class)?;
        self.choose(e, new, data, new)?;
        e.compare(VOPC_CMP_CLASS_F64, Operand::Vgpr(data), self.class)?;
        self.choose(e, new, old, new)?;
        // A signaling NaN wins, quieted: memory's, then the data's over it.
        e.vmov(self.class, Operand::InlineInt(CLASS_SIGNALING_NAN))?;
        for nan in [old, data] {
            e.compare(VOPC_CMP_CLASS_F64, Operand::Vgpr(nan), self.class)?;
            e.vop2(VOP2_OR_B32, self.temp, Operand::Literal(F64_HI_QUIET), nan + 1)?;
            e.vop2(VOP2_CNDMASK_B32, new, Operand::Vgpr(new), nan)?;
            e.vop2(VOP2_CNDMASK_B32, new + 1, Operand::Vgpr(new + 1), self.temp)?;
        }
        Ok(())
    }

    /// `new = vcc ? yes : no`, for the two dwords of an f64.
    fn choose(self, e: &mut Emit<'_, '_>, new: u8, yes: u8, no: u8) -> Result<(), CompileError> {
        for k in 0..2 {
            e.vop2(VOP2_CNDMASK_B32, new + k, Operand::Vgpr(no + k), yes + k)?;
        }
        Ok(())
    }
}
