//! LDS operations a target lost, built from the ones it kept.
//!
//! - gfx12 removed the float compare-stores (`ds_cmpst_[rtn_]f32`, `ds_cmpst_[rtn_]f64`) and
//!   `ds_wrap_rtn_b32`. Each becomes a compare-and-swap loop on the integer compare-store, as
//!   ACO builds atomics the hardware lacks: read the dword, compute what the lost operation
//!   would store, store it only where memory still holds what was read, and repeat for the
//!   lanes another wave overtook. A float compare-store that finds a different value (or NaN)
//!   ends without storing, the value it read being its result.
//! - gfx10.3 removed the src2 forms (`ds_*_src2_*`), which take their second operand from LDS
//!   at an address derived from the first. The operand is read, then the plain atomic runs.
//!
//! EXEC, VCC and SCC are kept; every LDS access is waited for, so the guest's own LGKM waits
//! need not cover the expansion.

use super::emit::Emit;
use super::{unsupported, Ctx, LOCAL_LABEL_BASE};
use crate::ir::{Ds, Fields, Instruction, InstructionFamily as F, Operand};
use crate::CompileError;

const SOPP_CBRANCH_EXECZ: u16 = 0x08;
const SOPP_CBRANCH_EXECNZ: u16 = 0x09;
const VOPC_CMP_EQ_F32: u16 = 0x02;
const VOPC_CMP_EQ_F64: u16 = 0x22;
const VOPC_CMP_EQ_U32: u16 = 0xc2;
const VOPC_CMP_GE_U32: u16 = 0xc6;
const VOPC_CMP_EQ_U64: u16 = 0xe2;
const VOP2_CNDMASK_B32: u16 = 0x01;
const VOP2_AND_B32: u16 = 0x1b;
const VOP2_ADD_NC_U32: u16 = 0x25;
const VOP2_SUB_NC_U32: u16 = 0x26;
const VOP2_LSHLREV_B32: u16 = 0x1a;
const VOP2_ASHRREV_I32: u16 = 0x18;
const DS_WRITE_B32: u16 = 0x0d;
const DS_CMPST_RTN_B32: u16 = 0x30;
const DS_READ_B32: u16 = 0x36;
const DS_CMPST_RTN_B64: u16 = 0x70;
const DS_READ_B64: u16 = 0x76;
/// The src2 forms are their plain operation's opcode plus this.
const SRC2_BASE: u16 = 0x80;
const DS_WRITE_SRC2_B32: u16 = 0x8d;
/// `offset1` bit 7 of a src2 form: the dword offset of its second address is in its first
/// address' bits 31:17 rather than in the offset fields.
const SRC2_OFFSET_IN_ADDRESS: u8 = 0x80;
/// The first address' bits that address LDS when bits 31:17 carry the offset.
const SRC2_ADDRESS_BITS: u32 = 0x1_ffff;

/// gfx1013 opcodes of the float compare-stores and `ds_wrap_rtn_b32`.
const DS_CMPST_F32: u16 = 0x11;
const DS_CMPST_RTN_F32: u16 = 0x31;
const DS_WRAP_RTN_B32: u16 = 0x34;
const DS_CMPST_F64: u16 = 0x51;
const DS_CMPST_RTN_F64: u16 = 0x71;

/// What a compare-and-swap loop stores.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Update {
    /// DATA1 where the value read equals DATA0 as a float (`wide`: f64); nothing otherwise.
    FloatCompare { wide: bool },
    /// `ds_wrap_rtn_b32`: the value read less DATA0 where it is at least DATA0, else plus DATA1.
    Wrap,
}

/// Lowers a gfx12 float compare-store or `ds_wrap_rtn_b32`.
pub(super) fn compare_and_swap(ctx: &mut Ctx<'_>, inst: &Instruction) -> Result<(), CompileError> {
    let Fields::Ds(d) = inst.fields else {
        return Err(unsupported(inst, ctx.target, "malformed DS"));
    };
    let (update, rtn) = match inst.opcode {
        DS_CMPST_F32 => (Update::FloatCompare { wide: false }, false),
        DS_CMPST_RTN_F32 => (Update::FloatCompare { wide: false }, true),
        DS_CMPST_F64 => (Update::FloatCompare { wide: true }, false),
        DS_CMPST_RTN_F64 => (Update::FloatCompare { wide: true }, true),
        DS_WRAP_RTN_B32 => (Update::Wrap, true),
        _ => return Err(unsupported(inst, ctx.target, "no compare-and-swap form")),
    };
    let wide = update == Update::FloatCompare { wide: true };
    let dwords = if wide { 2 } else { 1 };
    // s: EXEC (2), VCC (2), SCC; v: the value read, the compare-store's return, the new value.
    let s = ctx.transient_sgprs(inst, 5)?;
    let v = ctx.regs.scratch_vgprs(3 * dwords)?;
    let (old, ret, new) = (v, v + dwords, v + 2 * dwords);
    let mut e = Emit::new(ctx, inst);
    e.save(s)?;
    let read = if wide { DS_READ_B64 } else { DS_READ_B32 };
    e.ds(read, d.addr, old, [0, 0], [d.offset0, d.offset1])?;
    e.wait_for_lds()?;
    let loop_label = LOCAL_LABEL_BASE + inst.pc + 1;
    let done_label = LOCAL_LABEL_BASE + inst.pc + 3;
    e.label(loop_label)?;
    let store = match update {
        Update::FloatCompare { wide } => {
            // Lanes whose value differs from DATA0 are done: no store, the value is the result.
            let compare = if wide { VOPC_CMP_EQ_F64 } else { VOPC_CMP_EQ_F32 };
            e.compare(compare, Operand::Vgpr(old), d.data0)?;
            e.exec_and(Operand::VccLo)?;
            e.branch(SOPP_CBRANCH_EXECZ, done_label)?;
            d.data1
        }
        Update::Wrap => {
            e.compare(VOPC_CMP_GE_U32, Operand::Vgpr(old), d.data0)?;
            e.vop2(VOP2_SUB_NC_U32, ret, Operand::Vgpr(old), d.data0)?;
            e.vop2(VOP2_ADD_NC_U32, new, Operand::Vgpr(old), d.data1)?;
            e.vop2(VOP2_CNDMASK_B32, new, Operand::Vgpr(new), ret)?;
            new
        }
    };
    // gfx10 operand order: DATA0 the compare value, DATA1 the new one.
    let cmpst = if wide { DS_CMPST_RTN_B64 } else { DS_CMPST_RTN_B32 };
    e.ds(cmpst, d.addr, ret, [old, store], [d.offset0, d.offset1])?;
    e.wait_for_lds()?;
    // Lanes whose memory still held what they read are done; the others retry with what the
    // compare-store found.
    let equal = if wide { VOPC_CMP_EQ_U64 } else { VOPC_CMP_EQ_U32 };
    e.compare(equal, Operand::Vgpr(ret), old)?;
    for k in 0..dwords {
        e.vmov(old + k, Operand::Vgpr(ret + k))?;
    }
    e.exec_andn2(Operand::VccLo)?;
    e.branch(SOPP_CBRANCH_EXECNZ, loop_label)?;
    e.label(done_label)?;
    e.restore(s)?;
    if rtn {
        for k in 0..dwords {
            e.vmov(d.vdst + k, Operand::Vgpr(old + k))?;
        }
    }
    Ok(())
}

/// Lowers a src2 form (`ds_add_src2_u32` to `ds_add_src2_f32`): `MEM[A] op= MEM[B]` with `A` the
/// address VGPR and `B = A + 4 * k`, `k` the sign-extended {offset1[6:0], offset0}, or with
/// offset1 bit 7 `A[31:17]` sign-extended (then A's bits 16:0 are the address).
pub(super) fn src2(ctx: &mut Ctx<'_>, inst: &Instruction) -> Result<(), CompileError> {
    let Fields::Ds(d) = inst.fields else {
        return Err(unsupported(inst, ctx.target, "malformed DS"));
    };
    let plain = match inst.opcode {
        DS_WRITE_SRC2_B32 => DS_WRITE_B32,
        op => op - SRC2_BASE,
    };
    let v = ctx.regs.scratch_vgprs(3)?;
    let (a, b, value) = (v, v + 1, v + 2);
    let mut e = Emit::new(ctx, inst);
    let first = if d.offset1 & SRC2_OFFSET_IN_ADDRESS != 0 {
        e.vop2(VOP2_AND_B32, a, Operand::constant(SRC2_ADDRESS_BITS), d.addr)?;
        e.vop2(VOP2_ASHRREV_I32, b, Operand::constant(17), d.addr)?;
        e.vop2(VOP2_LSHLREV_B32, b, Operand::constant(2), b)?;
        e.vop2(VOP2_ADD_NC_U32, b, Operand::Vgpr(a), b)?;
        a
    } else {
        let field = (u32::from(d.offset1 & 0x7f) << 8) | u32::from(d.offset0);
        // 15 bits, sign-extended, in dwords.
        let dwords = ((field << 17) as i32) >> 17;
        e.vop2(VOP2_ADD_NC_U32, b, Operand::constant((dwords * 4) as u32), d.addr)?;
        d.addr
    };
    e.ds(DS_READ_B32, b, value, [0, 0], [0, 0])?;
    e.wait_for_lds()?;
    e.ds(plain, first, 0, [value, 0], [0, 0])?;
    e.wait_for_lds()
}

impl Emit<'_, '_> {
    /// An LDS instruction (gfx1013 operand order) at the address in `addr` plus `offsets`.
    fn ds(
        &mut self,
        opcode: u16,
        addr: u8,
        vdst: u8,
        [data0, data1]: [u8; 2],
        [offset0, offset1]: [u8; 2],
    ) -> Result<(), CompileError> {
        let info = crate::ir::memops::ds_op(opcode)
            .ok_or_else(|| unsupported(&self.origin, self.ctx.target, "unknown DS opcode"))?;
        let fields = Fields::Ds(Ds {
            vdst,
            addr,
            data0,
            data1,
            offset0,
            offset1,
            gds: false,
            dst_dwords: info.dst,
            data0_dwords: info.data0,
            data1_dwords: info.data1,
            uses_addr: true,
            writes_addr: false,
        });
        self.op(F::Ds, opcode, fields)
    }
}
