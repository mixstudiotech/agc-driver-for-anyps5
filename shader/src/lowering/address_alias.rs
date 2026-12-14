//! Relocate memory operands, preserving the guest's pointer values and condition registers.

use super::emit::Emit;
use super::{retarget, Ctx};
use crate::ir::{Fields, Flat, Instruction, InstructionFamily as F, Operand, Vop3};
use crate::CompileError;

impl Ctx<'_> {
    pub(super) fn alias_global(&mut self, inst: &Instruction, flat: Flat, opcode: u16) -> Result<(), CompileError> {
        let (end, offset) = self.low_address_alias.expect("checked by flat lowering");
        let saved = self.transient_sgprs(inst, 2)?;
        let temp = self.regs.scratch_vgprs(3)?;
        let mut e = Emit::new(self, inst);
        let mov = e.mask_op(0x04, 0x03);
        e.op(F::Sop1, mov, Fields::Sop1 { sdst: Operand::Sgpr(saved), src0: Operand::VccLo })?;
        let v = |n| Operand::Vgpr(n);
        let add = |e: &mut Emit<'_, '_>, low: Operand, high: Operand, extra: Operand| -> Result<(), CompileError> {
            let mut lo = Vop3::new(v(temp), [low, extra, Operand::InlineInt(0)]);
            lo.sdst = Some(Operand::VccLo);
            e.op(F::Vop3, 0x30f, Fields::Vop3(lo))?;
            let mut hi = Vop3::new(v(temp + 1), [high, Operand::InlineInt(0), Operand::VccLo]);
            hi.sdst = Some(Operand::VccLo);
            e.op(F::Vop3, 0x128, Fields::Vop3(hi))
        };
        match flat.saddr.filter(|s| *s != Operand::Null) {
            Some(Operand::Sgpr(base)) if flat.uses_vaddr => {
                add(&mut e, Operand::Sgpr(base), Operand::Sgpr(base + 1), v(flat.vaddr))?;
            }
            Some(Operand::Sgpr(base)) => {
                e.vmov(temp, Operand::Sgpr(base))?;
                e.vmov(temp + 1, Operand::Sgpr(base + 1))?;
            }
            _ => {
                e.vmov(temp, v(flat.vaddr))?;
                e.vmov(temp + 1, v(flat.vaddr + 1))?;
            }
        }
        if flat.offset != 0 {
            let mut lo = Vop3::new(v(temp), [v(temp), Operand::constant(flat.offset as u32), Operand::InlineInt(0)]);
            lo.sdst = Some(Operand::VccLo);
            e.op(F::Vop3, 0x30f, Fields::Vop3(lo))?;
            let mut hi = Vop3::new(v(temp + 1), [v(temp + 1), Operand::InlineInt(if flat.offset < 0 { -1 } else { 0 }), Operand::VccLo]);
            hi.sdst = Some(Operand::VccLo);
            e.op(F::Vop3, 0x128, Fields::Vop3(hi))?;
        }
        e.vop2(0x25, temp + 2, Operand::constant(offset), temp + 1)?;
        e.compare(0xc4, Operand::constant(end), temp + 1)?; // end > high
        e.vop2(0x01, temp + 1, v(temp + 1), temp + 2)?;
        e.op(F::Sop1, mov, Fields::Sop1 { sdst: Operand::VccLo, src0: Operand::Sgpr(saved) })?;
        let mut lowered = retarget(inst, opcode);
        lowered.fields = Fields::Flat(Flat { vaddr: temp, saddr: None, uses_vaddr: true, offset: 0, ..flat });
        e.ctx.push(lowered);
        Ok(())
    }
}
