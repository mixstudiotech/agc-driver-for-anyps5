//! The instructions of a compare-and-swap expansion (`lds`, `memory_atomic`), built in gfx1013
//! terms and lowered for the target as they are emitted.

use super::waitcnt::{encode_gfx10, GFX10_EXPCNT_MAX, GFX10_LGKMCNT_MAX, GFX10_VMCNT_MAX};
use super::Ctx;
use crate::ir::{opcodes, Fields, Instruction, InstructionFamily as F, Operand, VopExt};
use crate::CompileError;

const SOP1_MOV_B32: u16 = 0x03;
const SOP1_MOV_B64: u16 = 0x04;
const SOP2_AND_B32: u16 = 0x0e;
const SOP2_AND_B64: u16 = 0x0f;
const SOP2_ANDN2_B32: u16 = 0x14;
const SOP2_ANDN2_B64: u16 = 0x15;
const SOPC_CMP_LG_U32: u16 = 0x07;
const SOPP_NOP: u16 = 0x00;
const SOPP_WAITCNT: u16 = 0x0c;

/// Emits one expansion's instructions for the guest instruction `origin`.
pub(super) struct Emit<'c, 'r> {
    pub(super) ctx: &'c mut Ctx<'r>,
    pub(super) origin: Instruction,
}

impl<'c, 'r> Emit<'c, 'r> {
    pub(super) fn new(ctx: &'c mut Ctx<'r>, origin: &Instruction) -> Self {
        Self {
            ctx,
            origin: origin.clone(),
        }
    }

    pub(super) fn op(&mut self, family: F, opcode: u16, fields: Fields) -> Result<(), CompileError> {
        self.ctx.lower_gfx1013(&self.origin, family, opcode, fields)
    }

    /// The wave64 or wave32 form of a mask operation.
    pub(super) fn mask_op(&self, wave64: u16, wave32: u16) -> u16 {
        if self.ctx.wave64 {
            wave64
        } else {
            wave32
        }
    }

    /// EXEC and VCC into `s[0:1]` and `s[2:3]`, SCC into `s4`.
    pub(super) fn save(&mut self, s: u8) -> Result<(), CompileError> {
        let mov = self.mask_op(SOP1_MOV_B64, SOP1_MOV_B32);
        self.op(F::Sop1, mov, Fields::Sop1 { sdst: Operand::Sgpr(s), src0: Operand::ExecLo })?;
        self.op(F::Sop1, mov, Fields::Sop1 { sdst: Operand::Sgpr(s + 2), src0: Operand::VccLo })?;
        self.ctx.scalar_select(&self.origin, Operand::Sgpr(s + 4))
    }

    /// What [`Self::save`] saved.
    pub(super) fn restore(&mut self, s: u8) -> Result<(), CompileError> {
        let mov = self.mask_op(SOP1_MOV_B64, SOP1_MOV_B32);
        self.op(F::Sop1, mov, Fields::Sop1 { sdst: Operand::ExecLo, src0: Operand::Sgpr(s) })?;
        self.op(F::Sop1, mov, Fields::Sop1 { sdst: Operand::VccLo, src0: Operand::Sgpr(s + 2) })?;
        let scc = Fields::Sopc {
            src0: Operand::Sgpr(s + 4),
            src1: Operand::InlineInt(0),
        };
        self.op(F::Sopc, SOPC_CMP_LG_U32, scc)
    }

    /// `mask &= other` for a lane mask (EXEC or VCC).
    pub(super) fn mask_and(&mut self, mask: Operand, other: Operand) -> Result<(), CompileError> {
        let and = self.mask_op(SOP2_AND_B64, SOP2_AND_B32);
        let fields = Fields::Sop2 {
            sdst: mask,
            src0: mask,
            src1: other,
        };
        self.op(F::Sop2, and, fields)
    }

    pub(super) fn exec_and(&mut self, mask: Operand) -> Result<(), CompileError> {
        self.mask_and(Operand::ExecLo, mask)
    }

    pub(super) fn exec_andn2(&mut self, mask: Operand) -> Result<(), CompileError> {
        let andn2 = self.mask_op(SOP2_ANDN2_B64, SOP2_ANDN2_B32);
        let fields = Fields::Sop2 {
            sdst: Operand::ExecLo,
            src0: Operand::ExecLo,
            src1: mask,
        };
        self.op(F::Sop2, andn2, fields)
    }

    /// A NOP at `label`: hazard insertion never moves a branch target past a wait.
    pub(super) fn label(&mut self, label: u32) -> Result<(), CompileError> {
        self.op(F::Sopp, SOPP_NOP, Fields::Sopp { simm16: 0 })?;
        if let Some(last) = self.ctx.out.last_mut() {
            last.pc = label;
        }
        Ok(())
    }

    pub(super) fn branch(&mut self, opcode: u16, label: u32) -> Result<(), CompileError> {
        self.op(F::Sopp, opcode, Fields::Sopp { simm16: 0 })?;
        if let Some(last) = self.ctx.out.last_mut() {
            last.branch_target = Some(label);
        }
        Ok(())
    }

    pub(super) fn wait_for_lds(&mut self) -> Result<(), CompileError> {
        let simm16 = encode_gfx10(GFX10_VMCNT_MAX, GFX10_EXPCNT_MAX, 0);
        self.op(F::Sopp, SOPP_WAITCNT, Fields::Sopp { simm16 })
    }

    /// Waits for the vector memory accesses (an atomic's return).
    pub(super) fn wait_for_memory(&mut self) -> Result<(), CompileError> {
        let simm16 = encode_gfx10(0, GFX10_EXPCNT_MAX, GFX10_LGKMCNT_MAX);
        self.op(F::Sopp, SOPP_WAITCNT, Fields::Sopp { simm16 })
    }

    /// `vcc = src0 <op> vsrc1` (VOPC).
    pub(super) fn compare(&mut self, opcode: u16, src0: Operand, vsrc1: u8) -> Result<(), CompileError> {
        let fields = Fields::Vopc {
            sdst: Operand::VccLo,
            src0,
            vsrc1: Operand::Vgpr(vsrc1),
            ext: VopExt::None,
        };
        self.op(F::Vopc, opcode, fields)
    }

    pub(super) fn vmov(&mut self, vdst: u8, src0: Operand) -> Result<(), CompileError> {
        let fields = Fields::Vop1 {
            vdst: Operand::Vgpr(vdst),
            src0,
            ext: VopExt::None,
        };
        self.op(F::Vop1, opcodes::VOP1_MOV_B32, fields)
    }

    pub(super) fn vop2(&mut self, opcode: u16, vdst: u8, src0: Operand, vsrc1: u8) -> Result<(), CompileError> {
        let fields = Fields::Vop2 {
            vdst: Operand::Vgpr(vdst),
            src0,
            vsrc1: Operand::Vgpr(vsrc1),
            constant: None,
            ext: VopExt::None,
        };
        self.op(F::Vop2, opcode, fields)
    }
}
