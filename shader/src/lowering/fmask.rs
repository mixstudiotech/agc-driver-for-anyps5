//! Identity FMASK reads for fully expanded 4x color storage on gfx12.
//! Each coverage sample has its own physical fragment. This describes
//! neither compressed storage nor an unknown/partially shaded sample.
use super::{emit::Emit, unsupported, Ctx, DescriptorCache, SOP2_AND_B32};
use crate::ir::{Fields, Image, Instruction, InstructionFamily as F, Operand};
use crate::CompileError;

/// Both reaching-definition analysis and emission must agree on which
/// image instructions can inspect the guest format and resource type.
pub(super) fn candidate(opcode: u16, m: &Image) -> bool {
    opcode == 0
        && m.dim == 1
        && matches!(m.dmask, 1 | 3)
        && !m.r128
        && !m.bvh8
        && !m.tfe
        && !m.lwe
        && !m.d16
        && !m.uses_sampler
        && m.data_dwords == m.dmask.count_ones() as u8
}

impl Ctx<'_> {
    /// The read instruction is also used for ordinary textures. Test the
    /// original guest T# before conversion or reporting. A scalar decision
    /// is uniform over the wave. Preserve SCC and do not change EXEC or VCC.
    pub(super) fn expanded_read(&mut self, inst: &Instruction) -> Result<bool, CompileError> {
        let Fields::Mimg(m) = inst.fields else {
            return Ok(false);
        };
        if !candidate(inst.opcode, &m) {
            return Ok(false);
        }
        use Operand::{InlineInt as k, Literal, Sgpr as s};
        let saved = self.regs.scratch_sgprs(2).ok_or_else(|| {
            unsupported(
                inst,
                self.target,
                "expanded FMASK needs two non-spilled SGPRs",
            )
        })?;
        let tmp = s(saved + 1);
        let ordinary = self.fresh_label();
        let done = self.fresh_label();
        // The two paths do not contribute the same number of outstanding
        // memory operations. Join with empty counters and no reusable slots.
        self.emit_gfx12_waits(inst, Some(0), Some(0), Some(0), Some(0));
        self.scalar_select(inst, s(saved))?;
        let mut e = Emit::new(self, inst);
        const CMP_LG: u16 = 7;
        const SCC1: u16 = 5;
        let restore = Fields::Sopc {
            src0: s(saved),
            src1: k(0),
        };
        for (word, mask, value) in [(1, 0x1ff << 20, 161 << 20), (3, 0xf << 28, 9 << 28)] {
            e.op(
                F::Sop2,
                SOP2_AND_B32,
                Fields::Sop2 {
                    sdst: tmp,
                    src0: s(m.srsrc + word),
                    src1: Literal(mask),
                },
            )?;
            e.op(
                F::Sopc,
                CMP_LG,
                Fields::Sopc {
                    src0: tmp,
                    src1: Literal(value),
                },
            )?;
            e.branch(SCC1, ordinary)?;
        }
        e.op(F::Sopc, CMP_LG, restore)?;
        e.vmov(m.vdata, Literal(0x3210))?;
        if m.dmask == 3 {
            e.vmov(m.vdata + 1, k(0))?;
        }
        e.ctx.branch(inst, done)?;
        e.label(ordinary)?;
        e.op(F::Sopc, CMP_LG, restore)?;
        self.descriptor_cache = DescriptorCache::default();
        self.lower(inst)?;
        // Spill saves for this instruction are only on the ordinary path.
        self.restore_spills(inst)?;
        self.emit_gfx12_waits(inst, Some(0), Some(0), Some(0), Some(0));
        Emit::new(self, inst).label(done)?;
        self.descriptor_cache = DescriptorCache::default();
        Ok(true)
    }
}
