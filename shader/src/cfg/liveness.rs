//! Which registers hold a value that a later instruction reads.
//!
//! A backward dataflow over the blocks, as ACO's `live_var_analysis`: a register is live out of
//! a block when some successor reads it before writing it. [`crate::regalloc`] asks what is
//! live into the program. The lowering asks which SGPRs are dead where an expansion needs
//! registers of its own, and borrows those without keeping their values
//! ([`crate::lowering`]'s `spill`).

use crate::ir::opcodes::flag;
use crate::ir::{BasicBlock, RegFile, RegRange, ShaderIr};
use crate::regalloc::scalar_mask;

/// The registers live into and out of every block: scalar registers by operand code (s0 to
/// s105, VCC, TTMP, M0, EXEC) and the first 128 VGPRs, as masks.
pub struct Liveness {
    live_in: Vec<[u128; 2]>,
    live_out: Vec<[u128; 2]>,
}

impl Liveness {
    pub fn of(ir: &ShaderIr, wave64: bool) -> Self {
        let file = |range: &RegRange| usize::from(range.file == RegFile::Vector);
        // Per block and file, the registers read before any write, and those written.
        let summaries: Vec<[(u128, u128); 2]> = ir
            .blocks
            .iter()
            .map(|block| {
                let mut summary = [(0u128, 0u128); 2];
                for inst in &ir.instructions[block.instructions()] {
                    inst.each_use(wave64, |range| {
                        let (uses, defs) = &mut summary[file(&range)];
                        *uses |= scalar_mask(range.first, range.count) & !*defs;
                    });
                    inst.each_def(wave64, |range| {
                        summary[file(&range)].1 |= scalar_mask(range.first, range.count);
                    });
                }
                summary
            })
            .collect();
        let mut live_in = vec![[0u128; 2]; ir.blocks.len()];
        let mut live_out = vec![[0u128; 2]; ir.blocks.len()];
        let mut changed = true;
        while changed {
            changed = false;
            for (id, block) in ir.blocks.iter().enumerate().rev() {
                for (f, &(uses, defs)) in summaries[id].iter().enumerate() {
                    let out = block.successors.iter().fold(0u128, |acc, &s| acc | live_in[s][f]);
                    let value = uses | (out & !defs);
                    live_out[id][f] = out;
                    if value != live_in[id][f] {
                        live_in[id][f] = value;
                        changed = true;
                    }
                }
            }
        }
        Self { live_in, live_out }
    }

    /// The scalar and vector registers live into the program.
    pub fn entry(&self) -> (u128, u128) {
        self.live_in.first().map_or((0, 0), |&[scalar, vector]| (scalar, vector))
    }

    /// Whether the blocks' successors and the instructions' operands tell every read of an
    /// SGPR: no computed jump or call, no SGPR indexed through M0. Only then is a register that
    /// [`Self::scalars`] leaves out dead.
    pub fn follows(ir: &ShaderIr) -> bool {
        !ir.flow.has_dynamic_jumps()
            && ir.blocks.iter().filter(|block| block.reachable).all(|block| {
                ir.instructions[block.instructions()].iter().all(|inst| {
                    !inst.has_flag(flag::JUMP | flag::CALL)
                        && !(inst.has_flag(flag::RELATIVE) && inst.family.is_scalar_alu())
                })
            })
    }

    /// The scalar registers live before and after each instruction of `block`.
    pub fn scalars(&self, ir: &ShaderIr, block: &BasicBlock, wave64: bool) -> Vec<(u128, u128)> {
        let mut live = self.live_out[block.id][0];
        let mut points = vec![(0, 0); block.end - block.first];
        for (at, inst) in ir.instructions[block.instructions()].iter().enumerate().rev() {
            let after = live;
            inst.each_def(wave64, |range| {
                if range.file == RegFile::Scalar {
                    live &= !scalar_mask(range.first, range.count);
                }
            });
            inst.each_use(wave64, |range| {
                if range.file == RegFile::Scalar {
                    live |= scalar_mask(range.first, range.count);
                }
            });
            points[at] = (live, after);
        }
        points
    }
}
