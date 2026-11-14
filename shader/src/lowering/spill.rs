//! SGPR spilling to VGPR lanes, as ACO spills SGPRs to a linear VGPR. A program that leaves the
//! translation too few SGPRs above its own gets the transient SGPRs of an expansion from an
//! aligned block of the guest's SGPRs that the instruction being lowered neither reads nor
//! writes. The block's SGPRs whose values a later instruction reads are saved to lanes of a
//! reserved VGPR before the expansion and restored after the instruction
//! (`v_writelane_b32`/`v_readlane_b32`, which ignore EXEC). Blocks never reach the SGPRs the
//! translation owns ([`crate::regalloc::RegisterAllocator::translation_sgprs`]), which other
//! expansions of the same instruction may be using.
//!
//! Which SGPRs a later instruction reads comes from [`crate::cfg::liveness`], where the program
//! lets it be followed ([`Spilling::Live`]): an expansion takes the block with the fewest live
//! SGPRs, and a dead SGPR is neither saved nor restored. Otherwise every SGPR counts as live:
//! the highest block, saved whole.

use super::{unsupported, waitcnt, Ctx};
use crate::ir::opcodes::flag;
use crate::ir::{Fields, Instruction, InstructionFamily as F, Operand, RegFile, Vop3, SGPR_LIMIT};
use crate::CompileError;

const VOP3_READLANE_B32: u16 = 0x360;
const VOP3_WRITELANE_B32: u16 = 0x361;
/// Blocks start at multiples of 4, as descriptors held in SGPRs must.
const BLOCK_ALIGN: u16 = 4;

/// Which of the SGPRs an expansion borrows keep their values.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum Spilling {
    /// Every SGPR of the highest block the instruction leaves alone.
    #[default]
    All,
    /// Only the SGPRs a later instruction reads, of the block that has the fewest (D128).
    Live,
    /// `Live`'s block with every SGPR kept: what `Live` is checked against, since the two
    /// differ by the saves and restores of dead SGPRs alone.
    Checked,
}

impl Spilling {
    /// The switch as the runtime and the tools read it from `APS5_AGC_SPILL`: `all` keeps
    /// every SGPR, `checked` is `live`'s reference form; anything else, or no value, keeps only
    /// the live SGPRs, the default since it ran on the GPU (D128, user's decision 2026-11-24).
    pub fn from_switch(value: Option<&str>) -> Self {
        match value {
            Some("all") => Self::All,
            Some("checked") => Self::Checked,
            _ => Self::Live,
        }
    }
}

/// A block of SGPRs an expansion borrowed.
#[derive(Clone, Copy, Debug)]
struct Borrowed {
    base: u8,
    size: u8,
    /// The lane of the block's first SGPR: every SGPR of a block has its lane, saved or not.
    first_lane: u8,
    /// The SGPRs saved, by their place in the block.
    kept: u64,
}

impl Borrowed {
    fn kept(self) -> impl Iterator<Item = u8> {
        (0..self.size).filter(move |&k| self.kept >> k & 1 != 0)
    }
}

/// The reserved VGPR and the SGPR blocks borrowed for the instruction being lowered.
/// Its top `persistent` lanes hold values the whole program keeps (an NGG plan's, which found
/// no SGPRs: [`super::ngg::NggPlan::persistent_lanes`]); blocks use the lanes below them.
#[derive(Clone, Debug)]
pub(crate) struct SpillLanes {
    pub vgpr: u8,
    persistent: u8,
    saved: Vec<Borrowed>,
}

impl SpillLanes {
    pub fn new(vgpr: u8, persistent: u8) -> Self {
        Self {
            vgpr,
            persistent,
            saved: Vec::new(),
        }
    }
}

impl Ctx<'_> {
    /// `count` SGPRs (a block aligned to 4) for an expansion of `origin`: SGPRs `origin` does not
    /// touch and the translation does not reserve, the live ones ([`Ctx::live`]) saved to lanes
    /// of the spill VGPR until [`Self::restore_spills`]. Blocks of one instruction never overlap.
    pub(crate) fn spill_block(
        &mut self,
        origin: &Instruction,
        count: u8,
    ) -> Result<u8, CompileError> {
        let Some(spill) = self.spill.as_ref() else {
            return Err(unsupported(
                origin,
                self.target,
                "the translation needs SGPRs above the shader's own",
            ));
        };
        let lanes = if self.wave64 { 64 } else { 32 } - u16::from(spill.persistent);
        let size = u16::from(count).next_multiple_of(BLOCK_ALIGN);
        let used_lanes: u16 = spill.saved.iter().map(|block| u16::from(block.size)).sum();
        if used_lanes + size > lanes {
            return Err(unsupported(
                origin,
                self.target,
                "the SGPRs one instruction spills exceed the lanes of a VGPR",
            ));
        }
        let mut touched = origin.uses(self.wave64);
        touched.extend(origin.defs(self.wave64));
        touched.retain(|r| r.file == RegFile::Scalar);
        let owned = self.regs.translation_sgprs();
        let taken: Vec<(u16, u16)> = spill
            .saved
            .iter()
            .map(|block| (u16::from(block.base), u16::from(block.size)))
            .collect();
        let overlaps = |base: u16| {
            let end = base + size;
            touched
                .iter()
                .any(|r| r.first < end && base < r.first + r.count.max(1))
                || (owned.start < end && base < owned.end)
                || taken.iter().any(|&(b, n)| b < end && base < b + n)
        };
        // From the top down: the first block without a live SGPR, else the highest of those
        // with the fewest. With every SGPR live that is the first block.
        let all = (1u128 << size) - 1;
        let mut best: Option<(u32, u16)> = None;
        let mut base = (SGPR_LIMIT - size) / BLOCK_ALIGN * BLOCK_ALIGN;
        loop {
            if !overlaps(base) {
                let live = ((self.live >> base) & all).count_ones();
                if best.is_none_or(|(fewest, _)| live < fewest) {
                    best = Some((live, base));
                }
                if live == 0 || self.live == u128::MAX {
                    break;
                }
            }
            if base < BLOCK_ALIGN {
                break;
            }
            base -= BLOCK_ALIGN;
        }
        let Some((_, base)) = best else {
            return Err(unsupported(
                origin,
                self.target,
                "no SGPR block the instruction leaves alone can be spilled",
            ));
        };
        let kept = if self.keep_dead { all } else { (self.live >> base) & all };
        let block = Borrowed {
            base: base as u8,
            size: size as u8,
            first_lane: used_lanes as u8,
            kept: kept as u64,
        };
        let vgpr = spill.vgpr;
        // Instructions that save the same SGPRs of a block do it with the same sequence.
        let region = self.enter_region(flag::FOLD);
        let saved = self.save_block(origin, vgpr, block);
        self.leave_region(region);
        saved?;
        if let Some(spill) = self.spill.as_mut() {
            spill.saved.push(block);
        }
        Ok(block.base)
    }

    fn save_block(&mut self, origin: &Instruction, vgpr: u8, block: Borrowed) -> Result<(), CompileError> {
        // An earlier SMEM load may still be writing this borrowed block. The guest did
        // not read it here, so its own wait can be later than our save and overwrite. That
        // holds for a dead SGPR too: a load the guest never reads would land in the
        // expansion's value.
        self.lower_gfx1013(
            origin,
            F::Sopp,
            crate::ir::opcodes::SOPP_WAITCNT,
            Fields::Sopp {
                simm16: waitcnt::encode_gfx10(waitcnt::GFX10_VMCNT_MAX, waitcnt::GFX10_EXPCNT_MAX, 0),
            },
        )?;
        for k in block.kept() {
            let write = Vop3::new(
                Operand::Vgpr(vgpr),
                [
                    Operand::Sgpr(block.base + k),
                    Operand::InlineInt((block.first_lane + k) as i8),
                    Operand::Raw(0),
                ],
            );
            self.lower_gfx1013(origin, F::Vop3, VOP3_WRITELANE_B32, Fields::Vop3(write))?;
        }
        Ok(())
    }

    /// `v_readlane_b32 sdst, spill, lane`: an SGPR from a lane of the spill VGPR.
    pub(crate) fn read_lane(
        &mut self,
        origin: &Instruction,
        sdst: u8,
        lane: u8,
    ) -> Result<(), CompileError> {
        let vgpr = self.spill_vgpr(origin)?;
        let read = Vop3::new(
            Operand::Sgpr(sdst),
            [Operand::Vgpr(vgpr), Operand::InlineInt(lane as i8), Operand::Raw(0)],
        );
        self.lower_gfx1013(origin, F::Vop3, VOP3_READLANE_B32, Fields::Vop3(read))
    }

    /// `v_writelane_b32 spill, src, lane`: an SGPR or constant into a lane of the spill VGPR.
    pub(crate) fn write_lane(
        &mut self,
        origin: &Instruction,
        src: Operand,
        lane: u8,
    ) -> Result<(), CompileError> {
        let vgpr = self.spill_vgpr(origin)?;
        let write = Vop3::new(
            Operand::Vgpr(vgpr),
            [src, Operand::InlineInt(lane as i8), Operand::Raw(0)],
        );
        self.lower_gfx1013(origin, F::Vop3, VOP3_WRITELANE_B32, Fields::Vop3(write))
    }

    fn spill_vgpr(&self, origin: &Instruction) -> Result<u8, CompileError> {
        self.spill.as_ref().map(|spill| spill.vgpr).ok_or_else(|| {
            unsupported(
                origin,
                self.target,
                "the translation needs SGPRs above the shader's own",
            )
        })
    }

    /// Gives back every block [`Self::spill_block`] borrowed for `origin`, after its
    /// instructions: the SGPRs it saved get their values again.
    pub(crate) fn restore_spills(&mut self, origin: &Instruction) -> Result<(), CompileError> {
        let Some(spill) = self.spill.as_mut() else {
            return Ok(());
        };
        if spill.saved.is_empty() {
            return Ok(());
        }
        let (vgpr, saved) = (spill.vgpr, std::mem::take(&mut spill.saved));
        for block in saved.into_iter().filter(|block| block.kept != 0) {
            // As the save: one sequence for every instruction that saved these SGPRs.
            let region = self.enter_region(flag::FOLD);
            let restored = block.kept().try_for_each(|k| {
                let read = Vop3::new(
                    Operand::Sgpr(block.base + k),
                    [
                        Operand::Vgpr(vgpr),
                        Operand::InlineInt((block.first_lane + k) as i8),
                        Operand::Raw(0),
                    ],
                );
                self.lower_gfx1013(origin, F::Vop3, VOP3_READLANE_B32, Fields::Vop3(read))
            });
            self.leave_region(region);
            restored?;
        }
        Ok(())
    }
}
