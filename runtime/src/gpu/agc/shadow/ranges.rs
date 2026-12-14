//! The registers the shadow restores on each host generation, as pm4-proc generates them
//! (`amd::defs::shadowed_gfx115`: Mesa's gfx11 tables; `shadowed_gfx12`: derived from the gfx12
//! register database by the same rules, see `pm4-proc/src/shadow.rs`).

use super::super::Generation;
use super::BankImage;
use crate::amd::defs::{cp_gfx11 as cp, shadowed_gfx115, shadowed_gfx12, RegisterRange};
use crate::ir::RegisterBank;

/// Copies between register images start and end on this alignment (radv's `SI_CPDMA_ALIGNMENT`).
const COPY_ALIGNMENT: u32 = 32;

/// The ranges of one host generation, by Mesa's `ac_reg_range_type`.
#[derive(Debug)]
pub struct ShadowedRanges {
    pub uconfig: &'static [RegisterRange],
    pub context: &'static [RegisterRange],
    /// Graphics SH registers (`SPI_SHADER_*`).
    pub sh: &'static [RegisterRange],
    /// Compute SH registers (`COMPUTE_*`).
    pub cs_sh: &'static [RegisterRange],
}

static GFX115: ShadowedRanges = ShadowedRanges {
    uconfig: shadowed_gfx115::UCONFIG,
    context: shadowed_gfx115::CONTEXT,
    sh: shadowed_gfx115::SH,
    cs_sh: shadowed_gfx115::CS_SH,
};

static GFX12: ShadowedRanges = ShadowedRanges {
    uconfig: shadowed_gfx12::UCONFIG,
    context: shadowed_gfx12::CONTEXT,
    sh: shadowed_gfx12::SH,
    cs_sh: shadowed_gfx12::CS_SH,
};

impl ShadowedRanges {
    pub fn of(generation: &Generation) -> &'static Self {
        if generation.gfx12 {
            &GFX12
        } else {
            &GFX115
        }
    }

    /// The LOAD packet of each range type with its bank and ranges, in Mesa's order
    /// (`ac_create_shadowing_ib_preamble` loads the types in `ac_reg_range_type` order).
    pub(super) fn loads(&self) -> [(u32, RegisterBank, &'static [RegisterRange]); 4] {
        [
            (cp::pfp::LOAD_UCONFIG_REG::OPCODE, RegisterBank::UserConfig, self.uconfig),
            (cp::pfp::LOAD_CONTEXT_REG::OPCODE, RegisterBank::Context, self.context),
            (cp::pfp::LOAD_SH_REG::OPCODE, RegisterBank::Shader, self.sh),
            (cp::pfp::LOAD_SH_REG::OPCODE, RegisterBank::Shader, self.cs_sh),
        ]
    }

    fn of_bank(&self, bank: RegisterBank) -> impl Iterator<Item = &'static RegisterRange> {
        let (first, second): (&'static [RegisterRange], &'static [RegisterRange]) = match bank {
            RegisterBank::UserConfig => (self.uconfig, &[]),
            RegisterBank::Context => (self.context, &[]),
            RegisterBank::Shader => (self.sh, self.cs_sh),
        };
        first.iter().chain(second)
    }

    /// Whether a submission's preamble restores host register `dword` of `bank`: a value written
    /// outside the ranges does not outlive its submission.
    pub fn restores(&self, bank: RegisterBank, dword: u32) -> bool {
        let Some(offset) = dword.checked_mul(4).and_then(|byte| byte.checked_add(BankImage::of(bank).base)) else {
            return false;
        };
        self.of_bank(bank).any(|range| range.contains(offset))
    }

    /// The bytes of `bank`'s image, from the bank's start, that hold every register the ranges
    /// restore: what a copy between images moves.
    pub fn span(&self, bank: RegisterBank) -> std::ops::Range<u32> {
        let base = BankImage::of(bank).base;
        let (start, end) = self
            .of_bank(bank)
            .fold((u32::MAX, 0), |(start, end), range| (start.min(range.offset - base), end.max(range.end() - base)));
        start / COPY_ALIGNMENT * COPY_ALIGNMENT..end.next_multiple_of(COPY_ALIGNMENT)
    }

    /// The bytes of the SH bank's image, from the bank's start, that hold every compute
    /// register the ranges restore: what a save of the compute registers moves.
    pub fn compute_span(&self) -> std::ops::Range<u32> {
        let base = BankImage::of(RegisterBank::Shader).base;
        let (start, end) = self.cs_sh.iter().fold((u32::MAX, 0), |(start, end), range| (start.min(range.offset - base), end.max(range.end() - base)));
        start / COPY_ALIGNMENT * COPY_ALIGNMENT..end.next_multiple_of(COPY_ALIGNMENT)
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/gpu/agc/shadow/ranges.rs"]
mod tests;
