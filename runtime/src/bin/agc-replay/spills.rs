//! A check of the SGPRs expansions borrow without saving them ([`shader::lowering::Spilling`]).
//!
//! `Live` and `Checked` lower a program to the same instructions, except that `Checked` saves
//! and restores every borrowed SGPR and `Live` only the live ones. So the two are walked side
//! by side, and wherever `Checked` restores an SGPR that `Live` does not, the SGPR must be dead
//! in what `Live` made: no instruction after that point may read it before one writes it.
//! That liveness is taken from the lowered program itself, expansions, prologue and epilogue
//! included, not from the guest program whose liveness chose what to save.

use shader::ir::opcodes::flag;
use shader::ir::{Fields, Instruction, Operand, RegFile, RegRange, SGPR_LIMIT};
use shader::lowering::{LoweredProgram, Spilling};
use shader::{CompileOptions, Compiler, ShaderInterface};

/// What the check found, over one program or many.
#[derive(Clone, Copy, Default)]
pub struct SpillCheck {
    pub programs: u64,
    /// Programs one of the two forms did not lower for, and programs whose two forms differ by
    /// more than saves and restores.
    pub failed: u64,
    pub different: u64,
    pub saves: u64,
    pub restores: u64,
    /// Restores `Live` left out of SGPRs that are read afterwards: each one is an error.
    pub read_afterwards: u64,
    /// The first such: guest address, pc and SGPR.
    pub first: Option<(u64, u32, u16)>,
}

/// A lane move of a marked save or restore: the SGPR it restores, or `None` for a save.
fn lane_move(inst: &Instruction) -> Option<Option<u16>> {
    let Fields::Vop3(lane) = &inst.fields else { return None };
    if !inst.has_flag(flag::FOLD) {
        return None;
    }
    match (lane.vdst, lane.src[0]) {
        (Operand::Vgpr(_), Operand::Sgpr(_)) => Some(None),
        (Operand::Sgpr(restored), Operand::Vgpr(_)) => Some(Some(u16::from(restored))),
        _ => None,
    }
}

/// Equal but for the marks of where a sequence starts, which move when its first instruction
/// goes.
fn same(a: &Instruction, b: &Instruction) -> bool {
    let marks = flag::FOLD_HEAD | flag::COLD_HEAD;
    a.pc == b.pc && a.family == b.family && a.opcode == b.opcode && a.fields == b.fields && a.branch_target == b.branch_target && a.flags & !marks == b.flags & !marks
}

fn sgprs(inst: &Instruction, wave64: bool, uses: bool) -> u128 {
    let mut mask = 0u128;
    let mut add = |range: RegRange| {
        if range.file == RegFile::Scalar {
            for register in range.first..(range.first + range.count.max(1)).min(SGPR_LIMIT) {
                mask |= 1 << register;
            }
        }
    };
    if uses { inst.each_use(wave64, &mut add) } else { inst.each_def(wave64, &mut add) }
    mask
}

impl SpillCheck {
    pub fn of(compiler: &Compiler, words: &[u32], options: CompileOptions, interface: &ShaderInterface, guest: u64) -> Self {
        let mut check = Self { programs: 1, ..Self::default() };
        let lower = |spilling| {
            let interface = ShaderInterface { spilling, outline: shader::encode::outline::Outline::Off, ..interface.clone() };
            compiler.lower_with_interface(words, options, &interface).ok().map(|mut program| {
                program.split();
                program
            })
        };
        let (Some(live), Some(checked)) = (lower(Spilling::Live), lower(Spilling::Checked)) else {
            check.failed = 1;
            return check;
        };
        // Side by side: where `checked` has a lane move `live` lacks, the place in `live`.
        let place: Vec<(usize, usize)> = live.blocks.iter().enumerate().flat_map(|(b, block)| (0..block.instructions.len()).map(move |k| (b, k))).collect();
        let at = |n: usize| &live.blocks[place[n].0].instructions[place[n].1];
        let mut dropped: Vec<(usize, u16, u32)> = Vec::new();
        let mut next = 0;
        for inst in checked.instructions() {
            if next < place.len() && same(inst, at(next)) {
                next += 1;
                continue;
            }
            match lane_move(inst) {
                Some(None) => check.saves += 1,
                Some(Some(sgpr)) => {
                    check.restores += 1;
                    dropped.push((next, sgpr, inst.pc));
                }
                None => {
                    check.different = 1;
                    return check;
                }
            }
        }
        if next != place.len() {
            check.different = 1;
            return check;
        }
        if dropped.is_empty() {
            return check;
        }
        let live_before = Lowered::of(&live);
        for (n, sgpr, pc) in dropped {
            // Past the last instruction nothing is read.
            let read = n < place.len() && live_before.before(&live, place[n].0, place[n].1) >> sgpr & 1 != 0;
            if read {
                check.read_afterwards += 1;
                check.first.get_or_insert((guest, pc, sgpr));
            }
        }
        check
    }

    pub fn plus(&mut self, other: &Self) {
        self.programs += other.programs;
        self.failed += other.failed;
        self.different += other.different;
        self.saves += other.saves;
        self.restores += other.restores;
        self.read_afterwards += other.read_afterwards;
        self.first = self.first.or(other.first);
    }

    pub fn print(&self) {
        println!(
            "spill check: {} programs, {} not lowered both ways, {} whose forms differ by more than saves; live leaves out {} saves and {} restores; {} of those restores are of an SGPR read afterwards",
            self.programs, self.failed, self.different, self.saves, self.restores, self.read_afterwards,
        );
        if let Some((guest, pc, sgpr)) = self.first {
            println!("  first: program 0x{guest:x}, pc 0x{pc:x}, s{sgpr}");
        }
    }
}

/// The SGPRs live out of each block of a lowered program.
struct Lowered {
    live_out: Vec<u128>,
    wave64: bool,
}

impl Lowered {
    fn of(program: &LoweredProgram) -> Self {
        let wave64 = program.wave64;
        let successors = program.successors();
        let summaries: Vec<(u128, u128)> = program.blocks.iter().map(|block| {
            let (mut read, mut written) = (0u128, 0u128);
            for inst in &block.instructions {
                read |= sgprs(inst, wave64, true) & !written;
                written |= sgprs(inst, wave64, false);
            }
            (read, written)
        }).collect();
        let (mut live_in, mut live_out) = (vec![0u128; program.blocks.len()], vec![0u128; program.blocks.len()]);
        loop {
            let mut changed = false;
            for b in (0..program.blocks.len()).rev() {
                let out = successors[b].iter().fold(0u128, |all, &next| all | live_in[next]);
                let entering = summaries[b].0 | (out & !summaries[b].1);
                if out != live_out[b] || entering != live_in[b] {
                    (live_out[b], live_in[b]) = (out, entering);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Self { live_out, wave64 }
    }

    /// The SGPRs live before instruction `k` of block `b`.
    fn before(&self, program: &LoweredProgram, b: usize, k: usize) -> u128 {
        let mut live = self.live_out[b];
        for inst in program.blocks[b].instructions[k..].iter().rev() {
            live = (live & !sgprs(inst, self.wave64, false)) | sgprs(inst, self.wave64, true);
        }
        live
    }
}
