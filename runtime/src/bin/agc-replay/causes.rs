//! Where a translation's instructions come from, for `expansion`: what each class of guest
//! instruction lowers to, and the marked sequences by what they convert, report or save.
//! Counts only.

use shader::descriptors::{LUT_BUFFER_FORMATS, LUT_GFX12_SWIZZLE_MODES, LUT_SWIZZLE_MODES};
use shader::ir::opcodes::flag;
use shader::ir::{memops, Fields, Instruction, InstructionFamily as F, MemKind, ShaderIr, Vop3, VopExt};
use shader::cfg::liveness::Liveness;
use shader::lowering::{LoweredProgram, DISPATCH_LABEL, EPILOGUE_END_LABEL, EPILOGUE_LABEL, MISS_LABEL, PROLOGUE_LABEL};

/// Guest instruction classes.
const CLASSES: [&str; 18] = [
    "float multiply-add", "SDWA", "DPP", "other VALU", "interpolation", "SALU", "branch", "wait", "scalar load", "sample",
    "image load", "image store/atomic", "image query/BVH", "buffer load", "buffer store/atomic", "flat/global", "LDS", "export/other",
];
/// Marked sequences, by what they do.
const KINDS: [&str; 6] = ["T#", "V#", "S#", "write report", "SGPR save", "SGPR restore"];
const SAVE: usize = 4;
/// MIMG `DIM`.
const DIMS: [&str; 8] = ["1D", "2D", "3D", "cube", "1D array", "2D array", "2D MSAA", "2D MSAA array"];

fn class(inst: &Instruction) -> usize {
    match (&inst.fields, inst.family) {
        (_, F::Sopp | F::Sopk) if inst.mnemonic().contains("waitcnt") => 7,
        (_, F::Sopp) if inst.branch_target.is_some() => 6,
        (_, F::Sop1 | F::Sop2 | F::Sopk | F::Sopc | F::Sopp) => 5,
        (Fields::Smem(_), _) => 8,
        (Fields::Vop1 { ext: VopExt::Sdwa(_), .. } | Fields::Vop2 { ext: VopExt::Sdwa(_), .. } | Fields::Vopc { ext: VopExt::Sdwa(_), .. }, _) => 1,
        (Fields::Vop1 { ext: VopExt::Dpp16(_) | VopExt::Dpp8 { .. }, .. } | Fields::Vop2 { ext: VopExt::Dpp16(_) | VopExt::Dpp8 { .. }, .. }, _) => 2,
        (_, F::Vop1 | F::Vop2 | F::Vop3 | F::Vop3p | F::Vopc) => {
            let name = inst.mnemonic();
            usize::from(!((name.starts_with("v_mad") || name.starts_with("v_mac")) && name.contains("_f"))) * 3
        }
        (_, F::Vintrp | F::Vinterp | F::Ldsdir) => 4,
        (Fields::Mimg(image), _) => {
            let flags = memops::image(inst.opcode).map_or(0, |op| op.flags);
            if image.bvh8 || flags & (memops::img::BVH | memops::img::BVH8 | memops::img::BVH64 | memops::img::RESINFO) != 0 {
                12
            } else if image.uses_sampler {
                9
            } else if image.kind == MemKind::Load {
                10
            } else {
                11
            }
        }
        (Fields::Mubuf(buffer) | Fields::Mtbuf(buffer), _) => if buffer.kind == MemKind::Load { 13 } else { 14 },
        (Fields::Flat(_), _) => 15,
        (_, F::Ds) => 16,
        _ => 17,
    }
}

/// A lowered program's instructions by where they come from.
#[derive(Clone, Default)]
pub struct Causes {
    /// Reachable guest instructions, and the unmarked instructions they lowered to, by class.
    guest: [u64; 18],
    lowered: [u64; 18],
    unreachable: u64,
    /// Unmarked instructions of the prologue, epilogue and stubs, and those whose pc is no guest
    /// instruction's (what follows a conversion where loaded, and labels).
    stubs: u64,
    tails: u64,
    /// Marked sequences and their instructions off the rare paths, by kind.
    sequences: [u64; 6],
    marked: [u64; 6],
    /// T# conversions that look the image up for a report.
    reported: u64,
    rare: u64,
    /// Programs whose every SGPR read can be followed ([`Liveness::follows`]) and their
    /// reachable guest instructions.
    followed: u64,
    followed_guest: u64,
    programs: u64,
}

impl Causes {
    pub fn of(ir: &ShaderIr, lowered: &LoweredProgram) -> Self {
        let mut causes = Self { programs: 1, ..Self::default() };
        let mut per_guest = vec![0u32; ir.instructions.len()];
        for block in &lowered.blocks {
            let stub = matches!(block.guest_pc, PROLOGUE_LABEL | DISPATCH_LABEL | MISS_LABEL | EPILOGUE_LABEL | EPILOGUE_END_LABEL);
            let instructions = &block.instructions;
            let mut at = 0;
            while at < instructions.len() {
                let inst = &instructions[at];
                if inst.has_flag(flag::FOLD) {
                    let mut end = at + 1;
                    while end < instructions.len() && instructions[end].has_flag(flag::FOLD) && !instructions[end].has_flag(flag::FOLD_HEAD) {
                        end += 1;
                    }
                    causes.sequence(&instructions[at..end]);
                    at = end;
                    continue;
                }
                if inst.has_flag(flag::COLD) {
                    causes.rare += 1;
                } else if stub {
                    causes.stubs += 1;
                } else if let Some(guest) = ir.instruction_at(inst.pc) {
                    per_guest[guest] += 1;
                } else {
                    causes.tails += 1;
                }
                at += 1;
            }
        }
        let mut reachable = vec![false; ir.instructions.len()];
        for block in ir.blocks.iter().filter(|block| block.reachable) {
            for i in block.instructions() {
                reachable[i] = true;
            }
        }
        for (guest, inst) in ir.instructions.iter().enumerate() {
            if !reachable[guest] {
                causes.unreachable += 1;
                continue;
            }
            let class = class(inst);
            causes.guest[class] += 1;
            causes.lowered[class] += u64::from(per_guest[guest]);
        }
        if Liveness::follows(ir) {
            causes.followed = 1;
            causes.followed_guest = causes.guest.iter().sum();
        }
        causes
    }

    /// One marked sequence, told apart by what it loads: a T# conversion reads the table's mode
    /// entry or an entry of the report table's converted part, a V# conversion its buffer format, a write report only the known bucket's pair; a
    /// save or restore moves SGPRs through lanes (or, with none to save, only waits); an S#
    /// conversion does none of these.
    fn sequence(&mut self, sequence: &[Instruction]) {
        let hot: Vec<&Instruction> = sequence.iter().filter(|inst| !inst.has_flag(flag::COLD)).collect();
        self.rare += (sequence.len() - hot.len()) as u64;
        let loads = |dwords: u8, offsets: &[u32]| {
            hot.iter().any(|inst| {
                matches!(&inst.fields, Fields::Smem(s) if !s.buffer && s.dwords == dwords && (offsets.is_empty() || offsets.contains(&(s.offset as u32))))
            })
        };
        let lanes: Vec<&Vop3> = hot.iter().filter_map(|inst| match &inst.fields {
            Fields::Vop3(lane) => Some(lane),
            _ => None,
        }).collect();
        let kind = if loads(1, &[LUT_SWIZZLE_MODES, LUT_GFX12_SWIZZLE_MODES]) || loads(16, &[]) {
            0
        } else if loads(1, &[LUT_BUFFER_FORMATS]) {
            1
        } else if loads(2, &[]) {
            3
        } else if let Some(first) = lanes.first() {
            if first.vdst.is_vgpr() { SAVE } else { SAVE + 1 }
        } else if hot.len() == 1 {
            // A borrowed block with no live SGPR: the wait of a save is all that is left.
            SAVE
        } else {
            2
        };
        self.sequences[kind] += 1;
        self.marked[kind] += hot.len() as u64;
        if kind == 0 && (loads(2, &[]) || loads(16, &[])) {
            self.reported += 1;
        }
    }

    fn fields(&mut self) -> Vec<&mut u64> {
        let mut all: Vec<&mut u64> = Vec::new();
        all.extend(self.guest.iter_mut());
        all.extend(self.lowered.iter_mut());
        all.extend(self.sequences.iter_mut());
        all.extend(self.marked.iter_mut());
        all.extend([
            &mut self.unreachable, &mut self.stubs, &mut self.tails, &mut self.reported, &mut self.rare, &mut self.followed,
            &mut self.followed_guest, &mut self.programs,
        ]);
        all
    }

    pub fn plus(&mut self, other: &Self) {
        let mut other = other.clone();
        for (mine, theirs) in self.fields().into_iter().zip(other.fields()) {
            *mine += *theirs;
        }
    }

    pub fn scaled(&self, by: u64) -> Self {
        let mut scaled = self.clone();
        for field in scaled.fields() {
            *field *= by;
        }
        scaled
    }

    /// Whether any program was counted.
    pub fn counted(&self) -> bool {
        self.programs != 0
    }

    pub fn print(&self, title: &str) {
        let guest: u64 = self.guest.iter().sum();
        let own: u64 = self.lowered.iter().sum();
        let marked: u64 = self.marked.iter().sum();
        let ratio = |part: u64| if guest == 0 { 0.0 } else { part as f64 / guest as f64 };
        println!("\ncauses, {title}: {guest} reachable guest instructions = 1.000 ({} unreachable), {} programs", self.unreachable, self.programs);
        println!(
            "  every time x{:.3}: the guest's own x{:.3}, prologue and stubs x{:.3}, after conversions where loaded x{:.3}, marked sequences x{:.3}; rare paths x{:.3}",
            ratio(own + self.stubs + self.tails + marked), ratio(own), ratio(self.stubs), ratio(self.tails), ratio(marked), ratio(self.rare),
        );
        println!("  {:<22} {:>14} {:>14} {:>8} {:>8}", "guest class", "guest", "lowered", "x", "adds");
        for (class, name) in CLASSES.iter().enumerate() {
            if self.guest[class] == 0 {
                continue;
            }
            println!(
                "  {:<22} {:>14} {:>14} {:>8.2} {:>+8.3}",
                name, self.guest[class], self.lowered[class], self.lowered[class] as f64 / self.guest[class] as f64,
                (self.lowered[class] as f64 - self.guest[class] as f64) / guest.max(1) as f64,
            );
        }
        println!("  {:<22} {:>14} {:>14} {:>8} {:>8}", "marked sequence", "sequences", "instructions", "each", "adds");
        for (kind, name) in KINDS.iter().enumerate() {
            println!(
                "  {:<22} {:>14} {:>14} {:>8.1} {:>+8.3}",
                name, self.sequences[kind], self.marked[kind], self.marked[kind] as f64 / self.sequences[kind].max(1) as f64, ratio(self.marked[kind]),
            );
        }
        println!("  {} of the T# conversions look the image up for a report", self.reported);
        println!("  every SGPR read can be followed in {} of {} programs, {} of {guest} guest instructions", self.followed, self.programs, self.followed_guest);
    }
}

/// The image instructions of a program by opcode and `DIM`.
pub fn image_ops(ir: &ShaderIr) -> Vec<((&'static str, u8), u64)> {
    let mut ops: Vec<((&'static str, u8), u64)> = Vec::new();
    for block in ir.blocks.iter().filter(|block| block.reachable) {
        for inst in &ir.instructions[block.instructions()] {
            let Fields::Mimg(image) = &inst.fields else { continue };
            let key = (memops::image(inst.opcode).map_or("?", |op| op.name), image.dim);
            match ops.iter_mut().find(|(known, _)| *known == key) {
                Some((_, count)) => *count += 1,
                None => ops.push((key, 1)),
            }
        }
    }
    ops
}

pub fn dim(code: u8) -> &'static str {
    DIMS.get(usize::from(code)).copied().unwrap_or("?")
}
