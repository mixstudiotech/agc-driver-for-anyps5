//! Equal sequences of one program share a subroutine.
//!
//! A translation repeats itself: every T# conversion is some 150 instructions, 85 of them paths
//! that rarely run (a mip tail's slot, a report of an image not yet known), and a program that
//! samples thirty textures holds thirty copies that differ only in the SGPRs the guest loaded
//! the T# into. LLVM's machine outliner removes such repetition from any code; here the lowering
//! marks the sequences worth it ([`flag::FOLD`], and [`flag::COLD`] for the rare paths), and this
//! pass replaces the equal ones of a program by `s_call_b64` to one copy that returns with
//! `s_setpc_b64`.
//!
//! Sharing changes nothing a sequence computes: only sequences that are instruction for
//! instruction equal share a copy, whatever made them equal, and a sequence qualifies only if
//! it is entered at its first instruction, left after its last or by a branch to the label
//! right after it, and reads no PC. Sequences that differ only in a block of SGPRs they read
//! and never write (the guest's T#) share a copy too: it reads the block from the stage, SGPRs
//! each site copies its own block to before the call. The registers this adds, the return
//! address and the stage, are SGPRs that no instruction of the program reads or writes. A
//! program without such SGPRs, or one that indexes SGPRs relatively, is left as it is.
//!
//! A sequence that runs on every pass costs a call and a return more once shared, and the
//! copies to the stage if it needs them, so those are shared only from [`MIN_HOT`] instructions
//! on their hot path ([`MIN_STAGED`] through the stage); rare paths whenever it saves words. A
//! rare path inside a shared sequence stays inline in the copy: a second level of calls would
//! need a second return address.

use std::collections::HashMap;

use crate::cfg::computed::{SOP1_SETPC_B64, SOPK_CALL_B64};
use crate::ir::opcodes::{self, flag, Xlat, SOPP_ENDPGM};
use crate::ir::{Fields, Instruction, InstructionFamily as F, Operand, RegFile, RegRange, SGPR_LIMIT};
use crate::lowering::{derive, LoweredBlock, LoweredProgram, DISPATCH_LABEL, LOCAL_LABEL_BASE, MISS_LABEL, PROLOGUE_LABEL};

/// Which sequences share a subroutine.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum Outline {
    /// None: every sequence stays where the lowering put it.
    #[default]
    Off,
    /// The rare paths only.
    Cold,
    /// Rare paths, and the sequences that run on every pass.
    All,
}

impl Outline {
    /// The switch as the runtime and the tools read it from `APS5_AGC_OUTLINE`: `all` shares
    /// every marked sequence and `cold` the rare paths only; anything else, or no value, shares
    /// nothing. Off until a run on the GPU has passed with it on (D127).
    pub fn from_switch(value: Option<&str>) -> Self {
        match value {
            Some("all") => Self::All,
            Some("cold") => Self::Cold,
            _ => Self::Off,
        }
    }
}

/// What [`run`] did.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Outlined {
    pub routines: usize,
    pub calls: usize,
    /// Calls that copy their block of SGPRs to the stage first.
    pub staged: usize,
    /// Instructions the program is shorter by.
    pub saved: usize,
}

/// Labels of the subroutines: above the labels expansions make from a pc (pcs below 56 MiB).
const ROUTINE_LABEL_BASE: u32 = LOCAL_LABEL_BASE + 0x0380_0000;
const ROUTINE_LABEL_END: u32 = LOCAL_LABEL_BASE + 0x0400_0000;
/// Instructions on the hot path of a sequence from which it is shared: the call and the return
/// then add an eighth at most to what runs.
const MIN_HOT: usize = 16;
/// The same for a sequence shared through the stage, whose sites copy up to four SGPR pairs.
const MIN_STAGED: usize = 48;
/// The most SGPRs a sequence takes through the stage: a T#.
const STAGE_SGPRS: u8 = 8;
/// What the SGPRs of a sequence's block are called in its shape, by their place in the block.
const PARAMETER: u8 = 0xc0;
const SOP1_MOV_B32: u16 = 0x03;
const SOP1_MOV_B64: u16 = 0x04;

/// Where a branch of a sequence goes.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Target {
    None,
    /// The instruction of the sequence at this index.
    Inside(u32),
    /// The label right after the sequence.
    Exit,
}

/// An instruction as far as two sequences must agree on it.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct Shape {
    family: u8,
    opcode: u16,
    flags: u64,
    fields: Fields,
    target: Target,
    label: bool,
}

/// A block of SGPRs a sequence reads through its operands and never writes: the first, and
/// how many.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Block {
    first: u8,
    count: u8,
}

/// One marked sequence: instructions `start..end` of block `block`. Its shape names the SGPRs
/// it reads through its operands and never writes by the order they appear in; `names` are
/// those SGPRs, `written` the ones it writes. `parameter` is the block of them in which the
/// site differs from the others of its group.
struct Site {
    block: usize,
    start: usize,
    end: usize,
    shape: Vec<Shape>,
    names: Vec<u8>,
    written: u128,
    parameter: Option<Block>,
}

impl Site {
    fn len(&self) -> usize {
        self.end - self.start
    }

    fn within(&self, other: &Site) -> bool {
        self.block == other.block && other.start <= self.start && self.end <= other.end
    }
}

/// Sites that get one copy; `staged` when they reach it through the stage.
struct Group {
    sites: Vec<Site>,
    staged: bool,
}

impl Group {
    /// Instructions each site copies its block to the stage with.
    fn copies(&self) -> usize {
        match self.sites[0].parameter.filter(|_| self.staged) {
            Some(block) if block.first % 2 == 0 && block.count % 2 == 0 => usize::from(block.count / 2),
            Some(block) => usize::from(block.count),
            None => 0,
        }
    }

    /// Instructions the program is shorter by with the copy: each site keeps a call and its
    /// copies to the stage, and the copy ends with a return.
    fn saved(&self) -> isize {
        let (sites, len) = (self.sites.len() as isize, self.sites[0].len() as isize);
        sites * (len - 1 - self.copies() as isize) - (len + 1)
    }
}

fn is_label(pc: u32) -> bool {
    (LOCAL_LABEL_BASE..PROLOGUE_LABEL).contains(&pc)
}

/// Every operand of `fields` that can name an SGPR.
fn operands(fields: &mut Fields) -> Vec<&mut Operand> {
    match fields {
        Fields::Sop1 { sdst, src0 } => vec![sdst, src0],
        Fields::Sop2 { sdst, src0, src1 } => vec![sdst, src0, src1],
        Fields::Sopk { sdst, .. } => vec![sdst],
        Fields::Sopc { src0, src1 } => vec![src0, src1],
        Fields::Vop1 { vdst, src0, .. } => vec![vdst, src0],
        Fields::Vop2 { vdst, src0, vsrc1, .. } => vec![vdst, src0, vsrc1],
        Fields::Vopc { sdst, src0, vsrc1, .. } => vec![sdst, src0, vsrc1],
        Fields::Vop3(v) => {
            let mut all: Vec<&mut Operand> = v.src.iter_mut().collect();
            all.push(&mut v.vdst);
            all.extend(v.sdst.as_mut());
            all
        }
        Fields::Vop3p(v) => {
            let mut all: Vec<&mut Operand> = v.src.iter_mut().collect();
            all.push(&mut v.vdst);
            all
        }
        Fields::Smem(s) => vec![&mut s.sdata, &mut s.soffset],
        Fields::Mubuf(b) | Fields::Mtbuf(b) => vec![&mut b.soffset],
        Fields::Flat(f) => f.saddr.as_mut().into_iter().collect(),
        Fields::Vinterp(v) => v.src.iter_mut().collect(),
        _ => Vec::new(),
    }
}

/// `inst` with the SGPRs of `block` in its operands renamed to those from `to` on.
fn renamed(inst: &Instruction, block: Block, to: u8) -> Instruction {
    let mut inst = inst.clone();
    for operand in operands(&mut inst.fields) {
        if let Operand::Sgpr(sgpr) = *operand {
            if (block.first..block.first + block.count).contains(&sgpr) {
                *operand = Operand::Sgpr(to + (sgpr - block.first));
            }
        }
    }
    inst
}

/// The scalar registers `inst` reads and writes, as ranges, the SGPRs of `block` counted from
/// `to` on. `None` if a range lies half in the block.
fn touched(inst: &Instruction, block: Block, to: u8) -> Option<Vec<(bool, u16, u16)>> {
    let (first, end) = (u16::from(block.first), u16::from(block.first) + u16::from(block.count));
    let mut ranges = Vec::new();
    let mut whole = true;
    let mut note = |def: bool, range: RegRange| {
        if range.file != RegFile::Scalar {
            return;
        }
        let (from, until) = (range.first, range.first + range.count.max(1));
        let inside = from >= first && until <= end;
        whole &= inside || until <= first || from >= end;
        let from = if inside { from - first + u16::from(to) } else { from };
        ranges.push((def, from, range.count.max(1)));
    };
    inst.each_use(true, |range| note(false, range));
    inst.each_def(true, |range| note(true, range));
    ranges.sort_unstable();
    whole.then_some(ranges)
}

/// The program's marked sequences of `kind`, those that can share a subroutine.
struct Finder<'a> {
    program: &'a LoweredProgram,
    /// How many branches of the program go to each label.
    references: HashMap<u32, u32>,
}

impl<'a> Finder<'a> {
    fn new(program: &'a LoweredProgram) -> Self {
        let mut references = HashMap::new();
        for target in program.instructions().filter_map(|inst| inst.branch_target) {
            *references.entry(target).or_default() += 1;
        }
        Self { program, references }
    }

    fn sites(&self, kind: u64) -> Vec<Site> {
        let head = kind << 1;
        let mut sites = Vec::new();
        for (block, lowered) in self.program.blocks.iter().enumerate() {
            if matches!(lowered.guest_pc, DISPATCH_LABEL | MISS_LABEL) {
                continue;
            }
            let instructions = &lowered.instructions;
            let mut at = 0;
            while at < instructions.len() {
                if !instructions[at].has_flag(head) {
                    at += 1;
                    continue;
                }
                let start = at;
                at += 1;
                while at < instructions.len() && instructions[at].flags & (kind | head) == kind {
                    at += 1;
                }
                if let Some((shape, names, written)) = self.shape(instructions, start, at) {
                    sites.push(Site { block, start, end: at, shape, names, written, parameter: None });
                }
            }
        }
        sites
    }

    /// The shape of `instructions[start..end]`, the SGPRs it numbers and those the sequence
    /// writes, if the sequence can move: nothing in it depends on where it is, control enters
    /// only at its start and leaves only at its end.
    fn shape(&self, instructions: &[Instruction], start: usize, end: usize) -> Option<(Vec<Shape>, Vec<u8>, u128)> {
        let region = &instructions[start..end];
        let mut written = 0u128;
        for inst in region {
            inst.each_def(true, |range| {
                if range.file == RegFile::Scalar {
                    for sgpr in range.first..(range.first + range.count.max(1)).min(128) {
                        written |= 1 << sgpr;
                    }
                }
            });
        }
        let mut names: Vec<u8> = Vec::new();
        let inside: HashMap<u32, u32> = region
            .iter()
            .enumerate()
            .filter(|(_, inst)| is_label(inst.pc))
            .map(|(index, inst)| (inst.pc, index as u32))
            .collect();
        let exit = instructions.get(end).map(|inst| inst.pc).filter(|&pc| is_label(pc));
        let mut branches_in: HashMap<u32, u32> = HashMap::new();
        let mut shape = Vec::with_capacity(region.len());
        for inst in region {
            if inst.has_flag(flag::PC_RELATIVE | flag::END | flag::JUMP | flag::CALL | flag::RELATIVE) {
                return None;
            }
            let target = match inst.branch_target {
                None => Target::None,
                Some(label) => match inside.get(&label) {
                    Some(&index) => {
                        *branches_in.entry(label).or_default() += 1;
                        Target::Inside(index)
                    }
                    None if Some(label) == exit => Target::Exit,
                    None => return None,
                },
            };
            let mut fields = inst.fields;
            for operand in operands(&mut fields) {
                let Operand::Sgpr(sgpr) = *operand else { continue };
                if u16::from(sgpr) >= SGPR_LIMIT || written & (1 << sgpr) != 0 {
                    continue;
                }
                let index = names.iter().position(|&name| name == sgpr).unwrap_or_else(|| {
                    names.push(sgpr);
                    names.len() - 1
                });
                // More names than the shape can number: the sequence shares as it is or not.
                *operand = Operand::Sgpr(PARAMETER.checked_add(index as u8)?);
            }
            shape.push(Shape {
                family: inst.family as u8,
                opcode: inst.opcode,
                flags: inst.flags,
                fields,
                target,
                label: is_label(inst.pc),
            });
        }
        // No branch from outside lands in the middle.
        let closed = inside.keys().all(|label| {
            self.references.get(label).copied().unwrap_or(0) == branches_in.get(label).copied().unwrap_or(0)
        });
        closed.then_some((shape, names, written))
    }
}

/// The SGPRs no instruction of the program reads or writes.
fn unused_sgprs(program: &LoweredProgram) -> Option<[bool; SGPR_LIMIT as usize]> {
    let mut used = [false; SGPR_LIMIT as usize];
    let mut mark = |range: RegRange| {
        if range.file == RegFile::Scalar {
            for sgpr in range.first..(range.first + range.count.max(1)).min(SGPR_LIMIT) {
                used[usize::from(sgpr)] = true;
            }
        }
    };
    for inst in program.instructions() {
        if inst.has_flag(flag::RELATIVE) {
            return None;
        }
        inst.each_use(true, &mut mark);
        inst.each_def(true, &mut mark);
        // Operands as encoded too, whatever the instruction does with them.
        let mut fields = inst.fields;
        for operand in operands(&mut fields) {
            if let Operand::Sgpr(sgpr) = *operand {
                mark(RegRange { file: RegFile::Scalar, first: u16::from(sgpr), count: 2 });
            }
        }
    }
    Some(used.map(|used| !used))
}

/// The highest `count` unused SGPRs in a row from an even one, which are then taken.
fn take(unused: &mut [bool; SGPR_LIMIT as usize], count: u8) -> Option<u8> {
    let count = usize::from(count);
    let last = (SGPR_LIMIT as usize).checked_sub(count)?;
    let first = (0..=last).rev().filter(|first| first % 2 == 0).find(|&first| unused[first..first + count].iter().all(|&free| free))?;
    unused[first..first + count].fill(false);
    Some(first as u8)
}

/// Gives every site of `sites`, which have one shape, the block of SGPRs in which it differs
/// from the others. False if the names that differ do not make such a block at every site: one
/// of at most [`STAGE_SGPRS`], which the sequence does not write, placed alike in each, and
/// which renaming the operands moves as a whole.
fn parameters(program: &LoweredProgram, sites: &mut [Site]) -> bool {
    let names = sites[0].names.len();
    if sites.iter().any(|site| site.names.len() != names) {
        return false;
    }
    let differs: Vec<bool> = (0..names).map(|index| sites.iter().any(|site| site.names[index] != sites[0].names[index])).collect();
    if !differs.contains(&true) {
        return true;
    }
    let mut places: Option<Vec<u8>> = None;
    for site in sites.iter_mut() {
        let differing = || site.names.iter().zip(&differs).filter(|(_, &differs)| differs).map(|(&name, _)| name);
        let (Some(low), Some(high)) = (differing().min(), differing().max()) else { return false };
        let block = Block { first: low & !1, count: (high | 1) - (low & !1) + 1 };
        let inside = |sgpr: u8| (block.first..block.first + block.count).contains(&sgpr);
        let written = (block.first..block.first + block.count).any(|sgpr| site.written & (1 << sgpr) != 0);
        // A name every site shares stays what it is, so it cannot lie in the block.
        let shared = site.names.iter().zip(&differs).any(|(&name, &differs)| !differs && inside(name));
        if written || shared || block.count > STAGE_SGPRS {
            return false;
        }
        let place: Vec<u8> = differing().map(|name| name - block.first).collect();
        if places.get_or_insert_with(|| place.clone()) != &place {
            return false;
        }
        let placed = Block { first: PARAMETER, count: block.count };
        let region = &program.blocks[site.block].instructions[site.start..site.end];
        let moves = region.iter().all(|inst| {
            let moved = touched(&renamed(inst, block, PARAMETER), placed, PARAMETER);
            touched(inst, block, PARAMETER).is_some_and(|expected| moved == Some(expected))
        });
        if !moves {
            return false;
        }
        site.parameter = Some(block);
    }
    sites.iter().all(|site| site.parameter.map(|block| block.count) == sites[0].parameter.map(|block| block.count))
}

/// The sites of `sites` that get a copy to share, by shape, in the order the program has them
/// (equal programs get equal code). `hot` sequences keep to copies of their own SGPRs where
/// two sites read the same, and go through the stage only where no other does; rare paths all
/// go through it, for one copy. Without a `stage` only sites that read the same SGPRs share.
fn groups(program: &LoweredProgram, sites: Vec<Site>, hot: bool, stage: bool) -> Vec<Group> {
    let mut by_shape: HashMap<Vec<Shape>, Vec<Site>> = HashMap::new();
    let mut order: Vec<Vec<Shape>> = Vec::new();
    for mut site in sites {
        let key = std::mem::take(&mut site.shape);
        if !by_shape.contains_key(&key) {
            order.push(key.clone());
        }
        by_shape.entry(key).or_default().push(site);
    }
    let mut groups = Vec::new();
    for shape in order {
        let Some(mut sites) = by_shape.remove(&shape) else { continue };
        let hot_len = shape.iter().filter(|shape| shape.flags & flag::COLD == 0).count();
        let mut split: Vec<Group> = Vec::new();
        if !parameters(program, &mut sites) {
            // Only the sites that read the very same SGPRs can share.
            let mut same: Vec<Group> = Vec::new();
            for mut site in sites {
                site.parameter = None;
                match same.iter_mut().find(|group| group.sites[0].names == site.names) {
                    Some(group) => group.sites.push(site),
                    None => same.push(Group { sites: vec![site], staged: false }),
                }
            }
            split.extend(same);
        } else if sites.iter().all(|site| site.parameter == sites[0].parameter) {
            split.push(Group { sites, staged: false });
        } else if hot || !stage {
            // By block: a copy for each block two sites read, the stage for the rest.
            let mut blocks: Vec<Group> = Vec::new();
            for site in sites {
                match blocks.iter_mut().find(|group| group.sites[0].parameter == site.parameter) {
                    Some(group) => group.sites.push(site),
                    None => blocks.push(Group { sites: vec![site], staged: false }),
                }
            }
            let mut rest = Vec::new();
            for group in blocks {
                if group.sites.len() >= 2 {
                    split.push(group);
                } else {
                    rest.extend(group.sites);
                }
            }
            if !rest.is_empty() && stage {
                split.push(Group { sites: rest, staged: true });
            }
        } else {
            split.push(Group { sites, staged: true });
        }
        for mut group in split {
            let enough = !hot || hot_len >= if group.staged { MIN_STAGED } else { MIN_HOT };
            if group.sites.len() >= 2 && enough && group.saved() > 0 {
                group.sites[0].shape = shape.clone();
                groups.push(group);
            }
        }
    }
    groups
}

/// Replaces the equal marked sequences of `program` by calls of one copy each.
pub fn run(program: &mut LoweredProgram, policy: Outline) -> Outlined {
    let mut done = Outlined::default();
    if policy == Outline::Off || !program.target.is_gfx11_plus() {
        return done;
    }
    let taken = |label: u32| (ROUTINE_LABEL_BASE..ROUTINE_LABEL_END).contains(&label);
    if program.blocks.iter().any(|block| taken(block.guest_pc)) || program.instructions().any(|inst| taken(inst.pc)) {
        return done;
    }
    let host = |family: F, opcode: u16| {
        let info = opcodes::lookup(family, opcode)?;
        match info.translate(program.target) {
            Xlat::Op(op) => Some((op, info.flags)),
            _ => None,
        }
    };
    let (Some((call, call_flags)), Some((ret, ret_flags)), Some((end, end_flags)), Some(mov32), Some(mov64)) = (
        host(F::Sopk, SOPK_CALL_B64),
        host(F::Sop1, SOP1_SETPC_B64),
        host(F::Sopp, SOPP_ENDPGM),
        host(F::Sop1, SOP1_MOV_B32),
        host(F::Sop1, SOP1_MOV_B64),
    ) else {
        return done;
    };
    let Some(mut unused) = unused_sgprs(program) else {
        return done;
    };
    let Some(link) = take(&mut unused, 2) else {
        return done;
    };
    let link = Operand::Sgpr(link);
    let stage = take(&mut unused, STAGE_SGPRS);
    let finder = Finder::new(program);
    let hot = match policy {
        Outline::All => groups(program, finder.sites(flag::FOLD), true, stage.is_some()),
        _ => Vec::new(),
    };
    let cold: Vec<Site> = finder
        .sites(flag::COLD)
        .into_iter()
        .filter(|site| !hot.iter().flat_map(|group| &group.sites).any(|shared| site.within(shared)))
        .collect();
    let chosen: Vec<Group> = hot.into_iter().chain(groups(program, cold, false, stage.is_some())).collect();
    if chosen.is_empty() {
        return done;
    }
    // The first label is the guard's, the block that keeps the program from falling into them.
    let mut next_label = ROUTINE_LABEL_BASE + 1;
    let mut routines: Vec<LoweredBlock> = Vec::new();
    // What replaces each site, once every copy is taken: (block, start, end, instructions).
    let mut calls: Vec<(usize, usize, usize, Vec<Instruction>)> = Vec::new();
    for group in &chosen {
        let (first, shape) = (&group.sites[0], &group.sites[0].shape);
        let labels = shape.len() as u32 + 2;
        if next_label + labels > ROUTINE_LABEL_END {
            break;
        }
        let (entry, exit) = (next_label, next_label + labels - 1);
        let inside = |index: u32| entry + 1 + index;
        next_label += labels;
        let staged = stage.filter(|_| group.staged).zip(first.parameter);
        let source = &program.blocks[first.block].instructions[first.start..first.end];
        let mut body: Vec<Instruction> = Vec::with_capacity(source.len() + 1);
        for (index, (inst, shape)) in source.iter().zip(shape).enumerate() {
            let mut inst = match staged {
                Some((stage, block)) => renamed(inst, block, stage),
                None => inst.clone(),
            };
            if shape.label {
                inst.pc = inside(index as u32);
            }
            inst.branch_target = match shape.target {
                Target::None => None,
                Target::Inside(index) => Some(inside(index)),
                Target::Exit => Some(exit),
            };
            body.push(inst);
        }
        let origin = source.iter().find(|inst| !is_label(inst.pc)).unwrap_or(&source[0]).clone();
        let mut back = derive(&origin, F::Sop1, ret, ret_flags | flag::SUBROUTINE, Fields::Sop1 { sdst: Operand::Raw(0), src0: link });
        back.pc = exit;
        body.push(back);
        routines.push(LoweredBlock { guest_pc: entry, instructions: body, routine: Some(entry), ..LoweredBlock::default() });
        for site in &group.sites {
            let region = &program.blocks[site.block].instructions[site.start..site.end];
            let mut origin = region.iter().find(|inst| !is_label(inst.pc)).unwrap_or(&region[0]).clone();
            if is_label(origin.pc) {
                origin.pc = 0;
            }
            let mut replacement = Vec::new();
            if let (Some((stage, _)), Some(block)) = (staged, site.parameter) {
                let pairs = block.first % 2 == 0 && block.count % 2 == 0;
                let ((op, flags), step) = if pairs { (mov64, 2) } else { (mov32, 1) };
                for offset in (0..block.count).step_by(step) {
                    let fields = Fields::Sop1 { sdst: Operand::Sgpr(stage + offset), src0: Operand::Sgpr(block.first + offset) };
                    replacement.push(derive(&origin, F::Sop1, op, flags, fields));
                }
                done.staged += 1;
            }
            let flags = call_flags | flag::JUMP | flag::SUBROUTINE;
            let mut jump = derive(&origin, F::Sopk, call, flags, Fields::Sopk { sdst: link, simm16: 0, imm32: None });
            jump.branch_target = Some(entry);
            replacement.push(jump);
            calls.push((site.block, site.start, site.end, replacement));
            done.calls += 1;
        }
        done.routines += 1;
        done.saved += group.saved() as usize;
    }
    // Later sites of a block first: the earlier ones keep their places.
    calls.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
    for (block, start, end, replacement) in calls {
        program.blocks[block].instructions.splice(start..end, replacement);
    }
    if routines.is_empty() {
        return done;
    }
    // The copies go after the program's own blocks, before the stubs; nothing falls into them.
    let at = program.blocks.iter().position(|block| block.guest_pc == DISPATCH_LABEL).unwrap_or(program.blocks.len());
    let before = program.blocks[..at].iter().rev().find_map(|block| block.instructions.last());
    if before.is_none_or(|last| last.falls_through() || last.is_host_call()) {
        let origin = before.unwrap_or(&routines[0].instructions[0]);
        let mut stop = derive(origin, F::Sopp, end, end_flags, Fields::Sopp { simm16: 0 });
        if is_label(stop.pc) {
            stop.pc = 0;
        }
        let guard = LoweredBlock { guest_pc: ROUTINE_LABEL_BASE, instructions: vec![stop], ..LoweredBlock::default() };
        routines.insert(0, guard);
    }
    program.blocks.splice(at..at, routines);
    done
}
