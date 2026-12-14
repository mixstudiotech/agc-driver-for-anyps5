//! Descriptors converted once, where the program loads them, instead of at every use (D124).
//!
//! [`super::descriptors`] converts a guest V#, T# or S# where an instruction uses it, with a
//! cache that lasts one block and holds one descriptor of each kind: a program that loads its
//! descriptors once and uses them in many blocks, alternately or in a loop, converts them again
//! at almost every use. Here a descriptor is converted where it enters the registers instead:
//! after the scalar load that reads it, once the program has waited for the load, or in the
//! prologue for one the wave starts with in user SGPRs. The conversion overwrites the registers
//! with the host form, which the uses then read as it is.
//!
//! That is only right while nothing else reads those registers. Reaching definitions over the
//! SGPRs tie each load to the instructions its value can reach. A load converts a descriptor in
//! place when every instruction its value reaches reads the registers as that one descriptor,
//! and every load reaching those instructions loads all of it and converts it too. What reads
//! the guest form at a use keeps the conversion there: an image write, which reports the guest
//! T# after it ([`super::image_reports`]), a ray intersection, the LOD statistics of a pixel
//! shader's samples ([`super::mip_stats`]), and every data read. So does a 128-bit T#, whose
//! host form has eight dwords, and every descriptor of a program whose registers flow where the
//! analysis does not follow them (computed jumps, calls, relative SGPR indexing).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

use super::{derive, inline_scalar_literals, unsupported, waitcnt, Ctx};
use crate::ir::opcodes::{self, flag};
use crate::ir::{
    memops, Fields, Instruction, InstructionFamily as F, MemKind, Operand, RegFile, ResourceBinding,
    ResourceKind, ShaderIr, Smem,
};
use crate::CompileError;

/// SGPRs the analysis follows: s0 to s105.
const SGPRS: usize = crate::ir::SGPR_LIMIT as usize;
/// The pcs of the prologue's conversions, above any guest pc: the labels of a T# conversion
/// follow its pc.
const ENTRY_PC: u32 = 0x0100_0000;
const SOP1_MOV_B64: u16 = 0x04;
const SOPK_WAITCNT_LGKMCNT: u16 = 0x1a;
const SMEM_LOAD_DWORDX4: u16 = 0x02;
const SMEM_LOAD_DWORDX8: u16 = 0x03;
/// The wave's start, as the definition of every SGPR.
const ENTRY: usize = usize::MAX;
/// An SGPR defined more often than this keeps its descriptors converted where used.
const MAX_DEFS: usize = 63;
/// `s_load_dword` to `s_load_dwordx16`.
const SMEM_LOAD_LAST: u16 = 0x04;

/// A descriptor in SGPRs: its kind and first SGPR.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct Descriptor {
    pub kind: ResourceKind,
    pub first: u8,
}

impl Descriptor {
    pub fn dwords(self) -> u8 {
        if self.kind == ResourceKind::ImageDescriptor { 8 } else { 4 }
    }

    fn registers(self) -> Range<usize> {
        usize::from(self.first)..usize::from(self.first) + usize::from(self.dwords())
    }
}

/// Where a program's descriptors are converted in place, by guest pc.
#[derive(Clone, Debug, Default)]
pub struct InPlacePlan {
    /// Descriptors the wave starts with in user SGPRs, which the prologue converts.
    pub entry: Vec<Descriptor>,
    /// Scalar loads and the descriptors each converts once its data has arrived.
    pub loads: BTreeMap<u32, Vec<Descriptor>>,
    /// Uses that read a descriptor in its host form.
    pub uses: HashSet<(u32, Descriptor)>,
}

impl InPlacePlan {
    /// Whether the instruction at `pc` reads the descriptor at `first` in its host form.
    pub fn host_form(&self, pc: u32, kind: ResourceKind, first: u8) -> bool {
        self.uses.contains(&(pc, Descriptor { kind, first }))
    }
}

/// A guest T# read blocks conversion of all definitions reaching it, including
/// those shared with other image operations. Other live ranges remain eligible.
#[derive(Clone, Copy)]
pub(super) enum GuestImageReads {
    None,
    PixelLod,
    ExpandedMsaa4,
}

fn host_form_operands(inst: &Instruction, reads: GuestImageReads) -> [Option<Descriptor>; 2] {
    match &inst.fields {
        Fields::Mimg(m) => {
            let Some(info) = memops::image(inst.opcode) else { return [None, None] };
            if m.bvh8 || info.flags & (memops::img::BVH | memops::img::BVH8) != 0 {
                return [None, None];
            }
            let writes = m.kind != MemKind::Load || info.flags & (memops::img::STORE_OP | memops::img::ATOMIC_OP) != 0;
            let sampled = info.flags & memops::img::SAMPLER != 0 && info.flags & memops::img::GATHER == 0;
            let needs_guest = match reads {
                GuestImageReads::None => false,
                GuestImageReads::PixelLod => sampled,
                GuestImageReads::ExpandedMsaa4 => super::fmask::candidate(inst.opcode, m),
            };
            let image = (!writes && !m.r128 && !needs_guest)
                .then_some(Descriptor { kind: ResourceKind::ImageDescriptor, first: m.srsrc });
            let sampler = m.uses_sampler.then_some(Descriptor { kind: ResourceKind::SamplerDescriptor, first: m.ssamp });
            [image, sampler]
        }
        Fields::Mubuf(b) | Fields::Mtbuf(b) if b.kind != MemKind::Control => {
            [Some(Descriptor { kind: ResourceKind::BufferDescriptor, first: b.srsrc }), None]
        }
        _ => [None, None],
    }
}

/// The V# of an `s_buffer_load`, which the translation keeps as it is: it reads only fields the
/// conversion keeps, so it takes either form and needs neither.
fn either_form_operand(inst: &Instruction) -> Option<Descriptor> {
    match &inst.fields {
        Fields::Smem(s) if s.buffer && s.dwords > 0 && !inst.has_flag(flag::NO_SRC) => {
            Some(Descriptor { kind: ResourceKind::BufferDescriptor, first: s.sbase })
        }
        _ => None,
    }
}

/// Whether `inst` is a scalar load that loads all of `descriptor`.
fn loads_whole(inst: &Instruction, descriptor: Descriptor) -> bool {
    let Fields::Smem(s) = &inst.fields else { return false };
    let Operand::Sgpr(first) = s.sdata else { return false };
    let load = memops::smem(inst.opcode).is_some_and(|op| op.kind == MemKind::Load);
    let loaded = usize::from(first)..usize::from(first) + usize::from(s.dwords);
    load && s.dwords > 0
        && !inst.has_flag(flag::NO_SRC)
        && (s.buffer || inst.opcode <= SMEM_LOAD_LAST)
        && loaded.start <= descriptor.registers().start
        && descriptor.registers().end <= loaded.end
}

/// One instruction's read of a descriptor it could read in host form.
struct Use {
    pc: u32,
    descriptor: Descriptor,
    /// The definitions reaching it: the same for each of its SGPRs, sorted.
    defs: Vec<usize>,
    /// It reads the host form.
    host: bool,
}

/// Where the descriptors of `ir` can be converted in place. `user_sgprs`: the SGPRs the wave
/// starts with that hold user data; `preconverted`: descriptors the runtime converts.
pub fn plan(
    ir: &ShaderIr,
    wave64: bool,
    lod_statistics: bool,
    user_sgprs: u8,
    preconverted: &[ResourceBinding],
) -> InPlacePlan {
    let reads = if lod_statistics { GuestImageReads::PixelLod } else { GuestImageReads::None };
    plan_with_reads(ir, wave64, reads, user_sgprs, preconverted)
}

pub(super) fn plan_with_reads(
    ir: &ShaderIr,
    wave64: bool,
    reads: GuestImageReads,
    user_sgprs: u8,
    preconverted: &[ResourceBinding],
) -> InPlacePlan {
    let reachable: Vec<usize> = ir.blocks.iter().filter(|b| b.reachable).map(|b| b.id).collect();
    let instructions = || {
        reachable.iter().flat_map(|&b| ir.blocks[b].instructions())
    };
    if !crate::cfg::liveness::Liveness::follows(ir) {
        return InPlacePlan::default();
    }
    // At most one resource and one sampler. Both analysis passes can use
    // the fixed operand array without a temporary Vec per instruction.
    let operands = |inst: &Instruction| {
        host_form_operands(inst, reads).map(|operand| operand.filter(|d| {
            d.registers().end <= SGPRS && !preconverted.iter().any(|b| {
                b.kind == d.kind && b.base_sgpr == d.first && b.dword_count == d.dwords()
            })
        }))
    };

    // The SGPRs of the descriptors, each with an index into the dataflow's state.
    let mut track = [usize::MAX; SGPRS];
    let mut tracked = 0;
    for i in instructions() {
        for d in operands(&ir.instructions[i]).into_iter().flatten() {
            for r in d.registers() {
                if track[r] == usize::MAX {
                    track[r] = tracked;
                    tracked += 1;
                }
            }
        }
    }
    if tracked == 0 {
        return InPlacePlan::default();
    }
    let scalar_registers = |range: crate::ir::RegRange| {
        let end = usize::from(range.first + range.count).min(SGPRS);
        (range.file == RegFile::Scalar)
            .then(|| (usize::from(range.first)..end).filter(|&r| track[r] != usize::MAX))
            .into_iter()
            .flatten()
    };

    // Each tracked SGPR's definitions, by instruction index in program order: its state is a
    // mask with bit 0 for the entry and bit k + 1 for the k-th definition.
    let mut defs: Vec<Vec<usize>> = vec![Vec::new(); tracked];
    for i in instructions() {
        ir.instructions[i].each_def(wave64, |range| {
            for r in scalar_registers(range) {
                if defs[track[r]].last() != Some(&i) {
                    defs[track[r]].push(i);
                }
            }
        });
    }
    let bit = |t: usize, i: usize| match defs[t].binary_search(&i) {
        Ok(k) if k < MAX_DEFS => 1u64 << (k + 1),
        _ => 0,
    };
    let reached = |t: usize, mask: u64| -> Option<Vec<usize>> {
        if defs[t].len() > MAX_DEFS {
            return None;
        }
        let entry = (mask & 1 != 0).then_some(ENTRY);
        let mut found: Vec<usize> = defs[t]
            .iter()
            .enumerate()
            .filter(|&(k, _)| mask & (1 << (k + 1)) != 0)
            .map(|(_, &i)| i)
            .chain(entry)
            .collect();
        found.sort_unstable();
        Some(found)
    };

    // Reaching definitions at block boundaries.
    let blocks = ir.blocks.len();
    let mut last = vec![None; blocks * tracked];
    for &b in &reachable {
        for i in ir.blocks[b].instructions() {
            ir.instructions[i].each_def(wave64, |range| {
                for r in scalar_registers(range) {
                    last[b * tracked + track[r]] = Some(bit(track[r], i));
                }
            });
        }
    }
    let incoming = |out: &[u64], b: usize, t: usize| {
        let entry = u64::from(b == 0);
        ir.blocks[b]
            .predecessors
            .iter()
            .filter(|&&p| ir.blocks[p].reachable)
            .fold(entry, |mask, &p| mask | out[p * tracked + t])
    };
    let mut out = vec![0u64; blocks * tracked];
    loop {
        let mut changed = false;
        for &b in &reachable {
            for t in 0..tracked {
                let value = last[b * tracked + t].unwrap_or_else(|| incoming(&out, b, t));
                if out[b * tracked + t] != value {
                    out[b * tracked + t] = value;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Every read of a tracked SGPR: a descriptor read in host form ties its definitions to the
    // use; any other read rules out converting what reaches it.
    let mut uses: Vec<Use> = Vec::new();
    let mut blocked: HashSet<(usize, usize)> = HashSet::new();
    // Reads that take either form of a V#: the definitions reaching each of its SGPRs.
    let mut either: Vec<(Descriptor, Vec<(usize, usize)>)> = Vec::new();
    for &b in &reachable {
        let mut state: Vec<u64> = (0..tracked).map(|t| incoming(&out, b, t)).collect();
        for i in ir.blocks[b].instructions() {
            let inst = &ir.instructions[i];
            let candidates = operands(inst);
            let either_form = either_form_operand(inst);
            inst.each_use(wave64, |range| {
                let is = |d: &Descriptor| {
                    range.file == RegFile::Scalar
                        && range.first == u16::from(d.first)
                        && range.count == u16::from(d.dwords())
                };
                let descriptor = candidates.into_iter().flatten().find(is);
                let sets: Vec<(usize, Option<Vec<usize>>)> =
                    scalar_registers(range).map(|r| (r, reached(track[r], state[track[r]]))).collect();
                let mut block = |sets: &[(usize, Option<Vec<usize>>)]| {
                    for (r, found) in sets {
                        for &def in found.iter().flatten() {
                            blocked.insert((def, *r));
                        }
                    }
                };
                let Some(descriptor) = descriptor else {
                    match either_form.filter(is) {
                        Some(v) if sets.iter().all(|(_, found)| found.is_some()) => {
                            let pairs = sets.iter().flat_map(|(r, found)| found.iter().flatten().map(move |&def| (def, *r)));
                            either.push((v, pairs.collect()));
                        }
                        _ => block(&sets),
                    }
                    return;
                };
                let first = sets.first().and_then(|(_, found)| found.clone());
                let same = first.is_some() && sets.iter().all(|(_, found)| *found == first);
                let defs = first.unwrap_or_default();
                let whole = same
                    && defs.iter().all(|&def| match def {
                        ENTRY => descriptor.registers().end <= usize::from(user_sgprs),
                        def => loads_whole(&ir.instructions[def], descriptor),
                    });
                if !whole {
                    block(&sets);
                }
                uses.push(Use { pc: inst.pc, descriptor, defs, host: whole });
            });
            inst.each_def(wave64, |range| {
                for r in scalar_registers(range) {
                    state[track[r]] = bit(track[r], i);
                }
            });
        }
    }

    // The loads (or the entry) and the descriptors each would convert: ruled out when another
    // descriptor or a blocked read shares its SGPRs, or when a use it reaches cannot read the
    // host form; until nothing changes.
    let mut converts: HashMap<(usize, Descriptor), bool> = HashMap::new();
    for u in uses.iter().filter(|u| u.host) {
        for &def in &u.defs {
            converts.insert((def, u.descriptor), true);
        }
    }
    let mut claims: HashMap<(usize, usize), Descriptor> = HashMap::new();
    let mut ruled_out: Vec<(usize, Descriptor)> = Vec::new();
    for &(def, d) in converts.keys() {
        for r in d.registers() {
            match claims.insert((def, r), d) {
                Some(other) if other != d => ruled_out.extend([(def, d), (def, other)]),
                _ => {}
            }
        }
    }
    for &(def, r) in &blocked {
        if let Some(&d) = claims.get(&(def, r)) {
            ruled_out.push((def, d));
        }
    }
    // A read of either form is fine with the V# it reads converted, not with SGPRs of another.
    for (v, pairs) in &either {
        for &(def, r) in pairs {
            match claims.get(&(def, r)) {
                Some(&d) if d != *v => ruled_out.push((def, d)),
                _ => {}
            }
        }
    }
    for key in ruled_out {
        converts.insert(key, false);
    }
    loop {
        let mut changed = false;
        for u in uses.iter_mut().filter(|u| u.host) {
            if u.defs.iter().all(|&def| converts.get(&(def, u.descriptor)) == Some(&true)) {
                continue;
            }
            u.host = false;
            changed = true;
            for &def in &u.defs {
                for r in u.descriptor.registers() {
                    if let Some(&d) = claims.get(&(def, r)) {
                        converts.insert((def, d), false);
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    keep_what_converts_less(ir, wave64, &uses, &mut converts);
    for u in uses.iter_mut().filter(|u| u.host) {
        u.host = u.defs.iter().all(|&def| converts.get(&(def, u.descriptor)) == Some(&true));
    }

    let mut plan = InPlacePlan::default();
    for ((def, d), _) in converts.into_iter().filter(|&(_, yes)| yes) {
        match def {
            ENTRY => plan.entry.push(d),
            def => plan.loads.entry(ir.instructions[def].pc).or_default().push(d),
        }
    }
    plan.entry.sort_unstable_by_key(|d| d.first);
    for list in plan.loads.values_mut() {
        list.sort_unstable_by_key(|d| d.first);
    }
    plan.uses = uses.iter().filter(|u| u.host).map(|u| (u.pc, u.descriptor)).collect();
    plan
}

/// Keeps descriptors converted in place only in groups (loads, and the uses they share) that then
/// convert less often than the conversion where used does, which keeps one descriptor of each
/// kind per block: each conversion in place also copies its result back. A conversion counts 8
/// times for every loop around it (a backward branch and its target).
fn keep_what_converts_less(
    ir: &ShaderIr,
    wave64: bool,
    uses: &[Use],
    converts: &mut HashMap<(usize, Descriptor), bool>,
) {
    let kept: Vec<(usize, Descriptor)> =
        converts.iter().filter(|&(_, &yes)| yes).map(|(&key, _)| key).collect();
    if kept.is_empty() {
        return;
    }
    let index: HashMap<(usize, Descriptor), usize> =
        kept.iter().enumerate().map(|(i, &key)| (key, i)).collect();
    let mut group: Vec<usize> = (0..kept.len()).collect();
    fn root(group: &mut [usize], mut i: usize) -> usize {
        while group[i] != i {
            group[i] = group[group[i]];
            i = group[i];
        }
        i
    }
    let host = || uses.iter().filter(|u| u.host);
    for u in host() {
        let mut ids = u.defs.iter().filter_map(|&def| index.get(&(def, u.descriptor)).copied());
        if let Some(first) = ids.next() {
            for other in ids {
                let (a, b) = (root(&mut group, first), root(&mut group, other));
                group[a] = b;
            }
        }
    }
    let loops: Vec<(u32, u32)> = ir
        .instructions
        .iter()
        .filter_map(|inst| inst.branch_target.filter(|&to| to <= inst.pc).map(|to| (to, inst.pc)))
        .collect();
    let weight = |pc: u32| {
        let depth = loops.iter().filter(|&&(start, end)| start <= pc && pc <= end).count();
        8u64.pow(depth.min(4) as u32)
    };
    let where_used = converted_where_used(ir, wave64);
    let (mut before, mut after) = (vec![0u64; kept.len()], vec![0u64; kept.len()]);
    for u in host() {
        let first = u.defs.first().and_then(|&def| index.get(&(def, u.descriptor)));
        if let (Some(&i), true) = (first, where_used.contains(&(u.pc, u.descriptor))) {
            before[root(&mut group, i)] += weight(u.pc);
        }
    }
    for (i, &(def, _)) in kept.iter().enumerate() {
        let r = root(&mut group, i);
        after[r] += if def == ENTRY { 1 } else { weight(ir.instructions[def].pc) };
    }
    for (i, &key) in kept.iter().enumerate() {
        let r = root(&mut group, i);
        if after[r] >= before[r] {
            converts.insert(key, false);
        }
    }
}

/// The uses the conversion where used converts: with one descriptor of each kind per block, a
/// use converts unless the last one of its kind was the same and its SGPRs were not written since
/// ([`super::descriptors::DescriptorCache`]).
fn converted_where_used(ir: &ShaderIr, wave64: bool) -> HashSet<(u32, Descriptor)> {
    let kind_slot = |kind: ResourceKind| match kind {
        ResourceKind::ImageDescriptor => 0,
        ResourceKind::BufferDescriptor => 1,
        _ => 2,
    };
    let mut converted = HashSet::new();
    for block in ir.blocks.iter().filter(|b| b.reachable) {
        let mut slots: [Option<Descriptor>; 3] = [None; 3];
        for inst in &ir.instructions[block.instructions()] {
            inst.each_def(wave64, |range| {
                if range.file != RegFile::Scalar {
                    return;
                }
                let written = usize::from(range.first)..usize::from(range.first + range.count.max(1));
                for slot in &mut slots {
                    if slot.is_some_and(|d| d.registers().start < written.end && written.start < d.registers().end) {
                        *slot = None;
                    }
                }
            });
            let operands: Vec<Descriptor> = match &inst.fields {
                Fields::Mimg(m) => {
                    let bvh = m.bvh8
                        || memops::image(inst.opcode)
                            .is_some_and(|info| info.flags & (memops::img::BVH | memops::img::BVH8) != 0);
                    let image = Descriptor { kind: ResourceKind::ImageDescriptor, first: m.srsrc };
                    let sampler = Descriptor { kind: ResourceKind::SamplerDescriptor, first: m.ssamp };
                    match (bvh, m.uses_sampler) {
                        (true, _) => Vec::new(),
                        (false, true) => vec![image, sampler],
                        (false, false) => vec![image],
                    }
                }
                Fields::Mubuf(b) | Fields::Mtbuf(b) if b.kind != MemKind::Control => {
                    vec![Descriptor { kind: ResourceKind::BufferDescriptor, first: b.srsrc }]
                }
                _ => Vec::new(),
            };
            for d in operands {
                let slot = &mut slots[kind_slot(d.kind)];
                if *slot != Some(d) {
                    *slot = Some(d);
                    converted.insert((inst.pc, d));
                }
            }
        }
    }
    converted
}

/// Whether the guest instruction waits until no scalar load is outstanding.
fn waits_for_scalar_loads(inst: &Instruction) -> bool {
    match (inst.family, &inst.fields) {
        (F::Sopp, Fields::Sopp { simm16 }) if inst.opcode == opcodes::SOPP_WAITCNT => {
            waitcnt::decode_gfx10(*simm16).2 == 0
        }
        (F::Sopk, Fields::Sopk { sdst: Operand::Null, simm16, .. }) if inst.opcode == SOPK_WAITCNT_LGKMCNT => {
            simm16 & 0x3f == 0
        }
        _ => false,
    }
}

impl Ctx<'_> {
    /// Lowers a block's guest instructions. The descriptors a load converts in place wait in
    /// `in_place_pending` for the program's own wait for its scalar loads, and are converted
    /// earlier only when an instruction touches their SGPRs or the block ends. `live`: the
    /// scalar registers live before and after each instruction, where that is known.
    pub(super) fn lower_block(&mut self, instructions: &[Instruction], live: Option<&[(u128, u128)]>) -> Result<(), CompileError> {
        let plan = self.in_place;
        for (at, inst) in instructions.iter().enumerate() {
            let (before, after) = live.map_or((u128::MAX, u128::MAX), |live| live[at]);
            // The shader debugger's check stands before everything the instruction brings, so
            // that a wave stops with the registers as the guest left them.
            if let Some(plan) = self.debug_probe {
                self.debug_boundary(inst, plan)?;
            }
            // What stands before the instruction, and the instruction's own expansions.
            self.live = before;
            let inst = inline_scalar_literals(inst);
            if inst.has_flag(flag::END) {
                // The wave ends: nothing reads the registers any more.
                self.in_place_pending.clear();
            } else if inst.ends_block() || self.touches_pending(&inst) {
                self.convert_pending(&inst, true)?;
            }
            self.lower_guest(&inst)?;
            self.live = after;
            if waits_for_scalar_loads(&inst) {
                self.convert_pending(&inst, false)?;
            }
            if let Some(list) = plan.loads.get(&inst.pc) {
                // Each T# conversion's labels follow its pc: the load's second dword and the one
                // after it, which no other instruction starts at (scalar loads are two dwords).
                let mut images = 0;
                for &descriptor in list {
                    let mut origin = inst.clone().into_owned();
                    origin.pc = inst.pc + 4 + images;
                    images += u32::from(descriptor.kind == ResourceKind::ImageDescriptor);
                    self.in_place_pending.push((origin, descriptor));
                }
            }
        }
        match instructions.last() {
            Some(last) => self.convert_pending(last, true),
            None => Ok(()),
        }
    }

    /// The prologue's part: the descriptors the wave starts with in user SGPRs.
    pub(super) fn convert_entry_descriptors(&mut self, first: &Instruction) -> Result<(), CompileError> {
        let plan = self.in_place;
        for (k, &descriptor) in plan.entry.iter().enumerate() {
            // A load of the descriptor stands for the wave's start: spilled blocks keep clear of
            // what it defines.
            let dwords = descriptor.dwords();
            let load = Fields::Smem(Smem {
                sdata: Operand::Sgpr(descriptor.first),
                sbase: 0,
                offset: 0,
                soffset: Operand::Null,
                glc: false,
                dlc: false,
                dwords,
                buffer: false,
            });
            let opcode = if dwords == 8 { SMEM_LOAD_DWORDX8 } else { SMEM_LOAD_DWORDX4 };
            let mut origin = derive(first, F::Smem, opcode, 0, load);
            origin.pc = ENTRY_PC + 4 * k as u32;
            self.convert_in_place(&origin, descriptor)?;
        }
        Ok(())
    }

    fn touches_pending(&self, inst: &Instruction) -> bool {
        if self.in_place_pending.is_empty() {
            return false;
        }
        let mut touches = false;
        let mut check = |range: crate::ir::RegRange| {
            touches |= range.file == RegFile::Scalar
                && self.in_place_pending.iter().any(|(_, d)| {
                    let r = d.registers();
                    usize::from(range.first) < r.end && r.start < usize::from(range.first + range.count.max(1))
                });
        };
        inst.each_use(self.wave64, &mut check);
        inst.each_def(self.wave64, &mut check);
        touches
    }

    /// Converts the waiting descriptors, after a wait for the loads unless the program has
    /// just waited for them.
    fn convert_pending(&mut self, at: &Instruction, wait: bool) -> Result<(), CompileError> {
        if self.in_place_pending.is_empty() {
            return Ok(());
        }
        if wait {
            let simm16 = waitcnt::encode_gfx10(waitcnt::GFX10_VMCNT_MAX, waitcnt::GFX10_EXPCNT_MAX, 0);
            self.lower_gfx1013(at, F::Sopp, opcodes::SOPP_WAITCNT, Fields::Sopp { simm16 })?;
        }
        for (origin, descriptor) in std::mem::take(&mut self.in_place_pending) {
            self.convert_in_place(&origin, descriptor)?;
        }
        Ok(())
    }

    /// Converts the descriptor where the use conversion would ([`super::descriptors`]: its slot,
    /// or a spilled block that keeps clear of the descriptor, since `origin` defines it), then
    /// copies the host form over the guest's.
    fn convert_in_place(&mut self, origin: &Instruction, descriptor: Descriptor) -> Result<(), CompileError> {
        let (kind, first) = (descriptor.kind, descriptor.first);
        self.descriptor_cache.forget(kind);
        let converted = match kind {
            ResourceKind::ImageDescriptor => self.converted_tsharp(origin, first, false)?,
            ResourceKind::BufferDescriptor => self.converted_vsharp(origin, first)?,
            ResourceKind::SamplerDescriptor => self.converted_ssharp(origin, first)?,
            ResourceKind::ScalarMemoryPair => {
                return Err(unsupported(origin, self.target, "not a descriptor"));
            }
        };
        for k in (0..descriptor.dwords()).step_by(2) {
            let pair = Fields::Sop1 { sdst: Operand::Sgpr(first + k), src0: Operand::Sgpr(converted + k) };
            self.lower_gfx1013(origin, F::Sop1, SOP1_MOV_B64, pair)?;
        }
        // The slot holds the conversion of what the registers no longer hold.
        self.descriptor_cache.forget(kind);
        self.restore_spills(origin)
    }
}
