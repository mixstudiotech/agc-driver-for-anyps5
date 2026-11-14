//! What translation adds to a title's programs, from a directory of translated programs
//! (`APS5_AGC_SHADER_DUMP`): guest and host instructions by class, the guest's SDWA, DPP and
//! packed instructions (gfx11 has no SDWA), VGPRs and scratch. With `--work FILE`, an
//! agc-player `--programs` listing of a frame from the same run, the frame's dispatches are
//! weighed by their waves, per program and per marker path. Prints numbers, never code.

use shader::decode::host::HostDecoder;
use shader::decode::Decoder;
use shader::ir::{Fields, FlatSegment, Instruction, InstructionFamily as F, MemKind, VopExt};
use shader::regalloc::decode_vgpr_blocks;
use shader::{ShaderStage, TargetIsa};
use std::collections::HashMap;
use std::error::Error;
use std::path::Path;

/// Rows of the per-program and per-path tables.
const ROWS: usize = 40;

/// Instruction counts by class.
#[derive(Clone, Copy, Debug, Default)]
struct Mix {
    total: u64,
    salu: u64,
    branch: u64,
    wait: u64,
    smem: u64,
    valu: u64,
    sdwa: u64,
    dpp: u64,
    packed: u64,
    load: u64,
    store: u64,
    atomic: u64,
    sample: u64,
    scratch: u64,
    lds: u64,
    export: u64,
}

impl Mix {
    fn of(instructions: &[Instruction]) -> Self {
        let mut mix = Self::default();
        for instruction in instructions {
            mix.add(instruction);
        }
        mix
    }

    fn memory(&mut self, kind: MemKind) {
        match kind {
            MemKind::Load => self.load += 1,
            MemKind::Store => self.store += 1,
            MemKind::Atomic => self.atomic += 1,
            MemKind::Control => {}
        }
    }

    fn add(&mut self, inst: &Instruction) {
        self.total += 1;
        match (&inst.fields, inst.family) {
            (_, F::Sopp | F::Sopk) if inst.mnemonic().contains("waitcnt") => self.wait += 1,
            (_, F::Sopp) if inst.branch_target.is_some() => self.branch += 1,
            (_, F::Sop1 | F::Sop2 | F::Sopk | F::Sopc | F::Sopp) => self.salu += 1,
            (_, F::Smem) => self.smem += 1,
            (Fields::Vop1 { ext, .. } | Fields::Vop2 { ext, .. } | Fields::Vopc { ext, .. }, _) => {
                self.valu += 1;
                match ext {
                    VopExt::Sdwa(_) => self.sdwa += 1,
                    VopExt::Dpp16(_) | VopExt::Dpp8 { .. } => self.dpp += 1,
                    VopExt::None => {}
                }
            }
            (_, F::Vop3) => self.valu += 1,
            (_, F::Vop3p) => {
                self.valu += 1;
                self.packed += 1;
            }
            (Fields::Mubuf(buffer) | Fields::Mtbuf(buffer), _) => self.memory(buffer.kind),
            (Fields::Flat(flat), _) if flat.segment == FlatSegment::Scratch => self.scratch += 1,
            (Fields::Flat(flat), _) => self.memory(flat.kind),
            (Fields::Mimg(image), _) if image.uses_sampler => self.sample += 1,
            (Fields::Mimg(image), _) => self.memory(image.kind),
            (_, F::Ds) => self.lds += 1,
            (_, F::Exp) => self.export += 1,
            _ => {}
        }
    }

    fn vmem(&self) -> u64 {
        self.load + self.store + self.atomic + self.sample
    }

    fn scaled(&self, by: u64) -> Self {
        let s = |value: u64| value * by;
        Self {
            total: s(self.total), salu: s(self.salu), branch: s(self.branch), wait: s(self.wait), smem: s(self.smem), valu: s(self.valu),
            sdwa: s(self.sdwa), dpp: s(self.dpp), packed: s(self.packed), load: s(self.load), store: s(self.store), atomic: s(self.atomic),
            sample: s(self.sample), scratch: s(self.scratch), lds: s(self.lds), export: s(self.export),
        }
    }

    fn plus(&mut self, other: &Self) {
        let fields = [
            (&mut self.total, other.total), (&mut self.salu, other.salu), (&mut self.branch, other.branch), (&mut self.wait, other.wait),
            (&mut self.smem, other.smem), (&mut self.valu, other.valu), (&mut self.sdwa, other.sdwa), (&mut self.dpp, other.dpp),
            (&mut self.packed, other.packed), (&mut self.load, other.load), (&mut self.store, other.store), (&mut self.atomic, other.atomic),
            (&mut self.sample, other.sample), (&mut self.scratch, other.scratch), (&mut self.lds, other.lds), (&mut self.export, other.export),
        ];
        for (field, value) in fields {
            *field += value;
        }
    }
}

/// What lies inside loops (between a backward branch and its target): instructions, memory
/// operations, and scalar instructions; loops run their bodies many times, so these dominate.
#[derive(Clone, Copy, Debug, Default)]
struct Loops {
    count: u64,
    total: u64,
    vmem: u64,
    salu: u64,
    /// Descriptor uses inside loops by kind (T#, V#, S#): uses, the most distinct sources one
    /// loop uses, and uses whose source registers the loop itself writes.
    uses: [u64; 3],
    distinct: [u64; 3],
    varying: [u64; 3],
}

/// The descriptor sources an instruction uses: (kind 0 T#, 1 V#, 2 S#; first SGPR; dwords).
fn descriptor_sources(inst: &Instruction) -> Vec<(usize, u8, u8)> {
    match &inst.fields {
        Fields::Mimg(image) => {
            let mut sources = vec![(0, image.srsrc, if image.r128 { 4 } else { 8 })];
            if image.uses_sampler {
                sources.push((2, image.ssamp, 4));
            }
            sources
        }
        Fields::Mubuf(buffer) | Fields::Mtbuf(buffer) => vec![(1, buffer.srsrc, 4)],
        Fields::Smem(smem) if smem.buffer => vec![(1, smem.sbase, 4)],
        _ => Vec::new(),
    }
}

impl Loops {
    fn of(instructions: &[Instruction]) -> Self {
        let mut ranges: Vec<(u32, u32)> = instructions
            .iter()
            .filter_map(|inst| inst.branch_target.filter(|&target| target <= inst.pc).map(|target| (target, inst.pc)))
            .collect();
        ranges.sort_unstable();
        let mut loops = Self { count: ranges.len() as u64, ..Self::default() };
        for inst in instructions {
            if ranges.iter().any(|&(start, end)| inst.pc >= start && inst.pc <= end) {
                let mut mix = Mix::default();
                mix.add(inst);
                loops.total += 1;
                loops.vmem += mix.vmem();
                loops.salu += mix.salu + mix.smem + mix.wait;
            }
        }
        // Per loop: the distinct sources of each kind, and uses of sources the loop writes.
        for &(start, end) in &ranges {
            let body: Vec<&Instruction> = instructions.iter().filter(|inst| inst.pc >= start && inst.pc <= end).collect();
            let mut written = [false; 128];
            for inst in &body {
                inst.each_def(true, |range| {
                    if range.file == shader::ir::RegFile::Scalar {
                        for register in range.first..range.first + range.count {
                            if let Some(slot) = written.get_mut(register as usize) {
                                *slot = true;
                            }
                        }
                    }
                });
            }
            let mut distinct: [Vec<u8>; 3] = Default::default();
            for inst in &body {
                for (kind, first, dwords) in descriptor_sources(inst) {
                    loops.uses[kind] += 1;
                    if !distinct[kind].contains(&first) {
                        distinct[kind].push(first);
                    }
                    if (first..first + dwords).any(|register| written.get(register as usize).copied().unwrap_or(true)) {
                        loops.varying[kind] += 1;
                    }
                }
            }
            for kind in 0..3 {
                loops.distinct[kind] = loops.distinct[kind].max(distinct[kind].len() as u64);
            }
        }
        loops
    }
}

/// Descriptor conversions a program runs (static counts, by kind: T#, V#, S#): where used, as
/// the translation converts them, with a cache of one descriptor of each kind per block; and
/// with the descriptors [`shader::lowering::in_place`] finds converted once where loaded.
#[derive(Clone, Copy, Debug, Default)]
struct Conversions {
    where_used: [u64; 3],
    in_place: [u64; 3],
    /// Of those, inside loops.
    loop_where_used: [u64; 3],
    loop_in_place: [u64; 3],
    /// Uses (any converted descriptor read), the uses the plan gives the host form, and the
    /// loads and entry descriptors it converts.
    uses: [u64; 3],
    host: [u64; 3],
    defs: [u64; 3],
}

impl Conversions {
    fn of(ir: &shader::ShaderIr, wave64: bool, plan: &shader::lowering::in_place::InPlacePlan) -> Self {
        use shader::ResourceKind as K;
        let loops: Vec<(u32, u32)> = ir.instructions.iter()
            .filter_map(|inst| inst.branch_target.filter(|&target| target <= inst.pc).map(|target| (target, inst.pc)))
            .collect();
        let in_loop = |pc: u32| loops.iter().any(|&(start, end)| pc >= start && pc <= end);
        let kind_index = |kind: K| match kind { K::ImageDescriptor => 0, K::BufferDescriptor => 1, _ => 2 };
        let mut counts = Self::default();
        for block in ir.blocks.iter().filter(|block| block.reachable) {
            let (mut now, mut after): ([Option<u8>; 3], [Option<u8>; 3]) = Default::default();
            for inst in &ir.instructions[block.instructions()] {
                inst.each_def(wave64, |range| {
                    if range.file != shader::ir::RegFile::Scalar {
                        return;
                    }
                    for cache in [&mut now, &mut after] {
                        for (k, slot) in cache.iter_mut().enumerate() {
                            let dwords = if k == 0 { 8 } else { 4 };
                            if slot.is_some_and(|first| u16::from(first) < range.first + range.count && range.first < u16::from(first) + dwords) {
                                *slot = None;
                            }
                        }
                    }
                });
                // What the translation converts where used: no BVH T#, no `s_buffer_load` V#.
                let converted: Vec<(K, u8)> = match &inst.fields {
                    Fields::Mimg(image) => {
                        let bvh = shader::ir::memops::image(inst.opcode).is_some_and(|info| info.flags & shader::ir::memops::img::BVH != 0) || image.bvh8;
                        let mut list = Vec::new();
                        if !bvh {
                            list.push((K::ImageDescriptor, image.srsrc));
                            if image.uses_sampler {
                                list.push((K::SamplerDescriptor, image.ssamp));
                            }
                        }
                        list
                    }
                    Fields::Mubuf(buffer) | Fields::Mtbuf(buffer) if buffer.kind != MemKind::Control => vec![(K::BufferDescriptor, buffer.srsrc)],
                    _ => Vec::new(),
                };
                let looped = in_loop(inst.pc);
                for (kind, first) in converted {
                    let k = kind_index(kind);
                    counts.uses[k] += 1;
                    counts.host[k] += u64::from(plan.host_form(inst.pc, kind, first));
                    if now[k] != Some(first) {
                        now[k] = Some(first);
                        counts.where_used[k] += 1;
                        counts.loop_where_used[k] += u64::from(looped);
                    }
                    if !plan.host_form(inst.pc, kind, first) && after[k] != Some(first) {
                        after[k] = Some(first);
                        counts.in_place[k] += 1;
                        counts.loop_in_place[k] += u64::from(looped);
                    }
                }
            }
        }
        for descriptor in &plan.entry {
            counts.in_place[kind_index(descriptor.kind)] += 1;
            counts.defs[kind_index(descriptor.kind)] += 1;
        }
        for (&pc, list) in &plan.loads {
            for descriptor in list {
                let k = kind_index(descriptor.kind);
                counts.in_place[k] += 1;
                counts.defs[k] += 1;
                counts.loop_in_place[k] += u64::from(in_loop(pc));
            }
        }
        counts
    }

    fn scaled(&self, by: u64) -> Self {
        let s = |values: [u64; 3]| values.map(|value| value * by);
        Self {
            where_used: s(self.where_used), in_place: s(self.in_place), loop_where_used: s(self.loop_where_used), loop_in_place: s(self.loop_in_place),
            uses: s(self.uses), host: s(self.host), defs: s(self.defs),
        }
    }

    fn plus(&mut self, other: &Self) {
        for k in 0..3 {
            self.where_used[k] += other.where_used[k];
            self.in_place[k] += other.in_place[k];
            self.loop_where_used[k] += other.loop_where_used[k];
            self.loop_in_place[k] += other.loop_in_place[k];
            self.uses[k] += other.uses[k];
            self.host[k] += other.host[k];
            self.defs[k] += other.defs[k];
        }
    }

    fn summary(&self) -> String {
        let kinds = ["T#", "V#", "S#"];
        (0..3)
            .map(|k| format!(
                "{} {}->{} (loops {}->{}; uses {} host {} loads {})",
                kinds[k], self.where_used[k], self.in_place[k], self.loop_where_used[k], self.loop_in_place[k], self.uses[k], self.host[k], self.defs[k],
            ))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// A dumped program, decoded on both sides.
struct Program {
    stage: ShaderStage,
    wave_size: u64,
    guest_vgprs: u16,
    host_vgprs: u16,
    /// Bytes of scratch per lane the guest asked for, and whether the host program has scratch.
    guest_scratch: u32,
    host_scratch: bool,
    guest_mix: Mix,
    host_mix: Option<Mix>,
    guest_loops: Loops,
    host_loops: Option<Loops>,
    /// Instructions by mnemonic, guest and host.
    guest_names: HashMap<String, u64>,
    host_names: HashMap<String, u64>,
    /// None when the guest program did not analyze on its own (code it links is not dumped).
    conversions: Option<Conversions>,
    /// The translation as the lowering leaves it, by what its instructions belong to.
    paths: Option<Paths>,
    /// The same by what each instruction comes from ([`crate::causes`]).
    causes: Option<crate::causes::Causes>,
    /// Image instructions by opcode and `DIM`.
    images: Vec<((&'static str, u8), u64)>,
    /// With `AGC_REPLAY_SPILL_CHECK=1`: the SGPRs borrowed without a save ([`crate::spills`]).
    spills: Option<crate::spills::SpillCheck>,
}

/// Instructions of a lowered program: on the rarely run paths (a report's slow path, a mip
/// tail's slot), in the marked sequences that run every time (descriptor conversions, SGPR
/// saves, write reports), and the rest (the guest's own instructions and their expansions).
/// Without the rare paths this is what runs on a pass through the program, as far as counting
/// instructions once can tell; sharing sequences ([`shader::encode::outline`]) does not change
/// it but for a call and a return.
#[derive(Clone, Copy, Default)]
struct Paths {
    rare: u64,
    marked: u64,
    rest: u64,
}

impl Paths {
    fn of(program: &shader::lowering::LoweredProgram) -> Self {
        use shader::ir::opcodes::flag;
        let mut paths = Self::default();
        for inst in program.instructions() {
            if inst.has_flag(flag::COLD) {
                paths.rare += 1;
            } else if inst.has_flag(flag::FOLD) {
                paths.marked += 1;
            } else {
                paths.rest += 1;
            }
        }
        paths
    }

    fn scaled(&self, by: u64) -> Self {
        Self { rare: self.rare * by, marked: self.marked * by, rest: self.rest * by }
    }

    fn plus(&mut self, other: &Self) {
        self.rare += other.rare;
        self.marked += other.marked;
        self.rest += other.rest;
    }

    fn summary(&self, guest: u64) -> String {
        format!(
            "{} every time (x{}): {} the guest's and their expansions (x{}), {} in descriptor conversions, saves and write reports; {} more on rare paths",
            self.marked + self.rest, ratio(self.marked + self.rest, guest), self.rest, ratio(self.rest, guest), self.marked, self.rare,
        )
    }
}

fn names(instructions: &[Instruction]) -> HashMap<String, u64> {
    let mut names = HashMap::new();
    for inst in instructions {
        let sdwa = matches!(&inst.fields, Fields::Vop1 { ext: VopExt::Sdwa(_), .. } | Fields::Vop2 { ext: VopExt::Sdwa(_), .. } | Fields::Vopc { ext: VopExt::Sdwa(_), .. });
        let name = if sdwa { format!("{} (sdwa)", inst.mnemonic()) } else { inst.mnemonic() };
        *names.entry(name).or_default() += 1;
    }
    names
}

/// The token after `name` in a dump's metadata, up to a comma, space or line end.
fn field<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let start = text.find(name)? + name.len();
    let rest = &text[start..];
    let end = rest.find([',', '\n', ' ', ')']).unwrap_or(rest.len());
    Some(rest[..end].trim())
}

fn number(text: &str) -> Option<u64> {
    match text.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => text.parse().ok(),
    }
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect()
}

fn target(name: &str) -> Option<TargetIsa> {
    Some(match name {
        "Gfx103" => TargetIsa::Gfx103,
        "Gfx11" => TargetIsa::Gfx11,
        "Gfx115" => TargetIsa::Gfx115,
        _ => return None,
    })
}

/// Every program of the dump directory, by guest address, and how many did not decode.
fn programs(directory: &Path) -> Result<(HashMap<u64, Program>, usize), Box<dyn Error>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if path.extension().is_some_and(|extension| extension == "txt") {
            paths.push(path);
        }
    }
    // Every core translates: each worker takes the next program and keeps its own results.
    // `AGC_REPLAY_THREADS=1` for times that compare with one program after another.
    let threads = std::env::var("AGC_REPLAY_THREADS").ok().and_then(|threads| threads.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |cores| cores.get()))
        .clamp(1, paths.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let parts: Vec<std::io::Result<(HashMap<u64, Program>, usize, Timings)>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads).map(|_| scope.spawn(|| worker(&paths, &next))).collect();
        workers.into_iter().map(|worker| worker.join().expect("a translating thread panicked")).collect()
    });
    let (mut programs, mut failed, mut timings) = (HashMap::new(), 0, Timings::default());
    for part in parts {
        let (part, missed, times) = part?;
        programs.extend(part);
        failed += missed;
        timings.merge(&times);
    }
    timings.print(threads);
    Ok((programs, failed))
}

/// One thread's share of [`programs`]: the programs it took from `paths`, how many did not
/// decode, and what translating them took.
fn worker(paths: &[std::path::PathBuf], next: &std::sync::atomic::AtomicUsize) -> std::io::Result<(HashMap<u64, Program>, usize, Timings)> {
    let guest_decoder = Decoder::new();
    let mut hosts: HashMap<TargetIsa, HostDecoder> = HashMap::new();
    let mut programs = HashMap::new();
    let mut failed = 0;
    let mut timings = Timings::default();
    let fresh = std::env::var("AGC_REPLAY_FRESH").as_deref() == Ok("1");
    let check_spills = std::env::var("AGC_REPLAY_SPILL_CHECK").as_deref() == Ok("1");
    while let Some(path) = paths.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
        let text = std::fs::read_to_string(path)?;
        let Some(guest) = field(&text, "guest=").and_then(number) else { continue };
        let stage = match field(&text, "stage: ") {
            Some("Fragment") => ShaderStage::Fragment,
            Some("Vertex") => ShaderStage::Vertex,
            _ => ShaderStage::Compute,
        };
        let wave_size = field(&text, "wave_size: ").and_then(number).unwrap_or(64);
        let wave64 = wave_size == 64;
        let host_rsrc1 = field(&text, "rsrc1=").and_then(number).unwrap_or(0) as u32;
        let host_rsrc2 = field(&text, "rsrc2=").and_then(number).unwrap_or(0) as u32;
        let guest_rsrc1 = field(&text, "guest_rsrc1: ").and_then(number).unwrap_or(0) as u32;
        let guest_scratch = field(&text, "scratch_bytes_per_lane: ").and_then(number).unwrap_or(0) as u32;
        let guest_words = words(&std::fs::read(path.with_extension("guest.bin"))?);
        let mut host_words = words(&std::fs::read(path.with_extension("host.bin"))?);
        if let Some(program_words) = field(&text, "program_words=").and_then(number) {
            host_words.truncate(program_words as usize);
        }
        let Ok(guest_ir) = guest_decoder.decode(&guest_words) else {
            failed += 1;
            continue;
        };
        let mut paths = None;
        let (mut causes, mut images, mut spills) = (None, Vec::new(), None);
        let conversions = {
            let isa = field(&text, "target: ").and_then(target).unwrap_or(TargetIsa::Gfx11);
            let interface = shader::ShaderInterface {
                guest_pgm_rsrc1: Some(guest_rsrc1),
                guest_pgm_rsrc2: field(&text, "guest_rsrc2: ").and_then(number).map(|value| value as u32),
                guest_code_address: Some(guest),
                ..shader::ShaderInterface::default()
            };
            let options = shader::CompileOptions::new(isa, stage, wave_size as u8);
            // As the runtime reads it: one FMA for a multiply-add unless `APS5_AGC_PRECISION=exact`.
            let precision = shader::PrecisionMode::from_switch(std::env::var("APS5_AGC_PRECISION").ok().as_deref());
            let compiler = shader::Compiler::new(isa).with_precision(precision);
            let started = std::time::Instant::now();
            let analyzed = compiler.analyze(&guest_words, options, &interface).ok();
            let analyze = started.elapsed();
            analyzed.map(|ir| {
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                guest.hash(&mut hasher);
                format!("{:?}", (&ir.metadata.descriptor_uses, &ir.metadata.pointer_uses, &ir.metadata.buffer_fill)).hash(&mut hasher);
                timings.digest = timings.digest.wrapping_add(hasher.finish());
                let started = std::time::Instant::now();
                let plan = shader::lowering::in_place::plan(&ir, wave64, stage == ShaderStage::Fragment, ir.metadata.user_sgpr_count, &[]);
                let planned = started.elapsed();
                // As the runtime translates, with `APS5_AGC_IN_PLACE=0` respected the same way.
                let translating = shader::ShaderInterface {
                    descriptor_lut: Some(0x200_0000_0000),
                    image_reports: Some(0x200_0010_0000),
                    mip_stats_table: (stage == ShaderStage::Fragment).then_some(0x200_0020_0000),
                    in_place_descriptors: std::env::var("APS5_AGC_IN_PLACE").as_deref() != Ok("0"),
                    outline: shader::encode::outline::Outline::from_switch(std::env::var("APS5_AGC_OUTLINE").ok().as_deref()),
                    spilling: shader::lowering::Spilling::from_switch(std::env::var("APS5_AGC_SPILL").ok().as_deref()),
                    converted_images: std::env::var("APS5_AGC_CONVERTED_IMAGES").as_deref() != Ok("0"),
                    ..interface
                };
                let started = std::time::Instant::now();
                let compiled = compiler.compile_with_interface(&guest_words, options, &translating).ok();
                let compile = started.elapsed();
                timings.host_words += compiled.as_ref().map_or(0, |artifact| artifact.program_words as u64);
                timings.add(analyze, planned, compiled.is_some().then_some(compile), guest);
                // `AGC_REPLAY_FRESH=1`: the host side of every count below is this translation,
                // not the code the run dumped.
                if let Some(artifact) = compiled.filter(|_| fresh) {
                    host_words = artifact.code[..artifact.program_words].to_vec();
                }
                let lowered = compiler.lower_with_interface(&guest_words, options, &translating).ok();
                paths = lowered.as_ref().map(Paths::of);
                causes = lowered.as_ref().map(|lowered| crate::causes::Causes::of(&ir, lowered));
                images = crate::causes::image_ops(&ir);
                if check_spills {
                    spills = Some(crate::spills::SpillCheck::of(&compiler, &guest_words, options, &translating, guest));
                }
                Conversions::of(&ir, wave64, &plan)
            })
        };
        let host_mix = field(&text, "target: ").and_then(target).and_then(|isa| {
            let decoder = match hosts.entry(isa) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => entry.insert(HostDecoder::new(isa).ok()?),
            };
            decoder.decode(&host_words, stage).ok().map(|ir| (Mix::of(&ir.instructions), Loops::of(&ir.instructions), names(&ir.instructions)))
        });
        let host_names = host_mix.as_ref().map(|(_, _, names)| names.clone()).unwrap_or_default();
        let (host_mix, host_loops) = (host_mix.as_ref().map(|(mix, _, _)| *mix), host_mix.as_ref().map(|(_, loops, _)| *loops));
        programs.insert(guest, Program {
            stage,
            wave_size,
            guest_vgprs: decode_vgpr_blocks(guest_rsrc1, wave64),
            host_vgprs: decode_vgpr_blocks(host_rsrc1, wave64),
            guest_scratch,
            host_scratch: host_rsrc2 & 1 != 0,
            guest_mix: Mix::of(&guest_ir.instructions),
            host_mix,
            guest_loops: Loops::of(&guest_ir.instructions),
            host_loops,
            guest_names: names(&guest_ir.instructions),
            host_names,
            conversions,
            paths,
            causes,
            images,
            spills,
        });
    }
    Ok((programs, failed, timings))
}

/// Time per program: the guest analysis, the in-place plan ([`shader::lowering::in_place`]) and a
/// whole translation, with the slowest of the last two.
#[derive(Default)]
struct Timings {
    programs: u32,
    compiled: u32,
    analyze: std::time::Duration,
    plan: std::time::Duration,
    compile: std::time::Duration,
    slowest_plan: (std::time::Duration, u64),
    slowest_compile: (std::time::Duration, u64),
    /// Of every analyzed program's descriptor and pointer uses and fill: equal across builds
    /// that find the same.
    digest: u64,
    /// The translated programs' words.
    host_words: u64,
}

impl Timings {
    fn add(&mut self, analyze: std::time::Duration, plan: std::time::Duration, compile: Option<std::time::Duration>, guest: u64) {
        self.programs += 1;
        self.analyze += analyze;
        self.plan += plan;
        self.slowest_plan = self.slowest_plan.max((plan, guest));
        if let Some(compile) = compile {
            self.compiled += 1;
            self.compile += compile;
            self.slowest_compile = self.slowest_compile.max((compile, guest));
        }
    }

    /// Adds another thread's share.
    fn merge(&mut self, other: &Self) {
        self.programs += other.programs;
        self.compiled += other.compiled;
        self.analyze += other.analyze;
        self.plan += other.plan;
        self.compile += other.compile;
        self.slowest_plan = self.slowest_plan.max(other.slowest_plan);
        self.slowest_compile = self.slowest_compile.max(other.slowest_compile);
        self.digest = self.digest.wrapping_add(other.digest);
        self.host_words += other.host_words;
    }

    /// The times are each thread's own, summed: with more than one thread they include what
    /// the threads cost each other.
    fn print(&self, threads: usize) {
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        println!(
            "time ({threads} threads): {} programs analyzed in {:.0} ms, planned in {:.0} ms (slowest {:.2} ms, 0x{:x}); {} translated whole in {:.0} ms (slowest {:.2} ms, 0x{:x})",
            self.programs, ms(self.analyze), ms(self.plan), ms(self.slowest_plan.0), self.slowest_plan.1,
            self.compiled, ms(self.compile), ms(self.slowest_compile.0), self.slowest_compile.1,
        );
        println!("descriptor sources digest {:016x}; {} host words translated", self.digest, self.host_words);
    }
}

/// A dispatch or draw of the frame listing.
struct Work {
    path: String,
    guest: u64,
    dispatch: bool,
    /// Threads of a group and groups of a direct dispatch.
    threads: u64,
    groups: Option<u64>,
}

fn product(size: &str) -> Option<u64> {
    size.split('x').map(|part| part.parse::<u64>().ok()).product()
}

/// The dispatches and draws of an agc-player `--programs` listing.
fn work(listing: &str) -> Vec<Work> {
    let mut work = Vec::new();
    for line in listing.lines().filter(|line| line.starts_with("work ")) {
        let dispatch = line.contains(" dispatch cs ");
        let Some(guest) = field(line, "=guest ").and_then(number) else { continue };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let after = |name: &str| tokens.iter().position(|&token| token == name).and_then(|at| tokens.get(at + 1).copied());
        let (threads, groups, path) = if dispatch {
            let threads = after("threads").and_then(product).unwrap_or(0);
            let groups = after("groups").and_then(product);
            let path = line.find(" groups ").map(|at| {
                let rest = &line[at + 8..];
                rest.split_once(' ').map_or("", |(_, path)| path).trim().to_string()
            });
            (threads, groups, path.unwrap_or_default())
        } else {
            let path = line.find(" rsrc4 ").map(|at| line[at + 7..].split_once(' ').map_or("", |(_, path)| path).trim().to_string());
            (0, None, path.unwrap_or_default())
        };
        work.push(Work { path, guest, dispatch, threads, groups });
    }
    work
}

fn ratio(host: u64, guest: u64) -> String {
    if guest == 0 { "-".into() } else { format!("{:.2}", host as f64 / guest as f64) }
}

fn percent(part: u64, whole: u64) -> String {
    if whole == 0 { "-".into() } else { format!("{:.0}%", 100.0 * part as f64 / whole as f64) }
}

/// The class columns of one mix against another: guest/host counts.
fn columns(guest: &Mix, host: Option<&Mix>) -> String {
    let h = |pick: fn(&Mix) -> u64| host.map_or("?".to_string(), |mix| pick(mix).to_string());
    format!(
        "valu {}/{} salu {}/{} smem {}/{} wait {}/{} branch {}/{} vmem {}/{} lds {}/{} scratch {}/{}",
        guest.valu, h(|m| m.valu), guest.salu, h(|m| m.salu), guest.smem, h(|m| m.smem), guest.wait, h(|m| m.wait),
        guest.branch, h(|m| m.branch), guest.vmem(), h(Mix::vmem), guest.lds, h(|m| m.lds), guest.scratch, h(|m| m.scratch),
    )
}

/// The time each phase of one dumped program's translation takes, as the runtime translates it
/// (`APS5_AGC_IN_PLACE=0` respected): decoding and analysis, the register allocator, lowering,
/// encoding. Prints numbers only.
pub fn time_one(directory: &Path, address: u64) -> Result<bool, Box<dyn Error>> {
    use std::time::Instant;
    let wanted = format!("guest=0x{address:x}\n");
    let Some(path) = std::fs::read_dir(directory)?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|extension| extension == "txt"))
        .find(|path| std::fs::read_to_string(path).is_ok_and(|text| text.contains(&wanted)))
    else {
        println!("no dumped program has guest address 0x{address:x}");
        return Ok(false);
    };
    let text = std::fs::read_to_string(&path)?;
    let stage = match field(&text, "stage: ") {
        Some("Fragment") => ShaderStage::Fragment,
        Some("Vertex") => ShaderStage::Vertex,
        _ => ShaderStage::Compute,
    };
    let wave_size = field(&text, "wave_size: ").and_then(number).unwrap_or(64) as u8;
    let isa = field(&text, "target: ").and_then(target).unwrap_or(TargetIsa::Gfx11);
    let words = words(&std::fs::read(path.with_extension("guest.bin"))?);
    let options = shader::CompileOptions::new(isa, stage, wave_size);
    let interface = shader::ShaderInterface {
        guest_pgm_rsrc1: field(&text, "guest_rsrc1: ").and_then(number).map(|value| value as u32),
        guest_pgm_rsrc2: field(&text, "guest_rsrc2: ").and_then(number).map(|value| value as u32),
        guest_code_address: Some(address),
        descriptor_lut: Some(0x200_0000_0000),
        image_reports: Some(0x200_0010_0000),
        mip_stats_table: (stage == ShaderStage::Fragment).then_some(0x200_0020_0000),
        in_place_descriptors: std::env::var("APS5_AGC_IN_PLACE").as_deref() != Ok("0"),
        outline: shader::encode::outline::Outline::from_switch(std::env::var("APS5_AGC_OUTLINE").ok().as_deref()),
        spilling: shader::lowering::Spilling::from_switch(std::env::var("APS5_AGC_SPILL").ok().as_deref()),
        converted_images: std::env::var("APS5_AGC_CONVERTED_IMAGES").as_deref() != Ok("0"),
        ..shader::ShaderInterface::default()
    };
    let ms = |started: Instant| started.elapsed().as_secs_f64() * 1e3;
    let started = Instant::now();
    let once = Decoder::new().decode(&words);
    let decode = ms(started);
    let started = Instant::now();
    let ir = shader::Compiler::new(isa).analyze(&words, options, &interface)?;
    let analyze = ms(started);
    let blocks = ir.blocks.iter().filter(|block| block.reachable).count();
    let started = Instant::now();
    let mut registers = shader::regalloc::RegisterAllocator::new(&ir.metadata, options, &interface);
    let allocator = ms(started);
    let started = Instant::now();
    let precision = shader::PrecisionMode::from_switch(std::env::var("APS5_AGC_PRECISION").ok().as_deref());
    let program = shader::lowering::Lowerer::new(options, precision)
        .with_guest_code_address(interface.guest_code_address)
        .with_descriptor_conversion(interface.descriptor_lut, false)
        .with_native_dcc(true)
        .with_gds_buffer(interface.gds_buffer)
        .with_mip_stats_table(interface.mip_stats_table)
        .with_image_reports(interface.image_reports)
        .with_clear_codes(true)
        .with_in_place_descriptors(interface.in_place_descriptors)
        .with_spilling(interface.spilling)
        .with_converted_images(interface.converted_images)
        .lower(&ir, &mut registers)?;
    let lower = ms(started);
    let lowered: usize = program.blocks.iter().map(|block| block.instructions.len()).sum();
    let started = Instant::now();
    let encoded = shader::encode::Encoder::new(options).with_outline(interface.outline).encode(&program)?;
    let encode = ms(started);
    println!(
        "0x{address:x}: {} guest words, {} instructions, {} reachable blocks, {} lowered instructions, {} host words",
        words.len(), ir.instructions.len(), blocks, lowered, encoded.program_words,
    );
    let branches = program.instructions().filter(|inst| inst.branch_target.is_some()).count();
    let guest_branches = ir.instructions.iter().filter(|inst| inst.branch_target.is_some()).count();
    println!(
        "  computed flow: {} entries, {} jumps, dispatch table {}; branches: {guest_branches} guest, {branches} lowered",
        ir.flow.entries.len(), ir.flow.jumps.len(), program.dispatch.is_some(),
    );
    println!(
        "  one decode {decode:.0} ms ({}), analysis {analyze:.0} ms, register allocator {allocator:.0} ms, lowering {lower:.0} ms, encoding {encode:.0} ms",
        if once.is_ok() { "ok" } else { "failed" },
    );
    Ok(true)
}

pub fn run(directory: &Path, listing: Option<&Path>) -> Result<bool, Box<dyn Error>> {
    let (programs, failed) = programs(directory)?;
    let (mut guest_all, mut host_all, mut host_decoded) = (Mix::default(), Mix::default(), 0usize);
    let mut guest_matched = Mix::default();
    for program in programs.values() {
        guest_all.plus(&program.guest_mix);
        if let Some(host) = &program.host_mix {
            host_all.plus(host);
            guest_matched.plus(&program.guest_mix);
            host_decoded += 1;
        }
    }
    println!("{} programs decoded ({} not), {} with their host code decoded", programs.len(), failed, host_decoded);
    let (mut paths_all, mut paths_guest) = (Paths::default(), 0u64);
    for program in programs.values() {
        if let Some(paths) = &program.paths {
            paths_all.plus(paths);
            paths_guest += program.guest_mix.total;
        }
    }
    println!("all programs, as lowered: {}", paths_all.summary(paths_guest));
    println!(
        "all programs: guest {} instructions, host {} for the {} the host side decoded (x{}); guest SDWA {} ({} of VALU), DPP {}, packed {}",
        guest_all.total, host_all.total, guest_matched.total, ratio(host_all.total, guest_matched.total), guest_all.sdwa,
        percent(guest_all.sdwa, guest_all.valu), guest_all.dpp, guest_all.packed,
    );
    println!("  {}", columns(&guest_matched, Some(&host_all)));
    let (mut all_conversions, mut analyzed) = (Conversions::default(), 0);
    for conversions in programs.values().filter_map(|program| program.conversions.as_ref()) {
        all_conversions.plus(conversions);
        analyzed += 1;
    }
    println!("descriptor conversions where used -> with in-place conversion, static, {analyzed} programs analyzed: {}", all_conversions.summary());
    let mut spills = crate::spills::SpillCheck::default();
    for check in programs.values().filter_map(|program| program.spills.as_ref()) {
        spills.plus(check);
    }
    if spills.programs != 0 {
        spills.print();
    }
    for (stage, name) in [(ShaderStage::Fragment, "pixel"), (ShaderStage::Vertex, "vertex"), (ShaderStage::Compute, "compute")] {
        let mut total = crate::causes::Causes::default();
        for causes in programs.values().filter(|program| program.stage == stage).filter_map(|program| program.causes.as_ref()) {
            total.plus(causes);
        }
        total.print(&format!("{name} programs, each once"));
    }
    let mut images: HashMap<(&'static str, u8), u64> = HashMap::new();
    for program in programs.values() {
        for &(key, count) in &program.images {
            *images.entry(key).or_default() += count;
        }
    }
    let mut images: Vec<((&'static str, u8), u64)> = images.into_iter().collect();
    images.sort_by_key(|&(key, count)| (std::cmp::Reverse(count), key));
    println!("\nimage instructions by opcode and DIM, all programs ({} kinds, {} instructions):", images.len(), images.iter().map(|&(_, count)| count).sum::<u64>());
    for ((name, dim), count) in images.iter().take(60) {
        println!("  {count:>9} {name} {}", crate::causes::dim(*dim));
    }
    let mut by_dim = [0u64; 8];
    for ((_, dim), count) in &images {
        by_dim[usize::from(*dim & 7)] += count;
    }
    println!("  by DIM: {}", (0..8u8).map(|dim| format!("{} {}", crate::causes::dim(dim), by_dim[usize::from(dim)])).collect::<Vec<_>>().join(", "));
    let Some(listing) = listing else { return Ok(!programs.is_empty()) };
    let work = work(&std::fs::read_to_string(listing)?);
    let missing = work.iter().filter(|item| !programs.contains_key(&item.guest)).count();
    println!("frame: {} dispatches, {} draws; {} name a program the dump does not hold", work.iter().filter(|w| w.dispatch).count(), work.iter().filter(|w| !w.dispatch).count(), missing);

    // Per program, over the frame's direct dispatches: waves, and static instructions times waves.
    struct Weighed {
        dispatches: u64,
        waves: u64,
        guest: Mix,
        host: Mix,
        paths: Vec<String>,
    }
    let mut by_program: HashMap<u64, Weighed> = HashMap::new();
    let mut by_path: HashMap<String, Weighed> = HashMap::new();
    let (mut indirect, mut frame_guest, mut frame_host) = (0u64, Mix::default(), Mix::default());
    let mut weighed_names: HashMap<String, (u64, u64)> = HashMap::new();
    let (mut frame_conversions, mut unanalyzed_waves) = (Conversions::default(), 0u64);
    let (mut frame_paths, mut frame_paths_guest) = (Paths::default(), 0u64);
    let mut frame_causes = crate::causes::Causes::default();
    let mut draw_causes = [crate::causes::Causes::default(), crate::causes::Causes::default()];
    for item in work.iter().filter(|item| !item.dispatch) {
        if let Some(program) = programs.get(&item.guest) {
            if let Some(causes) = &program.causes {
                draw_causes[usize::from(program.stage == ShaderStage::Fragment)].plus(causes);
            }
        }
    }
    let mut draw_conversions = Conversions::default();
    for item in work.iter().filter(|item| !item.dispatch) {
        if let Some(conversions) = programs.get(&item.guest).and_then(|program| program.conversions.as_ref()) {
            draw_conversions.plus(conversions);
        }
    }
    for item in work.iter().filter(|item| item.dispatch) {
        let Some(program) = programs.get(&item.guest) else { continue };
        let Some(groups) = item.groups else {
            indirect += 1;
            continue;
        };
        let waves = groups * item.threads.div_ceil(program.wave_size).max(1);
        match &program.conversions {
            Some(conversions) => frame_conversions.plus(&conversions.scaled(waves)),
            None => unanalyzed_waves += waves,
        }
        let guest = program.guest_mix.scaled(waves);
        let host = program.host_mix.map_or_else(Mix::default, |mix| mix.scaled(waves));
        if let Some(causes) = &program.causes {
            frame_causes.plus(&causes.scaled(waves));
        }
        if let Some(paths) = &program.paths {
            frame_paths.plus(&paths.scaled(waves));
            frame_paths_guest += program.guest_mix.total * waves;
        }
        frame_guest.plus(&guest);
        frame_host.plus(&host);
        if program.host_mix.is_some() {
            for (name, count) in &program.guest_names {
                weighed_names.entry(name.clone()).or_default().0 += count * waves;
            }
            for (name, count) in &program.host_names {
                weighed_names.entry(name.clone()).or_default().1 += count * waves;
            }
        }
        let entry = by_program.entry(item.guest).or_insert_with(|| Weighed { dispatches: 0, waves: 0, guest: Mix::default(), host: Mix::default(), paths: Vec::new() });
        entry.dispatches += 1;
        entry.waves += waves;
        entry.guest.plus(&guest);
        entry.host.plus(&host);
        if !entry.paths.contains(&item.path) {
            entry.paths.push(item.path.clone());
        }
        let entry = by_path.entry(item.path.clone()).or_insert_with(|| Weighed { dispatches: 0, waves: 0, guest: Mix::default(), host: Mix::default(), paths: Vec::new() });
        entry.dispatches += 1;
        entry.waves += waves;
        entry.guest.plus(&guest);
        entry.host.plus(&host);
    }
    println!(
        "direct dispatches, instructions x waves: guest {} host {} (x{}); guest SDWA {} of VALU, host VALU x{}, SALU x{}, SMEM x{}, waits x{}; {} indirect dispatches not weighed",
        frame_guest.total, frame_host.total, ratio(frame_host.total, frame_guest.total), percent(frame_guest.sdwa, frame_guest.valu),
        ratio(frame_host.valu, frame_guest.valu), ratio(frame_host.salu, frame_guest.salu), ratio(frame_host.smem, frame_guest.smem),
        ratio(frame_host.wait, frame_guest.wait), indirect,
    );
    println!("direct dispatches, as lowered, x waves: {}", frame_paths.summary(frame_paths_guest));
    println!("descriptor conversions where used -> in place, x waves over the direct dispatches ({unanalyzed_waves} waves of programs not analyzed): {}", frame_conversions.summary());
    println!("descriptor conversions where used -> in place, once per draw (waves not known): {}", draw_conversions.summary());
    frame_causes.print("the frame's direct dispatches, x waves");
    draw_causes[1].print("the pixel programs of the frame's draws, once per draw");
    if draw_causes[0].counted() {
        draw_causes[0].print("the other programs the listing names for draws, once per draw");
    }

    println!("\ninstructions the translation adds, by mnemonic, x waves over the frame's direct dispatches (static counts):");
    let mut added: Vec<(&String, &(u64, u64))> = weighed_names.iter().collect();
    added.sort_by_key(|(_, &(guest, host))| std::cmp::Reverse(host as i64 - guest as i64));
    let net = frame_host.total.saturating_sub(frame_guest.total);
    for (name, &(guest, host)) in added.iter().take(45) {
        println!("{:>14} {:>14} {:>+14} {:>6}  {name}", guest, host, host as i64 - guest as i64, percent(host.saturating_sub(guest), net));
    }
    let removed: u64 = weighed_names.values().map(|&(guest, host)| guest.saturating_sub(host)).sum();
    println!("(by mnemonic the host has {removed} x waves fewer of some: SDWA forms become other mnemonics)");

    println!("\nprograms by host instructions x waves (static counts; loops not unrolled):");
    println!("{:>13} {:>5} {:>9} {:>6} {:>6} {:>5} {:>5} {:>5} {:>6} {:>7}  classes guest/host, path", "guest", "disp", "waves", "g.ins", "h.ins", "x", "sdwa", "dpp", "pk", "vgpr");
    let mut programs_sorted: Vec<(&u64, &Weighed)> = by_program.iter().collect();
    programs_sorted.sort_by_key(|(_, weighed)| std::cmp::Reverse(weighed.host.total));
    for (guest, weighed) in programs_sorted.iter().take(ROWS) {
        let program = &programs[guest];
        println!(
            "{:>#13x} {:>5} {:>9} {:>6} {:>6} {:>5} {:>5} {:>5} {:>6} {:>3}/{:<3} {} {}{} [{}] | {}",
            guest, weighed.dispatches, weighed.waves, program.guest_mix.total, program.host_mix.map_or(0, |mix| mix.total),
            ratio(program.host_mix.map_or(0, |mix| mix.total), program.guest_mix.total), program.guest_mix.sdwa, program.guest_mix.dpp,
            program.guest_mix.packed, program.guest_vgprs, program.host_vgprs,
            program.host_loops.map_or_else(String::new, |host| {
                let g = &program.guest_loops;
                format!(
                    "loops {}/{} in loops {}/{} (vmem {}/{}, scalar {}/{}; T# {} uses {} max {} varying, V# {}/{}/{}, S# {}/{}/{})",
                    g.count, host.count, g.total, host.total, g.vmem, host.vmem, g.salu, host.salu,
                    g.uses[0], g.distinct[0], g.varying[0], g.uses[1], g.distinct[1], g.varying[1], g.uses[2], g.distinct[2], g.varying[2],
                )
            }),
            columns(&program.guest_mix, program.host_mix.as_ref()),
            match (program.guest_scratch, program.host_scratch) {
                (0, false) => String::new(),
                (bytes, host) => format!(" scratch {bytes} B/lane host {}", if host { "on" } else { "off" }),
            },
            program.conversions.as_ref().map_or_else(|| "not analyzed".to_string(), Conversions::summary),
            weighed.paths.join("; "),
        );
    }

    println!("\npaths by host instructions x waves:");
    let mut paths_sorted: Vec<(&String, &Weighed)> = by_path.iter().collect();
    paths_sorted.sort_by_key(|(_, weighed)| std::cmp::Reverse(weighed.host.total));
    let total = frame_host.total.max(1);
    for (path, weighed) in paths_sorted.iter().take(ROWS) {
        println!(
            "{:>6} {:>4} disp {:>9} waves  guest {:>12} host {:>12} x{}  SDWA {} of VALU, VALU x{}  {}",
            percent(weighed.host.total, total), weighed.dispatches, weighed.waves, weighed.guest.total, weighed.host.total,
            ratio(weighed.host.total, weighed.guest.total), percent(weighed.guest.sdwa, weighed.guest.valu), ratio(weighed.host.valu, weighed.guest.valu), path,
        );
    }
    let stage_of = |guest: u64| programs.get(&guest).map(|program| program.stage);
    let draws = work.iter().filter(|item| !item.dispatch && stage_of(item.guest) == Some(ShaderStage::Fragment)).count();
    println!("\n{draws} draws with a pixel program in the dump (their waves are not known from the listing)");
    Ok(true)
}
