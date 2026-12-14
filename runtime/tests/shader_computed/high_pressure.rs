use shader::ir::opcodes::{self, Xlat};
use shader::ir::{Fields, Instruction, Operand};
use shader::lowering::{LoweredProgram, DISPATCH_LABEL, MISS_LABEL};
use shader::{CompileOptions, Compiler, ShaderInterface, ShaderStage, TargetIsa};
use std::collections::BTreeMap;
#[path = "kernel.rs"]
mod kernel;
#[cfg(all(windows, feature = "wddm"))]
#[path = "native.rs"]
mod native;

#[derive(Clone)]
struct Wave {
    base: u64,
    guest_pcs: Vec<u64>,
    scalar: [u32; 128],
    vector: Vec<[u32; 64]>,
    scc: bool,
    exec: u64,
    vcc: u64,
    stores: BTreeMap<u64, u32>,
    miss: Option<u64>,
}

impl Wave {
    fn new() -> Self {
        Self {
            base: kernel::BASE,
            guest_pcs: Vec::new(),
            scalar: std::array::from_fn(|r| 0x1743_0000 | r as u32),
            vector: (0..256)
                .map(|r| std::array::from_fn(|l| 0x5a00_0000 | r << 8 | l as u32))
                .collect(),
            scc: false,
            exec: 0,
            vcc: 0x8765_4321_1234_5678,
            stores: BTreeMap::new(),
            miss: None,
        }
    }
    fn value(&self, value: Operand) -> u32 {
        match value {
            Operand::Sgpr(r) => self.scalar[r as usize],
            Operand::InlineInt(v) => v as i32 as u32,
            Operand::Literal(v) => v,
            Operand::Null => 0,
            Operand::VccLo => self.vcc as u32,
            Operand::VccHi => (self.vcc >> 32) as u32,
            Operand::ExecLo => self.exec as u32,
            Operand::ExecHi => (self.exec >> 32) as u32,
            Operand::Scc => u32::from(self.scc),
            Operand::VccZ => u32::from(self.vcc == 0),
            Operand::ExecZ => u32::from(self.exec == 0),
            other => panic!("unsupported test operand {other:?}"),
        }
    }
    fn pair(&self, value: Operand) -> u64 {
        match value {
            Operand::Sgpr(r) => {
                u64::from(self.scalar[r as usize]) | u64::from(self.scalar[r as usize + 1]) << 32
            }
            Operand::ExecLo => self.exec,
            Operand::VccLo => self.vcc,
            Operand::InlineInt(v) => v as i64 as u64,
            Operand::Null => 0,
            Operand::VccZ => u64::from(self.vcc == 0),
            Operand::ExecZ => u64::from(self.exec == 0),
            Operand::Scc => u64::from(self.scc),
            other => panic!("unsupported test pair {other:?}"),
        }
    }
    fn put(&mut self, destination: Operand, value: u32) {
        match destination {
            Operand::Sgpr(r) => self.scalar[r as usize] = value,
            Operand::ExecLo => self.exec = self.exec & 0xffff_ffff_0000_0000 | u64::from(value),
            Operand::ExecHi => self.exec = self.exec & 0xffff_ffff | u64::from(value) << 32,
            Operand::VccLo => self.vcc = self.vcc & 0xffff_ffff_0000_0000 | u64::from(value),
            Operand::VccHi => self.vcc = self.vcc & 0xffff_ffff | u64::from(value) << 32,
            Operand::Null | Operand::Raw(0) => {}
            other => panic!("unsupported test destination {other:?}"),
        }
    }
    fn put_pair(&mut self, destination: Operand, value: u64) {
        match destination {
            Operand::Sgpr(r) => {
                self.scalar[r as usize] = value as u32;
                self.scalar[r as usize + 1] = (value >> 32) as u32;
            }
            Operand::ExecLo => self.exec = value,
            Operand::VccLo => self.vcc = value,
            Operand::Null | Operand::Raw(0) => {}
            other => panic!("unsupported pair destination {other:?}"),
        }
    }
}

fn is(inst: &Instruction, target: TargetIsa, guest: u16) -> bool {
    matches!(opcodes::lookup(inst.family, guest).map(|op| op.translate(target)), Some(Xlat::Op(op)) if op == inst.opcode)
}

fn execute(
    wave: &mut Wave,
    instructions: &[Instruction],
    labels: &BTreeMap<u32, usize>,
    entries: &BTreeMap<u32, usize>,
    target: TargetIsa,
    guest: bool,
    code_bytes: u32,
) {
    let mut at = 0;
    let mut anchor = 0u64;
    for _ in 0..10000 {
        let inst = &instructions[at];
        let mut next = at + 1;
        let pc = if guest {
            wave.guest_pcs
                .get(at)
                .copied()
                .unwrap_or(wave.base + u64::from(inst.pc))
        } else {
            at as u64 * 4
        };
        match inst.fields {
            Fields::Sop1 { sdst, src0 } if is(inst, target, 3) => wave.put(sdst, wave.value(src0)),
            Fields::Sop1 { sdst, src0 } if is(inst, target, 4) => {
                wave.put_pair(sdst, wave.pair(src0))
            }
            Fields::Sop1 { sdst, .. } if is(inst, target, 0x1f) => {
                anchor = pc + 4;
                wave.put_pair(sdst, anchor);
            }
            Fields::Sop1 { sdst, src0 } if is(inst, target, 0x20) || is(inst, target, 0x21) => {
                let address = wave.pair(src0);
                if is(inst, target, 0x21) {
                    wave.put_pair(sdst, pc + 4);
                }
                if guest {
                    if !wave.guest_pcs.is_empty() {
                        if let Some(pc) = wave.guest_pcs.iter().position(|&pc| pc == address) {
                            next = pc;
                        } else {
                            wave.miss = Some(address);
                            return;
                        }
                    } else if let Some(pc) = address
                        .checked_sub(wave.base)
                        .and_then(|p| u32::try_from(p).ok())
                        .and_then(|p| labels.get(&p))
                    {
                        next = *pc;
                    } else {
                        wave.miss = Some(address);
                        return;
                    }
                } else {
                    next = address as usize / 4;
                }
            }
            Fields::Sop1 { sdst, .. } if is(inst, target, 0x1b) => {
                wave.put(sdst, wave.value(sdst) & !1)
            }
            Fields::Sop2 { sdst, src0, src1 } => {
                let (a, b) = (wave.value(src0), wave.value(src1));
                let result = if is(inst, target, 0) || is(inst, target, 4) {
                    let sum =
                        u64::from(a) + u64::from(b) + u64::from(is(inst, target, 4) && wave.scc);
                    wave.scc = sum >> 32 != 0;
                    sum as u32
                } else if is(inst, target, 1) || is(inst, target, 5) {
                    let sub = u64::from(b) + u64::from(is(inst, target, 5) && wave.scc);
                    wave.scc = u64::from(a) < sub;
                    (u64::from(a).wrapping_sub(sub)) as u32
                } else if is(inst, target, 0xa) {
                    if wave.scc {
                        a
                    } else {
                        b
                    }
                } else if is(inst, target, 0xe) {
                    let v = a & b;
                    wave.scc = v != 0;
                    v
                } else if is(inst, target, 0x10) {
                    let v = a | b;
                    wave.scc = v != 0;
                    v
                } else if is(inst, target, 7) {
                    wave.scc = a < b;
                    a.min(b)
                } else if is(inst, target, 0x22) {
                    let v = ((a as i32) >> (b & 31)) as u32;
                    wave.scc = v != 0;
                    v
                } else {
                    panic!("unhandled SOP2 {inst:?}")
                };
                wave.put(sdst, result);
            }
            Fields::Sopc { src0, src1 } => {
                let (a, b) = (wave.value(src0), wave.value(src1));
                wave.scc = if is(inst, target, 0x12) {
                    wave.pair(src0) == wave.pair(src1)
                } else if is(inst, target, 6) {
                    a == b
                } else if is(inst, target, 7) {
                    a != b
                } else if is(inst, target, 0xa) {
                    a < b
                } else if is(inst, target, 0xd) {
                    a & (1 << (b & 31)) != 0
                } else {
                    panic!("unhandled SOPC {inst:?}")
                };
            }
            Fields::Sopp { .. } if is(inst, target, 1) => return,
            Fields::Sopp { .. }
                if is(inst, target, 2) || is(inst, target, 4) || is(inst, target, 5) =>
            {
                if is(inst, target, 2)
                    || (is(inst, target, 4) && !wave.scc)
                    || (is(inst, target, 5) && wave.scc)
                {
                    next = labels[&inst.branch_target.unwrap()];
                }
            }
            Fields::Sopp { .. } => {}
            Fields::Sopk { .. } if is(inst, target, 0x17) => {}
            Fields::Vop1 {
                vdst: Operand::Vgpr(d),
                src0,
                ..
            } => {
                for lane in 0..64 {
                    if wave.exec & (1 << lane) != 0 {
                        wave.vector[d as usize][lane] = if let Operand::Vgpr(r) = src0 {
                            wave.vector[r as usize][lane]
                        } else {
                            wave.value(src0)
                        };
                    }
                }
            }
            Fields::Vop3(v) if is(inst, target, 0x361) => {
                let Operand::Vgpr(d) = v.vdst else { panic!() };
                let lane = wave.value(v.src[1]) as usize;
                let value = wave.value(v.src[0]);
                wave.vector[d as usize][lane] = value;
            }
            Fields::Vop3(v) if is(inst, target, 0x360) => {
                let Operand::Vgpr(r) = v.src[0] else { panic!() };
                wave.put(
                    v.vdst,
                    wave.vector[r as usize][wave.value(v.src[1]) as usize],
                );
            }
            Fields::Smem(s) => {
                let index = wave.value(s.soffset);
                assert!(index <= code_bytes && index % 4 == 0);
                let landing = entries.get(&index).copied().unwrap_or(labels[&MISS_LABEL]);
                wave.put(s.sdata, ((landing as i64 * 4) - (anchor as i64)) as u32);
            }
            Fields::Flat(f) => {
                let address = wave.pair(f.saddr.unwrap())
                    + u64::from(wave.vector[f.vaddr as usize][0])
                    + f.offset as u64;
                wave.stores
                    .insert(address, wave.vector[f.vdata as usize][0]);
            }
            _ => panic!("unhandled model instruction {inst:?}"),
        }
        at = next;
    }
    panic!("computed test did not terminate");
}

fn lowered(words: &[u32], target: TargetIsa, interface: &ShaderInterface) -> LoweredProgram {
    Compiler::new(target)
        .lower_with_interface(
            words,
            CompileOptions::new(target, ShaderStage::Compute, 64),
            interface,
        )
        .unwrap()
}

#[test]
fn calls_returns_aliases_and_static_entries_preserve_guest_state() {
    let mut checks = 0;
    for target in [TargetIsa::Gfx115, TargetIsa::Gfx12] {
        for wide in [false, true] {
            for base in [kernel::BASE, 0xffff_ffe0] {
                for (source, destination) in [
                    (102, 102),
                    (104, 102),
                    (102, 104),
                    (2, 90),
                    (98, 98),
                    (106, 102),
                    (126, 102),
                    (102, 106),
                    (102, 126),
                ] {
                    let k = kernel::Kernel::at(source, destination, base);
                    let interface = ShaderInterface {
                        guest_code_address: Some(base),
                        guest_pgm_rsrc2: Some(16 << 1),
                        link_cell: wide.then_some(shader::link_requests::LinkCell {
                            table: 0x3000_0000,
                            offset: 64,
                        }),
                        ..ShaderInterface::default()
                    };
                    let ir = Compiler::new(target)
                        .analyze(
                            &k.words,
                            CompileOptions::new(target, ShaderStage::Compute, 64),
                            &interface,
                        )
                        .unwrap();
                    let program = lowered(&k.words, target, &interface);
                    assert!(
                        program.blocks.iter().any(|b| b.dispatch_pc.is_some()),
                        "the fixture must exercise borrowing"
                    );
                    let mut host = Vec::new();
                    let mut labels = BTreeMap::new();
                    let mut entries = BTreeMap::new();
                    for b in &program.blocks {
                        labels.insert(b.guest_pc, host.len());
                        if b.dynamic_entry {
                            entries.insert(b.dispatch_pc.unwrap_or(b.guest_pc), host.len());
                        }
                        host.extend(b.instructions.iter().cloned());
                    }
                    assert!(labels.contains_key(&DISPATCH_LABEL));
                    assert!(entries.contains_key(&k.callee));
                    let guest_labels = ir
                        .instructions
                        .iter()
                        .enumerate()
                        .map(|(i, x)| (x.pc, i))
                        .collect();
                    for direct in [false, true] {
                        for flag in [0, 1] {
                            for exec in [0, 1, u64::MAX] {
                                let mut expected = Wave::new();
                                expected.base = base;
                                expected.scc = direct;
                                expected.exec = exec;
                                expected.scalar[12] = k.offset as u32;
                                expected.scalar[13] = (k.offset >> 32) as u32;
                                expected.scalar[14] = flag;
                                if direct {
                                    expected.put_pair(
                                        Operand::scalar_destination(u16::from(destination))
                                            .unwrap(),
                                        k.return_pc,
                                    );
                                }
                                let mut actual = expected.clone();
                                execute(
                                    &mut expected,
                                    &ir.instructions,
                                    &guest_labels,
                                    &BTreeMap::new(),
                                    TargetIsa::Gfx1013,
                                    true,
                                    k.words.len() as u32 * 4,
                                );
                                execute(
                                    &mut actual,
                                    &host,
                                    &labels,
                                    &entries,
                                    target,
                                    false,
                                    k.words.len() as u32 * 4,
                                );
                                assert_eq!(actual.scalar[..106],expected.scalar[..106],"{target:?} wide={wide} source={source} destination={destination} direct={direct} exec={exec:x}");
                                assert_eq!(
                                    (actual.scc, actual.exec, actual.vcc),
                                    (expected.scc, expected.exec, expected.vcc)
                                );
                                assert_eq!(actual.vector[..6], expected.vector[..6]);
                                assert_eq!(actual.scalar[k.marker as usize], kernel::MARK);
                                checks += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    println!("computed semantic cases={checks}");
}

#[test]
fn special_and_constant_targets_report_the_original_full_address() {
    for target in [TargetIsa::Gfx115, TargetIsa::Gfx12] {
        for source in [
            Operand::VccZ,
            Operand::ExecZ,
            Operand::Scc,
            Operand::VccLo,
            Operand::ExecLo,
            Operand::InlineInt(-1),
            Operand::InlineInt(0),
        ] {
            let code = source.code(TargetIsa::Gfx1013).unwrap();
            let words = [
                kernel::mov(105, 105),
                0xbee6_2100 | u32::from(code),
                kernel::END,
            ];
            let cell = shader::link_requests::LinkCell {
                table: 0x3000_0000,
                offset: 64,
            };
            let interface = ShaderInterface {
                guest_code_address: Some(kernel::BASE),
                guest_pgm_rsrc2: Some(16 << 1),
                link_cell: Some(cell),
                ..ShaderInterface::default()
            };
            let program = lowered(&words, target, &interface);
            let mut instructions = Vec::new();
            let mut labels = BTreeMap::new();
            let mut entries = BTreeMap::new();
            for b in &program.blocks {
                labels.insert(b.guest_pc, instructions.len());
                if b.dynamic_entry {
                    entries.insert(b.dispatch_pc.unwrap_or(b.guest_pc), instructions.len());
                }
                instructions.extend(b.instructions.iter().cloned());
            }
            for zero in [false, true] {
                for scc in [false, true] {
                    let mut actual = Wave::new();
                    actual.scc = scc;
                    actual.exec = if zero { 0 } else { 0x8765_4321_1234_5678 };
                    actual.vcc = actual.exec;
                    let expected = actual.pair(source);
                    execute(
                        &mut actual,
                        &instructions,
                        &labels,
                        &entries,
                        target,
                        false,
                        words.len() as u32 * 4,
                    );
                    let at = cell.table
                        + u64::from(cell.offset)
                        + u64::from(shader::link_requests::CELL_TARGET);
                    let reported =
                        u64::from(actual.stores[&at]) | u64::from(actual.stores[&(at + 4)]) << 32;
                    assert_eq!(
                        reported, expected,
                        "{target:?} source={source:?} zero={zero} scc={scc}"
                    );
                    assert_eq!(actual.scc, scc);
                }
            }
        }
    }
}

#[test]
fn linked_calls_cross_guest_address_regions_and_return_with_new_values() {
    let address = kernel::BASE + 0x1_0000_1000;
    for target in [TargetIsa::Gfx115, TargetIsa::Gfx12] {
        let k = kernel::Kernel::new(98, 98);
        let helper = &k.words[k.callee as usize / 4..k.words.len() - 1];
        let regions = [shader::CodeRegion {
            address,
            words: helper,
        }];
        let linkage = shader::Linkage {
            regions: &regions,
            second_half: None,
        };
        let options = CompileOptions::new(target, ShaderStage::Compute, 64);
        let interface = ShaderInterface {
            guest_code_address: Some(kernel::BASE),
            guest_pgm_rsrc2: Some(16 << 1),
            ..ShaderInterface::default()
        };
        let ir = Compiler::new(target)
            .analyze_linked(&k.words, options, &interface, &linkage)
            .unwrap();
        let mut registers =
            shader::regalloc::RegisterAllocator::new(&ir.metadata, options, &interface);
        let program = shader::lowering::Lowerer::new(options, shader::PrecisionMode::default())
            .lower(&ir, &mut registers)
            .unwrap();
        let mut host = Vec::new();
        let mut labels = BTreeMap::new();
        let mut entries = BTreeMap::new();
        for b in &program.blocks {
            labels.insert(b.guest_pc, host.len());
            if b.dynamic_entry {
                entries.insert(b.dispatch_pc.unwrap_or(b.guest_pc), host.len());
            }
            host.extend(b.instructions.iter().cloned());
        }
        let guest_labels = ir
            .instructions
            .iter()
            .enumerate()
            .map(|(i, x)| (x.pc, i))
            .collect();
        for exec in [0, 1, u64::MAX] {
            let mut expected = Wave::new();
            expected.exec = exec;
            expected.guest_pcs = ir
                .instructions
                .iter()
                .map(|i| ir.layout.guest_address(i.pc))
                .collect();
            let offset = k.offset + address - (kernel::BASE + u64::from(k.callee));
            expected.scalar[12] = offset as u32;
            expected.scalar[13] = (offset >> 32) as u32;
            let mut actual = expected.clone();
            execute(
                &mut expected,
                &ir.instructions,
                &guest_labels,
                &BTreeMap::new(),
                TargetIsa::Gfx1013,
                true,
                ir.code_words as u32 * 4,
            );
            execute(
                &mut actual,
                &host,
                &labels,
                &entries,
                target,
                false,
                ir.code_words as u32 * 4,
            );
            assert_eq!(actual.scalar[..106], expected.scalar[..106]);
            assert_eq!(
                (actual.scc, actual.exec, actual.vcc),
                (expected.scc, expected.exec, expected.vcc)
            );
            assert_eq!(actual.scalar[k.marker as usize], kernel::MARK);
        }
        for outline in [
            shader::encode::outline::Outline::Off,
            shader::encode::outline::Outline::Cold,
            shader::encode::outline::Outline::All,
        ] {
            let encoded = shader::encode::Encoder::new(options)
                .with_outline(outline)
                .encode(&program)
                .unwrap();
            assert!(encoded.code.len() > encoded.program_words + ir.code_words);
        }
    }
}
