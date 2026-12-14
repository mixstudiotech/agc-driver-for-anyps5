//! Equal sequences of a program share a subroutine (`shader::encode::outline`, D127): what is
//! shared, that nothing is lost by it, and where control goes at the calls and the return.

use shader::encode::outline::{self, Outline};
use shader::ir::{Fields, Instruction, Operand};
use shader::lowering::{LoweredProgram, Lowerer};
use shader::regalloc::RegisterAllocator;
use shader::{CompileOptions, Compiler, PrecisionMode, ShaderInterface, ShaderStage, TargetIsa};

const WAIT_SCALAR: u32 = 0xbf8c_c07f; // s_waitcnt lgkmcnt(0)
const COORDINATES: [u32; 2] = [0x7e02_0280, 0x7e04_0280]; // v_mov_b32 v1, 0; v_mov_b32 v2, 0
const NEW_BLOCK: u32 = 0xbf84_0000; // s_cbranch_scc0 to the next instruction
const END: [u32; 2] = [0xbf8c_3f70, 0xbf81_0000]; // s_waitcnt vmcnt(0); s_endpgm

/// `s_load_dwordx8 s[first:first+7], s[0:1], 0x20`.
fn load_tsharp(first: u32) -> [u32; 2] {
    [0xf40c_0000 | first << 6, 0xfa00_0020]
}

/// `image_load v3, v[1:2], s[first:first+7] dmask:1`.
fn image_load(first: u32) -> [u32; 2] {
    [0xf000_0108, 0x0000_0301 | (first / 4) << 16]
}

/// A program that loads a T# into the SGPRs from each of `firsts` and reads an image through
/// it, each in a block of its own: one conversion for each.
fn lowered(firsts: &[u32]) -> LoweredProgram {
    let mut words: Vec<u32> = COORDINATES.to_vec();
    for &first in firsts {
        words.extend(load_tsharp(first));
        words.push(WAIT_SCALAR);
        words.extend(image_load(first));
        words.push(NEW_BLOCK);
    }
    words.extend(END);
    let target = TargetIsa::Gfx115;
    let options = CompileOptions::new(target, ShaderStage::Compute, 64);
    let interface = ShaderInterface {
        guest_pgm_rsrc2: Some(2 << 1),
        descriptor_lut: Some(0x200_0000_0000),
        image_reports: Some(0x200_0010_0000),
        ..ShaderInterface::default()
    };
    let ir = Compiler::new(target).analyze(&words, options, &interface).unwrap();
    let mut registers = RegisterAllocator::new(&ir.metadata, options, &interface);
    Lowerer::new(options, PrecisionMode::Exact)
        .with_descriptor_conversion(interface.descriptor_lut, false)
        .with_image_reports(interface.image_reports)
        .with_in_place_descriptors(true)
        .lower(&ir, &mut registers)
        .unwrap()
}

/// What an instruction does, apart from where it is and where its branches go.
fn operation(inst: &Instruction) -> (u8, u16, Fields) {
    (inst.family as u8, inst.opcode, inst.fields)
}

/// `fields` with the SGPRs `from..from + count` in the operands a conversion has renamed to
/// those from `to` on.
fn renamed(mut fields: Fields, (from, count): (u8, u8), to: u8) -> Fields {
    let operands: Vec<&mut Operand> = match &mut fields {
        Fields::Sop1 { sdst, src0 } => vec![sdst, src0],
        Fields::Sop2 { sdst, src0, src1 } => vec![sdst, src0, src1],
        Fields::Sopc { src0, src1 } => vec![src0, src1],
        Fields::Vop1 { vdst, src0, .. } => vec![vdst, src0],
        _ => Vec::new(),
    };
    for operand in operands {
        if let Operand::Sgpr(sgpr) = *operand {
            if (from..from + count).contains(&sgpr) {
                *operand = Operand::Sgpr(to + (sgpr - from));
            }
        }
    }
    fields
}

/// The program's own instructions with every call replaced by what its subroutine holds, read
/// with the SGPRs the instructions before the call copied to the stage.
fn inlined(program: &LoweredProgram) -> Vec<(u8, u16, Fields)> {
    let body = |label: u32| {
        let routine = program.blocks.iter().find(|block| block.guest_pc == label).expect("the called subroutine");
        let (back, body) = routine.instructions.split_last().expect("a subroutine returns");
        assert!(back.is_host_return());
        body.iter().map(operation).collect::<Vec<_>>()
    };
    let mut out: Vec<(u8, u16, Fields)> = Vec::new();
    for block in program.blocks.iter().filter(|block| block.routine.is_none()) {
        // The copies to the stage since the last other instruction: (stage, source).
        let mut copies: Vec<(u8, u8)> = Vec::new();
        for inst in &block.instructions {
            match (inst.branch_target.filter(|_| inst.is_host_call()), inst.fields) {
                (Some(label), _) => {
                    out.truncate(out.len() - copies.len());
                    let stage = copies.first().map(|&(stage, source)| ((stage, 2 * copies.len() as u8), source));
                    out.extend(body(label).into_iter().map(|(family, opcode, fields)| match stage {
                        Some((block, source)) => (family, opcode, renamed(fields, block, source)),
                        None => (family, opcode, fields),
                    }));
                    copies.clear();
                }
                (None, Fields::Sop1 { sdst: Operand::Sgpr(stage), src0: Operand::Sgpr(source) }) if stage >= 90 => {
                    copies.push((stage, source));
                    out.push(operation(inst));
                }
                _ => {
                    copies.clear();
                    out.push(operation(inst));
                }
            }
        }
    }
    out
}

fn length(program: &LoweredProgram) -> usize {
    program.instructions().count()
}

#[test]
fn equal_conversions_share_one_copy_and_nothing_is_lost() {
    let plain = lowered(&[4, 4, 4]);
    for (policy, routines, sites) in [(Outline::All, 1, 3), (Outline::Cold, 2, 6)] {
        let mut shared = plain.clone();
        let done = outline::run(&mut shared, policy);
        // All: the whole conversion. Cold: the mip tail's slot and the report's slow path.
        assert_eq!((done.routines, done.calls, done.staged), (routines, sites, 0), "{policy:?}");
        assert_eq!(length(&plain) - length(&shared), done.saved, "{policy:?}");
        // Put back in place, the copies give the program as it was. It ends the wave itself, so
        // nothing has to keep it from falling into them.
        let expected: Vec<_> = plain.instructions().map(operation).collect();
        assert_eq!(inlined(&shared), expected, "{policy:?}");
    }
    // One conversion alone stays where it is; so does everything when sharing is off.
    for (mut program, policy) in [(lowered(&[4]), Outline::All), (lowered(&[4, 4, 4]), Outline::Off)] {
        let before = program.clone();
        assert_eq!(outline::run(&mut program, policy), outline::Outlined::default());
        assert_eq!(program, before);
    }
}

#[test]
fn conversions_of_different_registers_share_a_copy_through_the_stage() {
    let plain = lowered(&[4, 12, 20]);
    let expected: Vec<_> = plain.instructions().map(operation).collect();
    // All: the conversion, which reads the T#. Cold: the report's slow path stores the T#; the
    // mip tail's slot reads only what the conversion left in its own SGPRs.
    for (policy, routines, sites, staged) in [(Outline::All, 1, 3, 3), (Outline::Cold, 2, 6, 3)] {
        let mut shared = plain.clone();
        let done = outline::run(&mut shared, policy);
        assert_eq!((done.routines, done.calls, done.staged), (routines, sites, staged), "{policy:?}");
        assert_eq!(length(&plain) - length(&shared), done.saved, "{policy:?}");
        assert_eq!(inlined(&shared), expected, "{policy:?}");
    }
    // Two of three read the same SGPRs: those two share a copy of their own, and the third
    // has no other to share the stage with.
    let mut mixed = lowered(&[4, 12, 4]);
    let done = outline::run(&mut mixed, Outline::All);
    assert_eq!((done.routines, done.calls, done.staged), (1, 2, 0));
}

/// A subroutine returns to the word after its call. In a program long enough for branch islands
/// a pool of them can lie right there: it then starts with a branch over its islands, like any
/// pool execution falls into (the first run on the GPU returned into the islands instead).
#[test]
fn a_return_does_not_land_in_the_islands_after_its_call() {
    const STORES: u32 = 12_000;
    const IMAGE_STORE: [u32; 2] = [0xf020_0108, 0x0001_0301]; // image_store v3, v[1:2], s[4:11] dmask:1
    // A branch over the stores, farther than a branch reaches once they are translated; every
    // store's report is the same sequence, so each ends with the call of its one copy.
    let mut words: Vec<u32> = COORDINATES.to_vec();
    words.extend(load_tsharp(4));
    words.extend([WAIT_SCALAR, 0xbf84_0000 | 2 * STORES]);
    for _ in 0..STORES {
        words.extend(IMAGE_STORE);
    }
    words.extend(END);
    let target = TargetIsa::Gfx115;
    let options = CompileOptions::new(target, ShaderStage::Compute, 64);
    let interface = ShaderInterface {
        guest_pgm_rsrc2: Some(2 << 1),
        descriptor_lut: Some(0x200_0000_0000),
        image_reports: Some(0x200_0010_0000),
        outline: Outline::All,
        ..ShaderInterface::default()
    };
    let compiler = Compiler::new(target);
    let mut lowered = compiler.lower_with_interface(&words, options, &interface).unwrap();
    outline::run(&mut lowered, Outline::All);
    let link = lowered.instructions().find(|inst| inst.is_host_call()).map(|call| match call.fields {
        Fields::Sopk { sdst: Operand::Sgpr(link), .. } => u32::from(link),
        other => panic!("a call's fields: {other:?}"),
    }).expect("the stores' reports share a copy");
    let code = compiler.compile_with_interface(&words, options, &interface).unwrap();
    let code = code.program();
    let is_branch = |word: u32| word & 0xffff_0000 == 0xbfa0_0000; // gfx11 s_branch
    let call = 0xb000_0000 | 0x14 << 23 | link << 16; // gfx11 s_call_b64 link, ...
    let (mut calls, mut pools) = (0, 0);
    for at in (0..code.len() - 1).filter(|&at| code[at] & 0xffff_0000 == call) {
        calls += 1;
        let branches = code[at + 1..].iter().take_while(|&&word| is_branch(word)).count();
        if branches != 0 {
            pools += 1;
            assert_eq!(code[at + 1] & 0xffff, branches as u32 - 1, "the pool after the call at word {at} starts with a branch over its islands");
        }
    }
    assert!(calls >= STORES as usize && pools != 0, "{calls} calls, {pools} of them before a pool");
}

#[test]
fn a_call_leads_to_the_copy_and_its_return_to_what_follows_each_call() {
    let mut program = lowered(&[4, 4]);
    outline::run(&mut program, Outline::All);
    program.split();
    let successors = program.successors();
    let ends_with = |block: usize, test: fn(&Instruction) -> bool| program.blocks[block].instructions.last().is_some_and(test);
    let callers: Vec<usize> = (0..program.blocks.len()).filter(|&block| ends_with(block, Instruction::is_host_call)).collect();
    assert_eq!(callers.len(), 2);
    let entry = successors[callers[0]].clone();
    assert_eq!(entry.len(), 1);
    assert!(program.blocks[entry[0]].routine.is_some());
    assert_eq!(successors[callers[1]], entry);
    let back: Vec<usize> = (0..program.blocks.len()).filter(|&block| ends_with(block, Instruction::is_host_return)).collect();
    assert_eq!(back.len(), 1);
    assert_eq!(successors[back[0]], [callers[0] + 1, callers[1] + 1]);
}
