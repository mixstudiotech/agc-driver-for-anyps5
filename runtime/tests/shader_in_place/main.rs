//! Descriptors converted once where loaded (`shader::lowering::in_place`, D124): when, and when
//! the conversion stays where the descriptor is used.

use shader::descriptors::{LUT_BUFFER_FORMATS, LUT_IMAGE_FORMATS, LUT_SWIZZLE_MODES};
use shader::ir::{Fields, Operand};
use shader::lowering::in_place::{self, InPlacePlan};
use shader::lowering::{LoweredProgram, Lowerer};
use shader::regalloc::RegisterAllocator;
use shader::{CompileOptions, Compiler, PrecisionMode, ShaderInterface, ShaderStage, TargetIsa};

const LOAD_TSHARP: [u32; 2] = [0xf40c_0100, 0xfa00_0020]; // s_load_dwordx8 s[4:11], s[0:1], 0x20
const LOAD_VSHARP: [u32; 2] = [0xf408_0100, 0xfa00_0020]; // s_load_dwordx4 s[4:7], s[0:1], 0x20
const WAIT_SCALAR: u32 = 0xbf8c_c07f; // s_waitcnt lgkmcnt(0)
const COORDINATES: [u32; 2] = [0x7e02_0280, 0x7e04_0280]; // v_mov_b32 v1, 0; v_mov_b32 v2, 0
const IMAGE_LOAD: [u32; 2] = [0xf000_0108, 0x0001_0301]; // image_load v3, v[1:2], s[4:11] dmask:1
const IMAGE_STORE: [u32; 2] = [0xf020_0108, 0x0001_0301]; // image_store v3, v[1:2], s[4:11] dmask:1
const READ_WORD: u32 = 0x870c_8105; // s_and_b32 s12, s5, 1
const SCALAR_BUFFER_LOAD: [u32; 2] = [0xf420_0302, 0xfa00_0000]; // s_buffer_load_dword s12, s[4:7], 0x0
const NEW_BLOCK: u32 = 0xbf84_0000; // s_cbranch_scc0 to the next instruction
const END: [u32; 2] = [0xbf8c_3f70, 0xbf81_0000]; // s_waitcnt vmcnt(0); s_endpgm

/// Two user SGPRs (the table pointer), descriptors converted through a table, image reports.
fn interface() -> ShaderInterface {
    ShaderInterface {
        guest_pgm_rsrc2: Some(2 << 1),
        descriptor_lut: Some(0x200_0000_0000),
        image_reports: Some(0x200_0010_0000),
        ..ShaderInterface::default()
    }
}

fn plan_and_program(words: &[u32]) -> (InPlacePlan, LoweredProgram) {
    let target = TargetIsa::Gfx115;
    let options = CompileOptions::new(target, ShaderStage::Compute, 64);
    let interface = interface();
    let ir = Compiler::new(target).analyze(words, options, &interface).unwrap();
    let plan = in_place::plan(&ir, true, false, ir.metadata.user_sgpr_count, &[]);
    let mut registers = RegisterAllocator::new(&ir.metadata, options, &interface);
    let program = Lowerer::new(options, PrecisionMode::Exact)
        .with_descriptor_conversion(interface.descriptor_lut, false)
        .with_image_reports(interface.image_reports)
        .with_in_place_descriptors(true)
        .lower(&ir, &mut registers)
        .unwrap();
    (plan, program)
}

/// The conversions' loads from the table at `offset`.
fn table_loads(program: &LoweredProgram, offset: u32) -> usize {
    program
        .instructions()
        .filter(|i| matches!(i.fields, Fields::Smem(s) if !s.buffer && s.dwords == 1
            && matches!(s.soffset, Operand::Sgpr(_)) && s.offset as u32 == offset))
        .count()
}

fn image_sources(program: &LoweredProgram) -> Vec<u8> {
    program.instructions().filter_map(|i| match i.fields { Fields::Mimg(m) => Some(m.srsrc), _ => None }).collect()
}

fn words(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

#[test]
fn a_tsharp_read_in_two_blocks_converts_once_where_loaded() {
    let program = words(&[&LOAD_TSHARP, &[WAIT_SCALAR], &COORDINATES, &IMAGE_LOAD, &[NEW_BLOCK], &IMAGE_LOAD, &END]);
    let (plan, lowered) = plan_and_program(&program);
    assert_eq!(plan.loads.keys().copied().collect::<Vec<_>>(), [0]);
    assert_eq!(plan.uses.len(), 2);
    // Both blocks read the T# where the program loaded it; its format and mode are looked up once.
    assert_eq!(image_sources(&lowered), [4, 4]);
    assert_eq!(table_loads(&lowered, LUT_IMAGE_FORMATS), 1);
    assert_eq!(table_loads(&lowered, LUT_SWIZZLE_MODES), 1);
}

#[test]
fn what_reads_the_guest_tsharp_keeps_the_conversion_where_used() {
    // An image write reports the guest T# after it; a scalar instruction reads a word of it.
    for second in [&IMAGE_STORE[..], &[READ_WORD, IMAGE_LOAD[0], IMAGE_LOAD[1]][..]] {
        let program = words(&[&LOAD_TSHARP, &[WAIT_SCALAR], &COORDINATES, &IMAGE_LOAD, &[NEW_BLOCK], second, &END]);
        let (plan, lowered) = plan_and_program(&program);
        assert!(plan.loads.is_empty() && plan.uses.is_empty(), "{second:08x?}");
        assert!(image_sources(&lowered).iter().all(|&s| s != 4), "{second:08x?}");
        assert_eq!(table_loads(&lowered, LUT_IMAGE_FORMATS), 2, "{second:08x?}");
    }
}

#[test]
fn a_vsharp_only_scalar_loads_read_is_not_converted() {
    // s_buffer_load reads the V# as the guest has it, in either block.
    let program = words(&[&LOAD_VSHARP, &[WAIT_SCALAR], &SCALAR_BUFFER_LOAD, &[NEW_BLOCK], &SCALAR_BUFFER_LOAD, &[WAIT_SCALAR], &END]);
    let (plan, lowered) = plan_and_program(&program);
    assert!(plan.loads.is_empty());
    assert_eq!(table_loads(&lowered, LUT_BUFFER_FORMATS), 0);
}

#[test]
fn expanded_fmask_protects_reaching_definitions_without_pinning_the_registers() {
    let options = CompileOptions::new(TargetIsa::Gfx12, ShaderStage::Compute, 64);
    let compiler = Compiler::new(TargetIsa::Gfx12);
    let si = ShaderInterface { expanded_msaa4: true, in_place_descriptors: true, ..interface() };
    let rgba = [0xf000_0f08, IMAGE_LOAD[1]];
    let reload = [LOAD_TSHARP[0], 0xfa00_0040, WAIT_SCALAR];
    for mask in [1, 3] {
        let guarded = [0xf000_0008 | (mask << 8), IMAGE_LOAD[1]];
        for first in [true, false] {
            let (a, b) = if first { (guarded, rgba) } else { (rgba, guarded) };
            for replace in [false, true] {
                // Two uses in distinct blocks make conversion at load profitable.
                let code = words(&[
                    &LOAD_TSHARP, &[WAIT_SCALAR], &COORDINATES, &a, &[NEW_BLOCK], &a, &[NEW_BLOCK],
                    if replace { &reload } else { &[] }, &b, &[NEW_BLOCK], &b, &END,
                ]);
                let ir = compiler.analyze(&code, options, &si).unwrap();
                let mut regs = RegisterAllocator::new(&ir.metadata, options, &si);
                let lowered = Lowerer::new(options, PrecisionMode::Exact)
                    .with_descriptor_conversion(si.descriptor_lut, false)
                    .with_image_reports(si.image_reports)
                    .with_in_place_descriptors(true)
                    .with_expanded_msaa4(true)
                    .lower(&ir, &mut regs).unwrap();
                let sources = image_sources(&lowered);
                assert_eq!(sources.len(), 4);
                assert!(sources[..2].iter().all(|&s| (s == 4) == (replace && !first)));
                assert!(sources[2..].iter().all(|&s| (s == 4) == (replace && first)));
                let binary = compiler.compile_with_interface(&code, options, &si).unwrap();
                assert_eq!(binary.code.iter().filter(|&&w| w == 0x3210).count(), 2);
                if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
                    println!("FMASK_REUSE {mask} {} {} {sources:?}", u8::from(first), u8::from(replace));
                }
            }
        }
    }
}
