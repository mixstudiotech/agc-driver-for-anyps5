//! Full expanded 4x storage. No physical FMASK or shader report is required
//! on the identity branch. All other descriptors use normal translation.
use shader::{
    ir::{Fields, Operand},
    lowering::Lowerer,
    regalloc::RegisterAllocator,
    CompileOptions, Compiler, PrecisionMode, ShaderInterface, ShaderStage, TargetIsa,
};

#[test]
fn identity_path_keeps_the_scalar_write_hazard_across_the_join() {
    // The ordinary MIMG retires the SGPR write. The identity path skips
    // that instruction, so its pending write must reach the joined read.
    let words = [
        0x7e00_0200, // v_mov_b32 v0, s0
        0x8700_8105, // s_and_b32 s0, s5, 1
        0xf000_0108, 0x0002_0401, // image_load, possible FMASK
        0x7e06_0200, // v_mov_b32 v3, s0
        0xbf81_0000,
    ];
    let si = ShaderInterface {
        descriptor_lut: Some(0x20000600000),
        expanded_msaa4: true,
        in_place_descriptors: true,
        ..Default::default()
    };
    let compiler = Compiler::new(TargetIsa::Gfx12);
    for wave in [32, 64] {
        let options = CompileOptions::new(TargetIsa::Gfx12, ShaderStage::Compute, wave);
        let binary = compiler.compile_with_interface(&words, options, &si).unwrap();
        let code = binary.program();
        let identity = code.iter().position(|&w| w == 0x3210).unwrap();
        let wait = code[identity..]
            .windows(2)
            .find(|pair| pair[1] == words[4] && pair[0] & 0xffff_0001 == 0xbf88_0000)
            .expect("joined scalar read needs sa_sdst(0)");
        if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
            println!("FMASK_JOIN {wave} {}", wait[0]);
        }
    }
}

#[test]
fn expanded_fmask_keeps_an_ordinary_image_path() {
    for (image, stage, isa, enabled, expected) in [
        (
            0xf0000108,
            ShaderStage::Compute,
            TargetIsa::Gfx12,
            true,
            true,
        ),
        (
            0xf0000308,
            ShaderStage::Compute,
            TargetIsa::Gfx12,
            true,
            true,
        ),
        (
            0xf0000f08,
            ShaderStage::Compute,
            TargetIsa::Gfx12,
            true,
            false,
        ),
        (
            0xf0000108,
            ShaderStage::Compute,
            TargetIsa::Gfx115,
            true,
            false,
        ),
        (
            0xf0000108,
            ShaderStage::Compute,
            TargetIsa::Gfx12,
            false,
            false,
        ),
    ] {
        let words = [image, 0x00020401, 0xbf810000];
        let options = CompileOptions::new(isa, stage, 64);
        let compiler = Compiler::new(isa);
        let si = ShaderInterface {
            descriptor_lut: Some(0x20000600000),
            expanded_msaa4: enabled,
            ..Default::default()
        };
        let binary = compiler
            .compile_with_interface(&words, options, &si)
            .unwrap();
        let ir = compiler.analyze(&words, options, &si).unwrap();
        let mut regs = RegisterAllocator::new(&ir.metadata, options, &si);
        let program = Lowerer::new(options, PrecisionMode::Exact)
            .with_descriptor_conversion(si.descriptor_lut, false)
            .with_expanded_msaa4(enabled)
            .lower(&ir, &mut regs)
            .unwrap();
        let insts: Vec<_> = program
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .collect();
        let special = insts.iter().position(|i| {
            matches!(
                i.fields,
                Fields::Vop1 {
                    vdst: Operand::Vgpr(4),
                    src0: Operand::Literal(0x3210),
                    ..
                }
            )
        });
        let ordinary: Vec<_> = insts
            .iter()
            .enumerate()
            .filter(|(_, i)| matches!(i.fields, Fields::Mimg(_)))
            .collect();
        assert_eq!(ordinary.len(), 1);
        assert_eq!(special.is_some(), expected);
        assert_eq!(binary.code.contains(&0x3210), expected);
        if let Some(at) = special {
            let y = image == 0xf0000308;
            if y {
                assert!(matches!(
                    insts[at + 1].fields,
                    Fields::Vop1 {
                        vdst: Operand::Vgpr(5),
                        src0: Operand::InlineInt(0),
                        ..
                    }
                ));
            }
            let join = insts[at + 1 + usize::from(y)].branch_target.unwrap();
            let exit = insts.iter().position(|i| i.pc == join).unwrap();
            assert!(ordinary[0].0 < exit);
            let guard: Vec<_> = insts[..at].iter().filter_map(|i| i.branch_target).collect();
            assert_eq!(guard.len(), 2);
            assert_eq!(guard[0], guard[1]);
            let normal = insts.iter().position(|i| i.pc == guard[0]).unwrap();
            assert!(at < normal && normal < ordinary[0].0);
            if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
                for inst in &insts[..normal + 2] {
                    println!(
                        "FMASK_IR {} {} {:?} {:?}",
                        u8::from(y),
                        inst.opcode,
                        inst.fields,
                        inst.branch_target
                    );
                }
            }
        }
    }
}
