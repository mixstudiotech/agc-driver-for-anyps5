use shader::{
    ir::{Fields, InstructionFamily as F},
    lowering::{LoweredProgram, Lowerer},
    regalloc::RegisterAllocator,
    CompileError, CompileOptions, Compiler, EsInput, PrecisionMode, ShaderInterface, ShaderStage,
    TargetIsa,
};

mod mesh;

const S_ENDPGM: u32 = 0xbf81_0000;

fn lower_vertex(
    words: &[u32],
    target: TargetIsa,
    interface: ShaderInterface,
) -> Result<LoweredProgram, CompileError> {
    let options = CompileOptions::new(target, ShaderStage::Vertex, 32);
    let ir = Compiler::new(target).analyze(words, options, &interface)?;
    let mut regs = RegisterAllocator::new(&ir.metadata, options, &interface);
    Lowerer::new(options, PrecisionMode::Exact)
        .with_vertex_stage(interface.vertex_stage)
        .with_es_input(interface.es_input)
        .lower(&ir, &mut regs)
}

#[test]
fn gfx12_geometry_primitive_fields_are_not_passthrough() {
    // Read v0, v1 and PrimitiveID before a full, non-passthrough EXP_PRIM.
    let words = [0x4a12_0300, 0x4a14_1302, 0xf800_0941, 10, S_ENDPGM];
    for (target, es_input, repack) in [
        (TargetIsa::Gfx12, EsInput::Geometry4, true),
        (TargetIsa::Gfx12, EsInput::Vertex, false),
        (TargetIsa::Gfx12, EsInput::Domain, false),
        (TargetIsa::Gfx115, EsInput::Geometry4, false),
    ] {
        let interface = ShaderInterface {
            es_input,
            guest_pgm_rsrc1: Some(3 << 29),
            ..Default::default()
        };
        let program = lower_vertex(&words, target, interface).unwrap();
        let insts: Vec<_> = program
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .collect();
        let exp = insts
            .iter()
            .find_map(|i| match i.fields {
                Fields::Exp(e) if e.target == 20 => Some(e),
                _ => None,
            })
            .unwrap();
        if repack && std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
            for i in &insts {
                println!("GS_PRIM {} {:?}", i.opcode, i.fields);
            }
        }
        assert_eq!(exp.vsrc[0] != 10, repack);
        assert_eq!(
            insts
                .iter()
                .filter(|i| i.family == F::Vop3 && i.opcode == 0x210)
                .count(),
            if repack { 6 } else { 0 }
        );
        for wave in [32, 64] {
            let artifact = Compiler::new(target)
                .compile_with_interface(
                    &words,
                    CompileOptions::new(target, ShaderStage::Vertex, wave),
                    &interface,
                )
                .unwrap();
            if repack {
                let allocated = (1 + (artifact.pgm_rsrc1 & 63)) * if wave == 32 { 8 } else { 4 };
                assert!(exp.vsrc[0] >= 11 && u32::from(exp.vsrc[0]) + 1 < allocated);
            }
        }
    }
}
