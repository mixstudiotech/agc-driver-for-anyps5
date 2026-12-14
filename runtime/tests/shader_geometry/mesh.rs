use super::*;
use agcdrv::agc::cmd::mesh::DirectMesh;
use shader::ir::Operand::{InlineInt, Sgpr, Vgpr};

#[test]
fn direct_mesh_launch_matches_gfx12_registers_and_dispatch() {
    for (local, vertices, primitives, groups, instances) in [
        (64, 64, 64, 148, 16384),
        (256, 256, 256, 65535, 1),
        (128, 13, 93, 1, 65535),
        (192, 1, 192, 7, 13),
        (64, 3, 1, 1, 1),
    ] {
        let mesh = DirectMesh::wave64(local, vertices, primitives).unwrap();
        let words = mesh.launch(groups, instances).unwrap();
        // PAL BuildDispatchMeshDirect and Mesa gfx12.json offsets in dwords.
        assert_eq!(
            words,
            [
                0xc0016900,
                0x2a6,
                1 << 19,
                0xc0037600,
                0xac,
                (local - 1) * 0x01000001,
                vertices + primitives * 512,
                0,
                0xc0034e00,
                groups,
                instances,
                1,
                2,
            ]
        );
        if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
            println!("MESH_STATE {local} {vertices} {primitives} {groups} {instances} {words:?}");
        }
    }
    for (threads, v, p) in [
        (0, 1, 1),
        (32, 1, 1),
        (65, 1, 1),
        (320, 1, 1),
        (64, 65, 64),
        (64, 64, 65),
        (64, 0, 1),
        (64, 1, 0),
    ] {
        assert!(DirectMesh::wave64(threads, v, p).is_err());
    }
    let m = DirectMesh::wave64(64, 64, 64).unwrap();
    for dim in [0, 65536, u32::MAX] {
        assert!(m.launch(dim, 1).is_err());
        assert!(m.launch(1, dim).is_err());
    }
}

#[test]
fn mesh_inputs_take_packed_ids_before_guest_writes() {
    // v_readfirstlane_b32 s10,v5 and s11,v6; export a constructed primitive.
    let words = [0x7e14_0505, 0x7e16_0506, 0xf800_0941, 18, S_ENDPGM];
    let interface = ShaderInterface {
        es_input: DirectMesh::wave64(64, 64, 64).unwrap().input(),
        guest_pgm_rsrc1: Some(3 << 29),
        guest_pgm_rsrc2: Some((3 << 16) | 4),
        ..Default::default()
    };
    for (target, wave) in [
        (TargetIsa::Gfx115, 64),
        (TargetIsa::Gfx12, 32),
        (TargetIsa::Gfx12, 64),
    ] {
        let options = CompileOptions::new(target, ShaderStage::Vertex, wave);
        let compiler = Compiler::new(target);
        let binary = compiler.compile_with_interface(&words, options, &interface);
        if target != TargetIsa::Gfx12 || wave != 64 {
            assert!(binary.is_err());
            continue;
        }
        let binary = binary.unwrap();
        assert_eq!(binary.pgm_rsrc1 >> 29 & 3, 0);
        assert_eq!(binary.pgm_rsrc2 >> 16 & 3, 0);
        assert_eq!(binary.pgm_rsrc2 >> 1 & 31, 2);
        assert!(shader::regalloc::decode_vgpr_blocks(binary.pgm_rsrc1, true) >= 7);
        // V_BFE_U32 v5,s4,0,16 and v6,s4,16,16, before guest code.
        assert_eq!(
            &binary.code[1..5],
            &[0xd6100005, 0x02410004, 0xd6100006, 0x02412004]
        );
        let ir = compiler.analyze(&words, options, &interface).unwrap();
        let mut regs = RegisterAllocator::new(&ir.metadata, options, &interface);
        let lowered = Lowerer::new(options, PrecisionMode::Exact)
            .with_vertex_stage(interface.vertex_stage)
            .with_es_input(interface.es_input)
            .lower(&ir, &mut regs)
            .unwrap();
        let insts: Vec<_> = lowered
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .collect();
        let ids: Vec<_> = insts
            .iter()
            .filter_map(|i| match i.fields {
                Fields::Vop3(f) if i.opcode == 0x210 && f.src[0] == Sgpr(4) => {
                    Some((f.vdst, f.src))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            ids,
            [
                (Vgpr(5), [Sgpr(4), InlineInt(0), InlineInt(16)]),
                (Vgpr(6), [Sgpr(4), InlineInt(16), InlineInt(16)]),
            ]
        );
        let guest = insts
            .iter()
            .position(|i| matches!(i.fields, Fields::Vop1 { src0: Vgpr(5), .. }))
            .unwrap();
        assert_eq!(
            insts[..guest]
                .iter()
                .filter(|i| i.family == F::Vop3 && i.opcode == 0x210)
                .count(),
            2
        );
        let exports: Vec<_> = insts
            .iter()
            .filter_map(|i| match i.fields {
                Fields::Exp(e) if e.target == 20 => Some(e.vsrc[0]),
                _ => None,
            })
            .collect();
        assert_eq!(exports.len(), 1);
        assert!(exports[0] > 18);
        if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
            for i in &insts {
                println!("MESH_IR {} {:?}", i.opcode, i.fields);
            }
        }
    }
}

#[test]
fn direct_mesh_rewrites_only_bound_draw_in_sealed_image() {
    // Two LOADs with pair counts (not word counts), then restore the
    // conventional vertex program and its graphics stage for the UI.
    let layout = DirectMesh::wave64(64, 64, 64).unwrap();
    let src = [
        0xc0039f00, 0x20000, 0, 0x80000000, 1, 0xc0002f00, 16384, 0xc0036300, 0x30000, 0,
        0x80000000, 2, 0xc0017600, 0x8c, 7, 0xc0012d00, 148, 2, 0xc0002f00, 1, 0xc0016900, 0x2a6,
        0, 0xc0017600, 0x89, 0x608c, 0xc0033500, 0x261, 0, 0x261, 0, 0xc0012d00, 3, 2, 0xffff1000,
    ];
    let rewrite = |words: &[u32]| {
        layout.image(
            0x10000,
            words,
            |a| a == 0x20000622500,
            |_, a, n| {
                Ok(match (a, n) {
                    (0x20000, 1) => vec![0x2a6, 0x80020],
                    (0x30000, 2) => vec![0x89, 0x6225, 0x86, 2],
                    _ => vec![],
                })
            },
        )
    };
    let dst = rewrite(&src).unwrap();
    let context = [0x2a6, 0x80020];
    let shader = [0x89, 0x6225, 0x86, 2];
    let borrowed = layout
        .image(
            0x10000,
            &src,
            |a| a == 0x20000622500,
            |_, a, n| {
                Ok(match (a, n) {
                    (0x20000, 1) => &context[..],
                    (0x30000, 2) => &shader[..],
                    _ => &[],
                })
            },
        )
        .unwrap();
    assert_eq!(borrowed, dst);
    assert_eq!(&dst[..15], &src[..15]);
    assert_eq!(&dst[15..28], &layout.launch(148, 16384).unwrap());
    assert_eq!(&dst[28..], &src[18..]);
    let mut changed = src;
    for (at, value) in [
        (0, 0xc0039f01),
        (3, 0),
        (4, 0),
        (4, 2),
        (6, 65536),
        (8, 0x30004),
        (9, 65536),
        (11, 1),
        (15, 0xc0012d01),
        (16, 0),
        (17, 0),
        (22, 0x80020),
        (25, 0x6225),
    ] {
        changed[at] = value;
        assert!(rewrite(&changed).is_err(), "accepted invalid word at {at}");
        changed[at] = src[at];
    }
    assert!(rewrite(&src[5..]).is_err());
    assert!(rewrite(&src[..17]).is_err());
    assert!(rewrite(&src[..18]).is_err());
    let default_instances = rewrite(&[&src[..5], &src[7..]].concat()).unwrap();
    assert_eq!(&default_instances[13..26], &layout.launch(148, 1).unwrap());
    let mut label = [
        0xc0081000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xc0033700, 0x100500, 0x10008, 0, 0, 0xc0064900,
        0x514, 0x23010000, 0x10008, 0, 1, 0, 0, 0xc0053c00, 0x13, 0x10008, 0, 1, 0xffffffff, 0x19,
    ];
    assert_eq!(rewrite(&label).unwrap(), label);
    for target in [0x10000, 0x10004, 0x10024, 0x10028] {
        label[18] = target;
        assert!(rewrite(&label).is_err());
    }
    for protected in [0x10000, 0x20004, 0x3000c] {
        let write = [0xc0033700, 0x100500, protected, 0, 9];
        assert!(rewrite(&[&write[..], &src[..]].concat()).is_err());
    }
    assert!(rewrite(&[0xc0023f00, 0x10000, 0, 0x900004]).is_err());
    let mut huge = vec![0xffff1000; 0xffff8 - src.len()];
    huge.extend(src);
    assert!(rewrite(&huge).is_err());
}
