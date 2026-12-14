//! Only the gfx12 wave64 encoding needs to recover gfx1013's half-wave address.
use shader::{CompileOptions, Compiler, ShaderStage, TargetIsa};

#[test]
fn only_adjacent_permutes_with_an_unchanged_address_share_the_index() {
    let target = TargetIsa::Gfx12;
    let options = CompileOptions::new(target, ShaderStage::Fragment, 64);
    let compiler = Compiler::new(target);
    for (case, first, middle, second, offset, expected) in [
        ("pair", 1, None, 16, 0, 1),
        ("clobber", 16, None, 16, 0, 2),
        ("register", 1, None, 15, 0, 2),
        ("offset", 1, None, 16, 4, 2),
        ("wrapped", 1, None, 16, 128, 1),
        ("exec", 1, Some(0xbefe_04c1), 16, 0, 2),
    ] {
        let mut guest = vec![0xdacc_0000, (first << 24) | 0x0310];
        guest.extend(middle);
        guest.extend([0xdacc_0000 | offset, 0x0500_0200 | second, 0xbf8c_c07f, 0xbf81_0000]);
        let shader = compiler.compile(&guest, options).unwrap();
        let code = shader.program();
        let count = |opcode| code.iter().filter(|&&w| w >> 16 == opcode).count();
        assert_eq!(count(0xd71f), expected, "{case}: {code:08x?}");
        assert_eq!(count(0xd612), expected, "{case}: {code:08x?}");
        assert_eq!(count(0xdacc), 2);
        if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
            println!("GFX12_PERMUTE_PAIR {case} {code:?}");
        }
    }
}

#[test]
fn vgpr_limit_fails_closed_without_overwriting_guest_data() {
    let target = TargetIsa::Gfx12;
    let options = CompileOptions::new(target, ShaderStage::Fragment, 64);
    for (address, offset, fits) in [(253, 4, true), (254, 0, true), (254, 4, false), (255, 0, false)] {
        let guest = [0xdacc_0000 | offset, 0x0100_0300 | address, 0xbf8c_c07f, 0xbf81_0000];
        let compiled = Compiler::new(target).compile(&guest, options);
        if fits {
            compiled.unwrap();
        } else {
            assert!(matches!(compiled, Err(shader::CompileError::OutOfRegisters { .. })));
        }
    }
}

fn compile(target: TargetIsa, wave: u8, op: u32, offset: u32) -> Vec<u32> {
    let guest = [
        0xd800_0000 | (op << 18) | offset,
        0x0100_0310, // v1, v16, v3
        0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
        0xbf81_0000,
    ];
    let options = CompileOptions::new(target, ShaderStage::Fragment, wave);
    Compiler::new(target).compile(&guest, options).unwrap().program().to_vec()
}

#[test]
fn permutes_preserve_independent_half_waves() {
    for op in [0xb2, 0xb3] {
        for offset in [0, 4, 127, 128, 255] {
            for wave in [32, 64] {
                let code = compile(TargetIsa::Gfx12, wave, op, offset);
                if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
                    println!("GFX12_PERMUTE {op} {offset} {wave} {code:?}");
                }
                let count = code.iter().filter(|&&w| w >> 16 == 0xd71f).count();
                assert_eq!(count, usize::from(wave == 64), "{code:08x?}");
            }
            let old = compile(TargetIsa::Gfx115, 64, op, offset);
            assert_eq!(old, compile(TargetIsa::Gfx115, 32, op, offset));
        }
    }
}
