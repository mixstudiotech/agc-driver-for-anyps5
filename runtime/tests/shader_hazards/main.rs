//! Hazards whose start reaches an instruction only around a loop (D126: the forward rules
//! iterate block entry states to a fixpoint before any fix goes in).
use shader::{CompileOptions, Compiler, ShaderStage, TargetIsa};

/// gfx11 `s_waitcnt_depctr sa_sdst(0)`.
const WAIT_SA_SDST: u32 = 0xbf88_fffe;
/// gfx11 `s_mov_b64 vcc, s[4:5]`.
const HOST_MOV_VCC: u32 = 0xbeea_0104;

#[test]
fn a_lane_mask_read_reaches_the_write_through_the_back_edge() {
    let looped = [
        0xbeea_0404, // s_mov_b64 vcc, s[4:5]
        0x0208_0702, // v_cndmask_b32 v4, v2, v3, vcc
        0xbf85_fffd, // s_cbranch_scc1 back to the s_mov_b64
        0xbf81_0000, // s_endpgm
    ];
    let mut straight = looped;
    straight[2] = 0xbf80_0000; // s_nop 0
    for target in [TargetIsa::Gfx11, TargetIsa::Gfx115] {
        let options = CompileOptions::new(target, ShaderStage::Fragment, 64);
        let code = |words: &[u32]| Compiler::new(target).compile(words, options).unwrap().program().to_vec();
        let waited = |code: &[u32]| code.windows(2).any(|pair| pair == [HOST_MOV_VCC, WAIT_SA_SDST]);
        assert!(waited(&code(&looped)), "{target:?}");
        assert!(!waited(&code(&straight)), "{target:?}");
    }
}

#[test]
fn gfx12_scalar_write_reaches_the_loop_header_only_on_a_back_edge() {
    const READ: u32 = 0x0600_0204; // VALU reads s4
    const WRITE: u32 = 0xbe84_0381; // s_mov_b32 s4, 1
    const NOP: u32 = 0xbf80_0000;
    const END: u32 = 0xbf81_0000;
    let compiler = Compiler::new(TargetIsa::Gfx12);
    for wave in [32, 64] {
        let options = CompileOptions::new(TargetIsa::Gfx12, ShaderStage::Compute, wave);
        for split in [false, true] {
            // A conditional jump to the next instruction splits the loop in two.
            let middle = if split { 0xbf84_0000 } else { NOP };
            for back in [false, true] {
                let tail = if back { 0xbf85_fffc } else { NOP };
                let binary = compiler.compile(&[READ, middle, WRITE, tail, END], options).unwrap();
                let code = binary.program();
                let at = code.iter().position(|&word| word == READ).unwrap();
                let prev = at.checked_sub(1).map(|i| code[i]);
                assert_eq!(prev == Some(WAIT_SA_SDST), back, "{code:08x?}");
                if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
                    println!("GFX12_HEADER_WAIT {wave} {} {} {}", u8::from(split), u8::from(back), prev.unwrap_or(0));
                }
            }
        }
    }
}
