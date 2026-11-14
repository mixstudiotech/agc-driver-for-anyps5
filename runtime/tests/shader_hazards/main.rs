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
