//! The shader debugger's breakpoint probes (`shader::debug_probe`, D144, D145).

use shader::debug_probe::DebugProbe;
use shader::{CompileOptions, Compiler, ShaderArtifact, ShaderInterface, ShaderStage, TargetIsa};

#[cfg(all(windows, feature = "wddm"))]
mod gpu;

/// Where the test program is, as a guest address.
const BASE: u64 = 0x1000_0000;
/// With the output's V# in s[0:3] and the workgroup's X in s4:
/// `s_mov_b32 s5, 0x12345678`, `v_mov_b32 v1, 0xabcd0000`, `v_add_nc_u32 v2, 7, v0`,
/// `v_lshlrev_b32 v6, 2, v0`, `ds_write_b32 v6, v2` (each thread's v2 into the LDS),
/// `s_cmp_eq_u32 s5, 0x12345678`, then at [`BREAK`] `s_cselect_b32 s6, 5, 9`,
/// `v_add_nc_u32 v3, s6, v2`, `v_lshl_add_u32 v5, s4, 6, v0`,
/// `buffer_store_dword v3, v5, s[0:3], 0 idxen`, `s_endpgm`: each thread stores 12 plus its ID
/// when the wave goes on from the breakpoint with SCC, v0 and EXEC as they were.
const PROGRAM: [u32; 17] = [
    0xbe85_03ff, 0x1234_5678, 0x7e02_02ff, 0xabcd_0000, 0x4a04_0087, 0x340c_0082, 0xd834_0000, 0x0000_0206,
    0xbf06_ff05, 0x1234_5678, 0x8506_8985, 0x4a06_0406, 0xd746_0005, 0x0401_0c04, 0xe070_2000, 0x8000_0305,
    0xbf81_0000,
];
const BREAK: u64 = BASE + 40;
/// The guest instructions before [`BREAK`].
const BEFORE: u32 = 6;
/// COMPUTE_PGM_RSRC2: four user SGPRs, TGID_X_EN, 512 bytes of LDS.
const RSRC2: u32 = 4 << 1 | 1 << 7 | 1 << 15;

fn compile(target: TargetIsa, wave: u8, probe: Option<DebugProbe>) -> ShaderArtifact {
    let interface = ShaderInterface { guest_pgm_rsrc2: Some(RSRC2), guest_code_address: Some(BASE), debug_probe: probe, ..ShaderInterface::default() };
    Compiler::new(target).compile_with_interface(&PROGRAM, CompileOptions::new(target, ShaderStage::Compute, wave), &interface).unwrap()
}

/// Every wave stops at [`BREAK`].
fn probe(buffer: u64, capacity: u32) -> DebugProbe {
    let mut breakpoints = [0; shader::debug_probe::BREAKPOINTS];
    breakpoints[0] = BREAK;
    DebugProbe { buffer, capacity, breakpoints, breaks: [0, u32::MAX], ..DebugProbe::default() }
}

#[test]
fn a_probe_keeps_the_registers_the_dispatch_gives() {
    for target in [TargetIsa::Gfx103, TargetIsa::Gfx11, TargetIsa::Gfx115] {
        for wave in [32, 64] {
            let plain = compile(target, wave, None);
            let probed = compile(target, wave, Some(probe(0x200_0000_0000, 4)));
            assert_eq!(probed.pgm_rsrc1 & 0x3f, plain.pgm_rsrc1 & 0x3f, "{target:?} wave{wave}: VGPR blocks");
            assert_eq!(probed.pgm_rsrc2, plain.pgm_rsrc2, "{target:?} wave{wave}");
            assert!(probed.code.len() > plain.code.len() + 20, "{target:?} wave{wave}: the probe is there");
        }
    }
}
