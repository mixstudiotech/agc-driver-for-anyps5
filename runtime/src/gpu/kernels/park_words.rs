//! Machine words of `park.s`, assembled by `driver/tools/kernels/park.py`
//! with llvm-mc (LLVM 21.1.6, `-arch=amdgcn -mcpu=gfx1013 -mattr=+wavefrontsize64`).
//! Do not edit by hand.

pub const WORDS: [u32; 23] = [
    0xf494_0100, // s_memrealtime s[4:5]
    0x0000_0000,
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0x8006_0304, // s_add_u32 s6, s4, s3
    0x8207_8005, // s_addc_u32 s7, s5, 0
    // wait:
    0xf401_4200, // s_load_dword s8, s[0:1], 0x0 glc dlc
    0xfa00_0000,
    0xf494_0280, // s_memrealtime s[10:11]
    0x0000_0000,
    0xbf8c_c07f, // s_waitcnt lgkmcnt(0)
    0xbf09_0208, // s_cmp_ge_u32 s8, s2
    0xbf85_0005, // s_cbranch_scc1 done
    0x808c_060a, // s_sub_u32 s12, s10, s6
    0x828d_070b, // s_subb_u32 s13, s11, s7
    0xbf84_0002, // s_cbranch_scc0 done
    0xbf8e_007f, // s_sleep 0x7f
    0xbf82_fff4, // s_branch wait
    // done:
    0x7e00_0202, // v_mov_b32_e32 v0, s2
    0x7e02_0280, // v_mov_b32_e32 v1, 0
    0xdc73_9004, // global_store_dword v1, v0, s[0:1] offset:4 glc slc dlc
    0x0000_0001,
    0xbbfd_0000, // s_waitcnt_vscnt null, 0x0
    0xbf81_0000, // s_endpgm
];
