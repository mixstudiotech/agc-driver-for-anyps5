//! Machine words of the experiments' host shaders in `shaders/`, assembled by
//! `driver/tools/kernels/wp0_shaders.py` with llvm-mc (LLVM 21.1.6, `-arch=amdgcn -mcpu=gfx1151 -mattr=+wavefrontsize64`).
//! Do not edit by hand.

pub const VS_QUAD: [u32; 36] = [
    0xbefe_01c1, // s_mov_b64 exec, -1
    0x9308_ff03, // s_bfe_u32 s8, s3, 0x80008
    0x0008_0008,
    0x8b09_ff03, // s_and_b32 s9, s3, 0xff
    0x0000_00ff,
    0xd71f_000a, // v_mbcnt_lo_u32_b32 v10, -1, 0
    0x0001_00c1,
    0xd720_000a, // v_mbcnt_hi_u32_b32 v10, -1, v10
    0x0002_14c1,
    0xbe8a_017e, // s_mov_b64 s[10:11], exec
    0x7d98_1408, // v_cmpx_gt_u32_e32 s8, v10
    0xf800_0941, // exp prim v0, off, off, off done
    0x0000_0000,
    0xbefe_010a, // s_mov_b64 exec, s[10:11]
    0x7d98_1409, // v_cmpx_gt_u32_e32 s9, v10
    0xd519_000b, // v_lshrrev_b32_e64 v11, v5, 50
    0x0001_6505,
    0x3616_1681, // v_and_b32_e32 v11, 1, v11
    0x7e16_0d0b, // v_cvt_f32_u32_e32 v11, v11
    0xd613_000b, // v_fma_f32 v11, v11, 2.0, -1.0
    0x03cd_e90b,
    0xd519_000c, // v_lshrrev_b32_e64 v12, v5, 44
    0x0001_5905,
    0x3618_1881, // v_and_b32_e32 v12, 1, v12
    0x7e18_0d0c, // v_cvt_f32_u32_e32 v12, v12
    0xd613_000c, // v_fma_f32 v12, v12, 2.0, -1.0
    0x03cd_e90c,
    0xd613_000d, // v_fma_f32 v13, v11, 0x3e800000, 0.5
    0x03c1_ff0b,
    0x3e80_0000,
    0x561a_18ff, // v_fmac_f32_e32 v13, 0x3e000000, v12
    0x3e00_0000,
    0x7e1c_02f2, // v_mov_b32_e32 v14, 1.0
    0xf800_08cf, // exp pos0 v11, v12, v13, v14 done
    0x0e0d_0c0b,
    0xbfb0_0000, // s_endpgm
];

pub const PS_PATTERN: [u32; 7] = [
    0x7e08_0f02, // v_cvt_u32_f32_e32 v4, v2
    0x7e0a_0f03, // v_cvt_u32_f32_e32 v5, v3
    0xd656_0006, // v_lshl_or_b32 v6, v5, 16, v4
    0x0411_2105,
    0xf800_0801, // exp mrt0 v6, off, off, off done
    0x0000_0006,
    0xbfb0_0000, // s_endpgm
];

pub const VS_RECORD: [u32; 36] = [
    0xbefe_01c1, // s_mov_b64 exec, -1
    0xbe94_00ff, // s_mov_b32 s20, 0xa5a5a5a5
    0xa5a5_a5a5,
    0xbe95_00ff, // s_mov_b32 s21, 0x5a5a5a5a
    0x5a5a_5a5a,
    0x9308_ff03, // s_bfe_u32 s8, s3, 0x80008
    0x0008_0008,
    0x8b09_ff03, // s_and_b32 s9, s3, 0xff
    0x0000_00ff,
    0xd71f_000a, // v_mbcnt_lo_u32_b32 v10, -1, 0
    0x0001_00c1,
    0xd720_000a, // v_mbcnt_hi_u32_b32 v10, -1, v10
    0x0002_14c1,
    0xbe8a_017e, // s_mov_b64 s[10:11], exec
    0x7d98_1408, // v_cmpx_gt_u32_e32 s8, v10
    0xf800_0941, // exp prim v0, off, off, off done
    0x0000_0000,
    0xbefe_010a, // s_mov_b64 exec, s[10:11]
    0x7d94_1480, // v_cmpx_eq_u32_e32 0, v10
    0x7e18_0208, // v_mov_b32_e32 v12, s8
    0x7e1a_02ff, // v_mov_b32_e32 v13, 0xff0
    0x0000_0ff0,
    0xdcd6_0000, // global_atomic_add_u32 v13, v12, s[20:21]
    0x0014_0c0d,
    0xbefe_010a, // s_mov_b64 exec, s[10:11]
    0x7d98_1409, // v_cmpx_gt_u32_e32 s9, v10
    0x301a_0a82, // v_lshlrev_b32_e32 v13, 2, v5
    0x7e18_0281, // v_mov_b32_e32 v12, 1
    0xdcd6_0000, // global_atomic_add_u32 v13, v12, s[20:21]
    0x0014_0c0d,
    0x7e16_0280, // v_mov_b32_e32 v11, 0
    0x7e1c_02f2, // v_mov_b32_e32 v14, 1.0
    0xbc7c_0000, // s_waitcnt_vscnt null, 0x0
    0xf800_08cf, // exp pos0 v11, v11, v11, v14 done
    0x0e0b_0b0b,
    0xbfb0_0000, // s_endpgm
];

pub const CS_READ: [u32; 14] = [
    0x3602_00ff, // v_and_b32_e32 v1, 0x3ff, v0
    0x0000_03ff,
    0xd646_0001, // v_lshl_add_u32 v1, s10, 6, v1
    0x0405_0c0a,
    0x3604_02ff, // v_and_b32_e32 v2, 0xff, v1
    0x0000_00ff,
    0x3206_0288, // v_lshrrev_b32_e32 v3, 8, v1
    0xf000_0184, // image_load v4, v[2:3], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
    0x0000_0402,
    0x300a_0282, // v_lshlrev_b32_e32 v5, 2, v1
    0xbf89_03f7, // s_waitcnt vmcnt(0)
    0xdc6a_0000, // global_store_b32 v5, v4, s[8:9]
    0x0008_0405,
    0xbfb0_0000, // s_endpgm
];

pub const VS_PROBE: [u32; 121] = [
    0xbe96_017e, // s_mov_b64 s[22:23], exec
    0xbefe_01c1, // s_mov_b64 exec, -1
    0xbe94_00ff, // s_mov_b32 s20, 0xa5a5a5a5
    0xa5a5_a5a5,
    0xbe95_00ff, // s_mov_b32 s21, 0x5a5a5a5a
    0x5a5a_5a5a,
    0xd71f_0014, // v_mbcnt_lo_u32_b32 v20, -1, 0
    0x0001_00c1,
    0xd720_0014, // v_mbcnt_hi_u32_b32 v20, -1, v20
    0x0002_28c1,
    0x3028_2887, // v_lshlrev_b32_e32 v20, 7, v20
    0x7e2a_0200, // v_mov_b32_e32 v21, s0
    0xdc6a_0000, // global_store_b32 v20, v21, s[20:21]
    0x0014_1514,
    0x7e2a_0201, // v_mov_b32_e32 v21, s1
    0xdc6a_0004, // global_store_b32 v20, v21, s[20:21] offset:4
    0x0014_1514,
    0x7e2a_0202, // v_mov_b32_e32 v21, s2
    0xdc6a_0008, // global_store_b32 v20, v21, s[20:21] offset:8
    0x0014_1514,
    0x7e2a_0203, // v_mov_b32_e32 v21, s3
    0xdc6a_000c, // global_store_b32 v20, v21, s[20:21] offset:12
    0x0014_1514,
    0x7e2a_0204, // v_mov_b32_e32 v21, s4
    0xdc6a_0010, // global_store_b32 v20, v21, s[20:21] offset:16
    0x0014_1514,
    0x7e2a_0205, // v_mov_b32_e32 v21, s5
    0xdc6a_0014, // global_store_b32 v20, v21, s[20:21] offset:20
    0x0014_1514,
    0x7e2a_0206, // v_mov_b32_e32 v21, s6
    0xdc6a_0018, // global_store_b32 v20, v21, s[20:21] offset:24
    0x0014_1514,
    0x7e2a_0207, // v_mov_b32_e32 v21, s7
    0xdc6a_001c, // global_store_b32 v20, v21, s[20:21] offset:28
    0x0014_1514,
    0x7e2a_0208, // v_mov_b32_e32 v21, s8
    0xdc6a_0020, // global_store_b32 v20, v21, s[20:21] offset:32
    0x0014_1514,
    0x7e2a_0209, // v_mov_b32_e32 v21, s9
    0xdc6a_0024, // global_store_b32 v20, v21, s[20:21] offset:36
    0x0014_1514,
    0x7e2a_020a, // v_mov_b32_e32 v21, s10
    0xdc6a_0028, // global_store_b32 v20, v21, s[20:21] offset:40
    0x0014_1514,
    0x7e2a_020b, // v_mov_b32_e32 v21, s11
    0xdc6a_002c, // global_store_b32 v20, v21, s[20:21] offset:44
    0x0014_1514,
    0x7e2a_020c, // v_mov_b32_e32 v21, s12
    0xdc6a_0030, // global_store_b32 v20, v21, s[20:21] offset:48
    0x0014_1514,
    0x7e2a_020d, // v_mov_b32_e32 v21, s13
    0xdc6a_0034, // global_store_b32 v20, v21, s[20:21] offset:52
    0x0014_1514,
    0x7e2a_020e, // v_mov_b32_e32 v21, s14
    0xdc6a_0038, // global_store_b32 v20, v21, s[20:21] offset:56
    0x0014_1514,
    0x7e2a_020f, // v_mov_b32_e32 v21, s15
    0xdc6a_003c, // global_store_b32 v20, v21, s[20:21] offset:60
    0x0014_1514,
    0xdc6a_0040, // global_store_b32 v20, v0, s[20:21] offset:64
    0x0014_0014,
    0xdc6a_0044, // global_store_b32 v20, v1, s[20:21] offset:68
    0x0014_0114,
    0xdc6a_0048, // global_store_b32 v20, v2, s[20:21] offset:72
    0x0014_0214,
    0xdc6a_004c, // global_store_b32 v20, v3, s[20:21] offset:76
    0x0014_0314,
    0xdc6a_0050, // global_store_b32 v20, v4, s[20:21] offset:80
    0x0014_0414,
    0xdc6a_0054, // global_store_b32 v20, v5, s[20:21] offset:84
    0x0014_0514,
    0xdc6a_0058, // global_store_b32 v20, v6, s[20:21] offset:88
    0x0014_0614,
    0xdc6a_005c, // global_store_b32 v20, v7, s[20:21] offset:92
    0x0014_0714,
    0xdc6a_0060, // global_store_b32 v20, v8, s[20:21] offset:96
    0x0014_0814,
    0xdc6a_0064, // global_store_b32 v20, v9, s[20:21] offset:100
    0x0014_0914,
    0x7e2a_0216, // v_mov_b32_e32 v21, s22
    0xdc6a_0068, // global_store_b32 v20, v21, s[20:21] offset:104
    0x0014_1514,
    0x7e2a_0217, // v_mov_b32_e32 v21, s23
    0xdc6a_006c, // global_store_b32 v20, v21, s[20:21] offset:108
    0x0014_1514,
    0xbc7c_0000, // s_waitcnt_vscnt null, 0x0
    0x9308_ff03, // s_bfe_u32 s8, s3, 0x80008
    0x0008_0008,
    0x8b09_ff03, // s_and_b32 s9, s3, 0xff
    0x0000_00ff,
    0xd71f_000a, // v_mbcnt_lo_u32_b32 v10, -1, 0
    0x0001_00c1,
    0xd720_000a, // v_mbcnt_hi_u32_b32 v10, -1, v10
    0x0002_14c1,
    0xbe8a_017e, // s_mov_b64 s[10:11], exec
    0x7d98_1408, // v_cmpx_gt_u32_e32 s8, v10
    0xf800_0941, // exp prim v0, off, off, off done
    0x0000_0000,
    0xbefe_010a, // s_mov_b64 exec, s[10:11]
    0x7d98_1409, // v_cmpx_gt_u32_e32 s9, v10
    0xd519_000b, // v_lshrrev_b32_e64 v11, v5, 50
    0x0001_6505,
    0x3616_1681, // v_and_b32_e32 v11, 1, v11
    0x7e16_0d0b, // v_cvt_f32_u32_e32 v11, v11
    0xd613_000b, // v_fma_f32 v11, v11, 2.0, -1.0
    0x03cd_e90b,
    0xd519_000c, // v_lshrrev_b32_e64 v12, v5, 44
    0x0001_5905,
    0x3618_1881, // v_and_b32_e32 v12, 1, v12
    0x7e18_0d0c, // v_cvt_f32_u32_e32 v12, v12
    0xd613_000c, // v_fma_f32 v12, v12, 2.0, -1.0
    0x03cd_e90c,
    0xd613_000d, // v_fma_f32 v13, v11, 0x3e800000, 0.5
    0x03c1_ff0b,
    0x3e80_0000,
    0x561a_18ff, // v_fmac_f32_e32 v13, 0x3e000000, v12
    0x3e00_0000,
    0x7e1c_02f2, // v_mov_b32_e32 v14, 1.0
    0xf800_08cf, // exp pos0 v11, v12, v13, v14 done
    0x0e0d_0c0b,
    0xbfb0_0000, // s_endpgm
];
