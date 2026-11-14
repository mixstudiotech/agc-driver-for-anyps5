// Diagnostic vertex program: vs_quad, after first storing what each lane was launched with.
// s[20:21] is the probe buffer, patched into the two literals (0xa5a5a5a5 low, 0x5a5a5a5a
// high). EXEC is first saved to s[22:23] and set to all lanes (merged waves launch with lane 0
// only); lane L then writes s0..s15 to dwords 32L..32L+15, v0..v9 to dwords 32L+16..32L+25 and the
// launch EXEC to 32L+26..27.
  s_mov_b64 s[22:23], exec
  s_mov_b64 exec, -1
  s_mov_b32 s20, 0xa5a5a5a5
  s_mov_b32 s21, 0x5a5a5a5a
  v_mbcnt_lo_u32_b32 v20, -1, 0
  v_mbcnt_hi_u32_b32 v20, -1, v20
  v_lshlrev_b32 v20, 7, v20
  v_mov_b32 v21, s0
  global_store_b32 v20, v21, s[20:21]
  v_mov_b32 v21, s1
  global_store_b32 v20, v21, s[20:21] offset:4
  v_mov_b32 v21, s2
  global_store_b32 v20, v21, s[20:21] offset:8
  v_mov_b32 v21, s3
  global_store_b32 v20, v21, s[20:21] offset:12
  v_mov_b32 v21, s4
  global_store_b32 v20, v21, s[20:21] offset:16
  v_mov_b32 v21, s5
  global_store_b32 v20, v21, s[20:21] offset:20
  v_mov_b32 v21, s6
  global_store_b32 v20, v21, s[20:21] offset:24
  v_mov_b32 v21, s7
  global_store_b32 v20, v21, s[20:21] offset:28
  v_mov_b32 v21, s8
  global_store_b32 v20, v21, s[20:21] offset:32
  v_mov_b32 v21, s9
  global_store_b32 v20, v21, s[20:21] offset:36
  v_mov_b32 v21, s10
  global_store_b32 v20, v21, s[20:21] offset:40
  v_mov_b32 v21, s11
  global_store_b32 v20, v21, s[20:21] offset:44
  v_mov_b32 v21, s12
  global_store_b32 v20, v21, s[20:21] offset:48
  v_mov_b32 v21, s13
  global_store_b32 v20, v21, s[20:21] offset:52
  v_mov_b32 v21, s14
  global_store_b32 v20, v21, s[20:21] offset:56
  v_mov_b32 v21, s15
  global_store_b32 v20, v21, s[20:21] offset:60
  global_store_b32 v20, v0, s[20:21] offset:64
  global_store_b32 v20, v1, s[20:21] offset:68
  global_store_b32 v20, v2, s[20:21] offset:72
  global_store_b32 v20, v3, s[20:21] offset:76
  global_store_b32 v20, v4, s[20:21] offset:80
  global_store_b32 v20, v5, s[20:21] offset:84
  global_store_b32 v20, v6, s[20:21] offset:88
  global_store_b32 v20, v7, s[20:21] offset:92
  global_store_b32 v20, v8, s[20:21] offset:96
  global_store_b32 v20, v9, s[20:21] offset:100
  v_mov_b32 v21, s22
  global_store_b32 v20, v21, s[20:21] offset:104
  v_mov_b32 v21, s23
  global_store_b32 v20, v21, s[20:21] offset:108
  s_waitcnt_vscnt null, 0x0
  s_bfe_u32 s8, s3, 0x80008
  s_and_b32 s9, s3, 0xff
  v_mbcnt_lo_u32_b32 v10, -1, 0
  v_mbcnt_hi_u32_b32 v10, -1, v10
  s_mov_b64 s[10:11], exec
  v_cmpx_gt_u32 s8, v10
  exp prim v0, off, off, off done
  s_mov_b64 exec, s[10:11]
  v_cmpx_gt_u32 s9, v10
  v_lshrrev_b32 v11, v5, 0x32
  v_and_b32 v11, 1, v11
  v_cvt_f32_u32 v11, v11
  v_fma_f32 v11, v11, 2.0, -1.0
  v_lshrrev_b32 v12, v5, 0x2c
  v_and_b32 v12, 1, v12
  v_cvt_f32_u32 v12, v12
  v_fma_f32 v12, v12, 2.0, -1.0
  v_fma_f32 v13, v11, 0.25, 0.5
  v_fmac_f32 v13, 0x3e000000, v12
  v_mov_b32 v14, 1.0
  exp pos0 v11, v12, v13, v14 done
  s_endpgm
