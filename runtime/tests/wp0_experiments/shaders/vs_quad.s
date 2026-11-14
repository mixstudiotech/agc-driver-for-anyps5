// E-xor vertex program: an NGG passthrough primitive shader (gfx11.5, wave64) drawing two
// triangles that cover the viewport. Vertex v (0..5) sits at x = bit v of 0b110010 ? 1 : -1,
// y = bit v of 0b101100 ? 1 : -1, z = 0.5 + x / 4 + y / 8, w = 1.
// Inputs (radv_shader_args.c, merged ES+GS on gfx11): s3 merged_wave_info (vertices in
// [7:0], primitives in [15:8]); v0 the packed primitive (passthrough); v5 VertexID.
// Merged ES-GS waves launch with EXEC holding only lane 0 (measured on mix with vs_probe):
// set all lanes first, as LLVM does for merged shaders (ac_init_exec_full_mask).
  s_mov_b64 exec, -1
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
