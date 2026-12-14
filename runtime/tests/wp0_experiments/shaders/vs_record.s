// E-idx vertex program (gfx11.5, wave64, NGG passthrough, rasterization killed): counts the
// VertexIDs it is given and the primitives of each wave. s[20:21] is the result buffer, patched
// into the two literals (0xa5a5a5a5 low, 0x5a5a5a5a high): dword v counts VertexID v, dword 1020
// sums the primitives.
// Merged ES-GS waves launch with EXEC holding only lane 0 (measured on mix with vs_probe):
// set all lanes first, as LLVM does for merged shaders (ac_init_exec_full_mask).
  s_mov_b64 exec, -1
  s_mov_b32 s20, 0xa5a5a5a5
  s_mov_b32 s21, 0x5a5a5a5a
  s_bfe_u32 s8, s3, 0x80008
  s_and_b32 s9, s3, 0xff
  v_mbcnt_lo_u32_b32 v10, -1, 0
  v_mbcnt_hi_u32_b32 v10, -1, v10
  s_mov_b64 s[10:11], exec
  v_cmpx_gt_u32 s8, v10
  exp prim v0, off, off, off done
  s_mov_b64 exec, s[10:11]
  v_cmpx_eq_u32 0, v10
  v_mov_b32 v12, s8
  v_mov_b32 v13, 0xff0
  global_atomic_add_u32 v13, v12, s[20:21]
  s_mov_b64 exec, s[10:11]
  v_cmpx_gt_u32 s9, v10
  v_lshlrev_b32 v13, 2, v5
  v_mov_b32 v12, 1
  global_atomic_add_u32 v13, v12, s[20:21]
  v_mov_b32 v11, 0
  v_mov_b32 v14, 1.0
  s_waitcnt_vscnt null, 0x0
  exp pos0 v11, v11, v11, v14 done
  s_endpgm
