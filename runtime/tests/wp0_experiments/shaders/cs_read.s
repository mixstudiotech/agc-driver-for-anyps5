// E-xor reader (gfx11.5 compute, wave64, 64x1x1 groups over a 256x256 image): loads texel
// (x, y) through the T# in s[0:7] and stores it to s[8:9] + (y * 256 + x) * 4. s10 is the
// group id x (USER_SGPR 10, TGID_X_EN); v0 the local id (x in [9:0] on gfx11).
  v_and_b32 v1, 0x3ff, v0
  v_lshl_add_u32 v1, s10, 6, v1
  v_and_b32 v2, 0xff, v1
  v_lshrrev_b32 v3, 8, v1
  image_load v4, v[2:3], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
  v_lshlrev_b32 v5, 2, v1
  s_waitcnt vmcnt(0)
  global_store_b32 v5, v4, s[8:9]
  s_endpgm
