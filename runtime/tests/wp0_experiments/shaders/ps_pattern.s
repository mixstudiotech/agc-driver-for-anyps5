// E-xor pixel program (gfx11.5, wave64): writes (y << 16) | x of the pixel to MRT0 as one
// 32-bit channel. SPI_PS_INPUT_ENA/ADDR = PERSP_CENTER | POS_X_FLOAT | POS_Y_FLOAT, so v[0:1]
// hold the barycentrics and v2, v3 the pixel centre (x + 0.5, y + 0.5).
  v_cvt_u32_f32 v4, v2
  v_cvt_u32_f32 v5, v3
  v_lshl_or_b32 v6, v5, 16, v4
  exp mrt0 v6, off, off, off done
  s_endpgm
