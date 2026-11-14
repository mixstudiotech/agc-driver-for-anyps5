# SDK occlusion clear shader fixture

`occlusion_clear_gs.bin` is the original 752-byte guest gfx1013 Shader::gs_text bytecode from the locally installed SDK 10.000 `api_agc/agc_occlusion_queries` ELF. It includes the PC-relative 144-byte vertex position table at byte 0x1b0. The original shader header declares shader_size=752 and embedded_constant_buffer_size_dqw=9.

SHA256: 4a0ae63d9091426baa45ffd97a5b9f939534f1b33a766df2843096359d7c7960.

The fixture verifies that constant buffer reads can use a bounded immutable GPU copy while GETPC values remain the original guest addresses. Runtime hardware fixtures retain their own exact copy and test native pixels using current translation.
