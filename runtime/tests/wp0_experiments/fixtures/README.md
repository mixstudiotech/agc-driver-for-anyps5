`occlusion_clear_gs.bin` and `occlusion_clear_ps.bin` are the unmodified gfx10.1.3
program words extracted from SDK 10's `agc_occlusion_queries` application. The
vertex program selects its fullscreen gray triangle with user SGPR 0 = `0xffffffff`;
its single parameter is `(0.5, 0.5, 0.5, 1)`. The pixel program returns that parameter.
The hardware fixture compiles these words with the current translator and relocates
the original program data and attribute ring to its own live allocations.

Guest SHA-256:

- GS: `4a0ae63d9091426baa45ffd97a5b9f939534f1b33a766df2843096359d7c7960`
- PS: `abfc95612c7f5a2fff9d47058bc6b052751287fc866fee0c51e6e1db7b4f8cb9`

The shader interface and register inputs come from the same application's shader
metadata and the first draw of the `diag-occlusion` capture. The fixture expects
RGBA8 sRGB `(188, 188, 188, 255)` at every pixel and checks the allocation guards.
