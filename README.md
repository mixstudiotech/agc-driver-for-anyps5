# AnyPS5 GPU Driver

Rust implementation of the PS5 AGC libraries for AnyPS5, translating guest commands
and shaders for native execution on AMD GPUs.

The AMD targets are RDNA 3.5 (`gfx1151`) and RDNA 4 (`gfx1200`).
Game compatibility is under development.

On WDDM, a submission beginning with a driver display-buffer wait is admitted after
earlier graphics batches retire and the buffer is reusable, keeping the graphics
engine available to D3D12 presentation. The original GPU wait preserves ordering.

## Components

On Windows, immutable low-address guest resources use a separate read-only GPU window because
the OS occupies their original GPU addresses. GLOBAL memory operands are relocated without
changing guest pointer values. Copies retain their submission residency and are invalidated
when guest mappings change. This restores the embedded model UVs in the PSR divergent texture
sampling example; it does not provide shared writable storage for low-address resources.

During confirmed process exit, cancelled guest submissions wait for libc to terminate the
process. They do not return a graphics error to a title that is still submitting while the
device drains. The shutdown thread itself continues without waiting for its own exit.

PC-relative shader literals can use captured shader storage even in kernels that write
buffers when guest permissions exclude GPU writes to the original binary. Unproven writers
retain the original storage. This supplies the PSR treelet builder's constant schedule and
three-level traversal color tables without changing guest shaders. The permission proof is
part of translation cache keys and capture format v4; older captures remain unproven.

The PSR denoiser's 6E4_FLOAT image format retains its native packed storage during GPU
ownership and layout transfers. CPU conversion for that format remains unsupported.

- `runtime`: AGC interfaces, GPU submission, memory management, and OS backends.
- `shader`: translation from PS5 `gfx1013` shaders to host ISA.
- `pm4-proc` and `isa-proc`: generated register, packet, and instruction definitions.

## Build

Use Rust and Cargo with a linker for your platform. Linux also requires the
`libdrm` and `libdrm_amdgpu` development libraries.
Run these commands from the repository root, selecting one backend.

Windows (WDDM):

```sh
cargo build -p runtime --release --features wddm --lib
```

Linux (DRM/amdgpu):

```sh
cargo build -p runtime --release --features libdrm-amdgpu --lib
```

## Test

Run the shader unit tests:

```sh
cargo test -p shader --release --lib
```

## License

[MIT](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.txt) for bundled components.
