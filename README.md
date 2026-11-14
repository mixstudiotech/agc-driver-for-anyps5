# AnyPS5 GPU Driver

Rust implementation of the PS5 AGC libraries for AnyPS5, translating guest commands
and shaders for native execution on AMD GPUs.

The AMD targets are RDNA 3.5 (`gfx1151`) and RDNA 4 (`gfx1200`).
Game compatibility is under development.

## Components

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
