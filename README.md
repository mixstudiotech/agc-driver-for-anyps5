# AnyPS5 GPU Driver

Rust implementation of the PS5 AGC libraries for AnyPS5, translating guest commands
and shaders for native execution on AMD GPUs.

The AMD targets are RDNA 3.5 (`gfx1151`) and RDNA 4 (`gfx1200`).
Game compatibility is under development.

The Windows VideoOut title can show `FPS: ... | Shaders: N` with the matching
VideoOut module. `AgcDriverCompiledShaders` reports successfully compiled and
placed program variants, including runtime kernels; cache hits and failed
translations do not increase it. The query reads an atomic counter without
waiting for the compiler. Titles refresh with the existing frame-driven FPS
update, approximately every two seconds while frames are presented.

Computed shader calls and jumps retain guest PCs and return addresses. When the
guest leaves no free dispatch SGPR block, the translator saves borrowed SGPRs in
a dedicated VGPR and routes dynamic entries through restore pads. Static paths
enter the original blocks directly. Source/destination overlap, linked code
regions, zero EXEC and scalar condition sources retain their instruction semantics.
The wide dispatch path also handles a shader's own code span crossing a 4 GiB
boundary; linked regions retain their existing per-region address constraints.

PRT imports retry ranges temporarily refused while guest mappings change. Successful
runs stay bound, deferred pages retain sparse zero mappings, and later synchronization
retries them even when the sparse snapshot generation is unchanged. Hard import errors
still propagate, with unvisited retry ranges retained.

Import planning keeps physical page identities and cache policies in separate contiguous
vectors. Identity-only scans avoid loading policy/padding bytes; matching still includes
both identity and policy. CPU measurements confirm faster construction and ID copies,
while full-plan timings vary. No game frame-rate gain is established by this change.

On WDDM, a submission beginning with a driver display-buffer wait is admitted after
earlier graphics batches retire and the buffer is reusable, keeping the graphics
engine available to D3D12 presentation. The original GPU wait preserves ordering.

Whole-range guest mapping invalidations can restore private texture mirrors while
earlier guest queues retain the old allocation. The exact invalidated bytes must
cover each physical run, and Driver conversions must have completed. Old storage
remains retained by both GPU uses and pending paging operations. Partial ranges
and pending Driver work still report Busy without removing image marks.

DMA commands retain their seven-dword ABI and use the hardware's 26-bit byte
count. Graphics acquire engine patches select ME/PFP for ordinary and compound
PWS commands; compound commands retain a validated, copyable footprint for later
patching, cancellation and predication. MEC engine 1 remains unsupported.

WDDM submissions contain at most eight IBs. Guest batches use at most six stubs,
leaving space for the preamble and main state replay. Each complete batch retains
its existing state restoration and resource lifetime; oversized raw requests fail
before reaching the KMD.

GTA V scene validation remains open. The loading-path fixes have native regression
coverage, but no controllable 3D scene or complete game pass is claimed.

Sparse texture mirrors retain exact live byte ranges across page-closed mapping
changes. Rebound pages are converted before their next guest submission, including
without another flip or shader report. Refreshes update dirty texels and initialize
only newly private pages. Retained fragments share one charged physical backing,
which stays alive through both GPU references and paging fences. Subpage releases
restore their complete shared-page owner group only when every owner is idle.
Busy release and sparse-mapping transactions retain their work for retry.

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
