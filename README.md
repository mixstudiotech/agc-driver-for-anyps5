# AnyPS5 GPU Driver

Rust implementation of the PS5 AGC libraries for AnyPS5, translating guest commands
and shaders for native execution on AMD GPUs.

The AMD targets are RDNA 3.5 (`gfx1151`) and `gfx12` (including RX 9070 `gfx1201`).
Game compatibility is under development.

The Windows backend keeps the Radeon 8060S as its default device. Set
`APS5_WDDM_DEVICE_ID=7550` to select the RX 9070 explicitly; selection never falls
back to another GPU. RX 9070 bring-up on KMD 32.0.32029.2010 has passed native
device-memory access, graphics/MEC command writes, topology queries and a translated
compute shader writing a checked result. The queried device has 4 shader engines
and 56 enabled CUs. The RX 9070 also passed the simple AGC compute sample and a
128 x 128 imported Addr3 display tile comparison. The December 14 RX 9070 run
of the single-triangle sample presented 180 frames. The matching build stalled
on the first graphics batch of the deferred rendering tutorial and generated
a WATCHDOG dump. Both sealed graphics ring samples passed with the explicit
linear submission setting on the RX 9070.
Linux gfx12 queues require topology discovery and currently report unsupported.

### Geometry shader input and primitive export on gfx12

The experimental setting `APS5_AGC_GFX12_GEOMETRY4=1` selects a limited vertex
ES and geometry GS ABI for four-DWORD records with up to three input vertices.
It requires a declared subgroup output bound from 1 to 256. Enable it only
for non-adjacency primitives. Passthrough, tessellation and fast launch keep
their existing paths. The shader cache and version 6 snapshots distinguish
this ABI from ordinary vertex and domain inputs.

The prologue unpacks vertex indices into guest DWORD offsets after preserving
the primitive ID. The encoder repacks primitive exports and keeps all three
edge flags and NULL. The offline test at `runtime/tests/shader_geometry`
checks the lowered instructions and the resource count for both wave sizes.
Its Z3 replay covers the integer expressions in the trace. Hardware rendering
of the new path remains unverified.

### Reading expanded 4x samples on gfx12

`APS5_AGC_GFX12_EXPANDED_MSAA4=1` is restricted to workloads with four
independent, fully stored color samples and in-bounds loads. For compute
IMAGE_LOAD of X or XY, the generated code checks the original descriptor
for 2D FMASK8_S4_F4 before conversion or reporting. In that case it returns
four 4-bit fragment pointers in X and zero in Y if requested. Ordinary loads
keep descriptor conversion and reporting. The in-place pass excludes
definitions reaching a guarded read. Independent descriptors and full
reloads of the same registers remain eligible. The guard adds branches
and drains memory counters at the join. Keep it off for compressed data, unknown or missing
samples, EQAA, or uses depending on fragment sharing. Hardware resolve and
the producer's MSAA storage semantics require separate validation.

### Full depth clears on gfx12

`APS5_AGC_GFX12_D32_CLEAR=1` enables an experimental WDDM path for immutable
StateBuffer submissions. It recognizes one display wait, two complete toolkit
fills, a compute flush and invalidate, then the first context LOAD. The second
fill must clear the entire HTILE allocation of a recorded single-layer,
single-sample, stencil-free Z32 target. The original 17 guest register pairs
supply the exact float. Two values in the same 14-bit bin remain distinct.

The driver retains the HTILE write and checks the live table, mapping generation,
GPU access, imported spans and alias information. A synchronized CP DMA fill
covers the padded depth plane and a terminal chain resumes at the LOAD.
Unrecognized prefixes keep the original submission. An unproven allocation
blocks an otherwise matched clear. Use ordinary graphics stubs with this option.
The range proofs in `runtime/tests/htile/prove.py --trace` cover the emitted
DMA intervals. Device cache visibility, output and cost remain unverified.

### Shader dependency checks on gfx12

The encoder visits scalar operands in order without building instruction-local
vectors. For loops it revisits a block only after an incoming state grows.
It merges adjacent waits and rebuilds only the blocks needing extra instructions.
The offline `shader_hazards` tests cover both wave sizes and single-block and
split loops. Run `runtime/tests/shader_hazards/prove_gfx12.py` with the
`APS5_GFX12_PROOF_TRACE=1` test log and `--out` to replay the scheduling
invariants and the loop-header wait checks.

### Direct mesh submissions on gfx12

On WDDM, `APS5_AGC_GFX12_MESH_THREADS=64` or `256` asserts a known one-dimensional
wave64 layout with equal thread, vertex and primitive limits for the process.
This experimental route is off by default. Use it only with CPU-final, immutable
graphics buffers and tables, base zero, no task shader, no draw ID and no
indirect or predicated draws. Each image must restore the default instance
count of one. Linear rings cannot share this setting.

The compiler takes X and Y from s4 before the guest can overwrite it.
Only a registered translated mesh program paired with a matching fast-launch
stage can change a direct draw. The driver writes the mesh state and dispatch
into a private primary IB. User data, label addresses and ordinary UI draws
stay in place. The version 6 snapshot input tag distinguishes this ABI.
The offline geometry tests cover layout selection, encoding, stage changes,
synchronization labels and rejection of writes into executable packets.
The SMT checks cover the integer expressions and selected packet encodings.

The command pass takes one snapshot of guest words and borrows immutable
published register tables. It reserves room for one expanded draw. For N
command words, P register pairs, R protected and written ranges, D draw
lookups and M registered programs, time is O(N + P + R log R + D log(M + 1))
excluding lock contention and guest I/O. Scratch space apart from input and
output is O(R + largest guest table). The RX 9070 direct mesh test timed
out. CPU replay agreement does not establish physical rendering.

### Sealed graphics rings on gfx12

The default encoder keeps the full inline context reservation. The two small
SDK RingBuffer samples can exhaust that reservation. The earlier non-chain
IB2 experiment timed out on the RX 9070 and remains confined to CPU tests.

The experimental WDDM setting `APS5_AGC_GFX12_LINEAR_RING=1` is for processes
that submit only sealed, CPU-recorded SDK graphics rings. It reserves 9 DW
for a patchable context LOAD, resolves its private marker after the last
patch and builds a primary image from the chain. Empty register LOADs become
NOPs. The register chunks, flip state and end-of-pipe labels stay at the
guest addresses. This path adds a CPU walk and copy. It rejects unsupported
commands, nested calls, cyclic links and writes into the same command chain.
Keep it off for general graphics workloads, GPU-written commands and replay.
Both RingBuffer samples using build 42917233E2AA presented 90 times and
exited cleanly. The frame 3 images matched, as did the frame 30 readbacks.
This check covers the two SDK workloads only.

### Wave64 lane addressing on gfx12

For `ds_permute_b32` and `ds_bpermute_b32`, preserve the two independent
32-lane groups of gfx1013. The gfx12 translation selects the issuing lane's
half after adding the byte offset. Adjacent operations can share this address
within one basic block. It costs one scratch VGPR, plus one when the low seven
offset bits are nonzero. Compilation reports register exhaustion if they do
not fit. Wave32 and gfx115 use the original address.

Run the `shader_permute` test with `APS5_GFX12_PROOF_TRACE=1`, `--nocapture`
and `--test-threads=1`. Pass its log to
`runtime/tests/shader_permute/prove_gfx12.py LOG --out DIRECTORY` to verify
the emitted sequences and replay the SMT queries for lane selection.

The `cmd_tables` test with `APS5_GFX12_PROOF_TRACE=1`, `--nocapture` and
`--test-threads=1` feeds `runtime/tests/cmd_tables/prove_ring.py`. Use the
saved test log as its positional argument and `--out` for the proof directory.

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
part of translation cache keys since capture format v4. Version 5 also records
the shader engine count. Older snapshots use the two-engine legacy profile.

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

### gfx12 offline checks

The queue owns the SPI attribute ring and GE position and primitive rings. After
the idle wait, its preamble restores the guest banks and writes the two register
groups directly. A queue reset cannot reload those eight words from the legacy
shadow. The shader ABI must use the same allocation. A `ContextUpdate` describes
the mask and value contributed by a guest write. Complete contributions use a
SET, while partial contributions preserve other fields through an RMW. StateBuffer
appends recover ownership from either encoding.

On gfx12 the coverage selector moves from guest PA_SC_AA_CONFIG bits 27–26
to SPI_PS_INPUT_ENA bits 17–16. The pixel shader controls the low 16 bits.
Changing the selector alone preserves those enables and the sample iteration
count. A full context table now reserves 23 companion slots. Its ring suffix
is 107 DWORDs. Use the matching encoder and patcher for each recording.

### gfx12 ray intersection checks

Compile the four WDDM ray fixtures for both wave widths without submitting
GPU work. The checker reads the generated machine words, verifies the BVH
wait, and proves the address grouping and triangle miss fixup. The model
starts after loading the input registers and assumes a ray unit result.
The hardware comparison and the SDK PSR applications need separate runs.

```powershell
$env:APS5_GFX12_PROOF_TRACE = '1'
cargo test --offline --release -p runtime --features wddm --test shader_bvh -- --nocapture --test-threads=1 | Set-Content -Encoding utf8 gfx12-ray.log
Remove-Item Env:APS5_GFX12_PROOF_TRACE
python runtime/tests/shader_bvh/prove_gfx12.py gfx12-ray.log --out .build/gfx12-ray-proof
```

### gfx12 queue and context validation

With Python, `z3-solver`, a PAL checkout and a Mesa checkout, run in PowerShell
from the driver directory. The Rust tests produce the input to the model.

```powershell
$env:APS5_GFX12_PROOF_TRACE = '1'
cargo test --offline --release -p runtime --features wddm,capture --test cmd_tables --test queue_state --test gfx12 -- --nocapture --test-threads=1 | Set-Content -Encoding utf8 gfx12-trace.log
Remove-Item Env:APS5_GFX12_PROOF_TRACE
python runtime/tests/gfx12/prove.py gfx12-trace.log --pal ../pal --mesa D:/projects/mesa-manet --out .build/gfx12-proof
```

The model checks selected linear register routes, complete and partial field
updates, the ring preamble, allocation bounds and 1xAA thin Addr3 equations
against the local headers. Each query is replayed in a fresh solver. The trace
does not cover all Rust control flow, GPU firmware, cache visibility or actual
page mappings. Independent VS and PS command buffers can still lose fields of
the shared stage register. General GS input repacking, guest metadata clears,
thick surfaces and mip-tail views require further work.

The ignored `rx9070_graphics_shadow_banks_before_draw` diagnostic checks for CP
writeback of three test values without drawing. After a device reset, follow the
machine's recovery procedure before running hardware diagnostics.

## License

[MIT](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.txt) for bundled components.
