// The clears a title left in a render target's compression metadata, moved into its pixels
// (PLAN §13.3). The host renders without DCC and HTILE, so a clear code in the guest's metadata
// is a clear that has not reached the pixels yet. One thread reads one record of sixteen
// metadata bytes; when the record's first dword is a clear code the thread fills the pixels the
// record stands for and marks the record expanded, so the next run finds nothing to do.
//
// A title fills all of a target's metadata with one code, and the driver only ever writes the
// expanded mark, so every record of a target is in the same state when a run starts. That is
// why a record can stand for more than one span of pixels: the metadata certainly holds
// `records` records (what the visible extent needs), the pixels may run further into padding.
//
// Built by build_clear_resolve.py; clear_resolve.rs lays the arguments out.

typedef unsigned int u32;

#define GROUP 64U
#define TARGETS 9U
#define PATTERNS 8U

typedef struct {
    __global u32 *metadata;
    __global u32 *pixels;
    // Null when the metadata says nothing about stencil.
    __global u32 *stencil;
    // The target's first thread in the dispatch, a multiple of GROUP.
    u32 first;
    u32 records;
    // Spans of pixels in all; record k stands for spans k, k + records, and so on.
    u32 spans;
    // Dwords of pixels in a span.
    u32 span;
    // Bits of a record's first dword that are zero in every clear code.
    u32 clear_mask;
    // The pattern of a clear code is three bits of the dword from here.
    u32 pattern_shift;
    u32 patterns_valid;
    // The code of a tile that holds one plane of constant depth (0: the target has none):
    // an exponent in the top byte of the tile's second dword, a fraction in its third.
    u32 plane;
    // ORed into every dword of a record whose pixels have been filled.
    u32 resolved;
    // Bits that are zero while the record's stencil is cleared, and what marks it filled.
    u32 stencil_mask;
    u32 stencil_resolved;
    u32 stencil_spans;
    u32 stencil_span;
    // The stencil clear value in each of the four bytes.
    u32 stencil_value;
    u32 patterns[PATTERNS][4];
} Target;

typedef struct {
    u32 count;
    u32 reserved;
    Target targets[TARGETS];
} Arguments;

__attribute__((reqd_work_group_size(GROUP, 1, 1)))
__kernel void agc_clear_resolve(__global const Arguments *a) {
    u32 thread = __builtin_amdgcn_workgroup_id_x() * GROUP + __builtin_amdgcn_workitem_id_x();
    u32 index = 0;
    for (u32 i = 1; i < a->count; ++i)
        if (thread >= a->targets[i].first) index = i;
    const __global Target *t = &a->targets[index];
    u32 record = thread - t->first;
    if (record >= t->records) return;

    __global u32 *words = t->metadata + 4 * record;
    u32 state = words[0];
    u32 code = state & t->clear_mask;
    u32 pattern = (state >> t->pattern_shift) & (PATTERNS - 1);
    int plane = t->plane != 0 && code == t->plane;
    u32 done = 0;
    if (plane || (code == 0 && ((t->patterns_valid >> pattern) & 1))) {
        u32 texel[4];
        if (plane) {
            // fraction * 2^(exponent - 149), in two steps that both stay normal numbers.
            const __global u32 *tile = t->pixels + record * t->span;
            float depth = (float)tile[2] * as_float(0x1a000000U) * as_float(((tile[1] >> 24) + 53U) << 23);
            texel[0] = texel[1] = texel[2] = texel[3] = as_uint(depth);
        } else {
            for (u32 i = 0; i < 4; ++i) texel[i] = t->patterns[pattern][i];
        }
        for (u32 span = record; span < t->spans; span += t->records) {
            __global u32 *out = t->pixels + span * t->span;
            for (u32 i = 0; i < t->span; i += 4) {
                out[i] = texel[0];
                out[i + 1] = texel[1];
                out[i + 2] = texel[2];
                out[i + 3] = texel[3];
            }
        }
        done = t->resolved;
    }
    if (t->stencil != 0 && (state & t->stencil_mask) == 0) {
        for (u32 span = record; span < t->stencil_spans; span += t->records) {
            __global u32 *out = t->stencil + span * t->stencil_span;
            for (u32 i = 0; i < t->stencil_span; ++i) out[i] = t->stencil_value;
        }
        done |= t->stencil_resolved;
    }
    if (done != 0)
        for (u32 i = 0; i < 4; ++i) words[i] |= done;
}
