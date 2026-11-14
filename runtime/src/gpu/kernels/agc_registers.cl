typedef unsigned int u32;

typedef struct {
    __global const u32 *input;
    __global u32 *status;
    __global u32 *flags;
    // lanes: how many lanes the grid has (groups of METADATA_GROUP).
    u32 dwords, states, allowed, lanes;
    u32 comparisons[32];
} MetadataArguments;

#define METADATA_GROUP 64U

// Whether the metadata is one uniform state, and which. A grid of lanes reads it: each lane
// compares every `lanes`-th dword with the first, so a 4K target's keys take microseconds, not
// one lane's walk through all of them before every draw (B56). Lane 0 judges the first dword.
// A lane that finds another value fails the queue; flags lane 0 already set no longer matter then.
__attribute__((reqd_work_group_size(METADATA_GROUP, 1, 1)))
__kernel void agc_metadata(__global const MetadataArguments *a) {
    u32 lane = __builtin_amdgcn_workgroup_id_x() * METADATA_GROUP + __builtin_amdgcn_workitem_id_x();
    if (!a->status[0]) {
        if (lane == 0) for (u32 i = 0; i < a->states; ++i) a->flags[i] = 0;
        return;
    }
    u32 value = a->input[0];
    if (lane == 0) {
        u32 valid = 0;
        for (u32 i = 0; i < a->allowed; ++i) {
            u32 at = 2 * (a->states + i);
            valid |= (value & a->comparisons[at + 1]) == a->comparisons[at];
        }
        if (!valid) { a->status[0] = 0; a->status[1] = 5; }
        for (u32 i = 0; i < a->states; ++i)
            a->flags[i] = valid && (value & a->comparisons[2 * i + 1]) == a->comparisons[2 * i];
    }
    u32 lanes = a->lanes ? a->lanes : 1U;
    for (u32 i = 1 + lane; i < a->dwords; i += lanes) {
        if (a->input[i] != value) { a->status[0] = 0; a->status[1] = 5; return; }
    }
}
