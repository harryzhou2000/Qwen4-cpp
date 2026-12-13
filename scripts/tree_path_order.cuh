// One warp plans the reduction for one output token. Each lane sees up to
// two distinct experts. Reconstruct first appearances after hiding siblings.
__device__ __forceinline__ uint64_t combine_bits(uint64_t v) {
    const auto lo = __reduce_or_sync(0xffffffffu, static_cast<unsigned>(v));
    const auto hi = __reduce_or_sync(0xffffffffu, static_cast<unsigned>(v >> 32));
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

__device__ __forceinline__ void make_path_plan(
    const uint64_t* masks, int count, uint32_t path, int token, int lane, uint8_t* plan) {
    // Entries above depth are zero, so they only select the root again.
    uint64_t visible = 0xffu;
#pragma unroll
    for (int d = 1; d < 8; ++d) {
        visible |= 0xffull << (8 * ((path >> (3 * d)) & 7));
    }

    uint64_t first[2];
    unsigned slot_mask[2];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int u = lane + pass * 32;
        const uint64_t mask = u < count ? masks[u] & visible : 0ull;
        first[pass] = mask & (0ull - mask);
        slot_mask[pass] = static_cast<unsigned>((mask >> (8 * token)) & 0xffu);
    }
    const uint64_t starts = combine_bits(first[0] | first[1]);
    // Transpose expert index so keys are ordered by virtual warp, then by
    // position within the warp. Only this token's eight terms go into keys.
    uint64_t keys = 0;
    int key[2];
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int rank = __popcll(starts & (first[pass] - 1));
        key[pass] = (rank & 7) * 8 + (rank >> 3);
        if (slot_mask[pass]) keys |= 1ull << key[pass];
    }
    keys = combine_bits(keys);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (slot_mask[pass]) {
            const int k = key[pass];
            const int place = __popcll(keys & ((1ull << k) - 1));
            const bool last = ((keys >> k) & ((0xffu >> (k & 7)) & ~1u)) == 0;
            plan[place] = static_cast<uint8_t>((__ffs(slot_mask[pass]) - 1) | (last ? 8 : 0));
        }
    }
}
