// Seppia modification. See Seppia-LICENSE.txt.
// One rollback CTA owns 64 rows of a single 128 x 128 state head.
template<bool Audit, bool KeepHalf>
__device__ __forceinline__ void commit_updates(float* __restrict__ snapshots,
                                              float* __restrict__ dst, int base,
                                              int winner, uint32_t path, int tid) {
    static_assert(k_rollback_cta_elems == 8192 && k_threads == 256);
    constexpr int words = 32 * 128 * 128 / 2;
    const float* tape = snapshots + (Audit ? 9 * words : 0);
    auto* half_state = reinterpret_cast<__half*>(snapshots + (Audit ? 10 : 1) * words) + base;
    const int head = base / (128 * 128);
    const int row = (base / 128) % 128 + (tid >> 5);
    const int col = (tid & 31) * 4;
    auto* values = reinterpret_cast<float4*>(dst);
    float4 s[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int index = i * 256 + tid;
        if (KeepHalf && (path >> 31)) {
            const auto* p = reinterpret_cast<const __half2*>(half_state) + index*2;
            const float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
            s[i] = make_float4(a.x, a.y, b.x, b.y);
        } else s[i] = values[index];
    }
    const int depth = (path >> 24) & 7;
#pragma unroll 1
    for (int step = 0; step <= depth; ++step) {
        const int node = (path >> (3 * step)) & 7;
        const float* update = tape + (node * 32 + head) * 260;
        const float4 k = *reinterpret_cast<const float4*>(update + col);
        const float decay = update[256];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float d = update[128 + row + i * 8];
            s[i].x = fmaf(k.x, d, s[i].x * decay);
            s[i].y = fmaf(k.y, d, s[i].y * decay);
            s[i].z = fmaf(k.z, d, s[i].z * decay);
            s[i].w = fmaf(k.w, d, s[i].w * decay);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float4 result = s[i];
        if (winner != 7) {
            if constexpr (KeepHalf) {
                auto* p = reinterpret_cast<__half2*>(half_state) + (i*256 + tid)*2;
                p[0] = __floats2half2_rn(result.x, result.y);
                p[1] = __floats2half2_rn(result.z, result.w);
                if constexpr (!Audit) continue;
            }
            // Old rollback rounds exactly once at the chosen row.
            result.x = __half2float(__float2half_rn(result.x));
            result.y = __half2float(__float2half_rn(result.y));
            result.z = __half2float(__float2half_rn(result.z));
            result.w = __half2float(__float2half_rn(result.w));
        }
        if constexpr (Audit) {
            const int offset = base + (i * 256 + tid) * 4;
            const float got[4] = {result.x, result.y, result.z, result.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float ref = winner == 7 ? snapshots[7 * words + offset + j] :
                    __half2float(reinterpret_cast<const __half*>(snapshots + winner * words)[offset+j]);
                if (__float_as_uint(got[j]) != __float_as_uint(ref)) asm volatile("trap;");
            }
        }
        values[i * 256 + tid] = result;
    }
}
