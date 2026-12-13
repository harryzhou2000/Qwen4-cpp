// Seppia modification. See Seppia-LICENSE.txt.
// SM89 decode specialization: eight queries, four heads, 128 features.
// Each warp owns sixteen committed groups and reuses their FP8 loads across
// all queries. One additional CTA scores groups that depend on the tree.
__global__ void __launch_bounds__(128, 3)
branch_index_kernel(const uint16_t* __restrict__ query, const uint8_t* __restrict__ pool,
                    int64_t pos, const int64_t* __restrict__ pos_dev, int stride,
                    float* __restrict__ scores, uint32_t* __restrict__ done,
                    const uint32_t* __restrict__ paths, const uint8_t* __restrict__ tail) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = lane >> 2;
    const int col = lane & 3;
    const int p = static_cast<int>(pos_dev ? *pos_dev : pos);
    const int committed = min(p / 4, stride);
    if (blockIdx.x == 0) {
        if (done && tid < k_topk_multi_max_m) done[tid] = 0;
        // Keep the scalar tree kernel's accumulation order here. A just-
        // completed key belongs to the ancestor at the end of its group.
#pragma unroll
        for (int mi = warp; mi < 8; mi += 4) {
            const unsigned path = paths[mi];
            const int visible = min((p + int((path >> 24) & 7u) + 1) / 4, stride);
            for (int b = committed; b < visible; ++b) {
                const int depth = 4 * b + 3 - p;
                const int ancestor = (path >> (3 * depth)) & 7u;
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(
                    tail + ancestor * 128 + lane * 4));
                float k[4];
                fp8x::unpack_e4m3x4(raw, k);
                float total = 0.f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float q[4];
                    load_bf16x4(query + (mi * 4 + h) * 128 + 4 * lane, q);
                    const float v = warp_reduce_sum(fmaf(q[0], k[0], fmaf(q[1], k[1],
                        fmaf(q[2], k[2], q[3] * k[3]))));
                    total += fmaxf(v, 0.f);
                }
                if (!lane) scores[mi * stride + b] = fmaxf(total * k_rsqrt_d, 0.f) + 0.f;
            }
        }
        return;
    }
    const int first = ((int(blockIdx.x) - 1) * 4 + warp) * 16;
    const int step = (int(gridDim.x) - 1) * 64;
    for (int base = first; base < committed; base += step) {
        float dots[4][4] = {};
        const int a = min(base + row, committed - 1);
        const int b = min(base + row + 8, committed - 1);
        const auto* keys = reinterpret_cast<const uint16_t*>(pool);
        const auto* qs = reinterpret_cast<const uint32_t*>(query);
#pragma unroll
        for (int kk = 0; kk < 64; kk += 8) {
            const int k = kk + col;
            const uint32_t key[4] = {
                fp8x::e4m3x2_to_bf16x2(__ldg(keys + a * 64 + k)),
                fp8x::e4m3x2_to_bf16x2(__ldg(keys + b * 64 + k)),
                fp8x::e4m3x2_to_bf16x2(__ldg(keys + a * 64 + k + 4)),
                fp8x::e4m3x2_to_bf16x2(__ldg(keys + b * 64 + k + 4))};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = (8 * i + row) * 64 + k;
                mma_m16n8k16_bf16(dots[i], key, __ldg(qs + q), __ldg(qs + q + 4));
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int mi = 2 * i + (col >> 1);
                const int group = base + row + 8 * half;
                const float x = fmaxf(dots[i][2 * half], 0.f);
                const float y = fmaxf(dots[i][2 * half + 1], 0.f);
                const float u = __shfl_xor_sync(0xffffffffu, x, 1);
                const float v = __shfl_xor_sync(0xffffffffu, y, 1);
                if (!(col & 1) && group < committed)
                    scores[mi * stride + group] = fmaxf(((x + y) + u + v) * k_rsqrt_d, 0.f) + 0.f;
            }
        }
    }
}
