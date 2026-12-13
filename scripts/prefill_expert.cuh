#pragma once
// Included after kernels_iq_sm86.cuh. Keep the original 64-pair work list,
// but divide each entry among CTAs with wider output tiles. All variants
// keep the same INT8 MMA and FP32 accumulation order as the source worker.
namespace q4iq {

template <int Rows, bool Gate>
__global__ void __launch_bounds__(256, 2) k_expert_s8tc_wide(
    const uint8_t* const* __restrict__ experts,
    const int* __restrict__ ids, const int* __restrict__ starts,
    const int* __restrict__ sizes, const int* __restrict__ count,
    const int* __restrict__ tokens, const int* __restrict__ slots,
    const float* __restrict__ weights, const block_q8_1* __restrict__ input,
    block_q8_1* __restrict__ inter, float* __restrict__ out, size_t offset
) {
    static_assert(Rows == 16 || Rows == 32);
    constexpr int Cols = 2048 / Rows, Blocks = (Gate ? 512 : 2048) / Cols;
    constexpr int Steps = Gate ? 8 : 2, Splits = 64 / Rows;
    constexpr int Copies = (Rows * 18 + 255) / 256;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, gth = lane & 3;
    const int warp_col = warp % (Cols / 16), warp_row = warp / (Cols / 16);
    const int col = (blockIdx.x % Blocks) * Cols;
    const int split = (blockIdx.x / Blocks) % Splits;
    const int step = gridDim.x / (Blocks * Splits);
    __shared__ __align__(16) int stage[2][Rows][76];
    const int total = *count;
    for (int j = blockIdx.x / (Blocks * Splits); j < total; j += step) {
        const int m = min(Rows, sizes[j] - split * Rows);
        if (m <= 0) continue;
        const int begin = starts[j] + split * Rows;
        const uint8_t* base = experts[ids[j]] + (Gate ? 0 : offset);
        const int st = (col / 16 + warp_col) * Steps;
        // One Q8_1 row per K step is 288 bytes. Replicate valid rows in
        // the tail so both m16n8k32 operations can run unconditionally.
        const int4* src[Copies];
        #pragma unroll
        for (int i = 0; i < Copies; ++i) {
            int v = tid + 256 * i;
            int pos = begin + min(v / 18, m - 1);
            int row = Gate ? tokens[pos] : pos;
            src[i] = reinterpret_cast<const int4*>(input + row * (Steps * 8)) + v % 18;
        }
        auto prefetch = [&](int k) {
            #pragma unroll
            for (int i = 0; i < Copies; ++i) {
                int v = tid + 256 * i;
                if (v < Rows * 18) {
                    auto dst = &stage[k & 1][v / 18][(v % 18) * 4];
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                        :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src[i] + k * 18) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        float a[8] = {};
        [[maybe_unused]] float b[8] = {};
        prefetch(0);
        #pragma unroll 1
        for (int k = 0; k < Steps; ++k) {
            // All readers of the previous stage must finish before reuse.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 1 < Steps) prefetch(k + 1);
            auto mma = [&](const uint8_t* ptr, float* x) {
                stile_kbx_mma_2x8_smem<Gate ? GGML_TYPE_IQ4_XS : GGML_TYPE_Q4_K, 76>(
                    ptr, st + k, lane, gid, gth, warp_row * 16, true, true,
                    stage[k & 1], nullptr, x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
            };
            mma(base, a);
            if constexpr (Gate) mma(base + offset, b);
        }
        __syncthreads();
        // Each warp pair contributes 32 contiguous features. XOR the row
        // into the column to avoid shared bank conflicts during transpose.
        auto result = reinterpret_cast<float*>(stage);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int t = warp_row * 16 + 2 * gth + (i & 1) + (i >> 2) * 8;
            int r = warp_col * 16 + gid + (i & 2) * 4;
            float x = a[i];
            if constexpr (Gate) x = __bfloat162float(__float2bfloat16(silu_f32(x) * b[i]));
            result[t * Cols + (r ^ ((t & 6) << 2))] = x;
        }
        __syncthreads();
        for (int v = warp; v < m * (Cols / 32); v += 8) {
            const int t = v / (Cols / 32), r = v % (Cols / 32) * 32;
            const int pos = begin + t;
            float x = result[t * Cols + r + (lane ^ ((t & 6) << 2))];
            if constexpr (Gate) {
                float amax = warp_reduce_max(fabsf(x));
                float d = amax * (1.0f / 127.0f);
                int q = amax > 0 ? max(-127, min(127, __float2int_rn(x * (127.0f / amax)))) : 0;
                int sum = __reduce_add_sync(0xffffffffu, q);
                auto dst = inter + pos * 16 + (col + r) / 32;
                dst->qs[lane] = (int8_t)q;
                if (!lane) dst->ds = __floats2half2_rn(d, d * (float)sum);
            } else {
                int idx = tokens[pos] * 8 + slots[pos];
                out[idx * 2048 + col + r + lane] = x * weights[idx];
            }
        }
        __syncthreads();
    }
}

} // namespace q4iq
