// Seppia modification. See Seppia-LICENSE.txt.
// One CTA owns every history and tree row for the same 32 channels.
// The block barrier must precede row 7's in-place state update.
template<bool Audit, class WeightT>
__global__ void __launch_bounds__(256)
branch_conv_kernel(const __nv_bfloat16* __restrict__ x, int stride,
                   const WeightT* __restrict__ weight, const float* state_in, float* state_out,
                   __nv_bfloat16* __restrict__ y, float* __restrict__ snapshots,
                   const uint32_t* __restrict__ paths) {
    constexpr int channels = 8192;
    const int lane = threadIdx.x & 31, t = threadIdx.x >> 5;
    const int col = blockIdx.x * 32 + lane;
    const uint32_t path = paths[t];
    const int depth = (path >> 24) & 7;
    __shared__ float window[11][32];
    const float current = __bfloat162float(x[t*stride + col]);
    float w[4];
    load_weights<WeightT,4>(weight, col, w);
    if (t < 3) window[t][lane] = state_in[t*channels + col];
    window[t+3][lane] = current;
    __syncthreads();
    float history[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int d = depth + i - 3;
        const int source = d < 0 ? 3 + d : 3 + int((path >> (3*d)) & 7);
        history[i] = window[source][lane];
    }
    float acc = w[0] * history[0];
    acc = fmaf(w[1], history[1], acc);
    acc = fmaf(w[2], history[2], acc);
    acc = fmaf(w[3], current, acc);
    const auto result = __float2bfloat16_rn(silu_f32(acc));
    float* dst = t == 7 ? state_out : snapshots + t*3*channels;
    if constexpr (Audit) {
        if (__bfloat16_as_ushort(result) != __bfloat16_as_ushort(y[t*channels+col]) ||
            __float_as_uint(history[1]) != __float_as_uint(dst[col]) ||
            __float_as_uint(history[2]) != __float_as_uint(dst[channels+col]) ||
            __float_as_uint(current) != __float_as_uint(dst[2*channels+col])) {
            asm volatile("trap;");
        }
    } else {
        y[t*channels + col] = result;
        dst[col] = history[1];
        dst[channels+col] = history[2];
        dst[2*channels+col] = current;
    }
}
