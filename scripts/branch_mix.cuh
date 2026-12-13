// Seppia modification. See Seppia-LICENSE.txt.
namespace seppia::models::qwen4::kernels_q4 {
namespace {
// Two warps per 16 x 256 panel. Each warp evaluates a pair of the original
// partial sums, keeping their rounding boundaries intact.
struct alignas(16) MixPanel {
    uint4 q[2][4][32];
    uint4 sc[16];
    __half d[16];
};
static_assert(sizeof(MixPanel) == 4384);

__global__ void pack_mix(const unsigned char* weights, MixPanel* panels) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = warp >> 2, half = (warp >> 1) & 1, section = warp & 1;
    const int row = blockIdx.x*32 + 2048*group + 16*half;
    const int r = lane >> 2, j = lane & 3;
    MixPanel& tile = panels[blockIdx.x*8 + warp/2];
    if (section == 0 && lane < 16) {
        const auto* p = weights + (row + lane)*210;
#pragma unroll
        for (int i = 0; i < 16; ++i)
            reinterpret_cast<unsigned char*>(&tile.sc[lane])[i] = p[192+i];
        tile.d[lane] = *reinterpret_cast<const __half*>(p + 208);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sb = (i & 1) + 2 * (i >> 1);
        auto word = [&](int off, int sub) {
            const auto* p = weights + (row + r + off)*210;
            unsigned q = 0;
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int t = sub + j*4 + z;
                const int l = p[section*64 + (sb & 1)*32 + t];
                const int h = p[128 + section*32 + t];
                const int v = ((l >> (4*(sb >> 1))) & 15) | (((h >> (2*sb)) & 3) << 4);
                q |= unsigned((v - 32) & 255) << (8*z);
            }
            return q;
        };
        tile.q[section][i][lane] = make_uint4(word(0,0), word(8,0), word(0,16), word(8,16));
    }
}

template<bool Audit>
__global__ void __launch_bounds__(512, 1)
panel_mix_kernel(const MixPanel* __restrict__ panels, const uint32_t* __restrict__ x,
                 const float2* __restrict__ xd, const __nv_bfloat16* __restrict__ xn,
                 __nv_bfloat16* mixed, uint16_t* tap, int stride, int offset, int* out, float2* ds) {
    __shared__ float red[4][4][8][32];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = warp >> 2, half = (warp >> 1) & 1, section = warp & 1;
    const int r = lane >> 2, j = lane & 3;
    const MixPanel& tile = panels[blockIdx.x*8 + warp/2];
    const float da = __half2float(tile.d[r]), db = __half2float(tile.d[r+8]);
    const uint4 a = tile.sc[r], b = tile.sc[r+8];
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        float sum[4] = {};
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int sub = part + 2*(z >> 1), sb = section*4 + sub;
            const int k = 2*sb + (z&1);
            const uint4 w = tile.q[section][sub][lane];
            const unsigned xa = x[(r*8+sb)*8+j+4*(z&1)];
            int v[4];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
                         : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                         : "r"((z&1) ? w.z : w.x), "r"((z&1) ? w.w : w.y), "r"(xa), "r"(0));
            const float dw[2] = {da * float(reinterpret_cast<const signed char*>(&a)[k]),
                                 db * float(reinterpret_cast<const signed char*>(&b)[k])};
            const float dx[2] = {xd[2*j*8+sb].x, xd[(2*j+1)*8+sb].x};
#pragma unroll
            for (int e = 0; e < 4; ++e)
                sum[e] = fmaf(dw[e >> 1] * dx[e & 1], float(v[e]), sum[e]);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
            red[group][2*section+part][2*j+(e&1)][half*16+r+8*(e>>1)] = sum[e];
    }
    __syncthreads();
    if (warp >= 8) return;
    const int d = blockIdx.x*32 + lane;
    float mix = 0.f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float gd = red[g][0][warp][lane] + red[g][1][warp][lane] +
                         red[g][2][warp][lane] + red[g][3][warp][lane];
        const float sig = sigmoid_f32(__bfloat162float(__float2bfloat16(gd)));
        mix = fmaf(__bfloat162float(xn[(warp*4+g)*2048+d]), sig, mix);
    }
    const auto result = __float2bfloat16(mix * .25f);
    const int row = warp*2048 + d;
    if constexpr (Audit) {
        if (__bfloat16_as_ushort(mixed[row]) != __bfloat16_as_ushort(result)) asm volatile("trap;");
    } else {
        mixed[row] = result;
        if (tap) tap[warp*stride+offset+d] = __bfloat16_as_ushort(result);
        if (out) emit_q8_1_warp32(__bfloat162float(result), out + (row/32)*8, ds + row/32, lane);
    }
}
} // namespace

void init_mix(const weights::Dense& w, void* dst, cudaStream_t stream) {
    pack_mix<<<64,512,0,stream>>>(static_cast<const unsigned char*>(w.data), static_cast<MixPanel*>(dst));
    CUDA_CHECK(cudaGetLastError());
}

void panel_mix(const void* ptr, const int* x, const float* xd, const __nv_bfloat16* xn,
               __nv_bfloat16* y, void* tap, int stride, int offset, int* out, float* ds,
               bool audit, cudaStream_t stream) {
    auto launch = [&](auto check) {
        panel_mix_kernel<decltype(check)::value><<<64,512,0,stream>>>(
            static_cast<const MixPanel*>(ptr), reinterpret_cast<const uint32_t*>(x),
            reinterpret_cast<const float2*>(xd), xn, y, static_cast<uint16_t*>(tap), stride,
            offset, out, reinterpret_cast<float2*>(ds));
    };
    if (audit) launch(std::true_type{});
    else launch(std::false_type{});
    CUDA_CHECK(cudaGetLastError());
}
} // namespace seppia::models::qwen4::kernels_q4
