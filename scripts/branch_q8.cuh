// Seppia modification. See Seppia-LICENSE.txt.
namespace seppia::models::qwen4::kernels_q4 {
namespace {
// Each warp reads one complete A fragment using a contiguous vector load per lane.
// The half2 scales for the two rows of a lane group occupy a single 32-byte sector.
struct alignas(16) Q8Tile {
    uint4 a[32];
    __half2 scales[8];
};
static_assert(sizeof(Q8Tile) == 16 * 34);

__global__ void pack_tile_kernel(const unsigned* __restrict__ qs, const __half* __restrict__ ds,
                                 Q8Tile* __restrict__ dst, int blocks) {
    const int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row = (b / blocks) * 16 + (lane >> 2);
    const int k = b % blocks;
    const int lo = row * blocks + k;
    const int hi = lo + 8 * blocks;
    const int a = lo * 8 + (lane & 3);
    const int c = hi * 8 + (lane & 3);
    dst[b].a[lane] = make_uint4(qs[a], qs[c], qs[a+4], qs[c+4]);
    if ((lane & 3) == 0) dst[b].scales[lane >> 2] = __halves2half2(ds[lo], ds[hi]);
}

template<int K>
__global__ void __launch_bounds__(128, 3)
branch_q8_kernel(const Q8Tile* __restrict__ w, const unsigned* __restrict__ x,
                 const float2* __restrict__ ds, __nv_bfloat16* __restrict__ out) {
    constexpr int blocks = K / 32;
    __shared__ float partial[4][8][17];
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, r = lane >> 2, t = lane & 3;
    float sum[4] = {};
    // Same assignment of 32-element blocks to warps as Seppia's 512-wide split.
    #pragma unroll 4
    for (int i = 0; i < blocks / 4; ++i) {
        const int k = (i >> 2) * 16 + warp * 4 + (i & 3);
        const auto& tile = w[blockIdx.x * blocks + k];
        const uint4 a = tile.a[lane];
        const float2 s = __half22float2(tile.scales[r]);
        const int xb = (r * blocks + k) * 8 + t;
        const float d0 = ds[2 * t * blocks + k].x;
        const float d1 = ds[(2 * t + 1) * blocks + k].x;
        int v0,v1,v2,v3;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                     : "=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3)
                     : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x[xb]),"r"(x[xb+4]),"r"(0));
        sum[0] = fmaf(s.x * d0, float(v0), sum[0]);
        sum[1] = fmaf(s.x * d1, float(v1), sum[1]);
        sum[2] = fmaf(s.y * d0, float(v2), sum[2]);
        sum[3] = fmaf(s.y * d1, float(v3), sum[3]);
    }
    partial[warp][2*t][r] = sum[0];
    partial[warp][2*t+1][r] = sum[1];
    partial[warp][2*t][r+8] = sum[2];
    partial[warp][2*t+1][r+8] = sum[3];
    __syncthreads();
    const int m = tid >> 4, j = tid & 15;
    const float val = partial[0][m][j] + partial[1][m][j] + partial[2][m][j] + partial[3][m][j];
    out[(m * gridDim.x + blockIdx.x) * 16 + j] = __float2bfloat16(val);
}
} // namespace

void pack_q8_tiles(const weights::Dense& w, void* dst, cudaStream_t stream) {
    SEPPIA_CHECK(w.rows % 16 == 0 && w.cols % 512 == 0, "unsupported Q8 tile shape");
    pack_tile_kernel<<<(w.rows / 16) * (w.cols / 128),128,0,stream>>>(
        static_cast<const unsigned*>(w.data), static_cast<const __half*>(w.scales),
        static_cast<Q8Tile*>(dst), w.cols / 32);
    CUDA_CHECK(cudaGetLastError());
}

void project_q8_tiles(const void* tiles, int rows, int cols, const int32_t* qs, const float* ds,
                      __nv_bfloat16* out, cudaStream_t stream) {
    auto launch = [&](auto k) {
        branch_q8_kernel<decltype(k)::value><<<rows / 16,128,0,stream>>>(
            static_cast<const Q8Tile*>(tiles), reinterpret_cast<const unsigned*>(qs),
            reinterpret_cast<const float2*>(ds), out);
    };
    if (cols == 512) launch(std::integral_constant<int,512>{});
    else if (cols == 2048) launch(std::integral_constant<int,2048>{});
    else if (cols == 4096) launch(std::integral_constant<int,4096>{});
    else SEPPIA_CHECK(false, "unsupported projection");
    CUDA_CHECK(cudaGetLastError());
}
} // namespace seppia::models::qwen4::kernels_q4
