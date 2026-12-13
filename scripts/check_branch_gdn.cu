// Seppia modification. See Seppia-LICENSE.txt.
// Standalone check of the SM89 packer and both reduction orders.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#define CUDA_CHECK(expr) do { auto e = (expr); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); std::exit(2); \
} } while (0)

namespace seppia::weights {
struct Dense { const void* data; const int32_t* row_map; int rows; };
}
#include "branch_gdn.cuh"

namespace q = seppia::models::qwen4::kernels_q4;

template <class T> T* upload(const std::vector<T>& data) {
    T* dev;
    CUDA_CHECK(cudaMalloc(&dev, data.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(dev, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

// Decode the GGUF byte layout directly, independent of the tensor core fragments.
struct Block {
    __half d, m;
    uint8_t sc[12], high[32], low[128];
};
static_assert(sizeof(Block) == 176);

float reference(const Block* w, const int8_t* x, const float2* dx, bool strided) {
    float partial[8]{};
    for (int k = 0; k < 64; ++k) {
        const Block& b = w[k / 8];
        const int j = k % 8, i = j % 4;
        const int scale = j < 4 ? b.sc[i] % 64 : (b.sc[8+i] & 15) + 16 * (b.sc[i] >> 6);
        const int minimum = j < 4 ? b.sc[i+4] % 64 : (b.sc[8+i] >> 4) + 16 * (b.sc[i+4] >> 6);
        int dot = 0;
        for (int t = 0; t < 32; ++t) {
            const int lo = (b.low[(j/2)*32+t] >> (4 * (j%2))) & 15;
            const int hi = (b.high[t] >> j) & 1;
            dot += (lo + 16 * hi) * int(x[32*k+t]);
        }
        float& v = partial[strided ? ((k/2) % 8) : k/8];
        v = std::fma(-__half2float(b.m) * minimum, dx[k].y, v);
        v = std::fma((__half2float(b.d) * scale) * dx[k].x, float(dot), v);
    }
    float total = 0;
    for (float v : partial) total += v;
    return total;
}

int main() {
    constexpr int rows = 12288;
    std::mt19937 rng(1234);
    std::vector<Block> w(rows * 8);
    for (auto& b : w) {
        b.d = __float2half((1 + rng()%1000) * 0.0000021f);
        b.m = __float2half((1 + rng()%1000) * 0.0000207f);
        for (auto& v : b.sc) v = uint8_t(rng());
        for (auto& v : b.high) v = uint8_t(rng());
        for (auto& v : b.low) v = uint8_t(rng());
    }
    std::vector<int8_t> x(8 * 2048);
    std::vector<float2> ds(8 * 64);
    for (auto& v : x) v = int8_t(int(rng()%255)-127);
    for (int k = 0; k < 512; ++k) {
        const float d = (rng()%1000) * 0.000057f;
        ds[k] = make_float2(d, d * std::accumulate(x.begin()+32*k, x.begin()+32*k+32, 0));
    }
    std::vector<int32_t> map(rows);
    for (int r = 0; r < rows; ++r) map[r] = (r * 101 + 87) % rows;
    auto* dw = upload(w);
    auto* dx = upload(x);
    auto* dd = upload(ds);
    auto* dm = upload(map);
    void* panel;
    CUDA_CHECK(cudaMalloc(&panel, w.size() * sizeof(Block)));
    std::vector<__nv_bfloat16> got(rows * 8);
    auto* out = upload(got);
    for (bool gather : {false, true}) {
        q::pack_gdn({dw, gather ? dm : nullptr, rows}, panel, nullptr);
        for (bool strided : {true, false}) {
            q::project_gdn(panel, rows, reinterpret_cast<int32_t*>(dx),
                           reinterpret_cast<float*>(dd), out, strided, nullptr);
            CUDA_CHECK(cudaMemcpy(got.data(), out, got.size()*2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < 8; ++t) for (int r = 0; r < rows; ++r) {
                const float ref = reference(w.data()+8*(gather ? map[r] : r),
                                            x.data()+2048*t, ds.data()+64*t, strided);
                if (__bfloat162float(got[t*rows+r]) != __bfloat162float(__float2bfloat16(ref))) {
                    std::fprintf(stderr, "mismatch at token %d, row %d, ref %g got %g\n",
                                 t, r, ref, __bfloat162float(got[t*rows+r]));
                    return 1;
                }
            }
            std::printf("strided=%d row_map=%d: %d BF16 outputs PASS\n",
                        int(strided), int(gather), rows*8);
        }
    }
    CUDA_CHECK(cudaFree(dw));
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dd));
    CUDA_CHECK(cudaFree(dm));
    CUDA_CHECK(cudaFree(panel));
    CUDA_CHECK(cudaFree(out));
}
