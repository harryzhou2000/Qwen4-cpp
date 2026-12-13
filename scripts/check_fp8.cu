// Independent E4M3 conversion and matrix orientation check for the SM89 experiment.
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#define CUDA_CHECK(x)                                                                              \
    do {                                                                                           \
        if ((x) != cudaSuccess) {                                                                  \
            fprintf(stderr, "CUDA at %d\n", __LINE__);                                             \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)
#define CUBLAS_CHECK(x)                                                                            \
    do {                                                                                           \
        if ((x) != CUBLAS_STATUS_SUCCESS) {                                                        \
            fprintf(stderr, "BLAS at %d\n", __LINE__);                                             \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while (0)
#include "prefill_fp8.cuh"

template <class T> static T *device(size_t count) {
    T *result;
    CUDA_CHECK(cudaMalloc(&result, count * sizeof(T)));
    return result;
}

template <class T> static void fill(std::vector<T> &host, int rows, int k, int seed, T *gpu) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < k; ++j) {
            host[i * k + j] =
                T(i == 0 ? 0.f : ((i * 37 + j * seed + i * j) % 113 - 56) * 0.015625f);
        }
    }
    CUDA_CHECK(cudaMemcpy(gpu, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
}

template <class T>
static std::vector<float> reference(const std::vector<T> &host, unsigned char *buf, int k,
                                    int padded) {
    std::vector<unsigned char> bytes(padded * k);
    CUDA_CHECK(cudaMemcpy(bytes.data(), buf, bytes.size(), cudaMemcpyDeviceToHost));
    std::vector<float> repr(host.size());
    for (int i = 0; i < padded * k; i += k) {
        float peak = 0;
        if (i < host.size()) {
            for (int j = 0; j < k; ++j)
                peak = fmaxf(peak, fabsf(float(host[i + j])));
        }
        for (int j = 0; j < k; ++j) {
            const float val = peak ? float(host[i + j]) * (448.f / peak) : 0.f;
            const __nv_fp8_e4m3 quant(val);
            if (quant.__x != bytes[i + j]) {
                fprintf(stderr, "FP8 mismatch at %d\n", i + j);
                std::exit(3);
            }
            if (i < host.size())
                repr[i + j] = float(quant);
        }
    }
    return repr;
}

int main(int argc, char **) {
    using BF = __nv_bfloat16;
    constexpr int n = 256, maxk = 4096, maxm = 2048;
    auto w = device<half>(n * maxk);
    auto x = device<BF>(maxm * maxk);
    auto x8 = device<unsigned char>(maxm * maxk);
    auto w8 = device<unsigned char>(n * maxk);
    auto ws = device<float>(n);
    auto y = device<BF>(maxm * n);
    auto temp = device<BF>(maxm * n);
    fp8pf::Cache cache;
    cache.init(256);
    if (argc > 1) {
        constexpr int outdim = 12288, k = 2048;
        std::vector<half> hw(outdim * k);
        std::vector<BF> hx(maxm * k);
        auto weights = device<half>(outdim * k);
        auto quant = device<unsigned char>(outdim * k);
        auto scales = device<float>(outdim);
        auto dst = device<BF>(outdim * maxm);
        fill(hw, outdim, k, 19, weights);
        fill(hx, maxm, k, 43, x);
        fp8pf::pack<<<outdim, 256>>>(weights, quant, scales, outdim, k);
        for (int i = 0; i < 2; ++i)
            cache.run(outdim, maxm, k, quant, scales, x, x8, temp, dst, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        return 0;
    }
    for (int k : {512, 2048, 4096}) {
        std::vector<half> hw(n * k);
        fill(hw, n, k, 19, w);
        fp8pf::pack<<<n, 256>>>(w, w8, ws, n, k);
        auto rw = reference(hw, w8, k, n);
        for (int m : {65, 128, 2048}) {
            std::vector<BF> hx(m * k), hy(m * n);
            fill(hx, m, k, 43, x);
            cache.run(n, m, k, w8, ws, x, x8, temp, y, nullptr);
            CUDA_CHECK(cudaMemcpy(hy.data(), y, m * n * sizeof(BF), cudaMemcpyDeviceToHost));
            auto rx = reference(hx, x8, k, (m + 15) & ~15);
            for (int i : {0, 1, 2, 17, m - 1})
                for (int j : {0, 1, 2, 13, 49, 255}) {
                    float sum = 0, xpeak = 0, wpeak = 0;
                    for (int t = 0; t < k; ++t) {
                        sum += rx[i * k + t] * rw[j * k + t];
                        xpeak = fmaxf(xpeak, fabsf(float(hx[i * k + t])));
                        wpeak = fmaxf(wpeak, fabsf(float(hw[j * k + t])));
                    }
                    const float want =
                        float(BF(float(BF(sum)) * ((xpeak / 448.f) * (wpeak / 448.f))));
                    const float got = float(hy[i * n + j]);
                    if (!std::isfinite(got) || fabsf(got - want) > 0.0001f + 0.008f * fabsf(want)) {
                        fprintf(stderr, "dot %d,%d m=%d k=%d want %f got %f\n", i, j, m, k, want,
                                got);
                        return 4;
                    }
                }
            printf("E4M3 bytes and 30 scaled dot products passed m=%d n=%d k=%d\n", m, n, k);
        }
    }
    return 0;
}
