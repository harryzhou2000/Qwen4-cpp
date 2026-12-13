// SM89 prefill only. Each row has a separate FP32 scale, including zero rows.
#pragma once
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <map>
#include <tuple>

namespace fp8pf {
template <class T>
__global__ void pack(const T *src, unsigned char *dst, float *scales, int rows, int k) {
    const int r = blockIdx.x, t = threadIdx.x;
    __shared__ float peaks[8];
    const int offset = r * k;
    float values[16];
    float peak = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = (t + 256 * i) * 8;
        if (col < k) {
            const uint4 bytes = r < rows ? *reinterpret_cast<const uint4 *>(src + offset + col)
                                         : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = float(reinterpret_cast<const T *>(&bytes)[j]);
                peak = fmaxf(peak, fabsf(v));
                values[i * 8 + j] = v;
            }
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    if ((t & 31) == 0)
        peaks[t >> 5] = peak;
    __syncthreads();
    peak = peaks[t & 7];
#pragma unroll
    for (int d = 4; d > 0; d /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    const float inv = peak > 0 ? 448.0f / peak : 0.0f;
    if (t == 0)
        scales[r] = peak / 448.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int col = (t + 256 * i) * 8;
        if (col < k) {
            uint2 packed;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = i * 8 + 2 * j;
                reinterpret_cast<unsigned short *>(&packed)[j] = __nv_cvt_float2_to_fp8x2(
                    make_float2(values[p] * inv, values[p + 1] * inv), __NV_SATFINITE, __NV_E4M3);
            }
            *reinterpret_cast<uint2 *>(dst + offset + col) = packed;
        }
    }
}

__global__ void scale(const __nv_bfloat16 *in, __nv_bfloat16 *out, const float *a, const float *w,
                      int n, int count) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= count)
        return;
    uint4 data = reinterpret_cast<const uint4 *>(in)[i / 8];
    auto p = reinterpret_cast<__nv_bfloat16 *>(&data);
    const float row = a[i / n];
    const float4 lo = reinterpret_cast<const float4 *>(w + i % n)[0];
    const float4 hi = reinterpret_cast<const float4 *>(w + i % n)[1];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        p[j] = __float2bfloat16(float(p[j]) * (row * reinterpret_cast<const float *>(&lo)[j]));
        p[4 + j] =
            __float2bfloat16(float(p[4 + j]) * (row * reinterpret_cast<const float *>(&hi)[j]));
    }
    reinterpret_cast<uint4 *>(out)[i / 8] = data;
}

struct Plan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulAlgo_t algo{};
    ~Plan() {
        if (op)
            cublasLtMatmulDescDestroy(op);
        if (x)
            cublasLtMatrixLayoutDestroy(x);
        if (w)
            cublasLtMatrixLayoutDestroy(w);
        if (y)
            cublasLtMatrixLayoutDestroy(y);
    }
};

struct Cache {
    static constexpr size_t workspace_size = 16ULL << 20;
    cublasLtHandle_t handle{};
    void *workspace{};
    float *xscale{};
    unsigned char *store{};
    std::map<std::tuple<int, int, int>, Plan> plans;
    void init(size_t bytes) {
        CUBLAS_CHECK(cublasLtCreate(&handle));
        CUDA_CHECK(cudaMalloc(&workspace, workspace_size));
        CUDA_CHECK(cudaMalloc(&xscale, 2048 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&store, bytes));
    }
    ~Cache() {
        plans.clear();
        if (handle)
            cublasLtDestroy(handle);
        if (workspace)
            cudaFree(workspace);
        if (xscale)
            cudaFree(xscale);
        if (store)
            cudaFree(store);
    }

    Plan &lookup(int n, int m, int k) {
        auto &p = plans[{n, m, k}];
        if (p.op)
            return p;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        const cublasOperation_t trans = CUBLAS_OP_T;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans,
                                                    sizeof trans));
        const int8_t fast = 0;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast,
                                                    sizeof fast));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.w, CUDA_R_8F_E4M3, k, n, k));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.x, CUDA_R_8F_E4M3, k, m, k));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.y, CUDA_R_16BF, n, m, n));
        cublasLtMatmulPreference_t pref;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,
                                                          CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &workspace_size, sizeof workspace_size));
        cublasLtMatmulHeuristicResult_t result{};
        int found = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, p.op, p.w, p.x, p.y, p.y, pref, 1,
                                                    &result, &found));
        CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
        if (!found || result.state != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "No E4M3 plan for %d x %d x %d\n", n, m, k);
            std::exit(2);
        }
        p.algo = result.algo;
        return p;
    }

    void run(int n, int rows, int k, const unsigned char *w, const float *wscale,
             const __nv_bfloat16 *x, void *xbuf, __nv_bfloat16 *ybuf, void *out, cudaStream_t s) {
        const int m = (rows + 15) & ~15;
        if (m > 2048 || n > 12288 || k > 4096 || (k % 16) || (n % 16))
            std::exit(2);
        auto &p = lookup(n, m, k);
        pack<<<m, 256, 0, s>>>(x, static_cast<unsigned char *>(xbuf), xscale, rows, k);
        auto *y = static_cast<__nv_bfloat16 *>(out);
        if (m == rows)
            ybuf = y;
        const float one = 1, zero = 0;
        CUBLAS_CHECK(cublasLtMatmul(handle, p.op, &one, w, p.w, xbuf, p.x, &zero, ybuf, p.y, ybuf,
                                    p.y, &p.algo, workspace, workspace_size, s));
        scale<<<(rows * n + 2047) / 2048, 256, 0, s>>>(ybuf, y, xscale, wscale, n, rows * n);
        CUDA_CHECK(cudaGetLastError());
    }
};
} // namespace fp8pf
