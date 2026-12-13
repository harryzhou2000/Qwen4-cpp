// Seppia modification. See Seppia-LICENSE.txt.
__global__ void __launch_bounds__(256)
save_delta_kernel(WideDelta* __restrict__ dst, const __nv_bfloat16* __restrict__ raw,
                  int stride, const __nv_bfloat16* __restrict__ conv,
                  const float* __restrict__ gate, const float* __restrict__ beta) {
    const int t = static_cast<int>(blockIdx.y);
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const uint4 x = reinterpret_cast<const uint4*>(raw + t * stride)[i];
    const uint4 y = reinterpret_cast<const uint4*>(conv + t * 8192)[i];
    reinterpret_cast<uint4*>(dst->raw[t])[i] = x;
    reinterpret_cast<uint4*>(dst->conv[t])[i] = y;
    if (i < 32) {
        dst->gate[t][i] = gate[t * 32 + i];
        dst->beta[t][i] = beta[t * 32 + i];
    }
}

void save_delta(WideDelta* dst, const __nv_bfloat16* raw, int stride,
                const __nv_bfloat16* conv, const float* gate, const float* beta,
                int rows, cudaStream_t stream) {
    save_delta_kernel<<<dim3(4, rows), 256, 0, stream>>>(dst, raw, stride, conv, gate, beta);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(256)
restore_history_kernel(const WideTape* __restrict__ tape, const __grid_constant__ WideHistory args) {
    const int layer = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (layer < 31) {
        const bool ple = layer == 30;
        const int rows = ple ? 9 : 3;
        float* dst = ple ? args.ple : args.conv[layer];
        for (int j = 0; j < rows; ++j) {
            const int t = args.keep + j - rows;
            dst[j * 8192 + c] = t < 0 ? dst[(args.keep + j) * 8192 + c] :
                __bfloat162float(ple ? tape->ple[t][c] : tape->delta[layer].raw[t][c]);
        }
    } else if (c < 10 * 128) {
        const int f = c / 128;
        const int d = c & 127;
        const int n = (args.pos + args.keep) & 3;
        for (int j = 0; j < n; ++j) {
            const int t = args.keep - n + j;
            if (t >= 0) args.tail[f][j * 128 + d] = __bfloat162float(tape->index[f][t][d]);
        }
    }
}

void restore_history(const WideTape* tape, const WideHistory& dest, cudaStream_t stream) {
    restore_history_kernel<<<dim3(32, 32), 256, 0, stream>>>(tape, dest);
    CUDA_CHECK(cudaGetLastError());
}
