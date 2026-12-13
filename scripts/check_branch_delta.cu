// Exercise the production commit, including FP16-to-FP32 transitions and
// non-adjacent parents, without loading model weights or a saved token tape.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int k_rollback_cta_elems = 8192;
constexpr int k_threads = 256;
constexpr int elements = 32 * 128 * 128;
constexpr int updates = 8 * 32 * 260;

#include "branch_delta.cuh"

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template<bool Keep>
__global__ void run(float* arena, float* state, unsigned path, int winner) {
    const int offset = blockIdx.x * k_rollback_cta_elems;
    commit_updates<false, Keep>(arena, state + offset, offset, winner, path, threadIdx.x);
}

template<bool Keep>
static int test() {
    float *arena, *state;
    check(cudaMalloc(&arena, elements * sizeof(float)));
    check(cudaMalloc(&state, elements * sizeof(float)));
    std::vector<float> expected(elements), actual(elements), tape(updates);
    std::vector<__half> packed(elements);
    for (int i = 0; i < elements; ++i) expected[i] = float(i % 2027 - 1013) / 1139.f;
    check(cudaMemcpy(state, expected.data(), elements * sizeof(float), cudaMemcpyHostToDevice));
    bool held = false;
    int trials = 0;
    // Each winner runs once following a full-precision commit and once
    // following a rounded commit. Alternate a chain with a branching tree.
    for (int w = 0; w < 8; ++w) {
        for (int winner : {7, w, 0, w}) {
            const bool chain = (trials % 4) < 2;
            const int parent[8] = {-1, 0, 0, 1, 0, 3, 1, 4};
            int nodes[8], count = 0;
            for (int n = winner; n >= 0; n = chain ? n-1 : parent[n]) nodes[count++] = n;
            unsigned path = unsigned(count-1) << 24;
            for (int d = 0; d < count; ++d) path |= unsigned(nodes[count-1-d]) << (3*d);
            if (held) path |= 0x80000000u;
            for (int i = 0; i < updates; ++i) {
                const float value = float((i*19 + trials*73) % 1021 - 510) / 1059.f;
                tape[i] = i % 260 == 256 ? 0.75f + 0.25f * value : value;
            }
            check(cudaMemcpy(arena, tape.data(), updates * sizeof(float), cudaMemcpyHostToDevice));
            run<Keep><<<elements/k_rollback_cta_elems, k_threads>>>(arena, state, path, winner);
            check(cudaGetLastError());
            held = Keep && winner != 7;
            if (held) {
                check(cudaMemcpy(packed.data(), arena + elements/2, elements * sizeof(__half),
                                 cudaMemcpyDeviceToHost));
                for (int i = 0; i < elements; ++i) actual[i] = __half2float(packed[i]);
            } else {
                check(cudaMemcpy(actual.data(), state, elements * sizeof(float), cudaMemcpyDeviceToHost));
            }
            for (int i = 0; i < elements; ++i) {
                const int head = i / 16384, row = (i / 128) % 128, col = i % 128;
                float v = expected[i];
                for (int k = count - 1; k >= 0; --k) {
                    const float* u = tape.data() + (nodes[k]*32 + head)*260;
                    v = std::fma(u[col], u[128+row], v * u[256]);
                }
                if (winner != 7) v = __half2float(__float2half_rn(v));
                if (std::memcmp(&v, &actual[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "Mismatch keep=%d trial=%d winner=%d index=%d got=%.9g ref=%.9g\n",
                                 int(Keep), trials, winner, i, actual[i], v);
                    std::exit(1);
                }
                expected[i] = v;
            }
            ++trials;
        }
    }
    check(cudaFree(arena));
    check(cudaFree(state));
    return trials * elements;
}

int main() {
    const int baseline = test<false>();
    const int carry = test<true>();
    std::printf("Delta %d, Carry %d bit-exact state elements across all winners\n", baseline, carry);
}
