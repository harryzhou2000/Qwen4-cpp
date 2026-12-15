#include "l0_common.h"
#include "kernels/dense/dense.h"

#include <array>
#include <fstream>
#include <string_view>

namespace {
using namespace seppia;
using namespace seppia::test::l0;
namespace dense = seppia::kernels::dense;
namespace gpu_cuda = seppia::cuda;

constexpr int rows = 260, cols = 8192, batch = 8, matrices = 80;
constexpr auto format = weights::DenseFormat::q8_0;
constexpr std::size_t tile_bytes = dense::s8tc_matrix_bytes(format, rows, cols);
constexpr std::size_t raw_bytes = rows * cols / 32 * 34;

template <class Fn>
double average_us(Stream stream, int repeat, Fn&& body) {
    auto start = gpu_cuda::Event::create(cudaEventDefault);
    auto stop = gpu_cuda::Event::create(cudaEventDefault);
    body();
    start.record(stream);
    for (int i = 0; i < repeat; ++i) body();
    stop.record(stream);
    stop.sync();
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start.get(), stop.get()));
    return ms * 1000.0 / repeat;
}

template <bool Copy>
__global__ void stream_vectors(const float4* src, float4* dst, int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v{};
    for (int i = tid; i < count; i += blockDim.x * gridDim.x) {
        float4 a = src[i];
        if constexpr (Copy) {
            dst[i] = a;
        } else {
            v.x += a.x;
            v.y += a.y;
            v.z += a.z;
            v.w += a.w;
        }
    }
    if constexpr (!Copy) dst[tid] = v;
}

void bandwidth(const GpuContext& ctx) {
    const auto stream = ctx.stream.get();
    constexpr int bytes = 512 << 20;
    DeviceArray<float4> input(bytes / sizeof(float4)), output(bytes / 2 / sizeof(float4));
    input.poison(0x3C, stream);
    const int grid = ctx.facts.sms * 16;
    for (int mode = 0; mode < 3; ++mode) {
        auto launch = [&] {
            if (mode == 0) {
                stream_vectors<false><<<grid, 256, 0, stream>>>(input.get(), output.get(), input.count());
            } else if (mode == 1) {
                stream_vectors<true><<<grid, 256, 0, stream>>>(input.get(), output.get(), output.count());
            } else {
                CUDA_CHECK(cudaMemcpyAsync(output.get(), input.get(), output.bytes(),
                                           cudaMemcpyDeviceToDevice, stream));
            }
        };
        for (int i = 0; i < 20; ++i) launch();
        const double us = average_us(stream, 30, launch);
        std::printf("BW,%d,%d,%.6f\n", mode, bytes, us);
    }
}

void run(const char* model, const char* offsets, bool profile) {
    GpuContext ctx;
    const auto stream = ctx.stream.get();
    SEPPIA_TEST_CHECK(ctx.facts.sms == 76 && tile_bytes * matrices > 2 * ctx.facts.l2_bytes);
    std::ifstream index(offsets), file(model, std::ios::binary);
    DeviceArray<uint8_t> raw(raw_bytes), packed(tile_bytes * matrices);
    std::vector<uint8_t> host(raw_bytes);
    for (int i = 0; i < matrices; ++i) {
        std::streamoff offset{};
        SEPPIA_TEST_CHECK(index >> offset);
        SEPPIA_TEST_CHECK(file.seekg(offset).read(reinterpret_cast<char*>(host.data()), raw_bytes));
        raw.upload(host);
        dense::repack_to_s8tc(raw.get(), format, rows, cols, packed.get() + tile_bytes * i, stream);
        ctx.sync();
    }
    if (!profile) bandwidth(ctx);
    Rng rng(20261215);
    DeviceArray<uint16_t> x(to_bf16(randn_bf16(rng, batch * cols, 0.5)));
    DeviceArray<float> tail(batch * 4);
    dense::prepare_q8_1(x.get(), batch, cols, false, stream, 0);
    const auto q = dense::q8_1_scratch(1);
    auto launch = [&](int i, bool fixed) {
        weights::Dense w{};
        w.data = packed.get() + i * tile_bytes;
        w.format = format;
        w.layout = weights::DenseLayout::s8tc_16x32;
        w.rows = rows;
        w.cols = cols;
        dense::SiluQ8Spec spec{256, 4, 0.25f, 2.0f, 0, 1, fixed};
#ifdef HC_FOUR_WARPS
        spec.four_warps = true;
#endif
        dense::gemv_silu_q8(x.get(), batch, cols, w, spec, true, nullptr, tail.get(),
                            ctx.facts, ctx.paths, stream);
    };
    for (int i = 0; i < (profile ? 10 : matrices); ++i) {
        std::array<uint8_t, batch * 256 + batch * 8 * sizeof(float2) + batch * 4 * sizeof(float)> ref{};
        for (bool fixed : {false, true}) {
            const int byte = fixed ? 0x55 : 0xAA;
            constexpr auto values = batch * 256;
            constexpr auto scales = batch * 8 * sizeof(float2);
            CUDA_CHECK(cudaMemsetAsync(q.qs, byte, values, stream));
            CUDA_CHECK(cudaMemsetAsync(q.ds, byte, scales, stream));
            tail.poison(static_cast<uint8_t>(byte), stream);
            launch(i, fixed);
            ctx.sync();
            decltype(ref) out{};
            CUDA_CHECK(cudaMemcpy(out.data(), q.qs, values, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(out.data() + values, q.ds, scales, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(out.data() + values + scales, tail.get(), tail.bytes(),
                                  cudaMemcpyDeviceToHost));
            if (!fixed) ref = out;
            SEPPIA_TEST_CHECK(ref == out);
        }
    }
    if (profile) return;
    std::printf("OK,%d,%zu,%zu\n", matrices, tile_bytes, static_cast<std::size_t>(ctx.facts.l2_bytes));
    for (int mode = 0; mode < 3; ++mode) {
        std::array<gpu_cuda::Graph, 2> graphs;
        auto group = [&](int fixed) {
            for (int i = 0; i < matrices; ++i) launch(mode == 1 ? 0 : i, fixed != 0);
        };
        if (mode != 2) {
            for (int fixed : {0, 1}) {
                graphs[fixed].capture(stream, [&] { group(fixed); });
                graphs[fixed].instantiate(stream);
            }
        }
        for (int block = 0; block < 12; ++block) {
            for (int side : {0, 1}) {
                const int fixed = side ^ (block & 1);
                const double us = average_us(stream, 50, [&] {
                    if (mode == 2) group(fixed);
                    else graphs[fixed].launch(stream);
                });
                std::printf("HC,%d,%d,%d,%d,%.6f\n", mode, block, side, fixed, us / matrices);
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) return 2;
    run(argv[1], argv[2], argc == 4 && std::string_view(argv[3]) == "profile");
}
