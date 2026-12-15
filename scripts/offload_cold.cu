// Compile alongside Seppia's unmodified src/kernels/moe/cache.cu. See verification.md.
#include "core/cuda_check.h"
#include "kernels/moe/cache.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace moe = seppia::kernels::moe;
namespace cache = moe::cache;

namespace {
constexpr size_t MiB = 1u << 20;
constexpr size_t up = 2048 * 512 / 256 * 136 * 2;
constexpr size_t down = 2048 * 512 / 256 * 144;
constexpr int threads = 256;

struct Buffer {
    std::byte* ptr{};
    bool host;
    Buffer(size_t bytes, bool pinned = false) : host(pinned) {
        if (host) CUDA_CHECK(cudaHostAlloc(&ptr, bytes, cudaHostAllocMapped));
        else CUDA_CHECK(cudaMalloc(&ptr, bytes));
    }
    ~Buffer() {
        if (host) cudaFreeHost(ptr);
        else cudaFree(ptr);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

__global__ void stream_copy(const float4* __restrict__ src, float4* __restrict__ dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void stream_read(const float4* src, float* sink, int n) {
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v{};
    for (int i = lane; i < n; i += gridDim.x * blockDim.x) {
        const float4 x = src[i];
        v.x += x.x;
        v.y += x.y;
        v.z += x.z;
        v.w += x.w;
    }
    sink[lane] = v.x + v.y + v.z + v.w;
}

template<class F>
void measure(cudaStream_t s, const char* op, const char* mode, size_t bytes, int slices,
             int warmups, int repeats, F enqueue) {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    const bool capture = std::strstr(mode, "graph") != nullptr;
    if (capture) {
        CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < slices; ++i) enqueue(i);
        CUDA_CHECK(cudaStreamEndCapture(s, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    }
    auto run = [&] {
        if (capture) CUDA_CHECK(cudaGraphLaunch(exec, s));
        else for (int i = 0; i < slices; ++i) enqueue(i);
    };
    cudaEvent_t start{}, end{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));
    for (int i = 0; i < warmups; ++i) run();
    std::array<double, 5> times{};
    for (double& t : times) {
        CUDA_CHECK(cudaEventRecord(start, s));
        for (int i = 0; i < repeats; ++i) run();
        CUDA_CHECK(cudaEventRecord(end, s));
        CUDA_CHECK(cudaEventSynchronize(end));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, end));
        t = 1000.0 * ms / (slices * repeats);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
    if (capture) {
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    std::printf("%s,%s,%zu,%d,%d", op, mode, bytes, slices, repeats);
    for (double t : times) std::printf(",%.6f", t);
    std::printf("\n");
    std::fflush(stdout);
}

void ceilings(cudaStream_t s, int sms) {
    Buffer a(512 * MiB), b(256 * MiB), p(256 * MiB, true);
    std::memset(p.ptr, 0x37, 256 * MiB);
    CUDA_CHECK(cudaMemsetAsync(a.ptr, 0x37, 512 * MiB, s));
    auto* src = reinterpret_cast<float4*>(a.ptr);
    auto* dst = reinterpret_cast<float4*>(b.ptr);
    measure(s, "read", "eager", 512 * MiB, 1, 20, 30, [&](int) {
        stream_read<<<sms * 8, threads, 0, s>>>(src, reinterpret_cast<float*>(dst),
                                               512 * MiB / sizeof(float4));
        CUDA_CHECK(cudaGetLastError());
    });
    measure(s, "copy", "eager", 512 * MiB, 1, 20, 30, [&](int) {
        stream_copy<<<sms * 8, threads, 0, s>>>(src, dst, 256 * MiB / sizeof(float4));
        CUDA_CHECK(cudaGetLastError());
    });
    measure(s, "d2d", "eager", 512 * MiB, 1, 20, 30, [&](int) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, 256 * MiB, cudaMemcpyDeviceToDevice, s));
    });
    measure(s, "h2d", "eager", 256 * MiB, 1, 20, 30, [&](int) {
        CUDA_CHECK(cudaMemcpyAsync(dst, p.ptr, 256 * MiB, cudaMemcpyHostToDevice, s));
    });
}

void transfer(cudaStream_t s, const cudaDeviceProp& dev, bool pinned, bool prefill, bool gate) {
    const int jobs = prefill ? 32 : 8;
    const size_t stride = gate ? up : down;
    const size_t payload = stride * jobs;
    const size_t minimum = std::max(64 * MiB, 2 * size_t(dev.l2CacheSize));
    const int slices = int(minimum / payload) + 2;
    const size_t pool = payload * slices;
    Buffer a(pool, pinned), b(pool), meta(cache::bytes(256, 64));
    auto* src = a.ptr;
    if (pinned) CUDA_CHECK(cudaHostGetDevicePointer(&src, a.ptr, 0));
    auto table = cache::bind(meta.ptr, 256, 64);
    Buffer tiles(2 * jobs * sizeof(moe::TileDesc)), counters(3 * sizeof(int32_t));
    auto* tile = reinterpret_cast<moe::TileDesc*>(tiles.ptr);
    auto* count = reinterpret_cast<int32_t*>(counters.ptr);
    std::vector<moe::TileDesc> descriptors(jobs);
    std::vector<int32_t> ids(jobs), slots(jobs);
    for (int j = 0; j < jobs; ++j) {
        ids[j] = (j * 5 + 3) % jobs;
        slots[j] = j;
        descriptors[j] = {ids[j], j * 16, 16, 0};
    }
    auto upload = [](void* dst, const void* from, size_t bytes) {
        CUDA_CHECK(cudaMemcpy(dst, from, bytes, cudaMemcpyHostToDevice));
    };
    upload(table.job_expert, ids.data(), jobs * sizeof(int32_t));
    upload(table.job_slot, slots.data(), jobs * sizeof(int32_t));
    upload(table.ctl + 2, &jobs, sizeof(jobs));
    upload(tile, descriptors.data(), jobs * sizeof(moe::TileDesc));
    upload(count, &jobs, sizeof(jobs));
    std::vector<unsigned char> pattern(payload);
    for (size_t i = 0; i < payload; ++i) pattern[i] = (i ^ (i >> 7) ^ (i >> 16)) & 255;
    for (int i = 0; i < slices; ++i) {
        pattern[0] = static_cast<unsigned char>(i);
        if (pinned) std::memcpy(a.ptr + i * payload, pattern.data(), payload);
        else upload(a.ptr + i * payload, pattern.data(), payload);
    }
    const auto enqueue = [&](int i) {
        const cache::Plane plane{src + i * payload, b.ptr + i * payload, stride};
        if (prefill) {
            cache::StagePlanes stage{};
            stage.planes[0] = plane;
            stage.plane_count = 1;
            cache::stage_batch(256, tile, count, table.job_expert, count, 0, jobs,
                               tile + jobs, count + 1, count + 2, stage, dev.multiProcessorCount, s);
        } else {
            auto t = table;
            t.planes[0] = plane;
            t.plane_count = 1;
            cache::fill(t, dev.multiProcessorCount, s);
        }
    };
    char op[64];
    std::snprintf(op, sizeof(op), "%s_%s_%s", pinned ? "mapped" : "device",
                  prefill ? "stage" : "fill", gate ? "up" : "down");
    const size_t traffic = pinned ? payload : 2 * payload;
    for (auto mode : {"eager", "warm_graph", "cold_graph"}) {
        CUDA_CHECK(cudaMemsetAsync(b.ptr, 0xce, pool, s));
        const bool warm = std::strcmp(mode, "warm_graph") == 0;
        measure(s, op, mode, traffic, slices, 2, pinned ? 3 : 20,
                [&](int i) { enqueue(warm ? 0 : i); });
        std::vector<unsigned char> got(payload);
        for (int i = 0; i < (warm ? 1 : slices); ++i) {
            pattern[0] = static_cast<unsigned char>(i);
            CUDA_CHECK(cudaMemcpy(got.data(), b.ptr + i * payload, payload, cudaMemcpyDeviceToHost));
            for (int j = 0; j < jobs; ++j) {
                if (std::memcmp(got.data() + j * stride, pattern.data() + ids[j] * stride, stride))
                    throw std::runtime_error("incorrect transferred bytes");
            }
        }
    }
}
}  // namespace

int main() try {
    cudaDeviceProp dev{};
    CUDA_CHECK(cudaGetDeviceProperties(&dev, 0));
    std::fprintf(stderr, "%s sm%d%d sms=%d L2=%d bytes\n", dev.name, dev.major, dev.minor,
                 dev.multiProcessorCount, dev.l2CacheSize);
    cudaStream_t s{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::puts("operation,mode,bytes,slices,repeats,us1,us2,us3,us4,us5");
    ceilings(s, dev.multiProcessorCount);
    for (bool pinned : {false, true})
        for (bool prefill : {false, true})
            for (bool gate : {true, false}) transfer(s, dev, pinned, prefill, gate);
    CUDA_CHECK(cudaStreamDestroy(s));
    std::fprintf(stderr, "PASS all transferred bytes\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
