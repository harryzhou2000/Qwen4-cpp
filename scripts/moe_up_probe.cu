#include "up_variants.cuh"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

using namespace seppia::kernels;
using namespace seppia::kernels::moe;

constexpr int layers = 40;
constexpr int experts = 256;
constexpr int rows = 8;
constexpr int slots = rows * 8;
constexpr int route_count = layers * slots;
constexpr int hidden = 2048;
constexpr int inter = 512;
constexpr int activation_count = rows * hidden;
constexpr int out_count = slots * inter;
constexpr size_t half_expert = (hidden / 256) * 136 * inter;
constexpr size_t layer_bytes = 2 * half_expert * experts;
constexpr int rounds = 96;
constexpr int checks = 8;

void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

template <class T>
struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
};

struct Work {
    Buffer<uint8_t> weights{layers * layer_bytes};
    Buffer<uint16_t> x{layers * activation_count};
    Buffer<uint16_t> y{layers * out_count};
    Buffer<int32_t> routes{rounds * route_count};
    Buffer<int32_t> indices{route_count};
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;

    Work() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
    }
    ~Work() {
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
        cudaStreamDestroy(stream);
    }

    void inputs(const char* path, const char* offsets) {
        std::ifstream gguf(path, std::ios::binary);
        std::ifstream index(offsets);
        std::vector<uint8_t> plane(half_expert * experts);
        std::vector<uint8_t> joined(layer_bytes);
        for (int layer = 0; layer < layers; ++layer) {
            for (int which : {0, 1}) {
                int64_t offset = 0;
                if (!(index >> offset) || offset <= 0 ||
                    !gguf.seekg(offset).read(reinterpret_cast<char*>(plane.data()), plane.size())) {
                    throw std::runtime_error("Invalid expert tensor");
                }
                for (int e = 0; e < experts; ++e) {
                    std::copy_n(plane.data() + e * half_expert, half_expert,
                                joined.data() + (2 * e + which) * half_expert);
                }
            }
            check(cudaMemcpy(weights.ptr + layer * layer_bytes, joined.data(), layer_bytes,
                             cudaMemcpyHostToDevice));
        }
        std::vector<uint16_t> activations(layers * activation_count);
        uint32_t state = 42;
        for (auto& value : activations) {
            state = 1664525u * state + 1013904223u;
            const float f = static_cast<float>(static_cast<int32_t>(state)) * 0x1p-31f;
            value = __bfloat16_as_ushort(__float2bfloat16_rn(f));
        }
        check(cudaMemcpy(x.ptr, activations.data(), activations.size() * sizeof(uint16_t),
                         cudaMemcpyHostToDevice));
    }

    void load(const char* path, int start) {
        std::ifstream file(path, std::ios::binary);
        std::vector<int32_t> ids(rounds * route_count);
        const size_t bytes = ids.size() * sizeof(int32_t);
        if (!file.seekg(start * route_count * sizeof(int32_t))
                 .read(reinterpret_cast<char*>(ids.data()), bytes)) {
            throw std::runtime_error("Truncated route trace");
        }
        for (int id : ids) {
            if (id < 0 || id >= experts) throw std::runtime_error("Invalid expert");
        }
        check(cudaMemcpy(routes.ptr, ids.data(), bytes, cudaMemcpyHostToDevice));
    }
};

using Fn = void (*)(const uint16_t*, const int32_t*, const uint8_t*, int, uint16_t*);

struct Trial {
    int warps;
    int blocks;
    Fn kernel;
    cudaGraphExec_t graph = nullptr;
    cudaFuncAttributes attr{};
    int active = 0;
    ~Trial() {
        if (graph) cudaGraphExecDestroy(graph);
    }

    void prepare(const Work& w, int sms) {
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        check(cudaFuncGetAttributes(&attr, kernel));
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 32 * warps, 0));
        check(cudaStreamBeginCapture(w.stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < layers; ++i) {
            kernel<<<sms * blocks, warps * 32, 0, w.stream>>>(
                w.x.ptr + i * activation_count, w.indices.ptr + i * slots,
                w.weights.ptr + i * layer_bytes, rows, w.y.ptr + i * out_count);
            check(cudaGetLastError());
        }
        cudaGraph_t captured = nullptr;
        check(cudaStreamEndCapture(w.stream, &captured));
        check(cudaGraphInstantiate(&graph, captured, 0));
        check(cudaGraphDestroy(captured));
    }

    void run(const Work& w, int round) const {
        check(cudaMemcpyAsync(w.indices.ptr, w.routes.ptr + round * route_count,
                              route_count * sizeof(int32_t), cudaMemcpyDeviceToDevice, w.stream));
        check(cudaGraphLaunch(graph, w.stream));
    }

    float time(const Work& w) const {
        check(cudaEventRecord(w.begin, w.stream));
        for (int i = 0; i < rounds; ++i) run(w, i);
        check(cudaEventRecord(w.end, w.stream));
        check(cudaEventSynchronize(w.end));
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, w.begin, w.end));
        return ms * 1000.0f / rounds;
    }
};

template <int Warps>
constexpr Fn candidate = up_warp_variant<hidden, inter, experts, ExpertFormat::iq4_xs,
                                         true, false, l2::Evict::none, Warps>;
constexpr Fn original = moe_up_q8_multi_cpasync_kernel<hidden, inter, experts,
                                                       ExpertFormat::iq4_xs, true, false,
                                                       l2::Evict::none>;

void measure(const char* model, const char* offsets, const char* path32, const char* path64,
             bool profile) {
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    if (device.major != 8 || device.minor != 9 || device.multiProcessorCount != 76) {
        throw std::runtime_error("Select the RTX 4080");
    }
    Work work;
    work.inputs(model, offsets);
    Trial variants[] = {
        {20, 2, original}, {12, 2, candidate<12>}, {16, 2, candidate<16>},
        {18, 2, candidate<18>}, {22, 2, candidate<22>}, {24, 2, candidate<24>},
        {16, 4, candidate<16>}, {20, 4, original},
    };
    constexpr int n = std::size(variants);
    if (profile) {
        work.load(path32, 0);
        for (int i : {7, 32, 0}) {
            for (int j : {0, 2}) {
                auto& t = variants[j];
                check(cudaFuncSetAttribute(t.kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
                t.kernel<<<device.multiProcessorCount * t.blocks, 32 * t.warps, 0, work.stream>>>(
                    work.x.ptr + i * activation_count, work.routes.ptr + i * slots,
                    work.weights.ptr + i * layer_bytes, rows, work.y.ptr + i * out_count);
                check(cudaGetLastError());
                check(cudaStreamSynchronize(work.stream));
            }
        }
        return;
    }
    for (auto& t : variants) t.prepare(work, device.multiProcessorCount);
    std::vector<uint16_t> ref(layers * out_count);
    std::vector<uint16_t> output(ref.size());
    const auto bytes = output.size() * sizeof(uint16_t);
    std::puts("depth_k,offset,block,position,warps,blocks_per_sm,resident_blocks,registers,shared_bytes,local_bytes,checked_words,rounds,us_per_40_layers");
    for (int depth : {32, 64}) {
        const int start = depth == 32 ? 0 : 256;
        work.load(depth == 32 ? path32 : path64, start);
        for (int i = 0; i < checks; ++i) {
            for (auto& t : variants) {
                const bool first = &t == &variants[0];
                check(cudaMemsetAsync(work.y.ptr, first ? 0xcc : 0x55, bytes, work.stream));
                t.run(work, i * (rounds / checks));
                check(cudaStreamSynchronize(work.stream));
                check(cudaMemcpy(output.data(), work.y.ptr, bytes, cudaMemcpyDeviceToHost));
                if (first) ref = output;
                if (ref != output) throw std::runtime_error("Gate and up output mismatch");
            }
        }
        for (const auto& t : variants) (void)t.time(work);
        for (int block = 0; block < n; ++block) {
            for (int pos = 0; pos < n; ++pos) {
                const auto& t = variants[(block + pos) % n];
                const float us = t.time(work);
                std::printf("%d,%d,%d,%d,%d,%d,%d,%d,%zu,%zu,%zu,%d,%.4f\n",
                            depth, start, block, pos, t.warps, t.blocks, t.active,
                            t.attr.numRegs, t.attr.sharedSizeBytes, t.attr.localSizeBytes,
                            checks * output.size(), rounds, us);
                std::fflush(stdout);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5 && argc != 6) return 2;
    try {
        measure(argv[1], argv[2], argv[3], argv[4], argc == 6);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
