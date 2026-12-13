// Differential test for the two IQ4 prefill kernels. The timing workload uses
// real prompts. These fixed random inputs exercise every partial tile length.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "kernels_iq_sm86.cuh"
#include "prefill_expert.cuh"

using namespace q4iq;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* ptr = nullptr;
    check(cudaMalloc(&ptr, v.size() * sizeof(T)));
    check(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

static void check_index(std::mt19937& rng) {
    constexpr int groups = 536576 / 4, rows = 517;
    std::vector<int8_t> ks(groups * 128), qs(rows * 4 * 128);
    for (auto& x : ks) x = int(rng() % 255) - 127;
    for (auto& x : qs) x = int(rng() % 255) - 127;
    auto k = upload(ks), q = upload(qs);
    auto kd = upload(std::vector<float>(groups, 0.01f));
    auto qd = upload(std::vector<float>(rows * 4, 0.02f));
    float* scores = nullptr;
    check(cudaMalloc(&scores, 64 * groups * sizeof(float)));
    std::vector<int> result(rows * 512), reference;
    auto dst = upload(result);
    for (int pos : {2049, 32768, 131079, 524288, 536576 - rows}) {
        for (int requested : {0, 64, 256, 512}) {
            const int stride = requested ? std::min(groups, ((pos + rows + 3) / 4 + 31) & ~31) : groups;
            const int batch = requested ? (std::min(requested, 64 * groups / stride) & ~7) : 16;
            check(cudaMemset(dst, requested ? 0x31 : 0x53, result.size() * sizeof(int)));
            for (int off = 0; off < rows; off += batch) {
                const int n = std::min(rows - off, batch), blocks = (n + 7) / 8;
                k_qsa_idx_score_s8tc_batched<<<dim3(blocks >= 4 ? 64 : 128, blocks),128>>>(
                    q + off * 512, qd + off * 4, k, kd, scores, nullptr, pos + off, stride, n);
                k_qsa_topk_512grp_iq<<<n,512>>>(scores, dst + off * 512, nullptr, pos + off, stride, nullptr);
            }
            check(cudaGetLastError());
            check(cudaMemcpy(result.data(), dst, result.size() * sizeof(int), cudaMemcpyDeviceToHost));
            if (!requested) reference = result;
            else if (reference != result) {
                std::fprintf(stderr, "Sparse group mismatch at position %d, batch %d\n", pos, requested);
                std::exit(1);
            }
        }
    }
    std::puts("Sparse IDs match at five offsets for 64, 256 and 512 queries");
}

static void check_kv(std::mt19937& rng) {
    constexpr int rows = 67, pos = 8192, len = rows + pos;
    std::vector<int8_t> kv(2 * len * 2 * 256);
    std::vector<half> scales(kv.size() / 32);
    std::vector<__nv_bfloat16> query(rows * 16 * 256);
    std::vector<int> groups(rows * 512);
    for (auto& v : kv) v = int(rng() % 256) - 128;
    for (auto& v : scales) v = __float2half((rng() % 64) * 0.00025f);
    for (auto& v : query) v = __float2bfloat16((int(rng() % 201) - 100) * 0.01f);
    for (auto& v : groups) v = rng() % (pos / 4);
    auto key = upload(kv), value = key + kv.size()/2;
    auto ks = upload(scales), vs = ks + scales.size()/2;
    auto q = upload(query);
    auto g = upload(groups);
    std::vector<float> out(rows * 16 * 258), reference;
    auto o = upload(out), m = o + rows * 16 * 256, l = m + rows * 16;
    for (int packed : {0, 1}) {
        check(cudaMemset(o, 0x71+packed, out.size() * sizeof(float)));
        if (packed)
            k_qsa_gqa8_f16tc_iq<1,true><<<dim3(rows,2),128>>>(q,key,value,ks,vs,g,o,m,l,nullptr,pos,1);
        else
            k_qsa_gqa8_f16tc_iq<1><<<dim3(rows,2),128>>>(q,key,value,ks,vs,g,o,m,l,nullptr,pos,1);
        check(cudaGetLastError());
        check(cudaMemcpy(out.data(), o, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (!packed) reference = out;
        else if (std::memcmp(out.data(), reference.data(), out.size() * sizeof(float))) {
            std::fprintf(stderr, "Packed KV output mismatch\n");
            std::exit(1);
        }
    }
    std::puts("Packed INT8 KV attention matches at all four group tails");
}

static void check_dense(std::mt19937& rng, block_q8_1* x) {
    constexpr int rows = 12288, elems = 8 * rows;
    std::vector<s8tc_tile_q5_K> q5(rows / 16 * 64);
    std::vector<s8tc_tile_q8_0> q8(512 / 16 * 64);
    for (auto& b : q5) {
        for (auto& v : b.ql) v = make_uint2(rng(), rng());
        for (auto& v : b.qh) v = rng();
        for (auto& v : b.dm) v = __floats2half2_rn(0.004f, 0.002f);
    }
    for (auto& b : q8) {
        for (auto& v : b.q) v = make_uint4(rng(),rng(),rng(),rng());
        for (auto& v : b.d) v = __float2half(0.001f * (1 + rng() % 7));
    }
    auto w5 = reinterpret_cast<const uint8_t*>(upload(q5));
    auto w8 = reinterpret_cast<const uint8_t*>(upload(q8));
    std::vector<__nv_bfloat16> host(elems + 8 * (3 * 512 + 128)), ref;
    auto y = upload(host);
    for (int fixed : {0, 1}) {
        check(cudaMemset(y, 0xa1 + fixed, host.size() * sizeof(*y)));
        auto g = y + elems, u = g + 4096, z = u + 4096;
        if (fixed) {
            k_s8tc_packed_16r_sk4<GGML_TYPE_Q5_K,1,false,2048><<<768,128>>>(w5,x,y,rows,2048,8);
            k_s8tc_packed_dual_16r_sk4<GGML_TYPE_Q8_0,1,2048><<<64,128>>>(w8,w8,x,g,u,512,2048,8);
            k_s8tc_packed_16r_sk4<GGML_TYPE_Q8_0,1,false,2048><<<32,128>>>(w8,x,z,512,2048,8);
            k_s8tc_packed_16r_sk4<GGML_TYPE_Q8_0,1,true,2048><<<4,128>>>(w8,x,z+4096,64,2048,8);
        } else {
            k_s8tc_packed_16r_sk4<GGML_TYPE_Q5_K,1,false><<<768,128>>>(w5,x,y,rows,2048,8);
            k_s8tc_packed_dual_16r_sk4<GGML_TYPE_Q8_0,1><<<64,128>>>(w8,w8,x,g,u,512,2048,8);
            k_s8tc_packed_16r_sk4<GGML_TYPE_Q8_0,1,false><<<32,128>>>(w8,x,z,512,2048,8);
            k_s8tc_packed_16r_sk4<GGML_TYPE_Q8_0,1,true><<<4,128>>>(w8,x,z+4096,64,2048,8);
        }
        check(cudaGetLastError());
        check(cudaMemcpy(host.data(), y, host.size() * sizeof(*y), cudaMemcpyDeviceToHost));
        if (!fixed) ref = host;
        else if (std::memcmp(ref.data(), host.data(), host.size() * sizeof(*y))) {
            std::fprintf(stderr, "Packed projection mismatch\n");
            std::exit(1);
        }
    }
    std::puts("Fixed 8 x 2048 dense projections match");
}

int main() {
    std::mt19937 rng(42);
    constexpr int pairs = 64 * 65 / 2, tokens = pairs / 8;
    constexpr size_t up = 32 * 8 * sizeof(s8tc_stile_iq4_xs);
    constexpr size_t down = 2 * up;
    std::vector<const uint8_t*> ptrs;
    for (int expert = 0; expert < 3; ++expert) {
        std::vector<uint8_t> packed(down + 128 * 2 * sizeof(s8tc_stile_q4_K));
        for (auto& x : packed) x = uint8_t(rng());
        for (size_t off = 0; off < down; off += sizeof(s8tc_stile_iq4_xs)) {
            auto* tile = reinterpret_cast<s8tc_stile_iq4_xs*>(packed.data() + off);
            for (auto& d : tile->d) d = __float2half((1 + rng() % 8) * 0.00001f);
        }
        for (size_t off = down; off < packed.size(); off += sizeof(s8tc_stile_q4_K)) {
            auto* tile = reinterpret_cast<s8tc_stile_q4_K*>(packed.data() + off);
            for (auto& d : tile->dm) d = __floats2half2_rn(0.003f, 0.004f);
        }
        ptrs.push_back(upload(packed));
    }
    std::vector<int> experts, starts, sizes, toks, slots;
    for (int m = 1; m <= 64; ++m) {
        experts.push_back(m % 3);
        starts.push_back(m * (m - 1) / 2);
        sizes.push_back(m);
    }
    std::vector<float> weights;
    for (int i = 0; i < pairs; ++i) {
        const int j = i * 17 % pairs;
        toks.push_back(j / 8);
        slots.push_back(j % 8);
        weights.push_back((1 + rng() % 8) / 32.f);
    }
    std::vector<block_q8_1> x(tokens * 64);
    for (auto& b : x) {
        int sum = 0;
        for (auto& q : b.qs) {
            q = int(rng() % 255) - 127;
            sum += q;
        }
        b.ds = __floats2half2_rn(0.005f, sum * 0.005f);
    }
    auto p = upload(ptrs);
    auto e = upload(experts), start = upload(starts), count = upload(sizes);
    auto n = upload(std::vector<int>{64}), tok = upload(toks), slot = upload(slots);
    auto input = upload(x);
    auto w = upload(weights);
    std::vector<block_q8_1> mid(pairs * 16);
    std::vector<float> out(pairs * 2048);
    auto inter = upload(mid);
    auto result = upload(out);
    std::vector<block_q8_1> expected_mid;
    std::vector<float> expected_out;
    constexpr int last_mode =
#ifdef CHECK_WIDE
        6;
#else
        4;
#endif
    for (int mode = 0; mode <= last_mode; ++mode) {
        check(cudaMemset(inter, 0xa0 + mode, mid.size() * sizeof(mid[0])));
        check(cudaMemset(result, 0xa0 + mode, out.size() * sizeof(float)));
        // Deliberately iterate multiple tiles per CTA.
        const bool adjacent = mode == 2 || mode == 4;
        const dim3 gu = adjacent ? dim3(23 * 16) : dim3(23, 16);
        const dim3 dn = adjacent ? dim3(23 * 64) : dim3(23, 64);
        if (mode == 0) {
            k_moe_gu_silu_s8tc_pf_stile<GGML_TYPE_IQ4_XS><<<gu,256>>>(
                p,e,start,count,n,tok,input,inter,up);
            k_moe_down_s8tc_pf_stile<GGML_TYPE_Q4_K><<<dn,256>>>(
                p,e,start,count,n,tok,slot,w,inter,result,down);
        } else if (mode <= 2) {
            k_moe_gu_silu_s8tc_pf_stile<GGML_TYPE_IQ4_XS,1><<<gu,256>>>(
                p,e,start,count,n,tok,input,inter,up);
            k_moe_down_s8tc_pf_stile<GGML_TYPE_Q4_K,1><<<dn,256>>>(
                p,e,start,count,n,tok,slot,w,inter,result,down);
        } else if (mode == 5) {
            k_expert_s8tc_wide<16,true><<<23*16,256>>>(
                p,e,start,count,n,tok,nullptr,nullptr,input,inter,nullptr,up);
            k_expert_s8tc_wide<16,false><<<23*64,256>>>(
                p,e,start,count,n,tok,slot,w,inter,nullptr,result,down);
        } else if (mode == 6) {
            k_expert_s8tc_wide<32,true><<<23*16,256>>>(
                p,e,start,count,n,tok,nullptr,nullptr,input,inter,nullptr,up);
            k_expert_s8tc_wide<32,false><<<23*64,256>>>(
                p,e,start,count,n,tok,slot,w,inter,nullptr,result,down);
        } else {
            k_moe_gu_silu_s8tc_pf_stile<GGML_TYPE_IQ4_XS,2><<<gu,256>>>(
                p,e,start,count,n,tok,input,inter,up);
            k_moe_down_s8tc_pf_stile<GGML_TYPE_Q4_K,2><<<dn,256>>>(
                p,e,start,count,n,tok,slot,w,inter,result,down);
        }
        check(cudaGetLastError());
        check(cudaMemcpy(mid.data(), inter, mid.size() * sizeof(mid[0]), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(out.data(), result, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (mode == 0) {
            expected_mid = mid;
            expected_out = out;
        } else if (std::memcmp(mid.data(), expected_mid.data(), mid.size() * sizeof(mid[0])) ||
                   std::memcmp(out.data(), expected_out.data(), out.size() * sizeof(float))) {
            std::fprintf(stderr, "Expert output mismatch for mode %d\n", mode);
            return 1;
        }
    }
    std::printf("All %d modes match for 1..64 rows, %zu Q8_1 blocks and %zu FP32 values\n",
                last_mode, mid.size(), out.size());
    // 17 active experts, 64 routed pairs. Each occupancy from 1 to 8 occurs.
    std::vector<int> active, offsets{0};
    for (int size : {1,2,3,4,5,6,7,8,1,2,3,4,5,6,1,2,4}) {
        active.push_back(int(active.size()));
        offsets.push_back(offsets.back() + size);
    }
    auto exp = upload(active), off = upload(offsets), na = upload(std::vector<int>{int(active.size())});
    std::vector<const uint8_t*> routed;
    for (int i : active) routed.push_back(ptrs[i%3]);
    auto dp = upload(routed);
    for (int pad : {0, 1}) {
        check(cudaMemset(inter, 0xa0 + pad, 64 * 16 * sizeof(mid[0])));
        check(cudaMemset(result, 0xa0 + pad, out.size() * sizeof(float)));
        if (pad) {
            k_moe_gu_silu_s8tc_stile<GGML_TYPE_IQ4_XS,true><<<304,256>>>(dp,exp,na,off,tok,input,inter,up);
            k_moe_down_s8tc_stile<GGML_TYPE_Q4_K,true><<<608,128>>>(dp,exp,na,off,tok,slot,w,inter,result,down);
        } else {
            k_moe_gu_silu_s8tc_stile<GGML_TYPE_IQ4_XS><<<304,256>>>(dp,exp,na,off,tok,input,inter,up);
            k_moe_down_s8tc_stile<GGML_TYPE_Q4_K><<<608,128>>>(dp,exp,na,off,tok,slot,w,inter,result,down);
        }
        check(cudaGetLastError());
        check(cudaMemcpy(mid.data(), inter, 64 * 16 * sizeof(mid[0]), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(out.data(), result, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (!pad) {
            expected_mid = mid;
            expected_out = out;
        } else {
            if (std::memcmp(mid.data(), expected_mid.data(), 64 * 16 * sizeof(mid[0]))) return 2;
            for (int j = 0; j < 64; ++j) {
                auto i = (toks[j] * 8 + slots[j]) * 2048;
                if (std::memcmp(&out[i], &expected_out[i], 2048 * sizeof(float))) return 3;
            }
        }
    }
    std::puts("Padded verification experts match");
    check_dense(rng, input);
    check_index(rng);
    check_kv(rng);
}
