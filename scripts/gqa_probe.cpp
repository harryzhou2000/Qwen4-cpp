#define main seppia_gqa_test_main
#include "gqa_original.inc"
#undef main

#include <array>
#include <string_view>

namespace {

#ifdef SEPPIA_PROBE_SCHEDULES
constexpr std::array modes{"grouped", "ordered", "ordered_grouped"};

void select_schedule(attn::GqaPrefill& p, int index) {
    using Schedule = attn::SparseSchedule;
    constexpr std::array schedules{Schedule::native, Schedule::per_query,
                                   Schedule::ordered_grouped};
    p.sparse_schedule = schedules[index];
}
#else
constexpr std::array modes{""};

void select_schedule(attn::GqaPrefill&, int) {}
#endif

void repeat_sparse(GpuContext& ctx, int prefix) {
    constexpr int rows = 256;
    constexpr int blocks = 2048 / k_qsa_r;
    constexpr kv::Format fmt = kv::Format::fp8;
    const int n = prefix + rows;
    const attn::GqaShape shape{.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
    Rng rng(20261215);
    const auto size = static_cast<std::size_t>(n) * k_hkv * k_d;
    const auto words = static_cast<std::size_t>(rows) * k_hq * k_d;
    PackedKv packed(fmt, n, k_hkv, k_d);
    {
        DeviceArray<uint16_t> k(to_bf16(randn_bf16(rng, size, 0.5)));
        DeviceArray<uint16_t> v(to_bf16(randn_bf16(rng, size, 0.5)));
        packed.pack_all(ctx, fmt, k.get(), v.get(), n, shape);
        ctx.sync();
    }
    DeviceArray<uint16_t> q(to_bf16(randn_bf16(rng, words, 0.5)));
    DeviceArray<uint16_t> gate(to_bf16(randn_bf16(rng, words, 0.8)));
    DeviceArray<uint16_t> out(words);
    for (const int common : {0, 384, 512}) {
        std::vector<int32_t> ids(rows * blocks);
        for (int i = 0; i < rows; ++i) {
            for (int b = 0; b < blocks; ++b) {
                const int j = (b < common) ? b : (b + (i % 4) * (blocks - common));
                ids[i * blocks + b] = (j * 131 + (i / 4) * 37) % (prefix / k_qsa_r);
            }
        }
        std::vector<uint16_t> unsorted;
        for (const bool sorted : {false, true}) {
            if (sorted) {
                for (int i = 0; i < rows; ++i) {
                    const auto first = ids.begin() + i * blocks;
                    std::sort(first, first + blocks);
                }
            }
            DeviceArray<int32_t> selected(ids);
            attn::GqaPrefill p{};
            p.q = q.get();
            p.gate = gate.get();
            p.format = fmt;
            packed.bind(p);
            p.tokens = rows;
            p.pos0 = prefix;
            p.kv_len = n;
            p.selected_blocks = selected.get();
            p.top_blocks = blocks;
            p.compress_ratio = k_qsa_r;
            p.budget_tokens = blocks * k_qsa_r;
            p.out = out.get();
            p.shape = shape;
            const auto launch = [&](int) { attn::gqa_prefill(p, ctx.stream.get()); };
            constexpr int count = static_cast<int>(modes.size());
            std::array<std::vector<uint16_t>, count> refs;
            for (int mode = 0; mode < count; ++mode) {
                select_schedule(p, mode);
                launch(0);
                ctx.sync();
                refs[mode] = out.download();
                if (std::string_view(modes[mode]) == "ordered_grouped") {
                    if (sorted) {
                        SEPPIA_TEST_CHECK(refs[mode] == unsorted);
                    } else {
                        unsorted = refs[mode];
                    }
                }
            }
            constexpr int repeats = count == 1 ? 8 : 9;
            for (int trial = 0; trial < repeats * count; ++trial) {
                const int rep = trial / count;
                const int mode = (trial + rep) % count;
                select_schedule(p, mode);
                const auto& ref = refs[mode];
                if constexpr (count > 1) out.poison_nan(ctx.stream.get());
                const double us = graph_avg_us(ctx.stream.get(), 20, launch);
                ctx.sync();
                const auto current = out.download();
                std::size_t diff = 0;
                double error = 0, norm = 0;
                for (std::size_t i = 0; i < words; ++i) {
                    diff += current[i] != ref[i];
                    const double a = bf16_to_f32(ref[i]);
                    const double d = a - bf16_to_f32(current[i]);
                    error += d * d;
                    norm += a * a;
                }
                const double rel = std::sqrt(error / norm);
                SEPPIA_TEST_CHECK(std::isfinite(rel) && rel < 0.01);
                if (mode > 0) SEPPIA_TEST_CHECK(diff == 0);
                std::printf("GQA%s,%d,%d,%d,%d,%d,%zu,%zu,%.10g,%.6f\n",
                            modes[mode], prefix, rows, common, int(sorted), rep + 1,
                            words, diff, rel, us);
            }
        }
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("gqa_probe", [] {
        GpuContext gpu;
        for (int prefix : {32768, 65536}) repeat_sparse(gpu, prefix);
    });
}
