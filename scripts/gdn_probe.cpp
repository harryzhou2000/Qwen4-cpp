#include "l0_common.h"
#include "kernels/gdn/gdn.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace gdn = seppia::kernels::gdn;

namespace {

void measure(GpuContext& ctx, int tokens) {
    Rng rng(20261215);
    gdn::Shape s{};
    s.head_map = gdn::HeadMap::tiled;
    const int stride = s.qkv_dim();
    const auto n = static_cast<std::size_t>(tokens);
    const auto nstate = s.recurrent_state_elems();
    const auto nout = n * s.value_dim();
    const auto bytes = gdn::prefill_workspace_bytes(s, tokens);
    SEPPIA_TEST_CHECK(bytes > 0);
    const auto qkv = randn_bf16(rng, n * stride, 0.5);
    std::vector<float> gg(n * s.v_heads), bb(n * s.v_heads);
    for (std::size_t i = 0; i < gg.size(); ++i) {
        gg[i] = static_cast<float>(-rng.uniform(0.01, 0.35));
        bb[i] = static_cast<float>(rng.uniform(0.05, 0.95));
    }
    const auto initial = randn(rng, nstate, 0.15);
    DeviceArray<uint16_t> x(to_bf16(qkv)), out(nout), ref(nout);
    DeviceArray<float> g(gg), b(bb), state(initial), recurrent(initial), result(nstate);
    DeviceArray<uint8_t> scratch(bytes);
    const auto* q = reinterpret_cast<const __nv_bfloat16*>(x.get());
    const auto* k = q + s.key_dim();
    const auto* v = k + s.key_dim();
    const auto stream = ctx.stream.get();
    for (std::size_t i = 0; i < n; ++i) {
        gdn::recurrent_step(
            s, q + i * stride, k + i * stride, v + i * stride, stride, stride, stride,
            g.get() + i * s.v_heads, b.get() + i * s.v_heads, recurrent.get(), recurrent.get(),
            reinterpret_cast<__nv_bfloat16*>(ref.get() + i * s.value_dim()), 1, stream);
    }
    ctx.sync();
    const auto ref_out = ref.download();
    const auto ref_state = recurrent.download();
    const auto run = [&](bool use_wy) {
        gdn::prefill(s, q, k, v, stride, stride, stride, g.get(), b.get(), state.get(),
                     result.get(), reinterpret_cast<__nv_bfloat16*>(out.get()), tokens, stream,
                     use_wy ? scratch.get() : nullptr, use_wy ? bytes : 0);
    };
    std::array<std::array<double, 6>, 2> timings{};
    for (int rep = 0; rep < 6; ++rep) {
        for (int j = 0; j < 2; ++j) {
            const int mode = (j + rep) % 2;
            timings[mode][rep] = graph_avg_us(stream, 30, [&](int) { run(mode != 0); });
        }
    }
    std::vector<uint16_t> one;
    for (int mode = 0; mode < 2; ++mode) {
        run(mode != 0);
        ctx.sync();
        const auto words = out.download();
        const auto matrix = result.download();
        if (mode == 0) one = words;
        std::size_t diff_ref = 0, diff_one = 0;
        for (std::size_t i = 0; i < nout; ++i) {
            diff_ref += words[i] != ref_out[i];
            diff_one += words[i] != one[i];
        }
        double delta = 0, norm = 0;
        for (std::size_t i = 0; i < nstate; ++i) {
            const double a = ref_state[i];
            const double d = a - matrix[i];
            delta += d * d;
            norm += a * a;
        }
        const double relative = std::sqrt(delta / norm);
        SEPPIA_TEST_CHECK(std::isfinite(relative) && relative < 0.01);
        std::printf("GDN,%d,%d,%zu,%zu,%zu,%zu,%.10g", tokens, mode + 1,
                    mode ? bytes : 0, nout, diff_ref, diff_one, relative);
        for (double us : timings[mode]) std::printf(",%.6f", us);
        std::printf("\n");
    }
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("gdn_probe", [] {
        GpuContext ctx;
        for (int tokens : {128, 256, 512, 1024, 2048, 4096}) measure(ctx, tokens);
    });
}
