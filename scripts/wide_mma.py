"""Tile the pinned Q6_K head kernel over two or four independent eight-row panels."""

from pathlib import Path
from textwrap import indent

from build_seppia_controls import edit
from build_seppia_decode import SPEC
from build_seppia_tree import between


def kernel(src):
    start = src.index(
        "template <int M, int ChunksPerStep, class Epi, bool Gather, l2::Evict Evict>\n"
        "__global__",
        src.index("gemv_mma_q5k_cpasync_kernel"),
    )
    end = src.index("\n}", start)
    body = src[start : end + 2]
    assert "gemv_mma_q6k_cpasync_kernel" in body
    body = body.replace("template <int M,", "template <int Panels, int M,")
    body = body.replace("gemv_mma_q6k_cpasync_kernel", "hybrid_q6_head_kernel")
    body = body.replace(
        "__launch_bounds__(ChunksPerStep * 128, (ChunksPerStep == 2) ? 4 : 8)",
        "__launch_bounds__(256, 2)",
    )
    body = body.replace(
        "float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};",
        """float acc[Panels][4] = {};
    const int row_base = static_cast<int>(blockIdx.y) * (8 * Panels);""",
    )
    body = (
        body[: body.index("    auto load_xd")]
        + body[body.index("    for (int step = 0;") :]
    )
    call = "        mma_q6k_smem_block<M>(pa, pb, half, q, rg, t, nblocks, blk_base, q8_qs, load_xd, acc);"
    assert call in body
    body = body.replace(
        call,
        """#pragma unroll
        for (int i = 0; i < Panels; ++i) {
            const int offset = (row_base + i * 8) * nblocks;
            auto load_xd = [&](int mi, int blk) {
                return __ldg(q8_ds + offset + mi * nblocks + blk).x;
            };
            mma_q6k_smem_block<8>(pa, pb, half, q, rg, t, nblocks, blk_base,
                                    q8_qs + offset * 8, load_xd, acc[i]);
        }""",
    )
    body = (
        body[: body.index("    const float sum = mma_cpasync_reduce_row")]
        + """#pragma unroll
    for (int i = 0; i < Panels; ++i) {
        const float sum = mma_cpasync_reduce_row<8, k_warps>(
            sm.red, acc[i], tid, warp, rg, t, r0, w.rows);
        const int pm = tid >> 4;
        const int pr = tid & 15;
        if (pm < 8 && (r0 + pr) < w.rows) epi.store1(r0 + pr, row_base + 8 * i + pm, sum);
    }
}"""
    )
    return (
        src[:start]
        + body
        + "\n\n"
        + src[start:]
        + """

namespace seppia::kernels::dense {
void hybrid_head(const void* x, int m, const weights::Dense& w, float* out, cudaStream_t stream) {
    SEPPIA_CHECK(w.format == weights::DenseFormat::q6_k && w.cols == 2048 &&
                 w.rows == 248320 && !w.row_map &&
                 (reinterpret_cast<std::uintptr_t>(w.data) & 15u) == 0u &&
                 (m == 16 || m == 32 || m == 64), "Unsupported hybrid head");
    const auto q8 = q8_scratch_for_current_device();
    static_assert(k_q8_slot_blocks >= 64 * 64);
    auto run = [&](auto rows) {
        constexpr int n = decltype(rows)::value;
        constexpr int panels = n == 16 ? 2 : 4;
        // Qwen4 has 2048 columns. Seppia's 2304-column HeadEpi adds a soft cap
        // absent from this model. Match its actual GemvEpi, including BF16 rounding.
        GemvEpi<8> epi{static_cast<const __nv_bfloat16*>(x), w.rows, out, nullptr};
        quantize_x_q8_1_flat_kernel<n, false><<<n * 16, 128, 0, stream>>>(
            epi.x, 2048, 64, q8.qs, q8.ds);
        CUDA_CHECK(cudaGetLastError());
        const dim3 grid(w.rows / 16, n / (8 * panels));
        hybrid_q6_head_kernel<panels, 8, 2, GemvEpi<8>, false, l2::Evict::none>
            <<<grid, 256, 0, stream>>>(w, q8.qs, q8.ds, 0u, epi);
        CUDA_CHECK(cudaGetLastError());
    };
    if (m == 16) run(std::integral_constant<int, 16>{});
    else if (m == 32) run(std::integral_constant<int, 32>{});
    else run(std::integral_constant<int, 64>{});
}
}  // namespace seppia::kernels::dense
"""
    )


def batched(replay, diagnostic):
    marker = '#include "models/qwen4/qwen4_internal.h"'
    edit(
        SPEC,
        marker,
        marker
        + """
namespace seppia::kernels::dense {
void hybrid_head(const void*, int, const weights::Dense&, float*, cudaStream_t);
}""",
    )
    body = Path(__file__).with_name("wide_head.cpp").read_text(encoding="utf8")
    if replay:
        body = body.replace(
            "target = answers[r];", "target = tape.empty() ? answers[r] : tape[r];"
        )
    if diagnostic:
        # Timing and comparison workers are separate from all throughput executables.
        body += "\n" + Path(__file__).with_name("head_clock.cpp").read_text(
            encoding="utf8"
        )
        # Rotate through sub-widths only when the proposal supplies enough real history.
        edit(
            SPEC,
            "    const auto prepare_lookup = [&]() {",
            "    int wanted = 16;\n    const auto prepare_lookup = [&]() {",
        )
        edit(
            SPEC,
            "        }\n    };\n    prepare_lookup();",
            """        }
        if (history.width >= wanted) {
            history.width = wanted;
            wanted = std::min(64, 2 * wanted);
        }
    };
    prepare_lookup();""",
        )
        marker = "    sampler.argmax(c,"
        body = body.replace(
            marker,
            """    lm_head.forward(c, {wp.final_h.data + i * model_.hidden, n, model_.hidden},
                    {state_->dev_logits, n, model_.vocab_size});
    const auto size = static_cast<std::size_t>(n) * model_.vocab_size;
    std::vector<float> a(size), b(size);
    CUDA_CHECK(cudaMemcpyAsync(a.data(), state_->dev_logits, size * 4,
                               cudaMemcpyDeviceToHost, stream_.get()));
    CUDA_CHECK(cudaMemcpyAsync(b.data(), logits + i * model_.vocab_size, size * 4,
                               cudaMemcpyDeviceToHost, stream_.get()));
    cuda::sync_download(stream_.get());
    SEPPIA_CHECK(std::memcmp(a.data(), b.data(), size * 4) == 0, "Q6_K logits mismatch");
    std::fprintf(stderr, "[head-check] %d %d %zu\\n", m, i, size);
"""
            + marker,
        )
    between(
        SPEC,
        "    const int c_mark = constraint",
        "    drafter.on_wide_round(",
        indent(body, " " * 4) + "\n",
    )
