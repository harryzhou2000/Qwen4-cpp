"""Pack eight-row HC down projections without changing the split or sum order."""

from build_branch import FORWARD, HEADER, HERE, INIT, INTERNAL, KERNEL, replace


def stage(rel, src, audit):
    if rel == HEADER:
        return (
            src
            + """
namespace seppia::models::qwen4::kernels_q4 {
void init_panel(const weights::Dense&, void*, cudaStream_t);
void panel_down(const void*, void*, const int*, const float*, int*, float*, float*, bool, cudaStream_t);
}
"""
        )
    if rel == KERNEL:
        return src + "\n" + (HERE / "branch_panel.cuh").read_text(encoding="utf8")
    if rel == INTERNAL:
        marker = "    cuda::Arena gdn_storage;"
        return replace(
            src,
            marker,
            marker
            + """
    cuda::Arena hc_storage;
    std::unordered_map<const void*, const void*> hc_tiles;""",
        )
    if rel == INIT:
        marker = "    cache_fp8_rows();"
        return replace(
            src,
            marker,
            marker
            + r"""
    if (state_->hc_tiles.empty()) {
        constexpr std::size_t bytes = 17u * 32 * 4352;
        constexpr std::size_t scratch = 81920;
        std::vector<weights::Dense> selected;
        for (const auto& layer : weights_->layers) {
            for (const auto* hc : {&layer.hc_attn, &layer.hc_mlp}) {
                const auto& w = hc->down_inject;
                if (w.data && w.scales && w.cols == 8192 && w.rows == 260 &&
                    w.format == weights::DenseFormat::q8_0 &&
                    state_->hc_tiles.emplace(w.data, nullptr).second) selected.push_back(w);
            }
        }
        SEPPIA_CHECK(selected.size() == 80, "Expected 80 merged HC Q8 projections");
        state_->hc_storage.resize(scratch + bytes * selected.size());
        CUDA_CHECK(cudaMemsetAsync(state_->hc_storage.at(0), 0, scratch, stream_.get()));
        for (std::size_t i = 0; i < selected.size(); ++i) {
            auto* dst = state_->hc_storage.at(scratch + i * bytes);
            kernels_q4::init_panel(selected[i], dst, stream_.get());
            state_->hc_tiles.at(selected[i].data) = dst;
        }
        std::fprintf(stderr, "[hc-packed] %zu %zu\n", selected.size(), scratch + bytes * selected.size());
    }""",
        )
    if rel == FORWARD:
        i = src.index("            kernels::dense::gemv_silu_q8(xn.data,")
        j = src.index(";", i) + 1
        body = """
            if (tokens == 8 && q8_xn && tail_rows == 4 && state_->hc_tiles.count(down_w.data)) {
                const auto in = kernels::dense::q8_1_scratch(0);
                const auto out = kernels::dense::q8_1_scratch(lo_q8_slot);
                kernels_q4::panel_down(state_->hc_tiles.at(down_w.data), state_->hc_storage.at(0),
                    in.qs, in.ds, out.qs, out.ds, inject_out, AUDIT, c.stream);
            }""".replace("AUDIT", str(audit).lower())
        code = (
            src[i:j] + body
            if audit
            else body + " else {\n" + src[i:j] + "\n            }"
        )
        return src[:i] + code + src[j:]
    return src


def mix(rel, src, audit):
    if rel == HEADER:
        return (
            src
            + """
namespace seppia::models::qwen4::kernels_q4 {
void init_mix(const weights::Dense&, void*, cudaStream_t);
void panel_mix(const void*, const int*, const float*, const __nv_bfloat16*, __nv_bfloat16*,
               void*, int, int, int*, float*, bool, cudaStream_t);
}
"""
        )
    if rel == KERNEL:
        return src + "\n" + (HERE / "branch_mix.cuh").read_text(encoding="utf8")
    if rel == INTERNAL:
        marker = "    cuda::Arena gdn_storage;"
        return replace(
            src,
            marker,
            marker
            + """
    cuda::Arena mix_storage;
    std::unordered_map<const void*, const void*> mix_tiles;""",
        )
    if rel == INIT:
        marker = "    cache_fp8_rows();"
        return replace(
            src,
            marker,
            marker
            + r"""
    if (state_->mix_tiles.empty()) {
        constexpr std::size_t bytes = 512u * 4384;
        std::vector<weights::Dense> selected;
        for (const auto& layer : weights_->layers) {
            for (const auto* hc : {&layer.hc_attn, &layer.hc_mlp}) {
                const auto& w = hc->up;
                if (w.data && !w.row_map && w.cols == 256 && w.rows == 8192 &&
                    w.format == weights::DenseFormat::q6_k &&
                    state_->mix_tiles.emplace(w.data, nullptr).second) selected.push_back(w);
            }
        }
        SEPPIA_CHECK(selected.size() == 80, "Expected 80 HC Q6 projections");
        state_->mix_storage.resize(bytes * selected.size());
        for (std::size_t i = 0; i < selected.size(); ++i) {
            auto* dst = state_->mix_storage.at(i * bytes);
            kernels_q4::init_mix(selected[i], dst, stream_.get());
            state_->mix_tiles.at(selected[i].data) = dst;
        }
        std::fprintf(stderr, "[mix-packed] %zu %zu\n", selected.size(), bytes * selected.size());
    }""",
        )
    if rel == FORWARD:
        i = src.index("            kernels::dense::gemv_gated_mix(lo.data,")
        j = src.index(";", i) + 1
        body = """
            if (tokens == 8 && lo_q8 && state_->mix_tiles.count(hc.up.data)) {
                const auto in = kernels::dense::q8_1_scratch(lo_q8_slot);
                const auto out = kernels::dense::q8_1_scratch(0);
                kernels_q4::panel_mix(state_->mix_tiles.at(hc.up.data), in.qs, in.ds, xn.data,
                    mixed.data, spec.tap_out, int(spec.tap_row_elems), int(spec.tap_col_offset),
                    emit_x_q8 ? out.qs : nullptr, out.ds, AUDIT, c.stream);
            }""".replace("AUDIT", str(audit).lower())
        code = (
            src[i:j] + body
            if audit
            else body + " else {\n" + src[i:j] + "\n            }"
        )
        return src[:i] + code + src[j:]
    return src
