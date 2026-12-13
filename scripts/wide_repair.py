"""Retain the verified projections and rebuild only the state affected by a rejection."""

from pathlib import Path

from build_qsa_tail import FORWARD, INTERNAL
from build_seppia_controls import Q, edit
from build_seppia_decode import SPEC

KH = Q + "qwen4_kernels.h"
CU = Q + "qwen4_kernels.cu"


def fragment(name):
    return Path(__file__).with_name(name).read_text(encoding="utf8") + "\n"


def repair():
    marker = "struct TreeCommit {"
    edit(KH, marker, fragment("wide_state.h") + marker)
    marker = "void commit_tree(const TreeCommit& args, cudaStream_t stream) {"
    edit(CU, marker, fragment("wide_state.cuh") + marker)
    marker = "    cuda::Arena snap_arena;"
    edit(
        INTERNAL, marker, marker + "\n    kernels_q4::WideTape* saving_wide = nullptr;"
    )
    marker = "    void copy_wide_checkpoint(bool save);"
    edit(
        INTERNAL,
        marker,
        marker
        + """
    kernels_q4::WideTape* wide_tape() const;
    void restore_wide_prefix(int pos, int keep);""",
    )

    marker = "        kernels_q4::ple_dilated_conv1d_silu_add("
    edit(
        FORWARD,
        marker,
        """        if (auto* tape = state_->saving_wide) {
            SEPPIA_CHECK(hc_dim == 8192, "unsupported wide PLE shape");
            CUDA_CHECK(cudaMemcpyAsync(tape->ple, gated_norm.data,
                                       static_cast<std::size_t>(tokens) * sizeof(tape->ple[0]),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
"""
        + marker,
    )
    marker = "            kernels::gdn::prefill(shape, q_ptr, k_ptr, v_ptr,"
    edit(
        FORWARD,
        marker,
        """            if (auto* tape = state_->saving_wide) {
                SEPPIA_CHECK(qkv_dim == 8192 && shape.v_heads == 32 && shape.head_dim == 128 &&
                             shape.k_heads == 16 && shape.conv_k == 4 && qkv_stride % 8 == 0,
                             "unsupported wide GDN shape");
                kernels_q4::save_delta(&tape->delta[gdn_idx], qkv_in, qkv_stride, qkv_conv.data,
                                       g_buf.data, beta_buf.data, tokens, c.stream);
            }
"""
        + marker,
    )
    marker = "        kernels::attn::gqa_pack_and_index_append(pk, app, c.stream);"
    edit(
        FORWARD,
        marker,
        """        if (auto* tape = state_->saving_wide) {
            SEPPIA_CHECK(idx_k_dim == 128 && idx_ratio == 4, "unsupported wide index shape");
            CUDA_CHECK(cudaMemcpyAsync(tape->index[full_idx], k_idx.data,
                                       static_cast<std::size_t>(tokens) * sizeof(tape->index[0][0]),
                                       cudaMemcpyDeviceToDevice, c.stream));
        }
"""
        + marker,
    )
    marker = "Qwen4Runtime::WidePassOut Qwen4Runtime::run_wide_layers("
    edit(
        FORWARD,
        marker,
        """kernels_q4::WideTape* Qwen4Runtime::wide_tape() const {
    const std::size_t off = wide_ckpt_bytes();
    SEPPIA_CHECK(off + sizeof(kernels_q4::WideTape) <= state_->snap_scratch_bytes &&
                 state_->kv_fmt == kv::Format::fp8 && state_->num_full == 10 &&
                 state_->num_gdn == 30 && state_->has_ple && model_.num_layers == 40 &&
                 (model_.full_attn_interval == 0 || model_.full_attn_interval == 4),
                 "unsupported wide tape layout");
    return reinterpret_cast<kernels_q4::WideTape*>(state_->snap_arena.at(off));
}

void Qwen4Runtime::restore_wide_prefix(int pos, int keep) {
    SEPPIA_CHECK(keep >= 1 && keep <= 64, "invalid retained width");
    copy_wide_checkpoint(false);
    auto* const tape = wide_tape();
    kernels_q4::WideHistory h{};
    h.pos = pos;
    h.keep = keep;
    h.ple = state_->ple_conv;
    for (int f = 0; f < 10; ++f) h.tail[f] = state_->qsa_k_tail[f];
    for (int g = 0; g < 30; ++g) h.conv[g] = state_->gdn_conv[g];
    kernels_q4::restore_history(tape, h, stream_.get());
    for (int g = 0; g < 30; ++g) {
        const auto& lw = weights_->layers[static_cast<std::size_t>(g + g / 3)];
        const kernels::gdn::Shape shape{
            .k_heads = 16, .v_heads = 32, .head_dim = 128, .conv_k = 4,
            .rms_eps = model_.rms_norm_eps, .head_map = lw.gdn.head_map,
        };
        const auto* d = &tape->delta[g];
        const auto* q = &d->conv[0][0];
        auto* const rec = state_->gdn_rec[g];
        kernels::gdn::prefill(shape, q, q + 2048, q + 4096, 8192, 8192, 8192,
                              &d->gate[0][0], &d->beta[0][0], rec, rec, &tape->out[0][0],
                              keep, stream_.get(), nullptr, 0);
    }
}

"""
        + marker,
    )
    marker = "    const WidePassOut wp = run_wide_layers(batch_tokens, round_pos, 0, need_dflash_taps, true);"
    edit(
        SPEC,
        marker,
        """    SEPPIA_CHECK(m <= 64, "wide tape limited to 64 rows");
    state_->saving_wide = wide_tape();
"""
        + marker
        + """
    state_->saving_wide = nullptr;""",
    )
    edit(
        SPEC,
        """            round_taps_ptr = replay_wide_accepted(
                std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(keep_acc + 1)),
                round_pos, need_dflash_taps, taps_dev);""",
        "            restore_wide_prefix(round_pos, keep_acc + 1);",
    )
