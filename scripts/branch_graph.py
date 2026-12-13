"""Stage the narrow verifier's fixed-address transfers inside its CUDA graph."""

from build_branch import FORWARD, SPEC, replace


def capture_io(rel, src, output=True):
    # Both eager fallback and graph replay use emit_decode_full. The graph key
    # already distinguishes trees and widths. Pinning is fixed at model load.
    if rel == SPEC:
        marker = "    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,"
        src = replace(
            src,
            marker,
            "    if (parents && state_->io_pinned.is_pinned()) return;\n" + marker,
        )
        if output:
            # A biased request still needs the post-modifier argmax. It is
            # queued after the graph on the same stream and overwrites its IDs.
            i = src.index(
                "            logits = modifier.apply(",
                src.index("run_decode_impl(m, true, true);"),
            )
            j = src.index("            cuda::sync_download(stream_.get());", i)
            src = (
                src[:i]
                + """            if (!state_->io_pinned.is_pinned() || modifier.is_active() || constraint) {
"""
                + src[i:j]
                + "            }\n"
                + src[j:]
            )
    if rel != FORWARD:
        return src
    i = src.index("void Qwen4Runtime::stage_ple_async(")
    j = src.index("    const std::size_t slot =", i)
    src = (
        src[:j]
        + """    if (tree && state_->ple_host_ring[0].is_pinned()) {
        // Drain any earlier non-tree transfer once. A tree's synchronous
        // argmax readback always completes before the CPU fills this slot again.
        if (state_->ple_host_in_flight[0]) {
            state_->ple_host_done[0].sync();
            state_->ple_host_in_flight[0] = false;
        }
        weights_->ple_table.gather_rows_raw(state_->ple_row_ids, state_->ple_host_ring[0].data());
        state_->ple_dev_in_use = false;
        return;
    }
"""
        + src[j:]
    )
    i = src.index("void Qwen4Runtime::emit_decode_full(")
    j = src.index("    const int hidden =", i)
    src = (
        src[:j]
        + """    if (record_snapshots && !c.is_measuring()) {
        if (state_->io_pinned.is_pinned()) {
            CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,
                                       64 + 6 * sizeof(int64_t), cudaMemcpyHostToDevice, c.stream));
        }
        if (state_->has_ple && state_->ple_host_ring[0].is_pinned()) {
            const std::size_t rows = static_cast<std::size_t>(m) * weights_->ple_table.params().n_heads;
            state_->ple_dev_raw.copy_from_host_async(state_->ple_host_ring[0].data(),
                                                     rows * state_->ple_row_bytes, c.stream);
        }
    }
"""
        + src[j:]
    )
    if output:
        marker = "    make_lm_head().forward(c, final_h, {state_->dev_logits, m, model_.vocab_size});"
        src = replace(
            src,
            marker,
            marker
            + """
    if (record_snapshots && !c.is_measuring() && state_->io_pinned.is_pinned()) {
        nn::Sampler sampler{};
        const kernels::head::Workspace ws{state_->head_scratch, state_->head_scratch_bytes,
                                          state_->head_counters, state_->head_counter_bytes};
        sampler.argmax(c, {state_->dev_logits, m, model_.vocab_size}, state_->dev_argmax,
                       model_.vocab_size, ws);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_tokens_pinned, state_->dev_argmax,
                                   static_cast<std::size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, c.stream));
    }""",
        )
    return src
