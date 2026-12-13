// Plain greedy IQ4 only. Keep all logits outside the checkpoint and captured projections.
SEPPIA_CHECK(!constraint && !modifier.has_penalties(), "wide head needs plain greedy");
const auto offset = wide_ckpt_bytes() + sizeof(kernels_q4::WideTape);
const auto bytes = static_cast<std::size_t>(m) * model_.vocab_size * sizeof(float);
SEPPIA_CHECK(offset + bytes + 256 <= state_->snap_scratch_bytes, "wide logits scratch");
auto* const logits = reinterpret_cast<float*>(state_->snap_arena.at(offset));
auto* const ids = reinterpret_cast<int32_t*>(state_->snap_arena.at(offset + bytes));
nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                          state_->decode_scratch.capacity_bytes(), stream_.get());
kernels::dense::hybrid_head(wp.final_h.data, m, lm_head.w, logits, stream_.get());
for (int i = 0; i < m; i += k_max_decode_m) {
    const auto n = std::min(k_max_decode_m, m - i);
    sampler.argmax(c, {logits + i * model_.vocab_size, n, model_.vocab_size},
                   ids + i, model_.vocab_size, hws);
}
std::array<int32_t, 64> answers;
CUDA_CHECK(cudaMemcpyAsync(answers.data(), ids, m * sizeof(int32_t), cudaMemcpyDeviceToHost,
                           stream_.get()));
cuda::sync_download(stream_.get());
for (int r = 0; r < m; ++r) {
    const int32_t target = answers[r];
    if (r == k_draft || target != batch_tokens[r + 1]) {
        out.accepted = r;
        out.next_tok = target;
        break;
    }
}
