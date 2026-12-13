// Materialize the existing BF16 GEMM inputs once. Keep the GGUF weights for
// <= 8-row GPU graphs. No expert, LM-head, router, KV or draft conversion.
if (state_->projections.empty()) {
    std::size_t bytes = 0;
    auto reserve = [&](const weights::Dense& w) {
        if (!w.data || w.rows < 64 || w.cols < 64 || w.row_map ||
            w.format == weights::DenseFormat::bf16) return;
        const auto [it, added] = state_->projections.emplace(w.data, w);
        if (added) bytes += math::align_up(static_cast<std::size_t>(w.rows) * w.cols * 2,
                                          std::size_t{256});
    };
    // PROJECTION_LIST
    SEPPIA_CHECK(bytes > 0 && bytes <= (std::size_t{5} << 30), "unexpected projection cache size");
    state_->projection_storage.resize(bytes);
    std::size_t offset = 0;
    for (auto& entry : state_->projections) {
        auto& w = entry.second;
        auto* p = state_->projection_storage.at(offset);
        kernels::dense::dequant_rows(w, p, stream_.get());
        offset += math::align_up(static_cast<std::size_t>(w.rows) * w.cols * 2, std::size_t{256});
        w = weights::Dense{p, nullptr, nullptr, nullptr, w.rows, w.cols, 0,
                           weights::DenseFormat::bf16};
    }
    std::fprintf(stderr, "[resident] %zu %zu\n", state_->projections.size(), bytes);
}
