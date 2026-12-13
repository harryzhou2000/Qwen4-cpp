// Cache only matrices that already take Seppia's FP8 GEMM path at 64 rows.
// Keep the narrow, BF16 fallback, activation quantization and GEMM code unchanged.
void Qwen4Runtime::cache_fp8_rows() {
    if (!state_->projections.empty() || !cfg_.facts.has_fp8) return;
    std::size_t bytes = 0;
    const auto aligned = [](std::size_t n) { return math::align_up(n, std::size_t{256}); };
    auto reserve = [&](const weights::Dense& w) {
        if (!w.data || w.row_map || w.rows % 16 || w.format == weights::DenseFormat::exl3 ||
            !can_prefill_quant_dense(w, 64)) return;
        if (state_->projections.emplace(w.data, State::PackedRows{w}).second) {
            bytes += aligned(static_cast<std::size_t>(w.rows) * w.cols) +
                     aligned(static_cast<std::size_t>(w.rows) * sizeof(float));
        }
    };
    // PROJECTION_LIST
    SEPPIA_CHECK(bytes > 0 && bytes <= (std::size_t{3} << 30), "unexpected FP8 cache size");
    state_->projection_storage.resize(bytes);
    std::size_t offset = 0;
    for (auto& entry : state_->projections) {
        auto& p = entry.second;
        const auto& w = p.weight;
        p.data = reinterpret_cast<uint8_t*>(state_->projection_storage.at(offset));
        offset += aligned(static_cast<std::size_t>(w.rows) * w.cols);
        p.scales = reinterpret_cast<float*>(state_->projection_storage.at(offset));
        offset += aligned(static_cast<std::size_t>(w.rows) * sizeof(float));
        kernels::dense::dequant_fp8_rows(w, p.data, p.scales, stream_.get());
    }
    SEPPIA_CHECK(offset == bytes, "FP8 cache size mismatch");
    std::fprintf(stderr, "[resident] %zu %zu\n", state_->projections.size(), bytes);
}
