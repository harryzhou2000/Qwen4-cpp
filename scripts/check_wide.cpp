// Diagnostic build only. Never use this worker for timings.
if (max_new_tokens == 64 && !(tested & (1 << (pos & 3)))) {
    tested |= 1 << (pos & 3);
    const auto stream = stream_.get();
    const auto read = [&](void* dst, const void* src, std::size_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream));
    };
    const auto read_aux = [&](float* ple, float* tail) {
        read(ple, state_->ple_conv, 9 * 8192 * sizeof(float));
        for (int f = 0; f < 10; ++f) read(tail + f * 384, state_->qsa_k_tail[f], 384 * sizeof(float));
    };
    std::vector<float> ple(9 * 8192), tail(10 * 384);
    auto actual_ple = ple, actual_tail = tail;
    read_aux(ple.data(), tail.data());
    const auto bytes = state_->gdn_arena.capacity_bytes();
    std::vector<std::byte> reference(bytes), actual(bytes);
    auto* tape = wide_tape();
    std::vector<__nv_bfloat16> new_ple(64 * 8192), index(10 * 64 * 128);
    std::array<int32_t, 64> tokens;
    SEPPIA_CHECK(state_->token_history.size() >= 64, "short diagnostic prefix");
    std::copy_n(state_->token_history.end() - 64, 64, tokens.begin());
    tokens[0] = anchor;
    copy_wide_checkpoint(true);
    for (const int width : {16, 32, 64}) {
        copy_wide_checkpoint(false);
        state_->saving_wide = tape;
        run_wide_layers({tokens.data(), static_cast<std::size_t>(width)}, pos, 0, true, true);
        state_->saving_wide = nullptr;
        read(new_ple.data(), tape->ple, width * 8192 * sizeof(__nv_bfloat16));
        read(index.data(), tape->index, sizeof(tape->index));
        cuda::sync_download(stream);
        // Compare the full width directly to the original pass before any rollback.
        for (int keep = width; keep > 0; --keep) {
            if (keep < width - 1 && keep != 33 && keep != 32 && keep != 31 &&
                keep != 16 && keep != 15 && keep != 9 && keep != 8 && keep != 7 &&
                keep != 4 && keep != 3 && keep != 1) continue;
            auto ref_ple = ple, ref_tail = tail;
            if (keep == width) {
                read_aux(ref_ple.data(), ref_tail.data());
            } else {
                copy_wide_checkpoint(false);
                // Recompute the original convolution from its raw projection and checkpoint.
                auto* tmp = static_cast<__nv_bfloat16*>(state_->decode_scratch.data());
                SEPPIA_CHECK(state_->decode_scratch.capacity_bytes() >= 64 * 8192 * 2, "conv scratch");
                int g = 0;
                for (int il = 0; il < model_.num_layers; ++il) {
                    if ((il + 1) % 4 == 0) continue;
                    const auto& w = weights_->layers[il].gdn;
                    const kernels::gdn::Shape shape{
                        .k_heads = 16, .v_heads = 32, .head_dim = 128, .conv_k = 4,
                        .rms_eps = model_.rms_norm_eps, .head_map = w.head_map,
                    };
                    auto* conv = state_->gdn_conv[g];
                    auto* rec = state_->gdn_rec[g];
                    auto* d = &tape->delta[g++];
                    kernels::gdn::conv1d_silu_strided(&d->raw[0][0], 8192, w.conv_w,
                        conv, conv, tmp, keep, 8192, 4, stream, nullptr, -1, 0);
                    kernels::gdn::prefill(shape, tmp, tmp + 2048, tmp + 4096, 8192, 8192, 8192,
                        &d->gate[0][0], &d->beta[0][0], rec, rec, &tape->out[0][0], keep, stream);
                }
                for (int t = 0; t < keep; ++t) {
                    std::memmove(ref_ple.data(), ref_ple.data() + 8192, 8 * 8192 * sizeof(float));
                    for (int c = 0; c < 8192; ++c)
                        ref_ple[8 * 8192 + c] = __bfloat162float(new_ple[t * 8192 + c]);
                    const int slot = (pos + t) & 3;
                    if (slot < 3) for (int f = 0; f < 10; ++f) for (int c = 0; c < 128; ++c)
                        ref_tail[(f * 3 + slot) * 128 + c] =
                            __bfloat162float(index[(f * 64 + t) * 128 + c]);
                }
            }
            read(reference.data(), state_->gdn_arena.data(), bytes);
            restore_wide_prefix(pos, keep);
            read(actual.data(), state_->gdn_arena.data(), bytes);
            read_aux(actual_ple.data(), actual_tail.data());
            cuda::sync_download(stream);
            const int n = (pos + keep) & 3;
            int bad_tail = 0;
            for (int f = 0; f < 10; ++f)
                bad_tail += std::memcmp(actual_tail.data() + f * 384, ref_tail.data() + f * 384,
                                        n * 128 * sizeof(float)) != 0;
            std::fprintf(stderr, "[wide-check] %d,%d,%d,%d,%d,%d\n", pos, width, keep,
                         std::memcmp(actual.data(), reference.data(), bytes) != 0,
                         std::memcmp(actual_ple.data(), ref_ple.data(), ple.size() * sizeof(float)) != 0,
                         bad_tail);
        }
    }
    copy_wide_checkpoint(false);
}
