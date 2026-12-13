// Diagnostic executable only. At the first full-width round in each alignment,
// compare all eight possible retained states with a same-width linear verifier.
// Both layouts use exactly the same token multiset and pre-round state.
if (max_new_tokens == 64 && m == 8 && !(tested & (1 << (round_pos & 3)))) {
    tested |= 1 << (round_pos & 3);
    const int parents[8] = {0, 0, 1, 1, 2, 3, 4, 5};
    const auto stream = stream_.get();
    const auto transfer = [&](void* host, void* dev, std::size_t bytes, bool save) {
        if (!bytes) return;
        CUDA_CHECK(cudaMemcpyAsync(save ? host : dev, save ? dev : host, bytes,
            save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, stream));
    };
    const auto recurrent = [&](std::vector<std::byte>& buffer, bool save) {
        std::size_t off = 0;
        for (auto* arena : {&state_->gdn_arena, &state_->ple_state_arena, &state_->qsa_tail_arena}) {
            const auto n = arena->capacity_bytes();
            transfer(buffer.data() + off, arena->data(), n, save);
            off += n;
        }
        cuda::sync_download(stream);
    };
    recurrent(saved, true);
    const auto diff = [](const auto& a, const auto& b) {
        std::size_t bad = 0;
        if (std::memcmp(a.data(), b.data(), a.size()) != 0) {
            for (std::size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
        }
        return bad;
    };
    for (int node = 0; node < m; ++node) {
        std::array<int, 8> order{};
        int n = 0;
        for (int i = node; i > 0; i = parents[i]) order[n++] = i;
        order[n++] = 0;
        std::reverse(order.begin(), order.begin() + n);
        int fill = n;
        for (int i = 0; i < m; ++i) {
            if (std::find(order.begin(), order.begin() + n, i) == order.begin() + n) {
                order[fill++] = i;
            }
        }
        std::array<int32_t, 8> line{};
        for (int i = 0; i < m; ++i) line[i] = batch_tokens[order[i]];
        const int blocks = (round_pos + n) / 4 - round_pos / 4;
        const bool fp32_final = node == 7;
        for (int which = 0; which < 2; ++which) {
            const bool linear = which == 1;
            recurrent(saved, false);
            const int row = linear ? n - 1 : node;
            set_tree_inputs({linear ? line.data() : batch_tokens.data(), 8}, round_pos,
                            linear ? nullptr : parents);
            const auto* out = run_decode_impl(8, true, true);
            if (row < 7) rollback_recurrent_to(row);
            commit.pos = round_pos;
            commit.path = state_->host_paths[row];
            kernels_q4::commit_tree(commit, stream);
            auto& sample = samples[which];
            for (auto* prefix : {&sample.taps, &sample.kv, &sample.pool}) {
                std::fill(prefix->begin(), prefix->end(), std::byte{});
            }
            recurrent(sample.state, true);
            // Seppia leaves the final physical row in FP32 and rolls all
            // earlier rows back from FP16. Compare at the common precision.
            if (!linear && fp32_final) {
                for (const auto* rec : state_->gdn_rec) {
                    const auto off = reinterpret_cast<const std::byte*>(rec) -
                                     reinterpret_cast<const std::byte*>(state_->gdn_arena.data());
                    auto* data = reinterpret_cast<float*>(sample.state.data() + off);
                    for (std::size_t i = 0; i < gdn_rec_layer_elems(model_); ++i) {
                        data[i] = __half2float(__float2half_rn(data[i]));
                    }
                }
            }
            const auto download = [&](std::vector<std::byte>& buffer, const void* src,
                                      std::size_t bytes, std::size_t offset = 0) {
                transfer(buffer.data() + offset, const_cast<void*>(src), bytes, true);
            };
            download(sample.logits, out + row * model_.vocab_size, sample.logits.size());
            download(sample.taps, state_->dev_taps, n * commit.tap_bytes);
            for (int f = 0; f < state_->num_full; ++f) {
                const auto kv_off = static_cast<std::size_t>(round_pos) * commit.kv_bytes;
                const auto kbase = static_cast<std::size_t>(f) * 16 * commit.kv_bytes;
                download(sample.kv, static_cast<const std::byte*>(commit.k[f]) + kv_off,
                         n * commit.kv_bytes, kbase);
                download(sample.kv, static_cast<const std::byte*>(commit.v[f]) + kv_off,
                         n * commit.kv_bytes, kbase + 8 * commit.kv_bytes);
                if (blocks) download(sample.pool, commit.pool[f] + (round_pos / 4) * 128,
                                     blocks * 128, f * 256);
            }
            cuda::sync_download(stream);
        }
        const auto& a = samples[0];
        const auto& b = samples[1];
        std::fprintf(stderr, "[path] %d,%d,%d,%d,%d,%zu,%zu,%zu,%zu,%zu\n",
            round_pos, node, n, blocks, static_cast<int>(fp32_final),
            diff(a.state, b.state), diff(a.logits, b.logits), diff(a.taps, b.taps),
            diff(a.kv, b.kv), diff(a.pool, b.pool));
    }
    recurrent(saved, false);
}
