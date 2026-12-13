// Included inside the pinned Seppia L0 test's anonymous namespace.
void check_tail_rejection(const GpuContext& gpu, bool profile) {
    constexpr int stride = k_qsa_d * k_qsa_r;
    constexpr int rows = 24;
    Rng rng(90517);
    DeviceArray<uint16_t> raw(to_bf16(randn_bf16(rng, rows * k_qsa_d, 0.7)));
    DeviceArray<float> norm(randn(rng, k_qsa_d, 0.25, 1.0));
    DeviceArray<uint16_t> kv_src(to_bf16(randn_bf16(rng, rows * k_hkv * k_d, 0.7)));
    DeviceArray<uint8_t> k_cache(rows * k_hkv * k_d * 2), v_cache(rows * k_hkv * k_d * 2);
    DeviceArray<float> tail(stride), saved(7 * stride);
    DeviceArray<uint8_t> pool(rows / k_qsa_r * k_qsa_d);
    DeviceArray<int64_t> position(1);
    const auto stream = gpu.stream.get();
    for (const auto fmt : {kv::Format::fp8, kv::Format::bf16}) {
        auto append = [&](int pos, int src, int n, bool capture) {
            if (!n) return;
            gpu.sync();
            position.upload(std::vector<int64_t>{pos});
            attn::GqaPackKv pk{};
            pk.format = fmt;
            pk.k = kv_src.get() + src * k_hkv * k_d;
            pk.v = kv_src.get() + src * k_hkv * k_d;
            pk.k_cache = k_cache.get();
            pk.v_cache = v_cache.get();
            pk.tokens = n;
            pk.pos_dev = position.get();
            pk.shape = {.q_heads = k_hq, .kv_heads = k_hkv, .head_dim = k_d};
            attn::QsaIndexAppend app{};
            app.k_raw = raw.get() + src * k_qsa_d;
            app.k_norm_weight = norm.get();
            app.k_raw_tail = tail.get();
            app.k_pool_fp8 = pool.get();
            app.tokens = n;
            app.pos_dev = position.get();
            app.prefix_tails = capture ? saved.get() : nullptr;
            attn::gqa_pack_and_index_append(pk, app, stream);
        };
        for (int offset = 0; offset < k_qsa_r; ++offset) {
            for (int width = 2; width <= 8; ++width) {
                for (int keep = 1; keep < width; ++keep) {
                    if (profile && (fmt != kv::Format::fp8 || offset != 2 || width != 8 || keep != 3)) {
                        continue;
                    }
                    const int end = offset + keep;
                    const int rem = end % k_qsa_r;
                    auto simulate = [&](int n, bool restore) {
                        tail.zero(stream);
                        pool.zero(stream);
                        saved.zero(stream);
                        append(0, 0, offset, false);
                        append(offset, 4, n, restore);
                        if (restore) {
                            CUDA_CHECK(cudaMemcpyAsync(tail.get(), saved.get() + (keep - 1) * stride,
                                                       tail.bytes(), cudaMemcpyDeviceToDevice, stream));
                        }
                        gpu.sync();
                        auto t = tail.download();
                        t.resize(static_cast<std::size_t>(rem) * k_qsa_d);
                        append(end, 16, k_qsa_r - rem, false);
                        gpu.sync();
                        auto p = pool.download();
                        p.resize(static_cast<std::size_t>(end / k_qsa_r + 1) * k_qsa_d);
                        return std::make_pair(t, p);
                    };
                    const auto ref = simulate(keep, false);
                    const auto old = simulate(width, false);
                    const auto fixed = simulate(width, true);
                    std::printf("[tail-case] %s,%d,%d,%d,%d,%d,%d,%d\n",
                                fmt == kv::Format::fp8 ? "fp8" : "bf16", offset, width, keep,
                                old.first != ref.first, old.second != ref.second,
                                fixed.first != ref.first, fixed.second != ref.second);
                    SEPPIA_TEST_CHECK(fixed == ref);
                }
            }
        }
    }
}
