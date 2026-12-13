// Seppia modification. See Seppia-LICENSE.txt.
// Compare the new eight-row scorer against the existing tensor core scorer
// on the committed pool and the scalar reference on each path-dependent tail.
void test_branch_index(const GpuContext& gpu) {
    Rng rng(68123);
    std::size_t body = 0, tails = 0;
    for (const int groups : {517, 10248, 16409, 131072}) {
        const int stride = groups + 3;
        const auto q = randn_bf16(rng, 8 * 4 * 128, 0.7);
        const auto pool = randn_bf16(rng, (stride + 8) * 128, 0.7);
        std::vector<uint8_t> fp8(pool.size());
        for (std::size_t i = 0; i < pool.size(); ++i) fp8[i] = f32_to_e4m3(pool[i]);
        DeviceArray<uint16_t> dq(to_bf16(q));
        DeviceArray<uint8_t> dk(fp8);
        const auto bytes = attn::qsa_index_select_scratch_bytes(8, stride);
        DeviceArray<float> ws((bytes + 3) / 4);
        DeviceArray<int32_t> selected(8 * 512), counts(8);
        attn::QsaIndexSelect args{};
        args.q_idx = dq.get();
        args.k_pool_fp8 = dk.get();
        args.m = 8;
        args.pos0 = 4 * groups;
        args.max_blocks = stride;
        args.scratch = ws.get();
        args.scratch_bytes = bytes;
        args.selected_blocks = selected.get();
        args.selected_counts = counts.get();
        const auto run_scores = [&](const attn::QsaIndexSelect& call) {
            attn::qsa_index_select(call, gpu.stream.get());
            gpu.sync();
            return ws.download();
        };
        const auto tc = run_scores(args);
        for (int rem = 0; rem < 4; ++rem) {
            DeviceArray<int64_t> pos(std::vector<int64_t>{4 * groups + rem});
            for (int tree = 0; tree < 3; ++tree) {
                const int fork[] = {0,0,0,1,2,4,3,6};
                std::vector<uint32_t> paths(8);
                for (int j = 1; j < 8; ++j) {
                    const int parent = tree == 0 ? j - 1 : tree == 1 ? fork[j] : 0;
                    const int depth = int((paths[parent] >> 24) & 7u) + 1;
                    paths[j] = (paths[parent] & 0xffffffu) | (uint32_t(j) << (3 * depth))
                             | (uint32_t(depth) << 24) | (uint32_t(parent) << 27);
                }
                DeviceArray<uint32_t> dp(paths);
                auto call = args;
                call.pos0 += rem;
                if (tree != 1) call.pos_dev = pos.get();
                call.paths = dp.get();
                call.tree_pool = dk.get() + 128 * stride;
                // A NaN in an unwritten position must fail the comparison.
                SEPPIA_TEST_EQ(cudaMemsetAsync(ws.get(), 255, bytes, gpu.stream.get()), cudaSuccess);
                const auto got = run_scores(call);
                const auto n = counts.download();
                const auto ids = selected.download();
                for (int j = 0; j < 8; ++j) {
                    const int depth = int((paths[j] >> 24) & 7u);
                    const int visible = groups + (rem + depth + 1) / 4;
                    const int off = j * stride;
                    SEPPIA_TEST_EQ(n[j], 512);
                    for (int i = 0; i < groups; ++i) {
                        SEPPIA_TEST_CHECK(got[off + i] == tc[off + i]);
                        ++body;
                    }
                    if (visible > groups) {
                        auto single = call;
                        single.m = 1;
                        single.q_idx = dq.get() + j * 512;
                        single.paths = dp.get() + j;
                        const auto ref = run_scores(single);
                        for (int i = groups; i < visible; ++i) {
                            SEPPIA_TEST_CHECK(got[off + i] == ref[i]);
                            ++tails;
                        }
                    }
                    std::vector<bool> seen(visible, false);
                    float low = 1.e30f;
                    for (int i = 0; i < 512; ++i) {
                        const int id = ids[512 * j + i];
                        SEPPIA_TEST_CHECK(id >= 0 && id < visible && !seen[id]);
                        seen[id] = true;
                        low = std::min(low, got[off + id]);
                    }
                    for (int i = 0; i < visible; ++i)
                        SEPPIA_TEST_CHECK(seen[i] || got[off + i] <= low);
                }
            }
        }
    }
    std::printf("  branch index: %zu committed and %zu tail scores, 384 top-512 rows PASS\n",
                body, tails);
}
