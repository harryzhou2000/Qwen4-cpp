// Compile against the checkout under test. Only aggregate counters leave this process.
#define main seppia_engine_loop_tests
#include "tests/cpu/engine_loop.cpp"
#undef main

#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const int slots = std::stoi(argv[1]);
    const int batch = std::stoi(argv[2]);
    models::BatchSpec spec{};
    spec.branch_mode = models::BranchMode::checkpointed;
    spec.checkpoint_bytes = 64u << 20;
    spec.kv_page_bytes = 165u << 10;
    spec.slot_state_bytes = 64u << 20;
    spec.checkpoint_slots = 32;
    spec.max_slots = 64;
    spec.recommended_max_slots = 32;
#ifdef SEMANTIC_CHECKPOINTS
    spec.supports_semantic_checkpoints = true;
#endif
    constexpr int ctx = 65536;
    FakeBatchRuntime runtime(spec, ctx);
    plan::RuntimePoolOptions in{};
    in.requested_max_batch_slots = batch;
    in.target_ctx_tokens = ctx;
    in.free_vram_bytes = std::size_t{4} << 30;
    in.vram_floor_bytes = 320u << 20;
#ifdef SEMANTIC_CHECKPOINTS
    in.requested_checkpoint_slots = slots;
#endif
    const auto pool = plan::init_runtime_pool(runtime, nullptr, in).pool;
    if (runtime.init_batch_pool_calls != 1 || pool.max_slots != batch) return 8;
    engine::LoopConfig config{};
#ifdef SEMANTIC_CHECKPOINTS
    config.turn_checkpoints = slots > 0 && pool.checkpoint_slots > 0;
#else
    if (slots != 0) return 9;
#endif
    config.cache_isolation = tier::CacheIsolation::tenant;
    config.prefill_chunk_tokens = 512;
    engine::Loop loop(runtime, nullptr, nullptr, config);
    int length, split, stop_after, tenant;
    while (std::cin >> length >> split >> stop_after >> tenant) {
        if (length <= 0 || length >= ctx - 256) return 3;
        std::vector<int32_t> ids(length);
        for (auto& id : ids) if (!(std::cin >> id)) return 4;
        Prompt prompt{};
        prompt.ids = ids;
        prompt.tenant_ns = tenant;
        prompt.checkpoint_splits[0] = split;
        prompt.checkpoint_split_count = 1;
        int generated = 0;
        int processed = 0;
        const auto stats = loop.generate(
            prompt, 16, Sampling{}, {}, [&](std::span<const int32_t> batch) {
                generated += static_cast<int>(batch.size());
                return stop_after == 0 || generated < stop_after;
            }, {}, {}, {}, [&](int done, int) { processed = done; });
        if (processed + stats.reused_tokens != length || generated != (stop_after ? stop_after : 16) ||
            (stats.finish == FinishReason::cancelled) != (stop_after != 0)) return 5;
#ifdef SEMANTIC_CHECKPOINTS
        uint64_t digest = 0;
        for (const int32_t token : ids) digest = FakeBatchRuntime::mix(digest, token);
        if (runtime.last_digest != digest) return 6;
#endif
        loop.kv_pool().verify_invariants();
        const auto status = loop.stats();
        const auto& kv = status.kv;
        if (status.active_slots != 0 || kv.checkpoint_slots_used > pool.checkpoint_slots) return 7;
        std::cout << pool.checkpoint_slots << ' ' << kv.checkpoint_slots_used << ' '
                  << stats.reused_tokens << ' ' << processed << ' ' << generated << '\n';
    }
}
