# Qwen4 turn checkpoints

**[Seppia #478 and KV reuse](after-478.md)** · [#470 on the RTX 4080](after-470.md) · [#470 on the A100](a100-470.md) · [#457](after-457.md) · [Wave B](after-448.md) · [0.8.2 release](after-451.md) · [#446](after-446.md) · [#442 integration](after-442.md) · [#439 integration](after-439.md) · [#431 replication](after-431.md) · [First study at #428](after-428.md) · [Commands and public replay](reproduce-428.md) · [Structural review](audit-428.md). Upstream #417 introduced automatic solo checkpoint allocation. This rerun compares that policy with four states on a single active slot and checks return-to-branch behavior with two active slots.

**Previous results** · [Routed prefill and disk parking after #336](after-336.md) · [Focused checks after #320](after-320.md) · [RTX 4080 after #307](after-307.md) · [RTX 4080 and packed prefill after #289](after-289.md) · [Expert staging after #284](after-284.md) · [RTX 4080 after #282](after-282.md) · [RTX 4080 after #278](rtx4080.md) · [A5000 performance](a5000-perf-278.md) · [Correctness after upstream #278](after-278.md) · [Earlier A100 comparison after #274](after-274.md). Upstream retains exact appends and can allocate multiple checkpoints automatically when at least two active slots fit. The remaining use case is bounded history with one active request.

## Results by workload

**[Latest results on #478](after-478.md).** Upstream handles exact retries and restored both alternating long conversations with 4 GiB of host parking. Four device states helped when the user changed the interrupted message or returned to an earlier prompt. On the A100 they cut the summed first-token wait over eight replies by 33.8% with host parking, with two changed texts out of eleven. The [direct cancellation check](after-478.md#what-happens-on-the-first-request-after-cancellation) shows the differences by action.

![A100 total wait for eight coding replies with and without host KV parking](a100-478-parking.svg)

At #478 the [32K prefill test](after-478.md#host-expert-staging-at-32k) gave mixed results. Elapsed time rose 6.41% on the 4080 and fell 1.96% on the A100. The following chart covers the earlier 4080 comparisons with both request timing and branch replays.

![RTX 4080 prefill time and checkpoint replay latency](rtx4080-refresh.svg)

The chart compares three revisions with complete public branch replays and repeated 32K timing blocks. Each comparison uses its own upstream baseline and an 8,192 MiB placement target on a **modified 32 GiB RTX 4080**. Runtime memory can exceed the placement target. The [commands](reproduce-428.md#recompute-the-published-tables) reproduce the chart and tables from the tracked records.

**Returning to older branches.** With one active request, four recurrent checkpoints cut the median sum of time to first token over eight public coding replies from 9.79–9.83 seconds to 4.43–4.48 seconds. Two checkpoints saved about 45%. The archive in automatic mode stayed within 0.5% of main. [With two active slots](after-439.md), main already preserved the branches we tested. Some restored outputs differed from cold execution on both builds. These timings do not establish accuracy.

**Expert staging.** Over the 13 fully paired 32K blocks in the chart, the prefill archive was faster in 12. Summed elapsed time fell 5.05%. The #439 total nevertheless rose 1.32% because of a slow opening request. At 14,848 MiB, six paired blocks on #428 and #431 took 3.17% less time. A [later #457 block](after-457.md#32k-prefill-and-slow-first-requests) went the other way. Its 18.123-second cold request outweighed the second-pair improvement. That later run has a different sample count and is shown separately. The [independent A100 comparison](a100-457.md) saved 2.4% across eight blocks.

**Scope.** The 32K run starts cold. It does not have a 32K cached prefix. The public replay includes an interrupted response, sibling edits, returns to prior states and a tenant change. The [logit checks](after-457.md#full-model-validation-on-the-rtx-4080) test numerical agreement under teacher forcing. They give no HumanEval score. The reports retain failures in the wider validation shapes, compiler spill checks and local release gates.

## Original comparison before #274

**16 December 2026** · [Design and source links](../../../plans/2026-12-16-seppia-semantic-checkpoints.md) · [Upstream `30a9613`](https://github.com/sfumato-ai/seppia/commit/30a9613660a02bdd807fc2ace12cd5802fc58c3b) · [Fork `83370ca`](https://github.com/harryzhou2000/seppia/commit/83370ca3b40909c52adc56c20cac10d4b098ef31)

**At the original revision, main needed a way to allocate recurrent checkpoints for this workload.** Its radix tree, turn boundaries and state copies are already usable. The live planner starts with zero checkpoint slots and leaves that count at zero. In an isolated, single-request Qwen4 server with host and disk parking disabled, main reported zero cached tokens. Supplying four device slots on the fork recovered **21,824 of 31,834 prompt tokens (68.6%)** across eight completed requests. This measures prefix reuse. We did not time the runs or grade model quality.

## Live model

Ubuntu 24.04.5, A100 80 GB PCIe, driver 620.70.06, CUDA 13.2, SM80 Release. Unsloth Qwen4-35B-A3B UD-IQ4_XS with FP8 KV, host embeddings, memory-mapped PLE, 5,632 MiB software placement budget, 8,192 context, 512-token prefill chunks, one active request, tenant isolation, no vision or drafter. Each of the four fitted states was **66,179,072 bytes (63.11 MiB)**, for 252.45 MiB total in addition to shared KV, allocator overhead and the active sequence.

The source was one private DeepSeek Codex conversation. The harness takes visible user and assistant messages, omits tool calls, tool results, reasoning and system instructions, and renders simplified ChatML with Qwen4's tokenizer. It uses the last five user turns to construct an interruption, a retry, an extension and two alternative branches. Earlier recorded assistant messages supply the history. The short generated responses are probes and do not replace that history. The client sends raw token IDs to `/v1/completions` and closes one stream after seven data events. That request returned no usage counters. A separate scheduler test confirms cancellation after seven accepted tokens.

| Request | Prompt | Main reused | Four slots reused | Four slots prefilled |
|---|---:|---:|---:|---:|
| Seed | 3,208 | 0 | 0 | 3,208 |
| Interrupt A | 4,023 | — | — | — |
| Retry A | 4,023 | 0 | 4,016 | 7 |
| Extend A | 4,205 | 0 | 4,016 | 189 |
| Branch B | 4,058 | 0 | 3,200 | 858 |
| Return to A | 4,205 | 0 | 4,192 | 13 |
| Redirect C | 4,019 | 0 | 3,200 | 819 |
| Return to B | 4,058 | 0 | 3,200 | 858 |
| Repeat B in another tenant | 4,058 | 0 | 0 | 4,058 |
| **Completed requests** | **31,834** | **0** | **21,824** | **10,010** |

The eight hit counts repeated across two stock and three uninstrumented fork runs. The aligned raw boundary on C is 4,016, already past the B/C divergence. Passing a pre-assistant split instead gives 4,000 and allows the scheduler replay below to reuse more of B.

A separate, public `/v1/chat/completions` probe used a short Python function. The server rendered 185, 185, 208 and 207 tokens for a root, repeat, extension and sibling. Main reused **0 / 0 / 0 / 0**. The fork reused **0 / 176 / 176 / 192**. See [main counters](gpu-main.json) and [four-slot counters](gpu-4.json).

### Does a restore preserve the state?

The [diagnostic build](https://github.com/harryzhou2000/Qwen4-cpp/blob/92fb1ab3e77475a275074662d2c05f1e7e08ffb5/scripts/semantic_verify.patch) kept a host copy of the active slot's packed KV, sparse index rows and recurrent state at each capture. After restoring into the active slot, it compared all packed bytes, position, PLE token history and the prefix of the newly bound page table. **All 17 restores matched their captures** over 19 saves, including controls. The client counted 16 reported hits. The disconnected stream has no usage record. The [audit report](gpu-audit.json) contains counts only. The diagnostic adds copies and synchronization and is excluded from the fork.

**Greedy text still varied.** With temperature zero, seed 1 and 12 output tokens, retry A differed from an isolated cold request on both builds. Returns to A and B matched on both. Of four pairs of identical retries under different preceding histories, one pair differed on each build. On main both requests in that pair had zero reported hits. The audit confirms fidelity to the saved state. It cannot establish that a fresh prefill produces identical values, that every relevant runtime value is captured, or that two decodes will follow the same path. The cause of the variation remains unresolved.

## Scheduler control

The [CPU harness](https://github.com/harryzhou2000/Qwen4-cpp/blob/92fb1ab3e77475a275074662d2c05f1e7e08ffb5/scripts/semantic_replay.cpp) runs Seppia's real planner, loop and radix pool with its fake model. It supplies pre-assistant splits, checks the feature's rolling token digest against uninterrupted prefill, verifies pool invariants, and includes the cancelled request. Main with manually injected slots bypasses its normal allocation decision. These manual counts are unavailable through the tested stock CLI.

| Device slots | Estimated state | Main with slots supplied, prefilled | Fork prefilled |
|---:|---:|---:|---:|
| 0 | 0 MiB | 35,857 | 35,857 |
| 1 | 63.11 MiB | 24,625 | 20,625 |
| 2 | 126.23 MiB | 16,609 | 16,609 |
| 3 | 189.34 MiB | 10,209 | 10,209 |
| 4 | 252.45 MiB | 10,033 | 10,033 |

The public fixture uses invented token IDs with the same prompt lengths and page-level forks. Its [complete scheduler report](cpu.json) was byte-identical to the private run across all ten configurations. Three slots saved almost as much work as four here. At one slot the fork's pre-assistant boundary survived where main's second end-of-prompt capture displaced it. At two to four slots the results tie. This trace provides no evidence for a general advantage from a more complex eviction policy.

### Reproduce

For this historical comparison, use [benchmark revision 92fb1ab](https://github.com/harryzhou2000/Qwen4-cpp/tree/92fb1ab3e77475a275074662d2c05f1e7e08ffb5). The newer scripts use the single-shot pool API from #274. Set `MAIN` and `FORK` to separate Seppia source directories at the pinned revisions. Use Linux, Python 3.10+, Ninja and a CUDA-capable Seppia build environment. The scheduler fixture requires neither weights nor a private session.

```bash
for src in "$MAIN" "$FORK"; do
  cmake -S "$src" -B "$src/build/sm80" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSEPPIA_BUILD_TESTS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=80-real
  cmake --build "$src/build/sm80" --target test_engine_loop
done
python3 scripts/semantic_replay.py --fixture --stock "$MAIN/build/sm80" \
  --feature "$FORK/build/sm80" > fixture.json
cmp fixture.json docs/benchmarks/coding/semantic-checkpoints/cpu.json
```

For the private variant, install `tokenizers==0.22.2` and replace `--fixture` with `--session "$TRACE" --tokenizer "$TOKENIZER"`. Use a DeepSeek Codex JSONL session with at least five visible user turns. The live probe needs prompts up to 8,064 tokens. The tested Qwen4 tokenizer JSON had SHA-256 `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`. Only the scheduler counters are exactly reproducible without the private session.

```bash
for src in "$MAIN" "$FORK"; do
  cmake --build "$src/build/sm80" --target seppia
done
probe=(python3 scripts/semantic_live.py --session "$TRACE" --tokenizer "$TOKENIZER"
       --model "$FIRST_GGUF_SHARD" --device 1 --budget-mib 5632)
"${probe[@]}" --binary "$MAIN/build/sm80/seppia" --slots 0 > main.json
"${probe[@]}" --binary "$FORK/build/sm80/seppia" --slots 4 > four.json
```

The [live driver](https://github.com/harryzhou2000/Qwen4-cpp/blob/92fb1ab3e77475a275074662d2c05f1e7e08ffb5/scripts/semantic_live.py) starts an authenticated loopback server, checks device headroom and stops its own process. Select the appropriate GPU index. For the optional byte audit, apply the patch only in a disposable copy of the fork at `83370ca`. The probe assumes a single worker, four slots and short, text-only requests.

```bash
git -C "$AUDIT" apply "$PWD/scripts/semantic_verify.patch"
cmake -S "$AUDIT" -B "$AUDIT/build/sm80" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=80-real
cmake --build "$AUDIT/build/sm80" --target seppia
"${probe[@]}" --binary "$AUDIT/build/sm80/seppia" --slots 4 --audit > audit.json
```

The feature passed the lint gate and `engine_loop`, `models_kv_pool`, `engine_options` and `gpu_memory_plan`. Each focused test passed five repetitions under both Clang 18 ASan/UBSan with leak checks and GCC 13 TSan. The TSan process used `setarch x86_64 -R`. Both main and the feature passed 59/60 CPU tests. Both failed `head.supports_pruned() == expect` at `tests/cpu/nn_ctx.cpp:471`. This study does not cover 512K, concurrent GPU requests, speculative decoding, vision, the RTX 4080, HumanEval or latency.
