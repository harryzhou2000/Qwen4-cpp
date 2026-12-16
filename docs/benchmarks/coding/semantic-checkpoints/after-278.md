# A5000 correctness checks after Seppia #278

17 December 2026 · [A5000 performance](a5000-perf-278.md) · [GPU results](a5000-278.json) · [Scheduler counters](cpu-278.json) · [Previous A100 results](after-274.md)

Both local PRs use [upstream main `be50add`](https://github.com/sfumato-ai/seppia/commit/be50addbd653642d447a1a326b9cc7d5bc0d333b). [#223](https://github.com/sfumato-ai/seppia/pull/223) at `c58b1f2` only pipelines host expert staging during prefill. [#275](https://github.com/sfumato-ai/seppia/pull/275) at `ea8ccc4` lets one active request retain a bounded history on the existing recurrent checkpoint path. The PR links may point to older revisions. These are separate builds. The RTX 4080 performance comparison is pending.

## What a single agent can reuse

With one request slot, main allocated no checkpoints. Four requested checkpoints recovered **21,824 of 31,834** prompt tokens on the live trace. Two-slot automatic mode allocated 32 checkpoints on this device and recovered 848 more tokens on the return to B. The benefit here is control over state capacity. Main already serves this trace well when the larger pool fits.

| Live build | Max batch | Fitted checkpoints | Reused | Retry A | Return A | Return B |
|---|---:|---:|---:|---:|---:|---:|
| Main | 1 | 0 | 0 | 0 | 0 | 0 |
| #275, four requested | 1 | 4 | 21,824 | 4,016 | 4,192 | 3,200 |
| Main, automatic | 2 | 32 | 22,672 | 4,016 | 4,192 | 4,048 |
| #275, automatic | 2 | 32 | 22,672 | 4,016 | 4,192 | 4,048 |

This is a sequential replay. A private DeepSeek coding conversation supplied the visible turns. The client interrupted one stream after seven events, retried, extended, branched, returned to both branches and changed tenant. The eight completed requests each generated 12 greedy tokens with seed 1 and temperature zero. The interrupted stream supplied no usage record. Other tenants reused zero tokens. The public chat probe reused 0, 176, 176 and 192 tokens on the final checkpoint-enabled builds. The `--vram-budget 5632mb` setting controls weight placement. The runtime can size the batch pool using additional free VRAM, so this setting is not a physical memory limit.

### Why branch B needs controls

The final matched replay gave the same eight responses on main with two request slots and #275 with either one or two. In separate instrumented #275 builds, **20 of 20 restores** preserved the referenced page IDs, packed prefix KV, recurrent state, PLE history and position. Each configuration verified ten restores, including a disconnected stream absent from usage. The diagnostic patch checks local GPU copies with host and disk parking off.

One of four fresh-tenant repetitions of B on **unmodified main** changed token four with zero reuse. The returned top two log probabilities tied at that step. In a #275 control, warming the 3,200-token prefix also changed token four at a tie. The first pass and the 4,048-token restore then agreed with each other. An earlier #275 build (`8f64582`, before removing a redundant tier lookup condition) showed a return-B mismatch against cold in two-slot mode and also showed a fourth-token change with checkpoints disabled and both hit counts zero. These observations show that a restore is unnecessary for this divergence. They do not identify the source of numerical variation or prove that every possible restore is correct.

The [public fixture](../../../../scripts/semantic_replay.py) uses invented IDs and the same page-level forks. Its counters matched the private CPU replay byte for byte. The fake runtime counts all nine prompts, receives explicit pre-assistant splits and simulates 4 GiB free, a 320 MiB floor and a 64K KV target. The live completions endpoint receives raw token IDs. These two workloads have different boundaries.

| CPU policy | Checkpoints | Prefilled of 35,857 |
|---|---:|---:|
| Automatic, one active slot on either build | 0 | 35,857 |
| Disabled, one or two active slots on #275 | 0 | 35,857 |
| #275, one active slot | 1 | 24,625 |
| #275, one active slot | 2 | 16,609 |
| #275, one active slot | 3 | 10,209 |
| #275, one active slot | 4 | 10,033 |
| Automatic, two active slots on either build | 23 | 9,985 |

## Expert staging and logits

Ubuntu 24.04, RTX A5000, CUDA 13.2 Release targeting SM86, driver 610.57.04, Unsloth Qwen4-35B-A3B UD-IQ4_XS, FP8 KV, 8,192 context, 512-token chunks, no vision or drafter. With the 12 GiB planning budget, all 40 layers had host-backed experts and 109 of 256 expert slots per layer. Two prompts crossed the 512-row pipeline threshold. Each prompt contributed one prefill step and eight forced decode steps over all 248,320 logits.

| Compared against one recording of main | Top-1 per run | Mean KL per run | Maximum KL per run |
|---|---:|---:|---:|
| Main repeated | 27/27 | 0.000640, 0.000853 | 0.00940, 0.01366 |
| #223 | 27/27 | 0.000590, 0.000843 | 0.00444, 0.00688 |
| #275 | 27/27 | 0.001408 | 0.02572 |

All passed Seppia's default thresholds. All logits matched exactly for the 46- and 1,481-token prompts. The 2,977-token prompt varied even between runs of main. `validate` uses `LogitsSession`, which bypasses the serving scheduler. Only the live tests above exercise restore behavior. The small prompt suite cannot establish HumanEval accuracy.

The full numerical MoE test passed with packed and unpacked weights, cache resizing and CUDA graph replay. Seppia’s sanitizer runner passed memory, synchronization and race checks for the smaller `--fast` case, which keeps 512 rows, both layouts and 65 missing experts to force bank reuse. An earlier full-size race check exceeded both 180 and 720 seconds. No full-size race result is claimed.

Two memory-profile runs per command showed zero retained VRAM and no orphan processes. Peak per-process VRAM was 10,176 MiB on main and 10,210 MiB on #223 in the matched validation workload. The separate four-request #275 chat probe peaked at 4,018 MiB with its smaller placement budget.

All three builds passed the CPU premerge gate, including 61 CPU tests and five repetitions of 22 multithreaded tests. Both PRs passed all 58 tests in each CPU-only sanitizer preset. Five focused #275 tests also passed five repetitions under both Clang 18 ASan/UBSan with leak checks and GCC 13 TSan.

The strict CUDA 13.2 SM86 spill audit failed on the same nine kernels on main and both PRs. These were two DFlash2 GEMV, two dense gated-mix, one MoE down and four generic MoE GEMM specializations. The reports matched byte for byte across 14,537 kernel entries. Dual-toolkit checks, the full GPU suite and fresh RTX 4080 performance evidence remain open.

## Reproduce

Use separate source directories `MAIN`, `PREFILL` and `CKPT` at the revisions above. Set `MODEL` to the first IQ4_XS GGUF shard. Run from this benchmark checkout on Linux with Python 3.10+, Ninja and the CUDA toolkit on PATH.

```bash
for src in "$MAIN" "$PREFILL" "$CKPT"; do
  cmake -S "$src" -B "$src/build/sm86" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=86-real -DSEPPIA_BUILD_TESTS=ON \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
  cmake --build "$src/build/sm86" --target seppia test_engine_loop
done
cmake --build "$PREFILL/build/sm86" --target test_nn_moe_prefill
"$PREFILL/build/sm86/test_nn_moe_prefill"
(cd "$PREFILL" && python3 scripts/check_cuda_sanitizers.py --build build/sm86 --filter '^nn_moe_prefill$')
python3 -S scripts/semantic_replay.py --fixture --stock "$MAIN/build/sm86" \
  --feature "$CKPT/build/sm86" > fixture.json
cmp fixture.json docs/benchmarks/coding/semantic-checkpoints/cpu-278.json

export SEPPIA_PLE_PREFAULT=0 CUDA_VISIBLE_DEVICES=0
python3 scripts/seppia_validation_prompts.py "$MAIN" prompts.json
args=(validate "$MODEL" --ctx 8192 --prefill-chunk 512 --embed-host --no-vision
      --kv-host-budget off --kv-disk off --drafter none --ple-io mmap
      --quant kv=fp8 --vram-budget 12gb --no-qcache --max-batch 1)
"$MAIN/build/sm86/seppia" "${args[@]}" --prompts prompts.json --record-logits main.bin --decode-steps 8
mem=(python3 "$MAIN/scripts/profile_mem.py" --gpu-index 0 --repeat 2 --poll-ms 100
     --forbid-nonzero --forbid-oom --forbid-orphans --max-vram-leak-mb 0 --timeout-s 180)
for src in "$MAIN" "$PREFILL"; do
  "${mem[@]}" -- "$src/build/sm86/seppia" "${args[@]}" --compare-logits main.bin
done
"$CKPT/build/sm86/seppia" "${args[@]}" --checkpoint-slots 4 --compare-logits main.bin
probe=(python3 scripts/semantic_live.py --device 0 --model "$MODEL" --budget-mib 5632)
"${mem[@]}" -- "${probe[@]}" --binary "$CKPT/build/sm86/seppia" --slots 4 --smoke
```

The three validation cases use upstream Python source and a short coding question. The public chat probe needs no session. For a comparable live trace, supply your own [session and tokenizer](README.md#reproduce). The live driver only reports counts, equality and numeric margins. The cross-build comparisons in the JSON used a transient in-memory comparison of response text. Replaying a different trace will produce different counts.

```bash
probe+=(--session "$TRACE" --tokenizer "$TOKENIZER")
"${probe[@]}" --binary "$MAIN/build/sm86/seppia"
"${probe[@]}" --binary "$CKPT/build/sm86/seppia" --slots 4
for src in "$MAIN" "$CKPT"; do
  "${probe[@]}" --binary "$src/build/sm86/seppia" --max-batch 2 --branch-controls
done
"${probe[@]}" --binary "$CKPT/build/sm86/seppia" --max-batch 2 --slots 0 --branch-controls
```

For the byte audit, apply [the diagnostic patch](../../../../scripts/semantic_verify.patch) in a disposable copy of `CKPT`, rebuild `seppia` and run the two checkpoint-enabled probes with `--audit` and without `--branch-controls`. This study does not cover concurrent traffic, a drafter, sealed KV, images, tiered storage or long contexts.
