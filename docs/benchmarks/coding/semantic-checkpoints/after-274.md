# Turn history with one active request

[Seppia #275](https://github.com/sfumato-ai/seppia/pull/275) · [Main `0db8b00`](https://github.com/sfumato-ai/seppia/commit/0db8b0017dd31123a5d9788949c53764843b04e5) · [Fork `94cd937`](https://github.com/harryzhou2000/seppia/commit/94cd937eb05c6cef08e4776dd5048f7a88e434f5) · [Original experiment](README.md)

**Use main when its automatic checkpoint allocation fits your workload.** [Upstream #274](https://github.com/sfumato-ai/seppia/pull/274) fixed pool initialization and enabled direct extension of an idle sequence. A retry or sibling can still miss that sequence. The [automatic policy](https://github.com/sfumato-ai/seppia/blob/0db8b0017dd31123a5d9788949c53764843b04e5/src/engine/plan.cpp#L220-L235) allocates recurrent checkpoints only if multiple request slots fit.

The fork keeps this policy at `--checkpoint-slots 0`. A positive value requests up to 32 turn checkpoints even with `--max-batch 1`. The planner budgets KV first, then fits snapshots in the remaining space. A completed prompt boundary survives an interrupted response until the snapshot or backing pages are evicted. The explicit option requires a compatible Qwen4 text runtime, unsealed KV and no drafter. All requests below ran sequentially, including the two-slot control.

## Live model replay

Ubuntu 24.04.5, A100 80 GB PCIe, CUDA 13.2 Release, SM80, Unsloth Qwen4-35B-A3B UD-IQ4_XS, 5,632 MiB software placement budget, 8,192 context, FP8 KV, 512-token chunks, tenant isolation, host and disk parking off. One run per configuration. The [original workload](README.md#live-model) uses visible messages from a private DeepSeek coding conversation to construct a retry, extension, sibling branches and a tenant switch. A client disconnect after seven stream events has no usage record and is excluded from the eight completed requests.

| Revision | Max batch | Fitted checkpoints | Reused of 31,834 | Retry A | Return A | Return B |
|---|---:|---:|---:|---:|---:|---:|
| [Main](gpu-274-single.json) | 1 | 0 | 0 | 0 | 0 | 0 |
| [PR, four requested](gpu-275-four.json) | 1 | 4 | 21,824 | 4,016 | 4,192 | 3,200 |
| [Main](gpu-274-two.json) | 2 | 26 | 22,672 | 4,016 | 4,192 | 4,048 |

Main with two slots recovered 848 more tokens on the return to B. At the [previously measured](README.md#live-model) 63.11 MiB per state, the fitted checkpoint capacities correspond to about 1.60 GiB on two-slot main and 252.45 MiB with four explicit checkpoints. These estimates exclude the extra active request slot, KV pages and allocator overhead. The automatic count depends on available VRAM.

The separate chat probe rendered 185, 185, 208 and 207 tokens for a seed, repeat, extension and sibling. Main with one slot reused zero throughout. Both other configurations reused 0 / 176 / 176 / 192 tokens. All cross-tenant probes were cold. The retry and both branch returns matched isolated cold output on both single-slot builds. Two-slot main diverged on the return to B. All four pairs of repeated retry controls matched on each build. These are short, greedy text checks with temperature zero, seed 1 and 12 output tokens. They cannot establish logit parity or accuracy. The [byte audit](README.md#does-a-restore-preserve-the-state) used the earlier revisions. No throughput or latency tests were run for this update.

## Scheduler replay

The [public fixture](../../../../scripts/semantic_replay.py) reproduced the [private scheduler counters](cpu-275.json) byte for byte. Both exercise the real single-shot planner, loop and radix tree with a fake model. The 4 GiB simulated free budget includes a 320 MiB floor and a 64K KV target. The scheduler receives pre-assistant splits and counts all nine prompts, including the request cancelled after seven accepted tokens. The live completions endpoint uses raw token IDs, so its split positions differ.

| Max batch | Policy | Fitted checkpoints | Tokens prefilled of 35,857 |
|---:|---|---:|---:|
| 1 | Automatic, both builds | 0 | 35,857 |
| 1 | Explicit, fork | 1 | 20,625 |
| 1 | Explicit, fork | 2 | 16,609 |
| 1 | Explicit, fork | 3 | 10,209 |
| 1 | Explicit, fork | 4 | 10,033 |
| 2 | Automatic, both builds | 23 | 9,985 |

The two-slot control processed 48 fewer tokens than the four-checkpoint configuration in this simulation. Its automatic policy kept a later page on B. The practical reason to use the option is to control state memory or stay at one active request. The counts above provide no evidence of a throughput advantage.

## Reproduce

Use [benchmark revision ba561a5](https://github.com/harryzhou2000/Qwen4-cpp/tree/ba561a5c9c0453e357f845b47de9621fe63d02c2) for the historical checkpoint API and separate source directories for the pinned main and fork. Run from this benchmark checkout on Linux with Ninja, Python 3.10+ and the Seppia build prerequisites. The CPU fixture needs no weights or session.

```bash
for src in "$MAIN" "$FORK"; do
  cmake -S "$src" -B "$src/build/sm80" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSEPPIA_BUILD_TESTS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=80-real
  cmake --build "$src/build/sm80" --target test_engine_loop
done
python3 -S scripts/semantic_replay.py --fixture --stock "$MAIN/build/sm80" \
  --feature "$FORK/build/sm80" > fixture.json
cmp fixture.json docs/benchmarks/coding/semantic-checkpoints/cpu-275.json
```

For live checks, select your GPU and use your own short DeepSeek session. See the [tokenizer and input requirements](README.md#reproduce). The [driver](../../../../scripts/semantic_live.py) starts and stops an authenticated loopback server for each run.

```bash
for src in "$MAIN" "$FORK"; do
  cmake --build "$src/build/sm80" --target seppia
done
probe=(python3 scripts/semantic_live.py --session "$TRACE" --tokenizer "$TOKENIZER"
       --model "$FIRST_GGUF_SHARD" --device 1 --budget-mib 5632)
"${probe[@]}" --binary "$MAIN/build/sm80/seppia" --slots 0
"${probe[@]}" --binary "$FORK/build/sm80/seppia" --slots 4
"${probe[@]}" --binary "$MAIN/build/sm80/seppia" --slots 0 --max-batch 2
```

Both revisions built and passed 60/61 CPU tests. The same `head.supports_pruned() == expect` assertion failed at `tests/cpu/nn_ctx.cpp:476` in both builds. The four focused tests passed five repetitions each under Clang 18 ASan/UBSan with leak checks and GCC 13 TSan on the fork. The lint gate passed on retry after the profiler self-test missed its tiny-write workload on the first run. The new comparison does not cover concurrent GPU traffic, 512K, speculative decoding, vision, or HumanEval.
