# One active request with several recurrent checkpoints

On a real 18,174-token code review, the four-state configuration recovered **8,192 tokens** after a one-operator edit. Mean time to the first token fell **43%** for both FP8 and Seal4 on an A100 PCIe. An exact repeat already worked with one state. Four FP8 states raised the peak in a separate resident benchmark by **200 MiB**. These data support an explicit setting for editing workloads. They give no reason to increase the default.

Two independent changes were tested against [Seppia `6e69ee9`](https://github.com/sfumato-ai/seppia/commit/6e69ee9e34d5673e378ffaa5eaa654f8dc678abc). Both use the existing prefix matcher, eviction policy, and prefill checkpoint intervals.

* [Rollback `48ba699`](https://github.com/harryzhou2000/seppia/commit/48ba6990fc2a5cf058f51b4837097ed36884acbd) discards a newly attached checkpoint if eviction parking, recurrent-state copying, or copying a sealed KV tail fails. An existing valid snapshot survives a failed read. There is no new flag.
* [Slots `71b1361`](https://github.com/harryzhou2000/seppia/commit/71b136173a71609f6fded1957c6512414b696532) wires the previously unused request for additional states through the live planner. This addresses [#475](https://github.com/sfumato-ai/seppia/issues/475). Set `SEPPIA_CHECKPOINT_SLOTS=4` or `--checkpoint-slots 4` while keeping `--max-batch 1`. The experiment uses each patch separately. Neither arm includes the other.

## Cache hits on an edited prompt

[The probe](../../../../scripts/seppia_checkpoint_slots.py) reads the pinned upstream `src/engine/kv_pool.cpp` and changes `aligned > best_pages` to `aligned >= best_pages`. The prompts share 8,976 tokens. After an original request, the next two requests use the edited prompt. Each trial starts in a fresh tenant. All requests emit 24 tokens at temperature zero. Each cell is the mean of two trials on the same worker. Hits agreed across both trials. TTFT is wall time to the first nonempty streamed completion chunk.

The worker had one active slot, a 32,768-token context, 128 pages initially mapped out of 2,048 reserved, a 16,384 MiB placement limit, 2,048-token prefill chunks and no disk or host KV parking. All three builds received the same environment setting of four. Main and rollback fit one state. The slots build fit four. We tested the mechanism with Unsloth UD-IQ4_XS on an A100. The original issue uses Q4_K_XL, an RTX 3090, MTP and a much larger context, so its available capacity and timings can differ.

The throughput tables below use a separate [llm-serving-bench v3.3](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3) workload. The 8K selection produced 6,168 prompt tokens. Each follow-up reused 6,160. All runs used `dense=bf16,kv=fp8`, 27,648 MiB placement, one active slot and no drafter. Peak is the maximum reported by the benchmark, and the other columns average process summaries on each device.

| KV | Configuration | Edit hit | Edit TTFT | Exact repeat hit | Repeat TTFT |
|---|---|---:|---:|---:|---:|
| FP8 | Main | 0 | 2,899.2 ms | 18,160 | 43.5 ms |
| FP8 | Rollback | 0 | 2,901.1 ms | 18,160 | 46.3 ms |
| FP8 | Four states | 8,192 | 1,653.6 ms | 18,160 | 44.2 ms |
| SEAL4 | Main | 0 | 3,015.5 ms | 18,160 | 49.7 ms |
| SEAL4 | Rollback | 0 | 3,016.6 ms | 18,160 | 55.1 ms |
| SEAL4 | Four states | 8,192 | 1,720.7 ms | 18,160 | 50.7 ms |

### RTX 4080, 48 follow-up tokens

| Configuration | Prefill tok/s | TTFT ms | Decode tok/s | Follow-up TTFT ms | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Main | 14,993.3 | 411.39 | 120.84 | 47.90 | 20,971.5 |
| Rollback | 14,984.6 | 411.63 | 121.39 | 47.74 | 20,971.5 |
| Four states | 14,953.6 | 412.49 | 116.28 | 48.81 | 21,171.5 |

### RTX 4080, 512 follow-up tokens

| Configuration | Prefill tok/s | TTFT ms | Decode tok/s | Follow-up TTFT ms | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Main | 13,169.9 | 516.42 | 114.18 | 56.65 | 20,971.5 |
| Rollback | 15,091.0 | 408.72 | 120.14 | 53.99 | 20,971.5 |
| Four states | 15,061.5 | 409.52 | 120.61 | 54.76 | 21,171.5 |
| Slots patch, default | 15,199.8 | 405.81 | 121.88 | 54.13 | 20,971.5 |

### A100 PCIe, 512 follow-up tokens

| Configuration | Prefill tok/s | TTFT ms | Decode tok/s | Follow-up TTFT ms | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Main | 13,228.2 | 466.28 | 172.50 | 81.60 | 19,912.5 |
| Rollback | 13,221.0 | 466.53 | 179.68 | 81.69 | 19,912.5 |
| Four states | 13,222.5 | 466.48 | 172.16 | 81.73 | 20,112.5 |
| Slots patch, default | 13,231.2 | 466.17 | 172.38 | 82.64 | 19,912.5 |

The RTX 4080 is a **32 GiB modified card** running native Windows. It ran three blocks of four repetitions per build, with launch orders four states / rollback / main, rollback / main / four states, and main / four states / rollback. Block 1, a separate two-run pilot, is included in the data. Its stock mean TTFT was 582.7 ms, including a first timed prefill of 757 ms. Main averaged 411.4 ms over the later 12 runs. The four-state short decode mean was 3.8% lower than main. The comparison is too short to attribute this difference to the planner.

For the longer 4080 runs we used the same forward and reverse order as on the A100. The decode column measures the follow-up. Every follow-up reached 512 tokens. The first requests generated 512 and 151 tokens in each two-run process. The first stock launch had an 842 ms opening prefill and averaged 109.11 tok/s. Its reversed-order launch averaged 119.25 tok/s. Both are retained. The four-state launches measured 120.58 and 120.64 tok/s. The same binary with the option omitted measured 120.92 and 122.84. One default-setting process was stopped by the host-memory guard at 3,493 MiB of free commit, below the 3,500 MiB threshold. We restarted it from scratch after freeing memory and included only the completed run.

The Linux A100 80 GB PCIe ran two repetitions per process. Block 1 ran main, rollback, four states and then the slots build with the setting omitted. Block 2 reversed that order. Main recorded 179.7 then 165.2 tok/s. The slots build at four recorded 165.2 then 179.1. With the setting omitted it recorded 179.6 then 165.1. Rollback recorded 179.6 then 179.7. **There is no stable ordering of decode speed across these runs.** The edited-prompt TTFT measurement is the reason to enable extra states.

## What the setting controls

* With the setting omitted, the live worker fitted one state. `--checkpoint-slots auto` overrode a valid environment value of four and restored one. Neither case produced an edit hit. An explicit `4` also produced the 8,192-token hit.
* An explicit `0` produced no live checkpoint and no repeat hit in this test. With `--cache-isolation off` and a request for four, the worker fitted zero and logged the clamp. Idle-slot reuse and separately configured tier parking have their own policies.
* The parser accepts `auto` or `0..32`. A malformed environment value fails during option loading. Explicit extras use only the budget left after accounting for KV growth, the active requests and speculative verification. At startup check `engine: batch pool slots=1 ckpt=4`. The dry-run VRAM estimate still budgets the baseline. Four is a ceiling and can be reduced by the model or available space.
* A CPU test also edits token 9,000 of a 16,384-token prompt. It covers single-slot matching, model limits, a one-byte capacity boundary, KV growth, speculative capacity and parsing. The live proof above measures actual matching with real weights.

## Save-failure proof

The regression fixture runs the real engine loop and pool with a fault-injecting runtime, traversing all 12 entries of `kv::k_format_names`. On unmodified production code, the first failed save left **one occupied checkpoint** where the test expected zero. With rollback, the loop test passed 30 consecutive times. It checks ownership, page accounting, visibility and retry when the recurrent copy fails, a sealed tail copy fails, or parking an unrelated victim throws. Reattaching a valid snapshot performs no redundant write. A failed sealed restore leaves the source available for a 64-token hit on retry.

The guard begins when attachment returns a new slot. It does not recover an allocation failure inside attachment or restore an evicted victim after a failed save. Error injection is confined to the CPU test. The GPU runs check ordinary operation and numerical parity.

## Numerical and integration checks

A separate stock reference was recorded on each device and KV format using three public review prompts, a 16,384-token context, and eight decode steps. All three binaries returned byte-identical comparison JSON for each device and format. M1 was exact (27/27, zero maximum absolute error). M8 matched 24/24 and R20 matched 96/96 top choices. The validator forces zero checkpoint slots, so the live experiment and injection tests above exercise behavior the validator cannot cover.

| Device | KV | R20 mean KL | R20 maximum KL | Stock and both branches |
|---|---|---:|---:|---|
| RTX 4080 | FP8 | 0.002137 | 0.015735 | Pass |
| RTX 4080 | Seal4 | 0.001205 | 0.010658 | Pass |
| A100 | FP8 | 0.015918 | 0.338935 | **Fail** against the 0.15 maximum |
| A100 | Seal4 | 0.001451 | 0.010501 | Pass |

Linux Release, ASan/LSan/UBSan and TSan each passed 77 CPU cases per branch. Both threaded runs passed 39 cases repeated five times. Six focused tests passed on Windows. Separate Linux process monitoring across three builds, two KV formats and two repetitions reported zero residual VRAM, no orphans and no OOMs. No model-test server listened on the Windows host.

Strict style and performance lint passed. The complete lint wrapper stayed red on stock and both branches on a busy Linux host. Its profiler self-test missed the 12,000 one-byte writes in B14. Running the unchanged B14 case in a private PID namespace recovered all 12,000 on every build. The CUDA 13.4 SM80 spill scan also remains red, with the same 29 existing hot entries among 18,072 and identical per-entry register, stack, local-load and local-store figures. The full Linux SM89 builds passed with zero hot spills for all three revisions. Neither patch edits CUDA kernels. The two patches also merged separately into [upstream #482](https://github.com/sfumato-ai/seppia/commit/d3b0b7ef2c74431cd6f47f52dca15a840f0c7491). The resulting trees `e8f2b61` and `ae74a91` passed `engine_loop` and `engine_options` on Linux. The GPU figures above use the earlier pinned parent. No-drafter runs with memory-mapped PLE reported a batch graph bypass without UVA. Both the measured baseline and patched engines used that path.

## Reproduce

The [measurements](checkpoint-fixes.json) include source and binary hashes, both weight hashes, the pilot, every launch summary, live requests, profiler samples, exit codes and per-shape metrics. The [telemetry](checkpoint-fixes-perf.txt) uses the same run identifiers followed by a one-based request index. It excludes completions and secrets. Recompute the published tables without a model or GPU from the benchmark repository root.

```bash
python scripts/seppia_checkpoint_report.py
python scripts/seppia_checkpoint_report.py --check
```

Use a clone of [the fork](https://github.com/harryzhou2000/seppia) that contains all three commits. Set `SRC` to its absolute path and `OUT` to a new working directory. For the A100 we used CUDA 13.4, GCC 13, Release, Ninja and SM80. For the RTX 4080 we used CUDA 13.5, MSVC 2022 and SM89. The examples below use Bash and a clean environment. Build once for each architecture. Set `MODEL` to the first [Unsloth GGUF shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS) and place the second alongside it. `DATA` contains v3.3 `long.jsonl`. The edit input generator also requires the Python `tokenizers` package and `models/tokenizer-compat/tokenizer.json`.

```bash
mkdir -p "$OUT"
git -C "$SRC" fetch origin codex/solo-checkpoint-slots codex/rollback-failed-checkpoints
git -C "$SRC" worktree add --detach "$OUT/main" 6e69ee9e34d5673e378ffaa5eaa654f8dc678abc
git -C "$SRC" worktree add --detach "$OUT/rollback" 48ba6990fc2a5cf058f51b4837097ed36884acbd
git -C "$SRC" worktree add --detach "$OUT/slots" 71b136173a71609f6fded1957c6512414b696532
for arm in main rollback slots
do
  cmake -S "$OUT/$arm" -B "$OUT/$arm/build/proof" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 -DSEPPIA_BUILD_TESTS=ON
  cmake --build "$OUT/$arm/build/proof" --target seppia test_engine_loop test_engine_options
  ctest --test-dir "$OUT/$arm/build/proof" --no-tests=error --output-on-failure -R '^(engine_loop|engine_options)$'
done

# Negative control in a separate worktree. Only the fixture changes.
git -C "$SRC" worktree add --detach "$OUT/negative" 6e69ee9
git -C "$SRC" diff 6e69ee9 48ba699 -- tests/cpu/engine_loop.cpp | git -C "$OUT/negative" apply -
(cd "$OUT/negative" && cmake --preset cpu-tests && cmake --build build-cpu --target test_engine_loop)
"$OUT/negative/build-cpu/test_engine_loop"  # expected nonzero
ctest --test-dir "$OUT/rollback/build/proof" --repeat until-fail:30 -R '^engine_loop$' --output-on-failure
```

The probe starts a private Linux worker on loopback with a temporary key. It uses tenant isolation, growing KV pages and `--ple-io mmap`. Send the same token IDs to all binaries. Each invocation terminates its own worker.

```bash
python scripts/seppia_checkpoint_slots.py --make-input "$SRC" > "$OUT/edits.json"
for arm in main rollback slots
do
  for kv in fp8 seal4
  do
    python scripts/seppia_checkpoint_slots.py --binary "$OUT/$arm/build/proof/seppia" \
      --model "$MODEL" --kv "$kv" --env-slots 4 --trials 2 \
      < "$OUT/edits.json" > "$OUT/$arm-$kv.json"
  done
done
```

For the five controls use the slots binary, `--trials 1` and FP8. First omit `--env-slots` entirely. For the other four set `--env-slots 4` and append `--slots auto`, `--slots 0`, `--slots 4`, or `--kv seal4 --isolation off` respectively.

For the throughput controls use the block order above. On the A100 set `CTX=32768`, `RUNS=2` and `N=512`. Add `--kv-grow on` on Linux. The 4080 tests used the default KV growth policy with `CTX=8192`, `RUNS=4` and `N=48` in the short series, then `RUNS=2` and `N=512` in the longer series. For additional memory checks run `python "$OUT/main/scripts/profile_mem.py" --repeat 2 --gpu-index 0 --max-vram-leak-mb 0 --forbid-orphans --forbid-oom --forbid-nonzero --timeout-s 420 --json "$OUT/profile.json" --` followed by the Linux bench command with one run and 48 tokens, once per KV format and build.

```bash
python scripts/seppia_validation_prompts.py "$OUT/main" "$OUT/review.json"
unset SEPPIA_CHECKPOINT_SLOTS
export SEPPIA_PLE_PREFAULT=0
common=(--prefill-chunk 2048 --embed-host --no-vision --kv-host-budget off --kv-disk off
        --drafter none --ple-io mmap --vram-budget 27648mb --no-qcache --max-batch 1 --spill-mode gpu)
growth=(--kv-grow on)
for kv in fp8 seal4
do
  "$OUT/main/build/proof/seppia" validate "$MODEL" "${common[@]}" "${growth[@]}" \
    --quant "dense=bf16,kv=$kv" --ctx 16384 --prompts "$OUT/review.json" \
    --record-logits "$OUT/$kv.bin" --decode-steps 8
  for arm in main rollback slots
  do
    extra=()
    if [ "$arm" = slots ]; then extra=(--checkpoint-slots 4); fi
    "$OUT/$arm/build/proof/seppia" validate "$MODEL" "${common[@]}" "${growth[@]}" \
      --quant "dense=bf16,kv=$kv" --ctx 16384 "${extra[@]}" \
      --compare-logits "$OUT/$kv.bin" --json "$OUT/$arm-$kv-validate.json"
  done
done
# Repeat per process. Use extra=() for the default slots control, growth=() on Windows.
arm=slots
extra=(--checkpoint-slots 4)
CTX=32768
RUNS=2
N=512
"$OUT/$arm/build/proof/seppia" bench "$MODEL" "${common[@]}" "${growth[@]}" \
  --quant dense=bf16,kv=fp8 --ctx "$CTX" "${extra[@]}" --suite long --bench-dir "$DATA" \
  --lengths 8K --runs "$RUNS" --tokens "$N" --temperature 0 --json "$OUT/bench.json"
```

Retain every validator exit code and JSON report, including the SM80 FP8 failures. The [build and sanitizer instructions](reproduce-428.md#local-build-and-test-gates) describe the CPU workflows and per-architecture checks. The CPU fixture, operational probe and no-drafter throughput checks answer different questions. These results do not establish bitwise continuation identity after a prefix edit, HumanEval accuracy or support for every model family.
