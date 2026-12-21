# How many recurrent checkpoints help a single coding request?

[Seppia #483](https://github.com/sfumato-ai/seppia/pull/483) fixed the one-slot default reported in [#475](https://github.com/sfumato-ai/seppia/issues/475). On a single request, main now tries to fit two states. We tested when keeping more actually saves work.

**FP8 KV benefited on this edit.** An edit after 8,976 shared tokens in an 18,174-token source review missed both states on main. Four slots preserved a state at token 8,192, cutting time to first token from 2.90 to 1.65 seconds. An exact repeat hit on both builds. The memory cost of two more states was 134 MiB in a separate FP8 control.

**Seal4 also needs free KV pages.** With dynamic growth, the edit missed on both builds. The exact repeat also missed after a 24-token answer with parking disabled. Mapping the whole 32K context up front restored both kinds of hit on the four-slot branch. Increasing the weight placement budget alone did not.

[Measurements](explicit-limit.json) · [Per-request telemetry](explicit-limit-perf.txt) · [Verifier](../../../../scripts/seppia_limit_report.py) · [Page accounting probe](../../../../scripts/seppia_seal_483.patch) · [Previous one-slot baseline](checkpoint-fixes.md)

## Live code review

The A100 PCIe 80 GB test used Unsloth Qwen4-35B-A3B UD-IQ4_XS, BF16 dense, 32,768 context tokens, one active request, 2,048-token chunks, host embeddings, mmap PLE and no vision. A worker served a real C++ source file from Seppia, then the same file with one comparison changed, then the exact edited request. Each trial used a new tenant cache namespace. In the main comparison we requested 24 greedy tokens per turn, with disk parking disabled. The client clock starts before the HTTP request and stops on the first nonempty streamed text. Prime times are excluded.

The first three live rows use a 16,384 MiB placement budget. The remaining rows use 27,648 MiB. The budget governs placement, not total device use. The parking cases add 8 GiB of host KV storage. MTP cases request four draft tokens. All other cases use no drafter. The last controls approximate part of #475's configuration. The hardware, weight quantization, context and disk policy differ from the issue.

| KV and configuration | Trials, stock / four | Edit hit, stock → four | Mean edit TTFT, ms | Change | Exact repeat hit, stock → four |
|---|---:|---:|---:|---:|---:|
| FP8, growth on | 4 / 4 | 0 → 8,192 | 2,898.5 → 1,652.6 | -43.0% | 18,160 → 18,160 |
| Seal4, growth on | 3 / 3 | 0 → 0 | 3,019.2 → 3,018.4 | ≈0% | 0 → 0 |
| Seal4, growth off | 3 / 3 | 0 → 8,192 | 3,079.0 → 1,755.2 | -43.0% | 18,160 → 18,160 |
| Seal4, higher budget | 1 / 1 | 0 → 0 | 1,492.4 → 1,490.6 | -0.1% | 0 → 0 |
| Seal4, host parking | 3 / 3 | 0 → 0 | 1,492.7 → 1,490.9 | -0.1% | 18,160 → 18,160 |
| Seal4, parking and MTP | 3 / 3 | 0 → 0 | 1,531.9 → 1,534.7 | +0.2% | 18,160 → 18,160 |
| FP8, parking and MTP | 3 / 3 | 0 → 8,192 | 1,469.0 → 868.0 | -40.9% | 18,160 → 18,160 |

| 4080, 6,168 input tokens | Prefill tok/s | TTFT ms | Decode tok/s | Peak MiB |
|---|---:|---:|---:|---:|
| Stock | 15,124.1 | 407.83 | 118.00 | 21,037.5 |
| Limit | 15,093.6 | 408.65 | 118.12 | 21,171.5 |

The two trial counts are for main and the branch respectively. Hits are tokens. Timings are arithmetic means of the individual edit requests. Small changes in the no-hit controls should be treated as noise. The experiment tests one type of edit. It does not measure general task completion or guarantee identical continuations.

With 8 GiB of host parking, all 12 Seal4 exact repeats across the two parking modes and both engines reported `reuse=parked` and 18,160 reused tokens. All 12 edits missed. FP8 plus MTP kept the earlier checkpoint on the branch and reduced edit latency by 40.9%. These are distinct reuse paths.

The RTX 4080 table is a **throughput control**, separate from the A100 edit latency. We used the modified 32 GiB card, CUDA 13.5, native Windows, FP8 KV, a 27,648 MiB placement budget, 8,192 context, no drafter and a 512-token output cap on the public v3.3 long 8K suite. One of the two initial generations in each block stopped at 151 tokens. The remaining measured generations reached 512. Medians across four blocks per build show a 0.82 ms TTFT difference, 0.12 tok/s decode difference and 134 MiB of extra VRAM. The opening stock block took 577 ms, compared with 405–408 ms for its other three. We kept all four. We see no consistent short-request speedup.

Windows validation passed on both builds with identical comparison files. R20 maximum KL was 0.015735 for FP8 and 0.010658 for Seal4. The six focused Windows tests also passed. The CPU, GPU and full-model checks used no public server.

## Why a single output token matters for Seal4

In this case the new [growth helper and request admission](https://github.com/sfumato-ai/seppia/blob/397e7aff410e08659cfe7d29005a45e921172577/src/engine/loop.cpp#L410-L422) map `ceil((18174 + 256) / 16) = 1152` pages of the 2,048-page reservation. A [sealed checkpoint](https://github.com/sfumato-ai/seppia/blob/397e7aff410e08659cfe7d29005a45e921172577/src/engine/kv_pool.cpp#L1159-L1172) needs its own copy of the last [240 tokens](https://github.com/sfumato-ai/seppia/blob/397e7aff410e08659cfe7d29005a45e921172577/include/seppia/kv.h#L58), or 15 pages. FP8 has no such tail. A reservation can [evict a checkpoint before the loop tries to grow](https://github.com/sfumato-ai/seppia/blob/397e7aff410e08659cfe7d29005a45e921172577/src/engine/loop.cpp#L424-L444). Capacity for four recurrent states alone cannot keep their KV tails alive.

| Output limit | Active pages after first request | Free pages | Cached tail pages | States still live with four requested | Exact repeat, main / branch |
|---:|---:|---:|---:|---:|---:|
| 19 | 1,137 | 0 | 15 | 1 | 18,160 / 18,160 |
| 20 | 1,138 | 14 | 0 | 0 | 0 / 0 |

The engine needs KV for `prompt + generated − 1` tokens. At 19, that is 18,192 tokens or 1,137 pages. Adding the tail fits exactly. At 20 the next page displaces the only remaining tail. The earlier 8,192-token checkpoint has already been evicted at either length.

The page counts come from the real engine loop and pool with a CPU test runtime on unmodified production code. The GPU worker independently reproduced the 19 → 20 repeat-hit boundary on both revisions. The isolated CPU probe covers 40 combinations of format, initial mapping, checkpoint count and output limit. This is a separate eviction policy question. The limit patch does not change the grow order, protect old tails or force a full allocation.

## Changes and checks

* [Main `397e7af`](https://github.com/sfumato-ai/seppia/commit/397e7aff410e08659cfe7d29005a45e921172577) and [limit `43c9961`](https://github.com/harryzhou2000/seppia/commit/43c9961a58bf361c8882623419fbab7c84e469ff) were tested at source trees `adaee9a` and `1a38f05`. The Linux builds were made before #483 was squash-merged. We checked the full Git tree IDs against the final commits. Neither includes the [failed-save rollback](https://github.com/sfumato-ai/seppia/pull/484).
* `--checkpoint-slots auto` and omission both fit two in the ordinary single-request case. Explicit `4` and `SEPPIA_CHECKPOINT_SLOTS=4` fit four. Valid CLI values take precedence. Invalid environment values fail during parsing. `0` disabled snapshots. With cache isolation off, a request for four fitted zero with a clamp notice. See `engine: batch pool slots=1 ckpt=4` at startup. The dry-run plan prices a baseline only.
* The caller sets a ceiling of 0–32. Allocation respects the model cap. The first two follow the normal single-request policy. Explicit extras are funded only after allowing for active requests, speculative verification and full KV growth, without counting memory reclaimable from experts. If the host RAM check discards all suffix verification slots, both pre-verification balances are restored. The regression on main alone reported three states where two were affordable. With the fix both auto and an explicit request for four fit two.
* Linux Release and ASan/LSan/UBSan passed 80 CPU tests. TSan passed 80 CPU tests. Each Release and TSan run also passed 42 threaded cases five times. Strict style and performance lint passed. The combined lint wrapper missed nine short-lived profiler fixtures on the busy shared host. All nine passed unchanged in private PID namespaces. SM89 had zero hot spills across 18,140 entries. SM80 had the same 29 hot spills on both builds.
* On the A100 two fresh resident `profile_mem.py` processes per format and build saw zero residual VRAM, orphans or OOMs. Peak VRAM rose from 19,956 to 20,090 MiB for FP8 and 20,014 to 20,162 MiB for Seal4. These are the 6,168-input, 48-output controls. They are separate from the low-budget live edits.
* A100 comparison reports were identical per format. M1 was exact, with top choices matching on 27/27 M1, 24/24 M8 and 96/96 R20 stages. Seal4 passed. FP8 R20 maximum KL was 0.338935 on both, above the 0.15 limit. The validator runs with no active checkpoints. Live hits and the CPU tests exercise the actual reuse path.
* The independent rollback tree `27b3923`, made by merging #484 into `397e7af`, passed both focused Linux tests and 30 consecutive `engine_loop` runs.

## Reproduce

The report check uses standard-library Python 3.11 or newer. For fresh GPU measurements set `SRC` to a clone of the [fork](https://github.com/harryzhou2000/seppia), `OUT` to a new absolute directory and `MODEL` to the first [Unsloth IQ4_XS shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS). The input builder uses the `tokenizers` package and the pinned tokenizer from `models/tokenizer-compat/tokenizer.json`. The measurement JSON lists both model hashes, binary hashes and the hash of the input token arrays.

```bash
python scripts/seppia_limit_report.py --check
mkdir -p "$OUT"
git -C "$SRC" fetch origin codex/explicit-checkpoint-limit
git -C "$SRC" worktree add --detach "$OUT/stock" 397e7aff410e08659cfe7d29005a45e921172577
git -C "$SRC" worktree add --detach "$OUT/limit" 43c9961a58bf361c8882623419fbab7c84e469ff
for arm in stock limit
do
  b="$OUT/$arm/build/proof"
  cmake -S "$OUT/$arm" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=80 -DSEPPIA_BUILD_TESTS=ON
  cmake --build "$b" --target seppia test_engine_loop test_engine_options
  ctest --test-dir "$b" --no-tests=error -R '^(engine_loop|engine_options)$' --output-on-failure
done
python scripts/seppia_checkpoint_slots.py --make-input "$SRC" > "$OUT/edits.json"
```

The scripts start a private authenticated server on Linux loopback, stop it after use and store no credentials. We used CUDA 13.4 and GCC 13. The probe generator emits the base script with the exact settings for each control. It leaves the original probe unchanged.

```bash
export PYTHONPATH="$PWD/scripts"
for variant in original fixed out19 out20 host mtphost
do
  python scripts/seppia_limit_report.py --write-probe "$variant" > "$OUT/$variant.py"
done
run_edit() {
  python "$OUT/$1.py" --model "$MODEL" --binary "$OUT/$2/build/proof/seppia" \
    --kv "$3" --env-slots 4 --budget-mib "$4" --trials "$5" < "$OUT/edits.json"
}
for arm in stock limit
do
  run_edit original "$arm" fp8 16384 2
  run_edit original "$arm" seal4 16384 2
  run_edit fixed "$arm" seal4 16384 1
  run_edit original "$arm" seal4 27648 1
  run_edit out19 "$arm" seal4 16384 1
  run_edit out20 "$arm" seal4 16384 1
  run_edit host "$arm" seal4 27648 1
  run_edit mtphost "$arm" seal4 27648 1
  run_edit mtphost "$arm" fp8 27648 1
done
```

Each `run_edit` starts a fresh worker. Run the first FP8 command twice, and the first Seal4 command once with two trials and once with one. For the fixed mapping run one trial then two on stock, and two then one on the branch. Repeat each host and MTP case with two trials in a second worker. The higher-budget and boundary cases each ran once per build. The environment variable is ignored by main. For the parser controls, run the limit binary without `--env-slots` or append `--slots auto`, `--slots 0`, `--slots 4`, or `--isolation off` with `--env-slots 4`. The results include all arguments.

For the CPU reproduction, use a separate checkout so the proof code never enters either measured binary. Each printed row follows the `page_test.columns` labels in the JSON. To exercise the planner failure on the unpatched engine, transplant only `test_suffix_ram_clamp_preserves_checkpoint_budget` and its call from the limit tree, dropping the final explicit assignment and second call to `check()` so this test exercises stock auto alone.

```bash
git -C "$SRC" worktree add --detach "$OUT/probe" 397e7aff410e08659cfe7d29005a45e921172577
git -C "$OUT/probe" apply "$PWD/scripts/seppia_seal_483.patch"
(
  cd "$OUT/probe"
  cmake --preset cpu-tests
  cmake --build build-cpu --target test_engine_loop
  build-cpu/test_engine_loop | grep '^sealed-probe '
)
```

Use the [previous numerical and memory commands](checkpoint-fixes.md#reproduce) with `stock` and `limit` as the two binaries. Pass `--checkpoint-slots 4` only to the latter. Record a fresh stock reference per format and device, retain nonzero validator exits, and run the two-process profile at `--ctx 32768 --kv-grow on --runs 1 --tokens 48`. On the 4080 use the same recipe with an 8,192-token context, 2,048-token prefill chunks, `--kv-grow on --runs 2 --tokens 512` and FP8 for the throughput blocks. Alternate stock then limit with limit then stock and repeat the pair of blocks once. Windows validation used 16,384 context with the default growth setting. Linux real-worker measurements used loopback on the A100. All 4080 checks ran through the native CLI or non-network tests.

### Integration and profiling fixtures

We also merged each patch separately into [`1036d23` from #485](https://github.com/sfumato-ai/seppia/commit/1036d2311fe2a907dc73c5f5b10622009ee7aac6) for six Linux CPU checks per tree. Those checks used `gpu_memory_plan`, `models_qwen4`, `engine_options`, `engine_loop`, `elastic_vmm_invariants` and `models_kv_pool`. The JSON records each merge tree and patch SHA. GPU measurements stay pinned to #483.

The full premerge lint wrapper missed some short-lived memory and I/O samples on both shared Linux hosts. For example, the limit branch detected 31/40 fault cases on one host and 35/40 on another. Both passed the three clean controls. The [host fixture runner](../../../../scripts/seppia_profile_host_cases.py) imports the original test cases from the checkout. It runs nine short-lived cases in a private PID namespace to shorten `/proc` scans. The other 34 run normally, including every cgroup case. Each of the three original PR heads passed all 43 in this split run. This is a separate check. The combined wrapper still failed.

```bash
runner="$PWD/scripts/seppia_profile_host_cases.py"
(
  cd "$OUT/limit"
  export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  python3 "$runner" normal
  unshare --user --map-current-user --pid --fork --mount-proc python3 "$runner" private
)
```

The normal group includes intentionally memory-limited subprocesses. Use a Linux test account with user systemd scopes and user namespaces available.
