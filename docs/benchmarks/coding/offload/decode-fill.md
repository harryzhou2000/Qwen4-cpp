# Overlap expert weight transfers during Qwen4 decode

**The benefit depends on how often experts have to cross PCIe.** On an A100 PCIe, overlapping the down-projection transfer with the gate and up projections raised output speed by about 6% with 96 expert slots per layer and about 4.3% with 156. Fully resident throughput was flat. These are single-request results for Unsloth Qwen4-35B-A3B UD-IQ4_XS.

![A100 output rates for the same Django continuations](decode-fill.svg)

[Stock `7eec49b`](https://github.com/sfumato-ai/seppia/commit/7eec49b7902a8841953f99b9d9e1afcd80cd9764) and [split `e9b621e`](https://github.com/harryzhou2000/seppia/commit/e9b621ef37a49b967fd2ac4069eac8f10d61d880) produced the same greedy output hashes in all 12 paired Django trials and all 164 HumanEval tasks. **Both scored 150/164**, below our local 153 target. Sampled replies sometimes differed. We are treating this as an experimental scheduling change.

[Measurements](decode-fill.json) · [Per-request telemetry](decode-fill-perf.txt) · [HumanEval hashes and timing](decode-fill-humaneval.csv) · [Offline verifier and chart](../../../../scripts/seppia_overlap_report.py)

## One request, 32K or 64K cached and another 8K

The [live probe](../../../../scripts/seppia_overlap_live.py) sends real code from the [Django SWE-bench Verified workload](../pilot.json) to a fresh authenticated loopback worker. A one-token prime populates the cache. The next message sequence includes the fixed assistant acknowledgement `OK` and the issue plus source excerpts. The service reports 32,790 or 65,558 cached tokens and **8,205 fresh tokens**. The fixed prompt does not depend on the answer to the prime.

We made two runs per configuration at temperature zero, reversing engine order in the second block. All responses reached 4,096 generated tokens, with the same number of verification rounds and identical SHA-256 over the streamed reasoning and answer text in each pair. These are natural live generations. No output tokens were forced. The matching criterion is equality of the full emitted text plus token count, without a raw token-ID comparison. TTFT includes the request through the first nonempty reasoning or answer chunk. Output rate is `(generated − 1) / (elapsed − TTFT)`. Each column averages the two measurements, with the percentage taken from the unrounded means. Priming time is excluded.

| Placement MiB | Cached prefix | Stock tok/s | Split tok/s | Change | Stock TTFT | Split TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| 10,752 | 32K | 171.07 | 181.33 | +6.00% | 1.651 s | 1.651 s |
| 10,752 | 64K | 167.56 | 177.58 | +5.99% | 1.703 s | 1.722 s |
| 14,848 | 32K | 274.62 | 286.50 | +4.32% | 1.264 s | 1.263 s |
| 14,848 | 64K | 272.94 | 284.59 | +4.27% | 1.328 s | 1.326 s |
| 27,648 | 32K | 373.04 | 372.89 | -0.04% | 0.645 s | 0.645 s |
| 27,648 | 64K | 366.55 | 366.63 | +0.02% | 0.665 s | 0.666 s |

### Public 8K benchmark

| Device | Placement MiB | Stock tok/s, both blocks | Split tok/s, both blocks | Stock → split peak MiB |
|---|---:|---:|---:|---:|
| RTX 4080 | 8,704 | 115.24, 129.09 | 136.76, 136.87 | 10,695.6 → 10,695.6 |
| RTX 4080 | 27,648 | 267.59, 365.80 | 365.74, 365.65 | 21,809.5 → 21,809.5 |
| A100 | 10,752 | 189.35, 189.55 | 201.28, 201.27 | 10,378.5 → 10,378.5 |
| A100 | 14,848 | 326.69, 326.55 | 340.74, 340.79 | 14,410.5 → 14,410.5 |
| A100 | 19,456 | 414.68, 414.70 | 414.52, 414.67 | 19,034.5 → 19,034.5 |
| A100 | 27,648 | 433.43, 433.38 | 434.06, 433.89 | 20,792.5 → 20,792.5 |

### Sampled responses

| Placement MiB | Prefix | Identical responses | Output lengths, stock / split |
|---:|---:|---:|---|
| 10,752 | 32K | 2/2 | 4096 / 4096, 4096 / 4096 |
| 10,752 | 64K | 0/3 | 3154 / 4096, 3154 / 4096, 3154 / 3103 |
| 14,848 | 32K | 2/2 | 4096 / 4096, 4096 / 4096 |
| 14,848 | 64K | 1/2 | 3154 / 3154, 4096 / 4096 |
| 27,648 | 32K | 2/2 | 4096 / 4096, 4096 / 4096 |
| 27,648 | 64K | 1/2 | 3154 / 3154, 4096 / 4096 |

**Reading the public benchmark.** Each process ran the 8K selection of [llm-serving-bench v3.3](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3) twice with 6,168 prompt tokens. The table lists each process mean in launch order within the arm, stock then split for the first block and split then stock for the second. Each measured follow-up generated 512 tokens. All A100 follow-ups reused 6,160 tokens. On the A100 the per-layer cache hit rates were 81.6%, 93.4% and 98.8% at the three offloaded budgets. At 19,456 MiB the 227-slot cache was almost resident. The difference there was under 0.1%.

The native **32 GiB RTX 4080** is a modified card. At 8,704 MiB the worker started with 66 of 256 expert slots per layer, shrank to 64 during KV growth and reported a 64.3% hit rate. It fitted zero checkpoints. Neither binary reused any follow-up tokens in that configuration. The first prompts generated 195 and 512 tokens, and both follow-ups generated 512. The split run was 6.0% faster in the reverse-order block. The first stock launches were slower at both budgets, including the fully resident control where this path is inactive. Both readings are included. The reverse-order resident comparison was 365.80 vs 365.65 tok/s. Do not interpret the cold-start difference as a speedup.

The budgets are software placement inputs, **not physical VRAM ceilings**. At 8,704 MiB the reported Windows peak was 10,696 MiB. A plan with 8,192 MiB could not fit the minimum live expert pool at the selected settings. Windows commit headroom also limited the offloaded runs. The long-context comparisons are from the A100. We did not start HTTP listeners on Windows.

**Sampling and repetition.** The sampled runs use high reasoning effort, seed 42, temperature 1, top-p 0.95, top-k 20, min-p 0 and no penalties, with a 4,096-token limit. We reversed order and repeated the lowest-budget 64K case a third time after the first outputs diverged. Equal lengths did not always mean equal text. Even the fully resident 64K control, where split fill is inactive, changed across repetitions. At 10,752 MiB and 64K the stock answer was stable across all three runs while split produced two different answers, neither matching stock. The cause remains unresolved. These sampled runs are excluded from the matched speed claims. Raw timing includes a slow second-block run immediately after profiling.

At temperature zero, the longest repeated nonoverlapping substring had 705 characters at 32K and 599 at 64K on both builds. The sampled 32K replies repeated 299 characters. Sampled 64K repetition varied with the answer. The comparison uses [the same substring and 512-character window checks](../../../../scripts/hybrid_copies.py) throughout. We did not grade Django solutions.

## What ran on the GPU

Both engines remap the selected expert IDs to the same slots. Stock fills both weight planes before launching the fused S8TC projections. With split fill, the main stream copies gate/up weights, then records a readiness event. The auxiliary stream waits for that event after its existing shared-expert work and copies down weights. The main stream can compute the up projection during this transfer. It waits for the auxiliary completion event immediately before the first down projection, which also joins the shared-expert work.

The branch uses the existing streams, events and kernels. It selects this schedule for 2–8 decode rows on the early shared-expert path with at least 32 MiB of L2, two matching offloaded weight planes, fused S8TC and PDL off. There is no new device arithmetic or workspace. Prefill, the CPU hybrid spill ring, late shared execution, other layouts and fully resident startup keep the previous schedule. An already captured graph can retain its schedule after cache size changes. SM86 was compiled separately. This is not a measured SM86 speed claim.

The following [Nsight Systems analysis](../../../../scripts/seppia_fill_trace.py) uses a separate 96-token run at 10,752 MiB on the A100. It groups kernels by CUDA launch correlation ID, then by the remap at each of 40 layers. The 66 qualifying graph replays contain 2,640 layer visits per build.

| Trace aggregate | Stock | Split |
|---|---:|---:|
| Remap start through down completion, summed across layers | 960.438 ms | 878.358 ms |
| First through last kernel, summed across the 66 replays | 1,349.803 ms | 1,266.527 ms |
| Visits overlapping the second transfer and up projection | 0 | 2,640 |
| Sum of intersections | 0 | 224.850 ms |
| Sum of time inside up kernels | 132.910 ms | 259.205 ms |
| Graph instantiation or device sync calls starting inside measured windows | 0 | 0 |

The critical interval through each routed expert layer fell **8.55%**. The up kernel itself took longer while competing with the copy. Adding overlapping kernel durations would overstate time saved. Split down launches started at least 352 ns after the recorded end of both producers. The raw timestamps also show small negative gaps on some consecutive operations, as low as −352 ns even for adjacent stock kernels on one stream. The trace provides timing evidence. Stream ordering and the output parity tests provide the safety checks. Startup on each build included 19 graph instantiations and 123 device synchronizations outside the measured windows.

In a separate Nsight Compute run, the mean long-scoreboard stall metric on the fill kernels was 93.26% on stock and 97.06% on split. The capture selected 12 kernel launches after skipping 480 matching launches, yielding four stock fills and six split fills. Splitting changes the launch count and therefore which layers a fixed skip covers. These small samples help identify memory waits. They do not compare the same layer or measure end-to-end speed.

## Correctness and limits

* [The CUDA fixture](https://github.com/harryzhou2000/seppia/blob/e9b621ef37a49b967fd2ac4069eac8f10d61d880/tests/l0/kernels_moe_cache.cpp) exercises packed IQ4_XS and Q4_K experts in eager execution and repeated CUDA graphs. Serial and split outputs, routes, cache metadata and both weight planes must agree exactly through hits, duplicate IDs, eviction, fetch scratch, shrink to zero and regrowth. Memcheck, synccheck and racecheck reported zero errors or hazards on both SM80 and SM89.
* With a 14,848 MiB placement and the same stock recording, A100 validation produced identical JSON for each build on FP8 and Seal4. Top-1 agreement was 27/27 on M1, 24/24 on M8 and 96/96 on R20. M1 was exact. Seal4 passed. FP8 R20 maximum KL was **0.339** on both, above the 0.15 threshold. Two fresh A100 processes per build showed zero residual VRAM and no orphan processes.
* HumanEval used one nearly deterministic greedy sample per task, seven DFlash2 draft tokens, thinking disabled and 512 output tokens. All answer and extracted-program hashes agreed. The [per-task file](decode-fill-humaneval.csv) stores hashes, grades, counts and both wall times, with no generated code. Each side had 11 assertion failures, two syntax errors and one exception. Matching stock does not meet the local accuracy target.
* Linux Release, ASan/LSan/UBSan and TSan passed 78 CPU cases. The 40 threaded tests passed five repetitions. A native stock run failed the elastic disk-location assertion once, followed by 20/20 clean repeats and a clean six-test rerun. Split passed the six checks and 20 repeats. Merging locally with [#482](https://github.com/sfumato-ai/seppia/commit/d3b0b7ef2c74431cd6f47f52dca15a840f0c7491) passed `engine_loop`, `engine_options` and `models_qwen4`. The measured commits above remain pinned.
* CUDA 13.4 SM89 full builds reported 0 hot spills among 18,140 kernel entries on each arm. SM80 reported the same 29 existing hot entries on both. CUDA 12.8 focused checks on the two touched objects reported 0/64 per arm and architecture on SM86, SM89 and SM120a. These are offline compilation results. Strict style and perf lint passed. The combined lint wrapper missed seven short-lived profiler self-tests on the busy Linux host. All seven passed unchanged inside a private PID namespace.

## Reproduce

Run from the benchmark repository. The offline check needs only Python 3.11 or later. The unflagged command prints the tables and regenerates the chart. The check reads the committed files without writing them.

```bash
python scripts/seppia_overlap_report.py
python scripts/seppia_overlap_report.py --check
```

Use a clone of [the Seppia fork](https://github.com/harryzhou2000/seppia) in `SRC` and a new output directory `OUT`. Build distinct Release binaries with CUDA 13.4, GCC 13, Ninja and SM80 for Linux or CUDA 13.5, MSVC and SM89 for Windows. The example uses Bash on Linux.

```bash
git -C "$SRC" fetch origin codex/overlap-expert-decode
git -C "$SRC" worktree add --detach "$OUT/stock" 7eec49b7902a8841953f99b9d9e1afcd80cd9764
git -C "$SRC" worktree add --detach "$OUT/split" e9b621ef37a49b967fd2ac4069eac8f10d61d880
for arm in stock split
do
  dir="$OUT/$arm/build/proof"
  cmake -S "$OUT/$arm" -B "$dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=80 -DSEPPIA_BUILD_TESTS=ON
  cmake --build "$dir" --target seppia test_models_qwen4 test_kernels_moe_cache
  ctest --test-dir "$dir" --no-tests=error --output-on-failure -R '^(models_qwen4|kernels_moe_cache)$'
  for tool in memcheck synccheck racecheck
  do
    compute-sanitizer --tool "$tool" --error-exitcode 85 "$dir/test_kernels_moe_cache" --fast
  done
done
```

Set `MODEL` to the first [Unsloth IQ4_XS shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS), `DRAFT` to the DFlash2 directory and `DATA` to the directory containing v3.3 `long.jsonl`. The [measurement file](decode-fill.json) includes the weight hashes. The DFlash2 block size was eight, with INT4 projections and INT8 context on the A100 or FP8 context on the 4080. Resolve the binary and model paths absolutely. The worker uses one GPU, and every invocation of the live script launches a separate authenticated loopback server. Its input builder needs the [Django source, tokenizer and cached task](../../../../scripts/coding_inputs.py) used by the existing coding suite.

```bash
export SEPPIA_PLE_PREFAULT=0 SEPPIA_DFLASH2_SUFFIX=0
BIN="$OUT/stock/build/proof/seppia"
B=10752
python scripts/seppia_overlap_live.py --binary "$BIN" --model "$MODEL" --drafter "$DRAFT" \
  --budget-mib "$B" --depth 32
# Repeat for 64, both binaries, and B=14848 or 27648. Use --sample --seed 42 for sampled rows.
common=(--prefill-chunk 4096 --embed-host --no-vision --kv-host-budget off --kv-disk off
        --ple-io mmap --quant dense=bf16,kv=fp8,draft=int8 --vram-budget "${B}mb"
        --no-qcache --max-batch 1 --spill-mode gpu --kv-grow on
        --drafter dflash2 --drafter-path "$DRAFT" --draft-tokens 7)
bench=("$BIN" bench "$MODEL" --ctx 81920 "${common[@]}" --suite long --bench-dir "$DATA" --lengths 8K)
"${bench[@]}" --runs 2 --tokens 512 --temperature 0 --json "$OUT/block.json"
```

Rebuild the argument arrays after changing `BIN` or `B`. For the near-resident A100 control use `B=19456`. For the smaller Windows test use `B=8704`, `--ctx 8192` and `--prefill-chunk 2048`. The Windows resident control used `B=27648` and the Linux context and chunk sizes. Each block runs stock then split, with the order reversed in the next block. For numerical validation use the [public three-prompt recipe](../semantic-checkpoints/checkpoint-fixes.md#reproduce) with this stock binary, `--vram-budget 14848mb` and `--ctx 16384`. For leak checks wrap the 96-token command below in `python scripts/profile_mem.py --repeat 2 --gpu-index 0 --max-vram-leak-mb 0 --forbid-orphans --forbid-oom --forbid-nonzero --timeout-s 390 --` from the stock Seppia tree.

For the profiler reruns use the same `B=10752` and separate report filenames per arm. The full SQLite traces include local file paths and are excluded. The [trace parser](../../../../scripts/seppia_fill_trace.py) derives the published aggregate fields from fresh reports.

```bash
profile=("${bench[@]}" --runs 1 --tokens 96 --temperature 0)
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node \
  --output "$OUT/run" "${profile[@]}"
nsys export -t sqlite -o "$OUT/run.sqlite" "$OUT/run.nsys-rep"
ncu --target-processes application-only --clock-control none --cache-control all --graph-profiling node \
  --kernel-name-base function --kernel-name 'regex:^(fill_kernel|moe_up_s8tc_persistent_kernel|moe_down_s8tc_persistent_kernel)$' \
  --launch-skip 480 --launch-count 12 --csv \
  --metrics gpu__time_duration.sum,dram__bytes_read.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,sm__warps_active.avg.pct_of_peak_sustained_active \
  "${profile[@]}" > "$OUT/counters.log" 2>&1
python scripts/seppia_fill_trace.py "$OUT/run.sqlite" --ncu "$OUT/counters.log"
```

For HumanEval use a fresh worker for each build with the same `B=10752` common flags and `--ctx 8192`. Export temporary `SEPPIA_API_KEY` and `SEPPIA_ADMIN_API_KEY` values before launching the worker. Use the same worker key for the client. Set `TASKS` to [HumanEval.jsonl.gz](https://github.com/openai/human-eval/blob/master/data/HumanEval.jsonl.gz). The [collector](../../../../scripts/seppia_overlap_grade.py) uses the existing prompt builder, code extractor and [network-disabled, read-only Docker grader](../../../../scripts/he_grade.py). It prints hashes and scores. Identical extracted programs were graded once by hash in the experiment. The reproduction command grades each one afresh.

```bash
"$BIN" serve "$MODEL" "${common[@]}" --ctx 8192 --stats-history 0 --cache-isolation tenant \
  --host 127.0.0.1 --port 18080
# In another shell with the same API key, after the worker is ready
python scripts/seppia_overlap_grade.py --port 18080 --tasks "$TASKS"
```
