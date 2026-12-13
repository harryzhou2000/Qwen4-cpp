# Seppia fork measurements on the RTX 4080

The [experimental engine branch](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce) starts at [upstream v0.6.4](https://github.com/sfumato-ai/seppia/tree/a0e33c296326dffbea5f23d7e76ab29b635fe69f). Its [BSL 1.1 license](../../../scripts/Seppia-LICENSE.txt) applies. This repository remains the workload and measurement harness. See the [plan](../../plans/2026-12-13-seppia-fork.md), [individual measurements](fork-runs.json), [GPU profiles](fork-profile.csv) and [register audit](fork-resources.csv).

## Migration

The modified 32 GiB GeForce RTX 4080 ran the Unsloth UD-IQ4_XS GGUF, Q4_K expert down, BF16 dense policy, FP8 KV, host Engram and token embeddings, INT8 DFlash2 and seven proposal slots. The first column below uses all 164 HumanEval prompts once with greedy decoding, thinking off, 8,192 context and a 512-token limit. This is nearly deterministic. The pass counts reuse isolated grading only when the generated program hash matches. All four migration runs matched every response hash in their respective [stock](seppia-decode-he.csv) or [tree](branch-phase-he.csv) references.

| Worker | HumanEval | Live TTFT | Live tok/s | Fixed tok/s |
|---|---:|---:|---:|---:|
| Untouched v0.6.4 | 154 | | | |
| Fork, off | 154 | | | |
| TreeConv | 157 | 758 ms | 355.1 | 376.3 |
| FullTree | 157 | 751 ms | 370.0 | 379.4 |

Live rows are single 4,096-token Django generations. They matched the earlier live response hashes, including FullTree's longest repeated substring of 544 characters. Fixed rates average two replays of the same [branch-order continuation](branch-phase-reproduction.md). Each reused 32,790 tokens and processed 8,205 new ones. The first TreeConv replay detected a wide-pass tape mismatch. The test adapter was corrected in [9b48b09](https://github.com/harryzhou2000/seppia/commit/9b48b0956a7638c88d7466d6f7d4e4bc1a301be3). Only trials with matching IDs and bytes are included. Forced replay cannot grade a response.

## GPU acceptance and repair

[The decision experiment](https://github.com/harryzhou2000/seppia/commit/f2cd0536d8bc92743af897cd29b720d1d1e72dbf) holds all 164 FullTree responses and the 157 passes in shadow and device modes. The shadow compared the emitted tokens, stop flags, position, winner, carry and path on all 1,071 eligible rounds out of 1,081 in the live request. The CUDA test checks 5,040 tree topologies, eight possible winners and nine stop configurations.

| FullTree decision | Live TTFT | Live tok/s | Fixed tok/s |
|---|---:|---:|---:|
| Host | 764.7 ms | 370.09 | 376.63 |
| Device | 744.8 ms | 370.27 | 374.96 |

Same binary, same live output, same prefix. These single live runs and two fixed trials per mode show no convincing speedup. Some runs overlapped compilation. Keep host decisions as default. The device path queues the recurrent and KV repair before waiting for the decision-copy event. The CPU still consumes that event and handles suffix lookup, streaming and draft tier selection. Changes to the winner after a terminal stop retain only the rows preceding the final emitted token.

Nsight Systems 2026.5.2 sampled 107 host and 110 device rounds. The median case is an eight-row narrow target. The mean interval from argmax completion to rollback start moved from 100.5 to 83.7 microseconds. Each interval had three graph launches. Two stream waits and one event wait became one stream wait and two event waits. Host API spans include time waiting for GPU work. Node tracing inflates launch costs. Use unprofiled rates above. The [profile table](fork-profile.csv) splits each interval at the end of the selector, first following kernel, end of argmax, beginning of rollback, end of tree commit and end of the next selector. Other columns overlap these phases. Nsight Compute 2026.4.1 measured one eight-thread decision kernel at 2,304 ns and 20 registers per thread. The mean Systems node time was 1.27 microseconds. The target Q6_K kernel took about 680 microseconds, followed by about 13 microseconds of argmax.

## Placement

Three optional copies take 1,582,087,680 bytes for FP8 projection rows, 519,045,120 bytes for GDN panels and 189,480,960 bytes for hyperconnections. The packs are runtime views. The GGUF is unchanged. Each row reports two fixed 32K + 8K replays. Board samples include other allocations and WDDM effects. Small deltas warrant more trials.

| Packs disabled | Mean tok/s | Peak MiB |
|---|---:|---:|
| None | 379.39 | 22,821 |
| FP8 rows | 373.94 | 21,311 |
| GDN | 370.19 | 22,325 |
| Hyperconnections | 374.69 | 22,639 |
| All | 370.96 | 20,633 |

All packs disabled also reproduced 157/164 with all hashes intact. The constrained control uses a 14,848 MiB engine budget, fixed KV and all packs off. The loader reported 90 of 256 expert slots per layer with 16.70 GiB of host expert weights. Some host staging fell back to pageable allocations. A software ceiling on a 32 GiB WDDM device cannot emulate every property of a physical 16 GiB card. At 32K, the 4,096-token live run used 14,819 MiB at peak, had 2,432 ms TTFT and achieved 175.77 tok/s. It matched the resident output byte for byte. The separate 512-token smoke test is excluded from these comparisons.

## Reproduction

Run the public checker without CUDA, weights or private responses.

~~~powershell
python -I -S scripts/fork_results.py
~~~

The checker reconstructs each per-task digest from historical task hashes, verdicts and any listed changes. Graph arrays in the JSON give width, snapshots, sparse mode, hits, captures, fallbacks and invalidations, in order. Process peaks apply to the entire run. Run-level counters include warmup. Each executable digest refers to the binary tested here. Use the recorded source revision for rebuilding.

Prepare the [workloads, tokenizer, local environment and tapes](branch-phase-reproduction.md). Use a separate Seppia clone, a VS 2022 x64 developer shell, Ninja and CUDA 13.5. Build the tagged revision in its own directory. Substitute unique tags for every run and keep GPU workloads sequential.

~~~powershell
$py = '.venv/Scripts/python.exe'
$src = 'C:/src/seppia'
$build = 'C:/build/seppia'
$rev = 'f2cd0536d8bc92743af897cd29b720d1d1e72dbf'
git -C $src switch --detach $rev
cmake -S $src -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
cmake --build $build --target seppia test_qwen4_tree -j 6
ctest --test-dir $build -R '^qwen4_tree$' --output-on-failure
$exe = "$build/seppia.exe"
$env:SEPPIA_TREE_DECISION = 'device'
& $py scripts/fork_bench.py he fulltree fork-newhe $exe --revision $rev
& $py scripts/fork_bench.py live fulltree fork-newlive $exe --revision $rev --depth 32 64 128 256 512
& $py scripts/fork_results.py --collect fork-newhe fork-newlive
~~~

Without tag arguments, `--collect` re-exports the existing tags from private local runs. Keep the historical 536,576-token context for migration. At 512K it limits the follow-up to 4,053 generated tokens. Pass `--ctx 540672` to measure a larger window separately. For the constrained runs set `SEPPIA_TREE_PACK_FP8`, `SEPPIA_TREE_PACK_GDN` and `SEPPIA_TREE_PACK_HC` to 0 and add `--fixed --budget 14848` to live generation. The harness checks the observed peak against 16,384 MiB. Do not reuse those environment variables for the packed controls.

For replay, build a dedicated binary with a test-only header. The private tape contains the actual response. Its digests cannot reconstruct it. Never grade or serve this binary.

~~~powershell
$root = (Get-Location).Path.Replace('\','/')
$header = "$build/replay.h"
@("#define REPLAY_ROOT `"$root/.runtime/prefill/replay/`"", "#include `"$root/scripts/replay_ids.h`"") | Set-Content -Encoding ascii $header
cmake -S $src -B "$build-replay" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON "-DSEPPIA_TREE_REPLAY_HEADER=$header"
cmake --build "$build-replay" --target seppia -j 6
Copy-Item "$build-replay/seppia.exe" "$build-replay/test-replay.exe"
& $py scripts/fork_bench.py replay fulltree fork-newfixed "$build-replay/test-replay.exe" --repeat 2 --revision $rev
~~~

For profiling, run once with `SEPPIA_TREE_DECISION=host` and once with `device`. Provide a fresh output stem for each trial. The capture starts at the follow-up and ends about 1.25 seconds after the first streamed delta. Run the commands from the benchmark repository.

~~~powershell
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx --nvtx-capture='forkbench@*' --capture-range-end=stop --export=sqlite --output=$stem $py -X utf8 scripts/fork_bench.py live fulltree fork-newtrace $exe --trace
python -I -S scripts/fork_profile.py "$hostStem.sqlite" "$deviceStem.sqlite"
ncu --target-processes all --kernel-name-base function --kernel-name "regex:^decide_tree_kernel" --launch-count 1 --metrics gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread --csv --log-file decision-ncu.csv $py -X utf8 scripts/fork_bench.py live fulltree fork-ncu $exe --tokens 64
& $py scripts/tree_resources.py --fork-build $build
~~~
