# Reproduce the Seppia coding decode study

[Results](fork-coding.md) · [All trials](fork-runs.json) · [Grouped measurements](fork-coding.csv) · [Engine fork](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-hybrid)

## Check the published results offline

Run these commands from the benchmark root with Python 3.10 or later. The first two use only the standard library. The third prints the zero-sum layer offsets from the published cost curves. No model, private completion, profiler or GPU is required.

~~~powershell
python -S scripts/fork_results.py
python -X utf8 -S scripts/fork_coding.py --check
python -S scripts/route_cache.py --costs docs/benchmarks/coding/fork-coding-costs.csv
~~~

Omit `--check` to regenerate [the grouped timings](fork-coding.csv), [the HumanEval comparison](fork-coding-accuracy.csv), [the four decode panels](fork-coding.svg), [the context sweep](fork-coding-depth.svg) and [the prefill comparison](fork-coding-prefill.svg). Each timing row names its input tags and any HumanEval runs with the same configuration. The offline verifier reconstructs HumanEval digests from the reference and the recorded changes. It checks model settings, budget, prefix reuse and the replay ID hashes against the published fingerprints. The main panels also require matching live hashes, speculative work and HumanEval digest for the fork and the corresponding upstream plain control. The GPU profiles have separate consistency checks. Raw traces, generated text and test programs stay local.

## Prepare the measurements

Use a native Windows x64 developer shell with VS 2022, Ninja and CUDA 13.5. The test target is SM89. Follow the [model and workload setup](branch-match-reproduction.md#prepare-the-runs), [HumanEval setup](fork.md#reproduction) and [64K recording procedure](fork-decode.md#reproduce-the-experiment). The frozen continuations are `path.ids` at 32K and `main64.ids`, `guard64.ids` and `tree64.ids` at 64K. Capture each once with its originating binary. The runner checks both text and ID digests. Rebuilding the inputs is necessary only to rerun inference. A fresh live generation may diverge on another driver or build even when greedy.

See [scripts/fork_results.py](../../../scripts/fork_results.py) for full revision IDs. Keep the normal executable for live output and HumanEval. Build the separate [replay adapter](../../../scripts/main_replay.py) at the same revision to time a frozen continuation. It passes up to eight forced target choices to each regular tree verification, compares proposals to those tokens and updates state with the chosen path. Wide verification uses the same tape. The ordinary target forward and drafter still run. Never use a replay executable to grade or serve.

Here is a clean build example. Use an unused directory for `$bins`. Repeat the loop with any additional revisions named by the run manifest. Archive exports leave the serving checkout untouched.

~~~powershell
$py = (Resolve-Path .venv/Scripts/python.exe).Path
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$bins = 'C:/bench/qwen4-builds'
$src = "$bins/source"
New-Item -ItemType Directory -Path $bins | Out-Null
git clone --no-checkout --branch codex/qwen4-hybrid https://github.com/harryzhou2000/seppia.git $src
$up = '80587d00cd27459cfc9cb71cd83437133e5ad1a9'
$stage = '9735fc3399b08ebd36b49f12c5133bc64014c5ab'
$coding = '5667d3a80ce695b3bda644287503c928add8a24b'
$pipeline = '207135ddba83101967d364be9e6698c5b7a94ea4'
function Build-SeppiaBenchmark([string]$tree, [string]$binary) {
    $build = "$tree/build/sm89"
    cmake -S $tree -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
    if ($LASTEXITCODE) { throw 'Configuration failed' }
    cmake --build $build --target seppia -j 6
    if ($LASTEXITCODE) { throw 'Build failed' }
    Copy-Item -LiteralPath "$build/seppia.exe" -Destination $binary
}
foreach ($rev in $up, $coding, $stage, $pipeline) {
    $dir = "$bins/$rev"
    New-Item -ItemType Directory -Path $dir | Out-Null
    git -C $src archive --format=zip --output="$dir/source.zip" $rev
    if ($LASTEXITCODE) { throw 'Export failed' }
    Expand-Archive -LiteralPath "$dir/source.zip" -DestinationPath "$dir/normal"
    Build-SeppiaBenchmark "$dir/normal" "$dir/seppia.exe"
    & $py -S scripts/main_replay.py $src "$dir/replay" --revision $rev
    if ($LASTEXITCODE) { throw 'Replay export failed' }
    Build-SeppiaBenchmark "$dir/replay" "$dir/test-replay.exe"
}
~~~

The [repeat driver](../../../scripts/repeat_fork.py) clears inherited Seppia overrides, restores recorded options and prints commands by default. Add `--execute` to run. Use a fresh suffix for each repetition and run only one server at a time. All replay builds use the same local request and response files. Do not compile while a large model occupies Windows commit space.

~~~powershell
$tags = & $py -X utf8 -S scripts/fork_coding.py --panel
& $py scripts/repeat_fork.py $bins @tags --suffix inspect
& $py scripts/repeat_fork.py $bins fork-cd-upc1 fork-cd-swzpc1 fork-cd-swzmc1 fork-cd-umc1 --suffix sample --execute
& $py scripts/repeat_fork.py $bins fork-cd-edz8le1 fork-cd-peq8le1 fork-cd-peq8he --suffix prefill --execute
~~~

The published tags retain the source and executable hashes from this system. A new build can have a different executable digest. The repeat driver verifies the revision and run settings, reports any change in responses or speculative work and refuses an accidental overwrite. The experimental harness saves a below-gate HumanEval result and returns status 3. The threshold for this study is 154/164. The earlier 157/164 controls retain their own threshold.

`--panel` chooses one process per configuration and workload from the main comparison. `--tags` lists every recorded trial, including intermediate builds and unsuccessful experiments. Repeating all of those needs the other revisions from the manifest. The 2,176, 4,224 and 8,320 token alignment trials used `47f6136253f87a5e463ee38f965a95c3a8c4f175`. For the newer upstream check, fetch the `main` branch of `https://github.com/sfumato-ai/seppia.git` into the source clone and add `21a81fd80afcd753911ef3d6288c83e8aa9ed01f` to the build loop.

The [resident control](fork-coding-paired.csv) uses the newer upstream build and the same `207135d` binaries with the three resident switches off and on. The `--blocks` option prints all 27 launch tags in their original order. Each of three blocks rotates which executable runs first for each workload. A live process supplies both depths. The two matched workloads use a separate process each. The paired percentages divide the measured rates within each group of three. The [grouped timings](fork-coding.csv) also include trials outside the balanced comparison.

~~~powershell
$order = & $py -X utf8 -S scripts/fork_coding.py --blocks
& $py scripts/repeat_fork.py $bins @order --suffix rotate --execute
~~~

The [engine instructions](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-hybrid/docs/QWEN4_CODING.md) show the serving options. For the long-context controls use the same fresh server for 128K, 256K and 512K, with a new cold prime before each extension. The server logs and the client must agree on `cached`, prompt length and generated tokens. The harness checks speculation and weight formats, and rejects a measured peak above 16,384 MiB for a budgeted run. Do not assume the 14,848 MiB placement parameter alone enforces that ceiling on a larger card.

The higher-placement trials use `--vram-budget 15498mb` in their own groups. Before launching each of these runs we checked that idle board usage was at most 745 MiB. They used fixed allocation or the fork's bounded growth. Larger prefill chunks need additional scratch space. Do not combine the higher placement input with 8K batches on the strength of the 4K measurements.

For bounded KV growth each `cache_maps` entry is `[mapped context, mean slots, KV bytes, combined bytes]`. `cache_index` identifies the entry at the end of the request. The initial combined page total is `cache_limit`. The validator checks each mapping against it, including the slot floor in the lowest-capacity layer. This total omits other tensors, scratch space and the driver. The board peak is sampled separately with a requested interval of 100 ms for Django and 500 ms for HumanEval. Brief spikes between samples may be missed.

## Expert placement

A dedicated diagnostic can capture the 40 × 8 × 8 routed expert IDs per round. Only this diagnostic synchronizes after each tree verification to record routing decisions. Use a clean shell without experiment overrides and save the two traces separately. The first 256 rounds of the 32K recording determine the capacity shifts. The simulation uses NumPy. It never feeds recorded IDs into an engine's cache policy.

~~~powershell
$root = 'C:/bench/qwen4-traces'
New-Item -ItemType Directory -Path $root | Out-Null
$env:SEPPIA_KV_HOST_BUDGET = 'off'
$rev = '2825a5dadfe66456c19e116374821082dec681b3'
& $py -S scripts/main_replay.py $src "$root/router" --revision $rev --record-routes
Build-SeppiaBenchmark "$root/router" "$root/routes-replay.exe"
foreach ($tape in 'path','main64') {
    & $py scripts/fork_bench.py replay off "route-$tape" "$root/routes-replay.exe" --revision $rev --tape $tape
    if ($LASTEXITCODE) { throw 'Routing capture failed' }
    Move-Item -LiteralPath .runtime/prefill/replay/routes.bin -Destination "$root/$tape.bin"
}
& $py scripts/route_cache.py --calibrate "$root/path.bin" --write-costs "$root/costs.csv" --slots 90 --slots 161 --csv "$root/routes.csv" "$root/path.bin" "$root/main64.bin"
~~~

Compare the two files to [costs](fork-coding-costs.csv) and [simulated misses](fork-coding-routes.csv). The simulation seeds slots with consecutive expert IDs and omits warmup and prefill. Only the two offline minimum columns look ahead. They use Belady's algorithm on the recorded traces to bound possible savings. To check the causal simulation against the actual GPU cache, use a different isolated binary that snapshots the existing hit and miss counters after the first token and again at the end. These diagnostics discard throughput. The resulting [counter table](fork-coding-cache.csv) gives the requested weight bytes from the two plane strides. It is not a hardware PCIe traffic counter.

~~~powershell
& $py -S scripts/main_replay.py $src "$root/counters" --revision $stage --cache-report
Build-SeppiaBenchmark "$root/counters" "$root/count-replay.exe"
& $py scripts/fork_coding_profile.py "$root" --cache-report --capture "$root/count-replay.exe" --revision $stage --suffix local
~~~

## Nsight Systems

Build ordinary executables at the revisions below and put `nsys` on PATH. The [profile script](../../../scripts/fork_coding_profile.py) invokes the live 32K client with NVTX capture. Set a new suffix and use a fresh trace folder for each recapture. Omitting `--capture` and `--revision` parses existing SQLite exports. These commands regenerate the source CSVs in this repository. Preserve the originals when comparing across machines.

~~~powershell
$env:PATH = "C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.2/target-windows-x64;" + $env:PATH
nsys --version
$early = 'cab10f3c51f9bf798a5bab59e288fe82819e99aa'
$dense = 'ffeb18acf78f3b1dcbdae3111d93e1bb7e336859'
$io = '3a4c717d128870df3ff6c9ab00325eff288febfe'
& $py scripts/fork_coding_profile.py $root --capture "$bins/$early/seppia.exe" --revision $early --suffix local
& $py scripts/fork_coding_profile.py $root --steady --capture "$bins/$dense/seppia.exe" --revision $dense --suffix local
& $py scripts/fork_coding_profile.py $root --steady --graph --capture "$bins/$io/seppia.exe" --revision $io --suffix local
& $py scripts/fork_coding_profile.py $root --staging --capture "$bins/$stage/seppia.exe" --revision $stage --suffix local
& $py scripts/fork_coding_profile.py $root --prefill --capture "$bins/$pipeline/seppia.exe" --revision $pipeline --suffix local
~~~

The [early trace](fork-coding-profile.csv) uses 512 tokens and variable windows. The later [node traces](fork-coding-steady.csv), [graph traces](fork-coding-graphs.csv) and [staged route traces](fork-coding-staging.csv) use 4,096 live tokens. Capture starts at streamed chunk 448, marks decode at 700 and stops at 824. The parser aligns 90 rounds using commit lengths from device copies of five layers × 2,048 BF16 taps per token. It checks the whole live text hash and the matching sequence of commit lengths. Same-stream kernels are ordered even when CUPTI timestamps overlap by a fraction of a microsecond. Node tracing perturbs graph launch timing. Use graph traces for host gaps and unprofiled runs for speed.

The [prefill traces](fork-coding-prefill.csv) use a separate 512-token request on the same 32K prefix. The NVTX range starts before the extension and the first streamed token marks the cut. The script groups GPU work between each layer's `split_tiles_kernel` and `combine_vec_top8_kernel`. It reads batch sizes from the combine grid and checks that all 40 layers see the same count. It verifies that each copy finishes before its consumer and that both alternating buffers are safe to reuse. The concurrency column is the intersection of the transfer and grouped GEMM intervals. The split-to-combine sum covers the routed part of the MoE. Use the live client data for end-to-end TTFT.

The staging command also groups the [3,600 paired layer intervals per budget](fork-coding-fill.csv) by observed fill time. Join on round and layer before computing per-pair time differences. The mean differences, weighted by group size, must reproduce the round-level change in the time from remap through down projection. See [the kernel analysis](fork-coding-kernels.md) for interpretation.

## Kernel resources and counters

For the compiler audit set `$env:NVCC_APPEND_FLAGS = '-Xptxas=-v'` before a clean Release build at `$stage`. Retain the complete build log as `$root/build.log` and put `cuobjdump` on PATH. A single clean log for this revision covers the dense, cache and down objects. With incremental builds supply the log that actually compiled each object. The local audit uses the unchanged dense object from `$dense` and cache and down objects from `$stage`.

~~~powershell
$build = "$bins/$stage/normal/build/sm89"
& $py -S scripts/fork_coding_profile.py --build $build --ptxas "$root/build.log" --down-ptxas "$root/build.log"
~~~

For Nsight Compute, build `test_kernels_dense_gemv` at `$dense` and enable access to GPU counters. These are controlled GPU tests at the indicated shapes. Other shapes or compiler versions may need different mangled-name filters. The parser checks each launch's dimensions and specialization. The measurements leave normal clock management active.

~~~powershell
$build = "$bins/$dense/normal/build/sm89"
cmake --build $build --target test_kernels_dense_gemv -j 6
$metrics = 'gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct'
ncu --target-processes all --clock-control none --kernel-name-base mangled --kernel-name 'regex:s8tc_gemv_16r_sk_kernel.*ELb0ELi[1-9][0-9]+EEEv' --launch-count 4 --metrics $metrics --csv --log-file "$root/dense.csv" "$build/test_kernels_dense_gemv.exe"
ncu --target-processes all --clock-control none --kernel-name-base mangled --kernel-name 'regex:s8tc_.*EvictE0ELb1EEEvPKhPKiPK6float2' --launch-count 2 --metrics $metrics --csv --log-file "$root/hc.csv" "$build/test_kernels_dense_gemv.exe"
& $py -S scripts/fork_coding_profile.py --ncu "$root/dense.csv" --ncu-hc "$root/hc.csv"
~~~
