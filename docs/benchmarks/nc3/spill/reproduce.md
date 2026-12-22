# Reproduce the NC3 spill and drafting campaign

Use PowerShell in the benchmark checkout. All inference ran in native Windows processes with a single CUDA device. No server is required. The CPU grader runs generated Python inside isolated containers. No remote inference or CPU experts are involved.

## Build and input identity

Follow the [base setup](../reproduce.md) for the compiler, Python packages, original Qwen4 tokenizer, pinned task image and prompts. Use a clean work directory for each build. The [published Seppia branch](https://github.com/harryzhou2000/seppia/tree/ae2c572ec430772a61f46f387023e8c77e1b98e3) contains the rebased implementation. These commands reproduce the [current measurements](rebase/README.md). The earlier local build is identified in [the pre-rebase report](README.md). Its outputs differ after the upstream router change.

```powershell
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
git clone --branch codex/nemotronh-nc3 --single-branch https://github.com/harryzhou2000/seppia.git ../seppia-nc3
$engine = (Resolve-Path "../seppia-nc3").Path
git -C $engine checkout --detach ae2c572ec430772a61f46f387023e8c77e1b98e3
$build = Join-Path $engine "build/sm89"
cmake -S $engine -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build $build -j 3 --target seppia test_model_contract_nemotronh test_model_spec_nemotronh test_models_nemotronh test_models_nemotronh_window test_models_dflash2 test_models_qwen4 test_fastpath_contracts test_kernels_mul1 test_kernels_moe_cache test_kernels_nemotronh_mamba test_dflash2_kernels
$exe = Join-Path $build "seppia.exe"
python scripts/download_model.py nc3
python scripts/download_model.py nc3 --verify
python scripts/download_model.py tokenizer
$model = (Resolve-Path "models/nc3/targets/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8").Path
$draft = (Resolve-Path "models/nc3/drafts/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw").Path
$work = Join-Path $PWD.Path ".runtime/nc3-spill"
New-Item -ItemType Directory -Force -Path $work | Out-Null
```

The downloader pins both repositories. Keep all files unchanged for the lifetime of an engine and reverify weights after replacing any file. The first task loader verifies the HumanEval archive, task order and serialized digest. The coding prompt builder checks the SHA-256 values in [pilot.json](../../coding/pilot.json) before inference. The prompt rendering check independently tokenizes the complete chat with the target's Jinja template.

## Main comparison

Run one native process per case or eight-task shard. The last HumanEval shard contains four tasks. This keeps prior request state out of the scored prompts. Use the same executable for every primary arm. A fresh run of the resident target serves as the local reference below. The two 8 GiB trials take substantially longer. To run only the four main modes, omit their two definitions and remove `cap8 cap8-dflash` from each `--full` list. Use this same reference for grades, comparisons, zero-margin replay and the external engine. The historical table used a different local reference. Its checksums are in the [earlier campaign](README.md).

```powershell
$trials = [ordered]@{
    resident = @()
    dflash = @("--draft","dflash2")
    spill = @("--vram-mib","15360","--host-mib","1024")
    combined = @("--vram-mib","15360","--host-mib","1024","--draft","dflash2")
    cap8 = @("--vram-mib","8192","--host-mib","1024")
    "cap8-dflash" = @("--vram-mib","8192","--host-mib","1024","--draft","dflash2")
}
$base = @("--bin",$exe,"--kv","int8","--windows-guard","--resume")
$compare = @("--reference","$work/resident","--output","$work/results")
foreach ($label in $trials.Keys) {
    $extra = $trials[$label]
    $dir = Join-Path $work $label
    foreach ($job in "coding","humaneval") {
        python scripts/nc3_bench.py $job @base --work $dir @extra
        if ($LASTEXITCODE) { throw "Incomplete $job for $label" }
    }
    python scripts/nc3_bench.py grade --work $dir --controls --grade-cache "$work/grades"
    if ($LASTEXITCODE) { throw "Incomplete grading for $label" }
    $compare += @("--arm","$label=$dir")
}
foreach ($suffix in "b","c") {
    foreach ($label in "resident","dflash","spill","combined") {
        $extra = $trials[$label]
        $dir = Join-Path $work "$label-$suffix"
        python scripts/nc3_bench.py coding @base --work $dir @extra --only branch32 branch64
        if ($LASTEXITCODE) { throw "Incomplete repeat $dir" }
        $compare += @("--arm","$label-$suffix=$dir")
    }
}
python scripts/nc3_compare.py @compare --full resident dflash spill combined cap8 cap8-dflash
```

The optional Windows guard polls system commit and available RAM. It stops only its own child if commit falls below 2.5 GiB or available RAM below 1.25 GiB by default. `--start-gib` changes the free commit required to begin. For the tight resident windows the queue retried with `--reserve-gib 1.25` and a lower start threshold. The polling guard is best effort and cannot stop memory usage from changing between samples. See [the Windows allocation probe](wddm.md). Omit `--windows-guard` on Linux. On the test desktop I scheduled cases in available memory windows and retried incomplete attempts. The run scheduler used the same `nc3_bench.run` function, arguments and resumable per-case files as the commands above. `--resume` checks the binary, argument vector, device, input digest and raw output digest. An interrupted request never counts as a finished result.

The grader requires Docker and the pinned `python@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34` image. The run here used a Linux Docker host over SSH. Each new program gets a fresh, unprivileged, networkless container with a read-only file system, 256 MiB and CPU/time limits. Keep the grade cache local and trusted. Two completions share a grade only if the entire extracted test program, including the public tests, hashes to the same value and the image matches. Omit `--grade-cache` to keep separate caches. The controls cover passing, assertion failure, syntax error, runtime exception and timeout.

Use `--only branch32 branch64` on the coding stage for the cached Django subset, or `--only all000` on the HumanEval stage for the first eight tasks. Use `grade --partial` only for interim inspection. Refresh the grade file after finishing more shards. The summary command rejects stale hashes, inconsistent placements, model or KV mismatches, silent draft fallback, missing accepted proposals on neural runs, cache misses on the timed continuation, and incomplete arms named in `--full`. No generated programs or model weights belong in the tracked results.

### Check the 512-token cap

Grade the primary pass first. To rerun all its capped tasks with a 1,536-token allowance, use the same work directories and engine. Each new answer must preserve the entire original 512-token prefix. This produces `extended-grade.json` separately. The original score stays in `humaneval.json`.

```powershell
foreach ($label in "resident","dflash") {
    $extra = $trials[$label]
    python scripts/nc3_bench.py extend-capped @base --work "$work/$label" --grade-cache "$work/grades" @extra
    if ($LASTEXITCODE) { throw "Cap check failed for $label" }
}
```

### Additional configurations

| Test | Changes to the main arguments |
|---|---|
| Literal 16 GiB planner | Replace 15360 with 16384. Check whole-device `vram` separately. |
| Lower placements | Use 11264 or 8192 MiB and retain the 1024 MiB host limit. |
| Full pinned mirror | Omit `--host-mib` while retaining the placement limit. Confirm the logged backing. |
| INT8 draft | Add `--draft-quant int8` to a neural arm. |
| Pinned selectors | Add `--host-codebooks` to a neural arm. |
| Linear suffix or hybrid | Use `--draft suffix` or `--draft hybrid`. |
| Full draft width | Add `--fixed-draft` to DFlash2. This sets the minimum confidence to zero. |

Use a separate directory for each row. Add each directory as `--arm label=path` before `--full`. Only name full, comparable runs in the latter argument. Every scored call uses greedy decoding and a closed thinking block. The native checkpoint test uses the same chunk boundaries for cold and restored calls so that reductions are comparable.

For the placement chart and the single-run draft controls below, reuse `$base`, `$work`, `$trials` and `$compare` from the main comparison. Run this block once before the numerical checks. The first eight entries complete the placement chart. Entries after `mirror16-dflash` are additional draft controls. Each label has its own directory. `cap11` and `cap11-dflash` also include the short coding controls. The full pinned 15 GiB, resident hybrid and resident suffix runs have two extra repetitions per Django prompt.

```powershell
$neural = @("--draft","dflash2")
$q8 = $neural + @("--draft-quant","int8")
$low = @("--vram-mib","11264","--host-mib","1024")
$literal = @("--vram-mib","16384")
$full = @("--vram-mib","15360")
$window = $trials["spill"]
$more = [ordered]@{
    mirror = $full
    "mirror-dflash" = $full + $neural
    cap11 = $low
    "cap11-dflash" = $low + $neural
    cap16 = $literal + @("--host-mib","1024")
    "cap16-dflash" = $literal + @("--host-mib","1024") + $neural
    mirror16 = $literal
    "mirror16-dflash" = $literal + $neural
    "resident-int8" = $q8
    "mirror-int8" = $full + $q8
    "spill-int8" = $window + $q8
    "spill-int8-host" = $window + $q8 + @("--host-codebooks")
    "cap11-int8" = $low + $q8
    "cap8-int8" = $trials["cap8"] + $q8
    fixed7 = $neural + @("--fixed-draft")
    suffix = @("--draft","suffix")
    hybrid = @("--draft","hybrid")
    "spill-hybrid" = $window + @("--draft","hybrid")
    "cap11-hybrid" = $low + @("--draft","hybrid")
    "cap11-suffix" = $low + @("--draft","suffix")
}
foreach ($label in $more.Keys) {
    $extra = $more[$label]
    $cases = @("--only","he","equal","branch32","branch64")
    if ($label -in "cap11","cap11-dflash","hybrid") { $cases = @() }
    if ($label -eq "cap8-int8") { $cases = @("--only","he","equal","branch32") }
    if ($label -eq "mirror-int8") { $cases = @("--only","he","branch32","branch64") }
    $suffixes = @("")
    if ($label -in "mirror","mirror-dflash","hybrid","suffix") { $suffixes += @("-b","-c") }
    foreach ($suffix in $suffixes) {
        if ($suffix) { $cases = @("--only","branch32","branch64") }
        $tag = "$label$suffix"
        python scripts/nc3_bench.py coding @base --work "$work/$tag" @extra @cases
        if ($LASTEXITCODE) { throw "Incomplete $tag" }
        $compare += @("--arm","$tag=$work/$tag")
    }
}
$extra = $more["hybrid"]
python scripts/nc3_bench.py humaneval @base --work "$work/hybrid" @extra
if ($LASTEXITCODE) { throw "Incomplete hybrid HumanEval" }
python scripts/nc3_bench.py grade --work "$work/hybrid" --controls --grade-cache "$work/grades"
if ($LASTEXITCODE) { throw "Incomplete hybrid grades" }
python scripts/nc3_compare.py @compare --full resident dflash spill combined cap8 cap8-dflash hybrid
```

The [router control](rebase/router.md) uses a separate build. Its four optional `old-blas*` labels are excluded from every headline timing and chart. On all the other labels the summary uses the resident target as its token reference. The 1 GiB host limit concerns the compressed expert backing. It leaves other allocations, file mappings and the operating system's file cache outside that limit.

## Numerical and state checks

```powershell
foreach ($label in "resident","spill") {
    $extra = $trials[$label]
    python scripts/nc3_bench.py proof --only int8 --work "$work/$label" --bin $exe --windows-guard @extra
}
& $exe validate $model --ctx 4096 --prefill-chunk 128 --quant kv=int8 --vram-budget 15360mb --spill-mode gpu --moe-host-budget 1024mb --verify-path "$work/resident/he-out.json" --tie-margin 0 --json "$work/verify.json"
python scripts/nc3_compare.py @compare --oracle-report docs/benchmarks/nc3/spill/rebase/ref-int8.json --trace "resident=$work/resident/int8.bin" --trace "spill=$work/spill/int8.bin" --verify "spill=$work/verify.json" --full resident dflash spill combined cap8 cap8-dflash
```

The verifier uses a 54-row [independent target replay](rebase/ref-int8.json) for this build. `--trace` matches the SHA-256 of the complete float32 trace to that replay. If the compiler or device changes the result, run the [numerical reference](../reproduce.md#check-the-logits-independently) on your new trace first, then pass that passing JSON with `--oracle-report`. The default without that flag is the original campaign's reference. The zero-margin replay checks the exact name and token count of every item from the matched resident pilot, including the warmup. The PR pilot contains 657 tokens. The earlier pilot had 650.

The final-page check requests a 4,096-token context. A matching follow-up restores 4,064 prefix tokens after an unrelated turn, appends 16 new input tokens and reaches the last page during generation. The cold control and restored turn must agree in generated IDs and draft statistics.

```powershell
foreach ($label in "resident","dflash","combined") {
    $extra = $trials[$label]
    python scripts/nc3_bench.py near-limit @base --work "$work/$label" @extra
    if ($LASTEXITCODE) { throw "Boundary check failed for $label" }
}
```

For independent draft checks, use a CUDA-enabled Python environment with PyTorch, NumPy and safetensors supporting the `pread` backend. The measured versions were PyTorch 2.14.1+cu130 and safetensors 0.8.0. Run these in a separate shell, after defining the paths above. Run GPU programs one at a time. The independent reference computes its own target taps from the same quantized weights.

```powershell
$oracle = Join-Path $work "oracle"
python scripts/nc3_draft_reference.py prepare --target $model --draft $draft --work $oracle
$env:SEPPIA_MODEL_PATH = $model
$env:SEPPIA_DRAFTER_PATH = $draft
$env:SEPPIA_NC3_ORACLE_TAPS = Join-Path $oracle "taps.bf16"
$env:SEPPIA_VRAM_BUDGET = "9216mb"
$env:SEPPIA_MOE_HOST_BUDGET = "1gb"
$env:SEPPIA_NC3_TEST_DISK = "1"
& "$build/test_model_contract_nemotronh.exe"
foreach ($format in "bf16","int8") {
    foreach ($hostTables in "0","1") {
        $env:SEPPIA_DRAFT_QUANT = $format
        $env:SEPPIA_DFLASH2_HOST_CODEBOOKS = $hostTables
        $stem = Join-Path $oracle "$format-$hostTables"
        & "$build/test_model_spec_nemotronh.exe" *>&1 | Set-Content -Encoding utf8NoBOM "$stem.log"
        if ($LASTEXITCODE) { throw "Speculative L1 failed or skipped" }
        python scripts/nc3_draft_reference.py compare --work $oracle --draft $draft --log "$stem.log" --output "$stem.json"
    }
}
```

PowerShell 7 supports `utf8NoBOM`. To preserve the measured L1 counters when creating the report, add one `--l1 "label=$stem.log"` argument per successful speculative test to `nc3_compare.py`. Each log must contain a single completed test. Compare the free-running greedy draft, top choice with the same predecessor, top-16 support overlap and total-variation distance. The controlled input covers one block. It gives no task-level pass rate. The optional disk test explicitly warms a prefix, discards the live tier, opens a new engine and then changes draft precision. Set `SEPPIA_NC3_TEST_DISK=0` for the shorter host-only check. The default resident path needs neither placement environment variable. For the recorded full graph sweep use BF16, GPU selectors, `SEPPIA_VRAM_BUDGET=8192mb`, `SEPPIA_MOE_HOST_BUDGET=1gb`, `SEPPIA_NC3_TEST_DISK=0` and `SEPPIA_NC3_TEST_GRAPHS=1`. A successful sweep reports `verify_mask=255 rollback_mask=127`. The device-wide free-memory delta includes other first-use costs and can vary if other GPU clients allocate concurrently.

### Match every numerical check in the report

The two-arm trace example is the minimum to check a build. [The published summary](rebase/summary.json) includes six `--trace` and six `--verify` files. Repeat the same `proof --only int8` and `--verify-path` commands for each of `resident`, `spill`, `cap16`, `cap11`, `cap8` and `mirror`. Use the placement flags from the coding blocks and keep the reference fixed at `$work/resident/he-out.json`. The native executable takes `--vram-budget Nmb --spill-mode gpu` for a nonresident placement and `--moe-host-budget 1024mb` for windowed runs. Use a unique output path for every invocation, then append `--trace "label=path"` and `--verify "label=path"` to the final comparison command for each pair.

For the nine `--l1` logs, run `test_model_spec_nemotronh` with the same target, drafter and prepared taps as above. Start each row with a clean process environment. The two budget columns set `SEPPIA_VRAM_BUDGET` and `SEPPIA_MOE_HOST_BUDGET`. A dash leaves the variable unset. Use `SEPPIA_DRAFT_QUANT` and `SEPPIA_DFLASH2_HOST_CODEBOOKS` for the next two columns. Leave disk and graph sweeps off except where specified.

| Label | VRAM | Expert host limit | Draft | Host codebooks | Extra switch |
|---|---|---|---|---:|---|
| resident | — | — | bf16 | 0 | — |
| mirror | 15360mb | — | bf16 | 0 | — |
| spill | 15360mb | 1024mb | bf16 | 0 | — |
| cap16 | 16384mb | 1024mb | bf16 | 0 | — |
| cap11 | 11264mb | 1024mb | bf16 | 0 | — |
| cap8 | 8192mb | 1024mb | bf16 | 0 | `SEPPIA_NC3_TEST_GRAPHS=1` |
| int8 | 11264mb | 1024mb | int8 | 0 | — |
| int8-host | 15360mb | 1024mb | int8 | 1 | — |
| int8-disk | 8192mb | 1024mb | int8 | 1 | `SEPPIA_NC3_TEST_DISK=1` |

These native tests use shorter contexts than the Django measurements. They leave more room for expert slots at a given budget. The graph sweep observed 76 MiB of additional device memory during warmup, inside the 96 MiB allowance, with 48 replays across all verification and rollback widths. For a complete report rerun the comparison once with all trace, replay and L1 arguments together. Include the [old BLAS controls](rebase/router.md#reproduce-the-isolated-control) in `$compare` and the additional `hybrid` label in `--full`.

## Compare graph capacity

The four-entry control is the local correctness commit `728388b`. Build it in a separate worktree with the same compiler flags as the larger-cache run. The immediate cache experiment changed the NC3 cache type and regression test. Later changes also raised the draft graph reserve from 64 to 96 MiB and restricted the public logits buffer to one row. The archived earlier build is not the PR snapshot. For a fresh isolated experiment on the published branch, replace `model::GraphCache<int, std::monostate, 2 * k_verify_rows>` with `model::GraphCache<int>` in `src/models/nemotronh/internal.h` in the control worktree and leave both reserves at their defaults. Use a clean shell for profiling. The following trace deliberately sets a tight **per-process** host pin limit. Both runs can fall back to a pageable startup uploader. The expert window remains pinned. This test measures staging costs and graph lifecycle on the same two prompts. The main coding trials use normal pinning without a profiler.

```powershell
python scripts/nc3_profile.py --prepare "$work/short.json"
$env:SEPPIA_HOST_PIN_LIMIT_MB = "900"
$profileArgs = @("--ctx","4096","--prefill-chunk","128","--quant","kv=int8","--vram-budget","8192mb","--moe-host-budget","800mb","--spill-mode","gpu","--prompts","$work/short.json","--temperature","0","--gen-tokens","96")
$draftArgs = @("--drafter","dflash2","--drafter-path",$draft,"--draft-tokens","7","--quant","draft=int8")
$exe4 = (Resolve-Path "../seppia-four/build/sm89/seppia.exe").Path
foreach ($label in "plain","four","sixteen") {
    $program = if ($label -eq "four") { $exe4 } else { $exe }
    $extra = @()
    if ($label -ne "plain") {
        $env:SEPPIA_DFLASH2_HOST_CODEBOOKS = "1"
        $extra = $draftArgs
    }
    $stem = Join-Path $work $label
    nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --output $stem $program validate $model @profileArgs @extra --json "$stem.json"
    nsys export --type sqlite --output "$stem.sqlite" "$stem.nsys-rep"
}
foreach ($label in "four","sixteen") {
    python scripts/nc3_profile.py --target "$work/plain" --spec "$work/$label" --output "$work/nsight-$label.json"
}
```

The archived plain trace predates the position fix and uses the same target-only path. No checkpoint or drafter runs in that control. The speculative traces isolate the one-line graph capacity change after the fix. The query uses the interval from the end of first-token sampling to the end of last-token sampling on HumanEval/32, following a 48-token warmup on HumanEval/0. It checks identical prompt and output tokens and rejects intervals more than 1% away from the CLI's decode time. Kernel durations include cache fills. Host node durations are shown separately. Device and API times can overlap.

For unprofiled controls use `coding --only he` with `--vram-mib 8192 --host-mib 1024 --draft dflash2`, no explicit pin limit, and default BF16 draft weights. Use four fresh directories in four-entry, sixteen-entry, sixteen-entry, four-entry order. Exclude the first warmup row and compute weighted decode as the sum of generated tokens after the first token in each answer divided by their summed decode durations. For Django use `--only branch32 branch64` and the placement in the results table.

## Sample device memory

The [peak samples](rebase/vram.csv) come from separate reruns of `branch32` using the same process arguments. Sampling includes model load, graph warmup, priming, eviction and the scored follow-up. It is independent of the three runs used for timing. For each of `resident`, `dflash`, `spill` and `combined`, use an empty output directory and start this monitor on the same GPU in a second shell just before the run. Stop it with Ctrl+C after the process exits.

```powershell
nvidia-smi -i 0 --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 50 > gpu.csv
```

In the benchmark shell run the following for each label, changing the label between runs. Check that all prompt and generated token IDs match the unmonitored control before including a run. Use the maximum of the memory column in MiB. The sampling interval is requested, and the actual spacing can be longer. The report stores elapsed time from the first sample to remove local timestamps.

```powershell
$label = "resident"
$extra = $trials[$label]
python scripts/nc3_bench.py coding --bin $exe --kv int8 --windows-guard --only branch32 --work "$work/peak-$label" @extra
```

The other measurement, `vram` in Seppia's [request telemetry](rebase/telemetry.md), is the cached difference between the total and free bytes from `cudaMemGetInfo`. These APIs do not report the same value on the test desktop. Neither is an isolated process memory counter.

## Rebuild the comparison chart

Run the [resident ExLlamaV3 comparison](exllama.md) as well for the external-engine rows. With the repeated resident suffix and hybrid controls the chart has eight rows. The current chart uses the median of three independent processes per prompt and mode, including the 15 GiB placements. The historical chart uses one observation for each of its two lower-memory rows. The renderer checks that repeated trials used the same hit length, and that the compared modes within an engine received the same number of fresh tokens. The two engines have different checkpoint boundaries.

```powershell
python scripts/nc3_chart.py "$work/results/summary.json" "$work/results/coding.svg" --exllama "$work/results/exllama.json"
```

Omit `--exllama` for a Seppia-only chart. To redraw the current chart using only tracked files, run `python scripts/nc3_chart.py docs/benchmarks/nc3/spill/rebase/summary.json docs/benchmarks/nc3/spill/rebase/coding.svg --exllama docs/benchmarks/nc3/spill/rebase/exllama.json`. Remove `rebase/` from each path to draw the original panel.

For the placement chart, run the additional placement configurations first. Use `branch32` instead of `branch64` for the shorter prompt. Both axes keep the same continuation, prefix hit length and fresh input length within a prompt. The renderer checks the engine binary, configured budgets and draft type before drawing any pair.

```powershell
python scripts/nc3_chart.py "$work/results/summary.json" "$work/results/placement.svg" --placement branch64
python scripts/nc3_chart.py docs/benchmarks/nc3/spill/rebase/summary.json docs/benchmarks/nc3/spill/rebase/placement.svg --placement branch64
```
