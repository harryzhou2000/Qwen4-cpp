# Reproduce the Seppia 0.8.3 measurements

These commands use PowerShell 7 from the benchmark repository root. Use the [Python setup and pinned inputs](../../../reproduce.md) and a Windows developer shell with Ninja. The RTX 4080 had 32 GiB. The resident cases exceed stock 16 GiB capacity. Run one process at a time. For a quick check, start with the two `coding` commands below.

## Build and verify the inputs

```powershell
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
git clone --branch codex/nemotronh-nc3 --single-branch https://github.com/harryzhou2000/seppia.git ../seppia-nc3
$engine = (Resolve-Path ../seppia-nc3).Path
git -C $engine checkout --detach 340eea7deaa81da63315c00b943b6ae177df3a52
$build = Join-Path $engine "build/sm89"
cmake -S $engine -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build $build -j 3 --target seppia test_model_contract_nemotronh test_model_spec_nemotronh
$exe = Join-Path $build "seppia.exe"
python scripts/download_model.py nc3
python scripts/download_model.py nc3 --verify
python scripts/download_model.py tokenizer
$model = (Resolve-Path "models/nc3/targets/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8").Path
$draft = (Resolve-Path "models/nc3/drafts/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw").Path
$work = Join-Path $PWD.Path ".runtime/nc3-083"
$raw = Join-Path $work "results"
$base = @("--bin",$exe,"--kv","int8","--windows-guard","--resume")
$df = @("--draft","dflash2")
$window = @("--vram-mib","15360","--host-mib","1024")
python scripts/nc3_bench.py coding @base --work "$work/resident" --only he branch32
python scripts/nc3_bench.py coding @base --work "$work/combined" @window @df --only he branch32
```

Use an empty work directory for each build. The recorded executable SHA-256 is in [summary.json](summary.json). A rebuilt Windows executable may have a different digest. The harness rejects mixed executables across the complete runs and checks prompt and output hashes before scoring. The local launcher reordered jobs as Windows commit became available and retried interrupted processes. The order below gives the same inputs and settings. The built-in guard waits for available commit. The native L1 checks below run outside that guard.

## Matched trials

The main trials include a short pilot and both Django prompts, except for the single 8 GiB INT8 draft control. The six complete runs add the remaining coding controls and 164 HumanEval tasks each. The first eight configurations use three fresh processes per Django prompt. Each repeat has a separate directory. The last two controls vary the draft placement budget and run only the Django prompts. Grade with the [isolated Docker runner](../../../reproduce.md). The grade cache is optional. It keys results by the entire program and pinned image.

```powershell
$repeat = @("resident","dflash","suffix","hybrid","spill","combined","mirror","mirror-dflash")
$full = @("resident","dflash","hybrid","spill","combined","cap11-dflash")
$copy = @("--vram-mib","15360")
$literal = @("--vram-mib","16384")
$trials = [ordered]@{
    resident = @()
    dflash = $df
    suffix = @("--draft","suffix")
    hybrid = @("--draft","hybrid")
    spill = $window
    combined = $window + $df
    mirror = $copy
    "mirror-dflash" = $copy + $df
    cap16 = $literal + @("--host-mib","1024")
    "cap16-dflash" = $literal + @("--host-mib","1024") + $df
    mirror16 = $literal
    "mirror16-dflash" = $literal + $df
    cap11 = @("--vram-mib","11264","--host-mib","1024")
    cap8 = @("--vram-mib","8192","--host-mib","1024")
    "resident-int8" = $df + @("--draft-quant","int8")
    fixed7 = $df + @("--fixed-draft")
}
$trials["cap11-dflash"] = $trials.cap11 + $df
$trials["cap8-dflash"] = $trials.cap8 + $df
$trials["cap8-int8"] = $trials.cap8 + $df + @("--draft-quant","int8")
$compare = @("--reference","$work/resident","--output",$raw)
foreach ($label in $trials.Keys) {
    $dir = Join-Path $work $label
    $extra = $trials[$label]
    $select = @("--only","he","branch32","branch64")
    if ($label -in $full) { $select = @() }
    if ($label -eq "cap8-int8") { $select = @("--only","he") }
    python scripts/nc3_bench.py coding @base --work $dir @extra @select
    if ($label -in $full) {
        python scripts/nc3_bench.py humaneval @base --work $dir @extra
        python scripts/nc3_bench.py grade --work $dir --controls --grade-cache "$work/grades"
    }
    $compare += @("--arm","$label=$dir")
}
foreach ($tag in "b","c") {
    foreach ($label in $repeat) {
        $dir = Join-Path $work "$label-$tag"
        $extra = $trials[$label]
        python scripts/nc3_bench.py coding @base --work $dir @extra --only branch32 branch64
        $compare += @("--arm","$label-$tag=$dir")
    }
}
foreach ($label in "reserve-copy","reserve-window") {
    $dir = Join-Path $work $label
    $extra = @("--vram-mib","16128") + $df
    if ($label -eq "reserve-window") { $extra += @("--host-mib","1024") }
    python scripts/nc3_bench.py coding @base --work $dir @extra --only branch32 branch64
    $compare += @("--arm","$label=$dir")
}
foreach ($label in "resident","dflash","combined") {
    $extra = $trials[$label]
    python scripts/nc3_bench.py near-limit @base --work "$work/$label" @extra
}
```

The two 15 GiB backing choices have the same GPU placement. `mirror` allows the full pinned host copy. `spill` limits the reusable pinned buffer to 1 GiB and reads from the mapped files. Check `expert_backing`, `pinned_expert_bytes` and `gpu_expert_slots` in [placement.csv](placement.csv). Leave `SEPPIA_DFLASH2_HOST_CODEBOOKS` unset during timings. The 8 GiB host selector test below is a separate native check.

The [planner check](planner.json) changes just the placement budget. The middle plan offsets Seppia 0.8.3's additional 768 MiB reserve for speculative decoding with spill. Sum `primary_vram_slots` over `expert_layers` and count layers with fewer than 128 slots. Mapped backing has zero `ram_slots` in the file tier. Its pinned staging allocation is listed separately as `expert_window_bytes`.

```powershell
foreach ($mb in 15360,16128,16384) {
    & $exe plan $model --ctx 81920 --prefill-chunk 1024 --quant kv=int8 --checkpoint-slots 4 --cache-isolation tenant --kv-disk off --drafter dflash2 --draft-tokens 7 --drafter-path $draft --spill-mode gpu --vram-budget "${mb}mb" --moe-host-budget 1024mb --json
}
```

## Numerical checks and checkpoint restoration

These controls need a quiet GPU. Compare the graph and eager traces at the same KV precision. The [independent INT8 reference](../ref-int8.json) is tied to the SHA-256 of the complete trace. Reuse it only when the file matches. If a different build changes the digest, [rerun the independent comparison](../../../reproduce.md#check-the-logits-independently) and supply the new validated JSON. The replay reference includes the warmup and three HumanEval answers.

```powershell
$oracle = "docs/benchmarks/nc3/spill/rebase/ref-int8.json"
$compare += @("--oracle-report",$oracle)
foreach ($label in "resident","spill","cap16","mirror") {
    $extra = $trials[$label]
    $dir = Join-Path $work $label
    python scripts/nc3_bench.py proof --bin $exe --windows-guard --work $dir @extra --only int8
    $flags = @()
    if ($label -ne "resident") {
        $flags = @("--vram-budget",($extra[1] + "mb"),"--spill-mode","gpu")
        if ($label -ne "mirror") { $flags += @("--moe-host-budget","1024mb") }
    }
    & $exe validate $model --ctx 4096 --prefill-chunk 128 --quant kv=int8 @flags --verify-path "$work/resident/he-out.json" --tie-margin 0 --json "$dir/verify.json"
    $compare += @("--trace","$label=$dir/int8.bin","--verify","$label=$dir/verify.json")
}
python scripts/nc3_bench.py proof --bin $exe --windows-guard --work "$work/resident" --only proof
& $exe validate $model --ctx 4096 --prefill-chunk 128 --quant kv=int8 --no-cuda-graphs --compare-logits "$work/resident/int8.bin" --json "$work/eager-int8.json"
& $exe validate $model --ctx 4096 --prefill-chunk 128 --quant kv=bf16 --no-cuda-graphs --compare-logits "$work/resident/proof.bin" --json "$work/eager-bf16.json"
```

The native speculative test exercises zero, partial and full acceptance, the target-only startup warmup, disjoint parked metadata, fragmented transfers, corrupt metadata and a sibling after an interruption. The graph control asks for every supported width. The disk control reopens the same store before decoding. The oracle requires the [PyTorch reference environment](../../reproduce.md#numerical-and-state-checks).

```powershell
$tapDir = Join-Path $work "oracle"
python scripts/nc3_draft_reference.py prepare --target $model --draft $draft --work $tapDir
$keys = @("MODEL_PATH","DRAFTER_PATH","NC3_ORACLE_TAPS","VRAM_BUDGET","MOE_HOST_BUDGET","NC3_TEST_GRAPHS","NC3_TEST_DISK","DRAFT_QUANT","DFLASH2_HOST_CODEBOOKS")
$saved = @{}
foreach ($key in $keys) { $saved[$key] = [Environment]::GetEnvironmentVariable("SEPPIA_$key") }
try {
    $env:SEPPIA_MODEL_PATH = $model
    $env:SEPPIA_DRAFTER_PATH = $draft
    $env:SEPPIA_NC3_ORACLE_TAPS = Join-Path $tapDir "taps.bf16"
    $cases = [ordered]@{
        resident = @($null,$null)
        spill = @("15360mb","1024mb")
        mirror = @("15360mb",$null)
        cap16 = @("16384mb","1024mb")
        cap8 = @("8192mb","1024mb")
        "int8-disk" = @("8192mb","1024mb")
    }
    foreach ($label in $cases.Keys) {
        $env:SEPPIA_VRAM_BUDGET = $cases[$label][0]
        $env:SEPPIA_MOE_HOST_BUDGET = $cases[$label][1]
        $env:SEPPIA_NC3_TEST_GRAPHS = [int]($label -eq "cap8")
        $env:SEPPIA_NC3_TEST_DISK = [int]($label -eq "int8-disk")
        $env:SEPPIA_DRAFT_QUANT = if ($label -eq "int8-disk") { "int8" } else { "bf16" }
        $env:SEPPIA_DFLASH2_HOST_CODEBOOKS = [int]($label -eq "int8-disk")
        if ($label -in "resident","spill") { & "$build/test_model_contract_nemotronh.exe" }
        & "$build/test_model_spec_nemotronh.exe" *>&1 | Set-Content -Encoding utf8NoBOM "$work/$label-spec.log"
        if ($LASTEXITCODE) { throw "Speculative check failed or skipped for $label" }
    }
} finally {
    foreach ($key in $keys) {
        [Environment]::SetEnvironmentVariable("SEPPIA_$key", $saved[$key])
    }
}
foreach ($label in "resident","spill","mirror","cap16","cap8","int8-disk") {
    $compare += @("--l1","$label=$work/$label-spec.log")
}
python scripts/nc3_compare.py @compare --full @full
foreach ($label in "resident","int8-disk") {
    python scripts/nc3_draft_reference.py compare --work $tapDir --draft $draft --log "$work/$label-spec.log" --output "$work/$label-draft.json"
}
```

## Rematch the resident comparison

Follow [the ExLlamaV3 procedure](../../exllama.md#reproduction-on-windows) with `$ref = "$work/resident"`. The measurements here reuse the earlier three launches per Django prompt and a single HumanEval pass for each policy. The collector rechecked those saved launches against the new reference, including prompt IDs, cache counters and scoring. Both [timing](../exllama-coding.csv) and [task](../exllama-tasks.csv) CSV files were byte-identical after rechecking. Only `reference_binary` changed in [exllama.json](exllama.json). To repeat the check with the same directory layout, run the following after obtaining the six external folders.

```powershell
$ex = Join-Path $work "exllama"
python scripts/nc3_exllama_report.py --reference "$work/resident" --plain "$ex/plain" --dflash "$ex/dflash" --repeat "$ex/plain-2" "$ex/dflash-2" --repeat "$ex/plain-3" "$ex/dflash-3" --output "$raw" --humaneval --grade-cache "$work/grades"
```

## Regenerate the figures

The charts can also be regenerated directly from the [published summary](summary.json). No GPU or weights are required for this step.

```powershell
$raw = "docs/benchmarks/nc3/spill/rebase/final"
python scripts/nc3_chart.py "$raw/summary.json" "$raw/coding.svg" --exllama "$raw/exllama.json"
python scripts/nc3_chart.py "$raw/summary.json" "$raw/placement.svg" --placement branch64 --observed-counts
```

The placement chart prints the number of observations for each policy. Its `--observed-counts` mode allows different repeat counts and still rejects missing intermediate runs or unmatched outputs. For a new run, leave `$raw` pointing at the new results directory. Omit the `--exllama` option if you ran Seppia alone.

Use [the memory sampling procedure](../../reproduce.md#sample-device-memory) to record a separate `branch32` launch for each policy listed in the [Windows device memory table](validation.md#windows-device-memory). Use the corresponding flags in `$trials` above. For each sample series, store the trial name, elapsed milliseconds from the first sample and the reported MiB. Include a series only after confirming that the timed and monitored runs match on prompt and response IDs, draft rounds and acceptance counts.

[Linux instructions](sm86/README.md#reproduce) cover the A5000, serving controls and the cold replay check.
