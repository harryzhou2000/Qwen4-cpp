# Reproduce the Qwen4 expert offload comparison

[Results](README.md) · [Trial manifest](runs.json) · [Server telemetry](perf.txt) · [Plan](../../../plans/2026-12-15-seppia-upstream.md)

## Verify the published results

Use Python 3.10 or later at the root of this repository with assertions enabled. The offline command only needs the standard library.

~~~powershell
python -X utf8 -S scripts/offload_report.py --check
~~~

The [report generator](../../../../scripts/offload_report.py) checks engine revisions, paired settings, cache placement, exact input and continuation lengths, replay hashes, graph and prefix reuse, the recorded peak versus each software target, logit comparisons, prompt hashes and verdict consistency. It also recomputes the driver's short, code and agent decode aggregates from the rounded individual rates and verifies median follow-up TTFT. The public driver only saves summaries of the long trials. The checker regenerates the CSVs, chart and telemetry extract in a temporary directory and compares them with Git. Omit `--check` to rewrite those files. Each manifest record contains the source and binary digests, configuration, sanitized measurements and hashes of the original server log and GPU samples. Rebuilding on another system can change the binary digest. The raw prompts, responses, grading programs, binaries, weights and full logs stay local.

The check covers both revision pairs independently. Pass `--out docs/benchmarks/coding/offload/submission` to select only the [PR measurements](submission/README.md), including when regenerating the tables. The report rejects mixed input and will not collect one pair into the other pair's published directory.

## Select a revision pair

The [build example](#build-both-servers) defaults to the original series. For [draft PR #223](https://github.com/sfumato-ai/seppia/pull/223), use a fresh `$root`, clone the fork branch `codex/qwen4-expert-offload-main` and substitute both IDs below before checking out either repository. Keep each pair in its own output directory. Use unique block numbers for live and HumanEval trials on the same host. The runner checks each arm's revision and the report rejects a mixture of revision pairs. The [submission checks](integration.md) document the build and test results for these pins.

~~~powershell
$baseId = '40ce0740cc988f578a4ccd7182c0555a5b7420e0'
$headId = 'c502159b74bb0840304ec46303c1419e15480878'
~~~

The newer [DFlash2 factory](https://github.com/sfumato-ai/seppia/blob/40ce0740cc988f578a4ccd7182c0555a5b7420e0/src/models/common/dflash2_config.cpp#L224-L228) can enable suffix lookup even with `--drafter dflash2`. The runner sets `SEPPIA_DFLASH2_SUFFIX=0` for both newer serving binaries to keep the original DFlash2-only comparison. Include that variable in both shells if launching the newer servers manually. It has no role in target-only validation.

The [new banner](https://github.com/sfumato-ai/seppia/blob/40ce0740cc988f578a4ccd7182c0555a5b7420e0/src/engine/live.cpp#L282-L289) prints the format of the first layer's input projection. With these weights this is `dense=q5_k` for both the BF16 policy and the public profile. The harness checks this separately from the actual quantization arguments. The [MoE telemetry](https://github.com/sfumato-ai/seppia/blob/40ce0740cc988f578a4ccd7182c0555a5b7420e0/src/models/qwen4/qwen4.cpp#L320-L326) now recognizes S8TC experts, so `moe_mma=ON` alone does not indicate an arithmetic change. The exporter checks the DFlash2 codebook location within each pair.

## Build both servers

Use a Visual Studio 2022 x64 developer PowerShell with Ninja, CMake 3.28+, CUDA 13.5 and the benchmark Python environment. The measurements used Python 3.13.7 and `tokenizers==0.23.3`. Unlike the offline checker, the runner imports the tokenizer even for the public benchmark. Follow the [model checks](../fork-4080-reproduction.md#prepare-binaries-and-inputs) for the IQ4 pair, DFlash2 and tokenizer. Use the [Django setup](../fork-coding-reproduction.md#prepare-the-measurements) and [HumanEval setup](../fork.md#reproduction) for the corresponding workloads. The public HTTP benchmark can run without the Django trajectory or any recorded model output. The [runner](../../../../scripts/offload_pr.py) downloads and verifies all four [v3.3 dataset files](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3) before running the pinned upstream driver.

Use new directories on an SSD. From the benchmark root, run the following in an otherwise clean environment. Replace the example SSD path if necessary.

~~~powershell
$py = (Resolve-Path '.venv/Scripts/python.exe').Path
& $py -m pip install tokenizers==0.23.3
$root = 'C:/seppia-offload-study'
$main = "$root/main"
$pr = "$root/pr"
$out = "$root/runs"
$baseId = '6156af6ad80e21e8f6c1a204f96cf3000c64a5a8'
$headId = '2e3fec58979086c6c13e09b1922a237bc07e0716'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:NVCC_APPEND_FLAGS = '-Xptxas=-v'
git clone https://github.com/sfumato-ai/seppia.git $main
git -C $main switch --detach $baseId
git clone --branch codex/qwen4-expert-offload https://github.com/harryzhou2000/seppia.git $pr
git -C $pr switch --detach $headId
function Build-OffloadStudy([string]$tree) {
    cmake -S $tree -B "$tree/build/sm89" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
    if ($LASTEXITCODE) { throw "Configuration failed for $tree" }
    cmake --build "$tree/build/sm89" --target seppia -j 4
    if ($LASTEXITCODE) { throw "Build failed for $tree" }
}
foreach ($tree in $main, $pr) { Build-OffloadStudy $tree }
~~~

## Use the unmodified executables

Each call starts one local server or validation process on CUDA device 0 and records one trial under a unique label. The runner verifies a clean tracked checkout and the expected revision. Keep both trees at their pins and use the corresponding binary. Run cases **serially** on an idle GPU. The measured system had a modified 32 GiB RTX 4080, Windows 11 Pro, driver 610.88, a Ryzen 9 7900X and 64 GiB RAM. Monitor Windows commit as well as physical memory. Capped runs can consume over 30 GiB of host commit. Our local watchdog interrupted trials when free commit fell below 1.7 GiB or free RAM below 0.7 GiB. The public runner checks sampled device memory after a run and does not manage other processes or provide a hard memory limit.

~~~powershell
function Invoke-OffloadStudy([string]$arm, [string]$test, [int]$cap, [int]$block, [string[]]$extra = @()) {
    $src = if ($arm -eq 'main') { $main } else { $pr }
    $options = @()
    if ($cap -eq 16) { $options += @('--pin-mib','11264') }
    if ($test.StartsWith('replay')) { $options += @('--exe', "$src/build/sm89/seppia-replay.exe") }
    & $py -X utf8 scripts/offload_pr.py $src $out $arm $test $cap $block @options @extra
    if ($LASTEXITCODE) { throw "Trial failed for $arm $test $cap $block" }
}

foreach ($arm in 'main','adaptive') {
    Invoke-OffloadStudy $arm public 16 1
    Invoke-OffloadStudy $arm public 12 3 @('--limit','1')
    Invoke-OffloadStudy $arm public 8 2 @('--limit','1')
}
foreach ($arm in 'adaptive','main') { Invoke-OffloadStudy $arm public 32 2 @('--limit','1') }
~~~

The 16 GiB run uses every short, code and agent entry plus 4K, 8K, 16K and 32K long windows. The other budgets use one entry from each short category and one agent session. At 8 GiB the long windows are 4K and 8K, at 12 GiB and resident the window is 32K. Each uses three long repetitions. A direct equivalent of the 16 GiB candidate launch follows. Run the client from a second shell, setting the cache path to the verified files. For main, remove `SEPPIA_QWEN4_OFFLOAD` and use the other tree for both commands.

~~~powershell
$env:SEPPIA_PLE_IO = 'mmap'
$env:SEPPIA_PLE_PREFAULT = '1'
$env:SEPPIA_VISION = 'off'
$env:SEPPIA_KV_HOST_BUDGET = 'off'
$env:SEPPIA_PREFILL_CHUNK = '4096'
$env:SEPPIA_HOST_PIN_LIMIT_MB = '11264'
$env:SEPPIA_QWEN4_OFFLOAD = 'adaptive'
$weight = 'models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
& "$pr/build/sm89/seppia.exe" serve $weight --embed-host --no-vision --quant 'kv=seal2' --ctx 131072 --vram-budget 14848mb --drafter dflash2 --drafter-path models/dflash2 --host 127.0.0.1 --port 8003
& $py "$pr/benchmark/bench.py" --url http://127.0.0.1:8003/v1 --cache "$HOME/.cache/llm-serving-bench-qwen4-pr-v3.3" --windows '4K,8K,16K,32K' --repeat 3 --limit 0 --temperature 0 --out "$root/public.json"
~~~

The runner clears inherited Seppia overrides. For Django it uses `--ctx 536576 --quant dense=bf16,kv=fp8,draft=int8 --draft-tokens 7` with DFlash2 and growing KV. The 8 GiB prefill chunk is 2,048, other capped chunks are 4,096 and resident uses automatic sizing. For HumanEval, context is 8,192, thinking is disabled and each completion is capped at 512. [Grading](../../../../scripts/he_grade.py) reuses exact program SHA-256 matches and otherwise uses network-disabled, read-only Docker containers. Keep Docker running for uncached grades. Generated programs must never run on the host.

~~~powershell
Invoke-OffloadStudy main validate 12 1
Invoke-OffloadStudy main validate 12 2 @('--compare')
foreach ($arm in 'off','prefill','overlap','frequency','adaptive') {
    Invoke-OffloadStudy $arm validate 12 2
}
Invoke-OffloadStudy adaptive validate 12 1
foreach ($arm in 'main','adaptive') {
    Invoke-OffloadStudy $arm he 12 1
    Invoke-OffloadStudy $arm live 12 3
    Invoke-OffloadStudy $arm live 16 1
    Invoke-OffloadStudy $arm live 32 1
}
foreach ($arm in 'adaptive','main') { Invoke-OffloadStudy $arm live 16 2 @('--seed','43') }
~~~

Validation records logits once with `--embed-host --no-vision --quant dense=bf16,kv=fp8,draft=int8 --ctx 8192 --vram-budget 10752mb --record-logits … --prompts … --decode-steps 16`. The next processes use `--compare-logits` against that same file. This tests target logits without a drafter. It uses the first public code prompt, the concatenation of all twenty prompts and the final prompt. The environment selects the experimental steps one at a time.

## Replay identical continuations

**Diagnostics only.** The two historical 4,096-token files are private model outputs. A reviewer can record a fresh continuation on main and replay it unchanged on both servers, or use the exact historical hashes if available. The public suite, live tests, grading and offline verification need no replay files.

The [adapter](../../../../scripts/main_replay.py) exports a separate tree per revision. Only the diagnostic verifier takes target choices from a tape. The normal draft, acceptance comparison, state updates, cache traffic and output stream remain active. We reused unchanged objects at the same revision, rebuilding the affected selector and both callers into separate libraries. The commands below give a clean full rebuild. Keep the benchmark root in place because the replay executable refers to it. Never serve traffic with that executable.

~~~powershell
foreach ($tree in $main, $pr) {
    $id = git -C $tree rev-parse HEAD
    $diag = "$tree/build/replay"
    & $py -X utf8 -S scripts/main_replay.py $tree $diag --revision $id
    if ($LASTEXITCODE) { throw 'Replay export failed' }
    Build-OffloadStudy $diag
    Copy-Item -LiteralPath "$diag/build/sm89/seppia.exe" -Destination "$tree/build/sm89/seppia-replay.exe"
}
~~~

### Record an independent comparison

Run the following after defining `Invoke-OffloadStudy` and building the diagnostic binaries above. For each depth, record one greedy answer on main. Replay that same answer on both builds. Discard the recording time. The example uses 12 GiB. The same recordings can be reused at the other targets.

~~~powershell
foreach ($test in 'replay32','replay64') {
    Invoke-OffloadStudy main $test 12 0 @('--local-tape','record')
    foreach ($block in 1,2,3) {
        $order = if ($block % 2) { 'main','adaptive' } else { 'adaptive','main' }
        foreach ($arm in $order) {
            Invoke-OffloadStudy $arm $test 12 $block @('--local-tape','replay')
        }
    }
}
Get-ChildItem -LiteralPath "$out/local" -Filter 'local-replay-*.json' | ForEach-Object {
    $run = Get-Content -Raw -LiteralPath $_.FullName | ConvertFrom-Json
    $run.rows | Select-Object tag,cached,tokens,ttft_ms,tps,ids_sha256,text_sha256
}
~~~

The runner checks the exact prefix length, 4,096 IDs and streamed text against each local recording. It rejects changed files and duplicate captures. An early stop cannot supply a complete tape. Use a fresh output directory for a new recording. The files stay under `$out/local` and the historical exporter ignores them. The local recording option was tested with a simulated stream, including changed text and token IDs. The measurements in this report used the historical files.

### Reproduce the historical comparison

See [32K capture](../branch-match-reproduction.md#prepare-the-runs) and [64K capture](../fork-decode.md#reproduce-the-experiment) for their original workers. Put `path.ids` and `main64.ids` under `.runtime/prefill/replay/response/`. The runner requires the published [token and text hashes](../../../../scripts/fork_results.py). A fresh greedy generation can differ. If the original hashes cannot be recovered, the exact replay cannot be repeated.

~~~powershell
foreach ($cap in 12,16,32,8) {
    $blocks = switch ($cap) { 12 { 3,4,5 } 16 { 1,2,3 } 32 { 1 } 8 { 3 } }
    foreach ($block in $blocks) {
        $order = if ($block % 2) { 'main','adaptive' } else { 'adaptive','main' }
        foreach ($test in 'replay32','replay64') {
            if ($cap -eq 8 -and $test -eq 'replay64') { continue }
            foreach ($arm in $order) { Invoke-OffloadStudy $arm $test $cap $block }
        }
    }
}
foreach ($arm in 'prefill','overlap','frequency') { Invoke-OffloadStudy $arm replay32 12 5 }
& $py -X utf8 scripts/offload_report.py --collect $out --out "$root/report"
~~~

Use a fresh working directory for a new campaign. The shared harness also stores HumanEval and live files in `.runtime/followup/`. Run labels must be unique there. The exporter removes request IDs, chat text and machine-specific paths. Recorded CLI arguments use relative paths and a representative loopback port of 8003 in place of the ephemeral port. It retains exact `[seppia:perf]` lines, per-task verdicts and hashes, public numerical records, placement messages and measured rates.

## Reproduce the submission series

Select the [submission IDs](#select-a-revision-pair) and build the Release and diagnostic executables using the instructions above. Define `Invoke-OffloadStudy` and keep the same memory guards. Use a fresh output directory. For independent matched samples use [local recording and replay](#record-an-independent-comparison) in place of the replay commands. The public, live, validation and HumanEval commands do not require tapes.

Both the 16 and 12 GiB public runs use all short, code and agent entries. The long windows remain 4K through 32K at 16 GiB and 32K at 12 GiB. The 8 GiB and resident runs are limited screens. Blocks 11 and 12 contain the initial logit checks. A top-choice mismatch on the long prompt motivated further runs against the same reference file in blocks 13–16. The [upstream comparison](https://github.com/sfumato-ai/seppia/blob/40ce0740cc988f578a4ccd7182c0555a5b7420e0/src/cli/validate.cpp#L465-L469) uses aggregate top-1 agreement of at least 95%, mean KL at most 0.01 and maximum KL at most 0.25. The report checks these thresholds and prints any top-1 misses separately.

HumanEval block 11 is the primary run. Block 12 adds `--he-prime` to send the first 8,192 characters of the first `long.jsonl` context as an independent one-token request immediately after the normal warm-up. Both servers receive it. Only the candidate redistributes expert slots. The prime is excluded from the 164 task scores and timing. The exporter checks its prompt hash, length, allocation log and zero KV reuse on every graded request.

We deferred grading until Docker Desktop could restart after the GPU runs. The first arm had already saved all 164 answers when Docker was unavailable. The other three used `--he-generate-only`. The commands below defer all four. With Docker running, rerun the same calls without that flag to reuse the saved completions and grade any new programs. The runner rejects a changed build, placement or warm-up on a deferred run. You can also omit the flag and grade immediately if there is enough host memory.

~~~powershell
function Invoke-SubmissionPair([string]$test, [int]$cap, [int]$block, [string[]]$extra = @()) {
    $order = if ($block % 2) { 'main','adaptive' } else { 'adaptive','main' }
    foreach ($arm in $order) { Invoke-OffloadStudy $arm $test $cap $block $extra }
}
Invoke-OffloadStudy main validate 12 11
Invoke-OffloadStudy adaptive validate 12 11
Invoke-SubmissionPair replay32 12 13
Invoke-SubmissionPair replay64 12 12
Invoke-SubmissionPair replay32 16 11
Invoke-SubmissionPair replay64 16 12
Invoke-SubmissionPair public 16 11
Invoke-SubmissionPair replay32 32 11
Invoke-SubmissionPair replay64 32 12
Invoke-SubmissionPair replay32 8 11
Invoke-SubmissionPair public 32 12 @('--limit','1')
Invoke-SubmissionPair public 8 12 @('--limit','1')
Invoke-SubmissionPair public 12 12
Invoke-SubmissionPair live 12 11
Invoke-SubmissionPair live 16 11
Invoke-OffloadStudy main validate 12 12 @('--compare')
foreach ($arm in 'off','prefill','overlap','frequency','adaptive') {
    Invoke-OffloadStudy $arm validate 12 12
}
foreach ($i in 1,2) {
    Invoke-SubmissionPair replay32 12 (13+$i)
    Invoke-SubmissionPair replay64 12 (12+$i)
    Invoke-SubmissionPair replay32 16 (11+$i)
    Invoke-SubmissionPair replay64 16 (12+$i)
}
foreach ($arm in 'prefill','overlap','frequency') { Invoke-OffloadStudy $arm replay32 12 15 }
Invoke-SubmissionPair he 12 11 @('--he-generate-only')
foreach ($block in 13,14,15) { Invoke-SubmissionPair validate 12 $block @('--compare') }
Invoke-OffloadStudy main validate 12 16 @('--compare')
Invoke-SubmissionPair he 12 12 @('--he-prime','--he-generate-only')
# Docker must be available for uncached grades from this point.
Invoke-SubmissionPair he 12 11
Invoke-SubmissionPair he 12 12 @('--he-prime')
& $py -X utf8 scripts/offload_report.py --collect $out --out "$root/submission-report"
& $py -X utf8 -S scripts/offload_report.py --check --out "$root/submission-report"
~~~
