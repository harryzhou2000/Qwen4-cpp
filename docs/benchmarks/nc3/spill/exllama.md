# Resident ExLlamaV3 comparison

This comparison uses the public [ExLlamaV3 1.7.5 release](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.5) as a second engine with direct support for the same two EXL3 checkpoints. It is a strong candidate for local inference with these weights. This comparison does not establish a ranking across all engines.

## External reference

The [DFlash2 author's recipe](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw/blob/1db54525569d42d426526d58fb274b5eda44338e/README.md) uses a 4.50 bpw SC-H8 target, 8.0 bpw draft, Q8 target KV, FP16 draft KV and FP32 Mamba state. Their settings allow seven proposals with dynamic length, confidence 0.25 and a 16-row limit. Their [RTX 4090 measurements](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw/blob/1db54525569d42d426526d58fb274b5eda44338e/eval/bench_exl3_8bpw_4090.json) give context for short greedy generation with a 512-token cap.

| Public 4090 workload | Target tok/s | With DFlash2 tok/s | Ratio |
|---|---:|---:|---:|
| All 21 prompts | 225.41 | 353.52 | 1.57× |
| Code instruction | 228.44 | 368.76 | 1.61× |
| Code reasoning | 226.88 | 395.83 | 1.74× |
| Agentic, about 3.5K | 172.75 | 253.22 | 1.47× |

Only 6 of the 21 greedy outputs agreed exactly with the target-only output at the recommended setting. Exact agreement is different from passing a functional test. These numbers use another GPU and different prompts and cannot answer the cached Django question.

## Local RTX 4080 results

The [summary](exllama.json), [per-request timings](exllama-coding.csv) and [all 328 HumanEval results](exllama-tasks.csv) are from the released Windows wheel. Every timed cached Django request emitted 1,024 tokens. The first streaming return held one token in all 12 cases. The three launches per mode produced the same answer at each length. The timings below show all samples in order.

| Mode | 32K TTFT, s | 32K tok/s | 64K TTFT, s | 64K tok/s |
|---|---|---|---|---|
| Target | 1.35, 1.34, 1.38 | 162.1, 161.2, 157.4 | 1.54, 1.52, 1.52 | 157.1, 156.8, 156.1 |
| DFlash2 | 1.36, 1.37, 1.36 | 167.5, 164.5, 166.4 | 4.51, 1.56, 1.56 | 145.9, 142.8, 147.7 |

One greedy pass over HumanEval gave **137/164** for the target and **139/164** for DFlash2. Weighted output rates were 160.7 and 314.8 tok/s. Both modes reached the 512-token cap on four tasks. Of 164 answer pairs, 124 had identical generated IDs. With DFlash2, tasks 1, 33, 86, 95 and 99 started passing and tasks 102, 119 and 144 stopped passing. The net difference of two solved tasks from a single pass is weak evidence of a quality change. Different reductions in verification and serial decoding can change token choices. The run does not isolate the cause.

The first pilot with DFlash2 generated the same tokens as both repeats, but HumanEval/32 took 7.79 s of decode on the first pass and 2.22 s on the next one. In the dedicated Triton cache, four new paged-attention split and four combine binaries have modification times inside the first pilot window. Two prefill binaries were written inside the first 64K DFlash2 process window. These observations are consistent with compilation on new shapes. They do not establish how much of either delay was due to compilation. Compare the first and subsequent launches in a fresh `TRITON_CACHE_DIR` when studying this effect.

## Local protocol

* One direct generator on the modified 32 GiB RTX 4080. The benchmark uses one visible device and no expert spill. All model loads and warmup calls are outside request timing.
* The [runner](../../../../scripts/nc3_exllama.py) reuses the exact token IDs and caps of verified Seppia inputs. Each case has a short warmup. The Django branch then primes the context, serves an unrelated request, and submits the follow-up. The recorded metrics include the actual prefix hit and the number of fresh tokens. The two implementations can checkpoint at different boundaries.
* The target uses ExLlamaV3's eight-bit K and V format. Its Mamba layers retain FP32 state. The DFlash2 model uses the publisher's dynamic recipe above. Seppia uses its INT8 KV implementation and its own adaptive policy and draft arithmetic. The labels describe comparable storage classes, without implying equal code paths or identical logits.
* The cold HumanEval pass uses up to eight tasks per new generator, a closed thinking block, greedy sampling and a 512-token cap. The 256-token prefill chunk is the minimum shared page size in this ExLlamaV3 configuration. Seppia's corresponding short-prompt chunk is 128. Both use 1,024 for Django. We check that no scored HumanEval prompt reports a hit.
* Wall TTFT includes direct generator enqueue through the first streaming return that produced tokens. Throughput uses tokens after that first return divided by the remaining time through the last return. If several tokens arrive in the first chunk, all are excluded. Native ExLlamaV3 timings are retained alongside these fields. The Seppia CLI measures the corresponding intervals internally. Neither series includes HTTP or tokenization.
* The [collector](../../../../scripts/nc3_exllama_report.py) independently checks the original chat rendering, request and output hashes, stop conditions, cache counters and agreement within and across engines. Keep the raw outputs locally. HumanEval uses the same extractor and isolated grade cache as the [Seppia campaign](reproduce.md).

## Reproduction on Windows

Start in the benchmark repository. Follow [the main setup](reproduce.md) first to verify both checkpoints and create a resident reference. `$ref` should point at the directory with the matched target-only Seppia `*.run.json`, logs and `*-out.json` files. Use the benchmark Python environment for the collector and a separate environment for the released GPU wheel.

```powershell
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
$ref = Join-Path $work "resident"
$ex = Join-Path $work "exllama"
New-Item -ItemType Directory -Path $ex -Force | Out-Null
uv venv --python 3.12.9 "$ex/venv"
$xp = "$ex/venv/Scripts/python.exe"
$wheel = "exllamav3-1.7.5+cu132.torch2.13.0-cp312-cp312-win_amd64.whl"
$url = "https://github.com/turboderp-org/exllamav3/releases/download/v1.7.5/" + $wheel.Replace("+","%2B")
curl.exe --fail --location --output "$ex/$wheel" $url
if ((Get-FileHash "$ex/$wheel" -Algorithm SHA256).Hash -ne "555e592ced4ab432a0974c1626e9dc27ca9142153e8907a75fcd09842fddd574") { throw "Unexpected wheel" }
uv pip install --python $xp "torch==2.13.0+cu132" --index-url https://download.pytorch.org/whl/cu132
uv pip install --python $xp "$ex/$wheel" "triton-windows==3.9.0.post30" "safetensors==0.8.0" "tokenizers==0.23.3" "numpy==2.5.5" psutil
$env:TRITON_CACHE_DIR = "$ex/triton-cache"
$env:TORCH_EXTENSIONS_DIR = "$ex/extensions"
$env:TORCHINDUCTOR_CACHE_DIR = "$ex/inductor"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
foreach ($mode in "plain","dflash") {
    $opts = @("--reference",$ref,"--work","$ex/$mode","--resume")
    if ($mode -eq "dflash") { $opts += "--dflash" }
    foreach ($label in "he","branch32","branch64","swe0") {
        & $xp -u scripts/nc3_exllama.py coding @opts --only $label
        if ($LASTEXITCODE) { throw "Failed $mode $label" }
    }
    for ($i = 0; $i -lt 164; $i += 32) {
        $jobs = @()
        for ($j = $i; $j -lt [Math]::Min(164,$i + 32); $j += 8) { $jobs += ("all{0:000}" -f $j) }
        & $xp -u scripts/nc3_exllama.py humaneval @opts --only @jobs
        if ($LASTEXITCODE) { throw "Failed $mode at shard $i" }
    }
}
$pairs = @()
foreach ($i in 2,3) {
    foreach ($mode in "plain","dflash") {
        $opts = @("--reference",$ref,"--work","$ex/$mode-$i","--resume")
        if ($mode -eq "dflash") { $opts += "--dflash" }
        foreach ($label in "he","branch32","branch64") {
            & $xp -u scripts/nc3_exllama.py coding @opts --only $label
            if ($LASTEXITCODE) { throw "Failed repeat $i of $mode $label" }
        }
    }
    $pairs += @("--repeat","$ex/plain-$i","$ex/dflash-$i")
}
python scripts/nc3_exllama_report.py --reference $ref --plain "$ex/plain" --dflash "$ex/dflash" @pairs --output "$work/results" --humaneval --grade-cache "$work/grades"
```

Use a distinct output directory after changing the setup or weights. The non-generating `--probe` option only checks construction and device identity. The full commands require enough free [Windows commit](wddm.md) and VRAM. The local queue used the same commands under a Windows headroom guard. Each run used a fresh process and retained the on-disk compiler cache across runs. The queue selected the next eligible job by available memory, so the order can differ from the loop above. A failed or interrupted job neither replaces the reference nor contributes timings. Omit the HumanEval loop and the collector's `--humaneval` option to compare only the coding pilot and Django cases. Grading new programs requires the isolated Docker setup described in the main instructions.
