# Reproduce the scheduler and attention experiments

[Live and fixed-stream results](crossed-replay.md) · [Attention and draft trials](attention.md) · [Base installation](tuned-reproduction.md)

## Offline checks

Run from the repository root with Python 3.13. These commands use only the standard library and the tracked measurements. The final command rebuilds the fixed-stream chart and the live context sweep.

```powershell
python -I -S scripts/verify_tuned.py
python -I -S scripts/verify_experiments.py
python -I -S scripts/verify_replay.py
python -I -S scripts/plot_replay.py
```

## Local builds

Use the [pinned Windows environment](tuned-reproduction.md), including the patched cache source, the [BF16 dense Seppia controls](verification-cost.md#reproduction), the Django inputs and the [isolated HumanEval grader](../followup/README.md). This study uses the full 32 GiB RTX 4080. Use VS 2022 x64 developer PowerShell with Ninja, CUDA 13.5, Nsight Systems 2026.5.2 and Nsight Compute 2026.4.1 on PATH. The profiler needs access to GPU performance counters. Use a fresh checkout for independent data collection. Some scripts resume completed rows or refuse to overwrite existing local results. Keep the GPU exclusive and run one benchmark at a time.

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$py = '.venv/Scripts/python.exe'
& $py -X utf8 scripts/build_prefill.py --wide
& $py -X utf8 scripts/build_prefill.py --fp8
& $py -X utf8 scripts/build_attention.py
& .runtime/prefill/attention/check.exe
& $py -X utf8 scripts/build_attention.py --mode 1
& $py -X utf8 scripts/build_attention.py --mode 1 --fp8
& $py -X utf8 scripts/pack_draft_q8.py
& $py -X utf8 scripts/build_seppia_decode.py --test curve suffix guard stock
```

The [packer](../../../scripts/pack_draft_q8.py) reads the BF16 DFlash2 safetensors, checks that requantizing all 21 projection tensors to Q4_0 exactly reproduces the installed asset, and uses the pinned upstream NumPy Q8_0 encoder. It copies the other 45 BF16 entries unchanged. The local Q8 pack SHA256 was `d3c6477d7b4e2e0549bd8b658a357127a526f0e7017cd256df8e84d7508fb885`. It stays under `.runtime`. No target weight repack is required.

## Serving

Choose one command at a time. All experimental profiles target GPU 0 and IQ4. The default experimental qwen4_fast mode remains DFlash2. Hybrid adds suffix matching. The mixed build selects FP8 prefill with BF16 GDN input and matrix loads. The Seppia curve build uses the measured cost selector, BF16 dense, FP8 KV and INT8 draft. The release profile remains the reference.

```powershell
./scripts/serve.ps1 seppia -Method dflash2 -Context 536576
./scripts/serve.ps1 seppia -SeppiaBuild curve -Context 536576
./scripts/serve.ps1 qwen4_fast -QwenBuild wide -Method hybrid -Context 536576
./scripts/serve.ps1 qwen4_fast -QwenBuild fp8 -Bf16Gdn -Method hybrid -Context 536576
./scripts/serve.ps1 qwen4_fast -QwenBuild ldsm -Method hybrid -Context 536576
./scripts/serve.ps1 qwen4_fast -QwenBuild mixed -Method hybrid -Context 536576
./scripts/serve.ps1 qwen4_fast -QwenBuild mixed -Method hybrid -Q8Draft -Context 536576
```

For the lab trials below, stop any manually started servers. The harness starts its own local worker for each configuration. The manual launchers default to thinking off. The benchmark sends high reasoning effort for Django and turns thinking off for HumanEval.

## Normal generation

```powershell
$wide = '256-5-0-2048-1'
$mix = '256-5-0-2048-1-3-fp8'
$tile = '256-5-0-2048-1-ldsm'
$q4 = '256-5-0-2048-1-3-mix4-fp8'
$q8 = '256-5-0-2048-1-3-mix8-fp8'
& $py -X utf8 scripts/qwen_hybrid.py
& $py -X utf8 scripts/tuned_accuracy.py --hybrid $wide $mix
& $py -X utf8 scripts/tuned_matrix.py --hybrid wide
& $py -X utf8 scripts/tuned_matrix.py --hybrid mixed
& $py -X utf8 scripts/seppia_decode.py --tag a suffix-int8 guard-int8
& $py -X utf8 scripts/seppia_decode.py --tag b guard-int8 suffix-int8
& $py -X utf8 scripts/seppia_decode.py --accuracy guard-int8 suffix-int8
& $py -X utf8 scripts/seppia_decode.py --inspect-cached guard-int8 suffix-int8
& $py -X utf8 scripts/seppia_decode.py --matrix guard-int8
& $py -X utf8 scripts/prefill_bench.py --launcher --tag curveL --repeats 1 seppia-curve
& $py -X utf8 scripts/prefill_bench.py --launcher --hybrid --tag tileA --repeats 2 $wide $tile
& $py -X utf8 scripts/prefill_bench.py --launcher --hybrid --tag tileB --repeats 2 $tile $wide
& $py -X utf8 scripts/tuned_accuracy.py --hybrid $tile
& $py -X utf8 scripts/prefill_bench.py --launcher --hybrid --tag mixA --repeats 2 $q4 $q8
& $py -X utf8 scripts/prefill_bench.py --launcher --hybrid --tag mixB --repeats 2 $q8 $q4
& $py -X utf8 scripts/tuned_accuracy.py --hybrid $q4 $q8
& $py -X utf8 scripts/tuned_matrix.py --hybrid ldsm
& $py -X utf8 scripts/tuned_matrix.py --hybrid mixed-ldsm
```

For the tagged attention pairs, each server produces a 4,096-token response followed by a 128-token cache check. Both queries follow a one-token prime. The two passes reverse server order. The HumanEval collector always uses normal workers and runs the five grader controls. Identical extracted programs reuse the isolated grader's cached verdict. The CSVs contain task IDs, hashes, outcomes and timing counters. The generated programs and prompt tokens remain local.

## Nsight

```powershell
ncu --kernel-name 'regex:.*k_qsa_gqa8_f16tc_iq.*' --launch-count 3 --section SpeedOfLight --section Occupancy --section LaunchStats --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis -o .runtime/prefill/attention/matrix .runtime/prefill/attention/check.exe
ncu --import .runtime/prefill/attention/matrix.ncu-repz --csv --page details | Set-Content -Encoding utf8 .runtime/prefill/attention/ncu.csv
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop --export=sqlite --output=.runtime/prefill/qldsm $py -X utf8 scripts/prefill_bench.py --hybrid --trace --tag tileTrace $tile
& $py -X utf8 scripts/prefill_results.py --export-attention
```

The export needs the local tagged pairs, NCU CSV and Systems SQLite database. It counts prefill through the first target token selection. [Earlier trace commands](tuned-reproduction.md) reproduce the wide comparison.

## Fixed-stream diagnostics

```powershell
& $py -X utf8 scripts/build_replay.py guard seppia qwen
& $py -X utf8 scripts/replay_django.py
& $py -X utf8 scripts/replay_django.py --export-only
```

The [replay harness](../../../scripts/replay_django.py) requires the pinned model and the exact same native capture hashes as [django-repetition.csv](django-repetition.csv). It deliberately stops if a new generation differs. The diagnostic executables read an explicit local mode file in `.runtime/prefill/replay`. Keep that directory private and use those binaries exclusively with this single-client harness. The final command re-exports the local records without starting inference. Normal launchers and HumanEval never select a replay worker.
