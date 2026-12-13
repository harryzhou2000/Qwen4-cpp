# Reproduce the tuned IQ4 tests

[Analysis](prefill.md) · [Coding sweep](tuned.md) · [Control table](prefill-tables.md)

The later [FP8 projection trials](projection-trials.md#reproduce) and [Seppia selector trials](verification-cost.md#reproduction) have separate binaries, exports and offline checks.

## Rebuild the published tables and figure

From the repository root using Python 3.13, the following commands need only the standard library and tracked CSV files.

```powershell
python -I -S scripts/prefill_results.py
python -I -S scripts/tuned_report.py
python -I -S scripts/verify_tuned.py
```

They write `prefill-tables.md`, `tuned.md` and `tuned.svg` in this directory. The two sets of pairs are tagged `paired` / `final` and `wideA` / `wideB` in [prefill.csv](prefill.csv). The [tuned](tuned-matrix.csv) and [wide](wide-matrix.csv) sweeps each use 15 requests with the same columns as [the original coding matrix](measurements.csv) plus a variant identifier.

The last command audits the published counters against the original HumanEval answer and program hashes, checks fixed-length Django output equality for the arithmetic-preserving cases, and checks prompt and cache counts in both sweeps. It does not regenerate or execute any completions.

## Build and serve

Use the [original model and coding setup](../../../README.md), the [Django input procedure](README.md), the pinned qwen4_fast cache source, and the same Unsloth UD-IQ4_XS repack, IQ4_NL n-gram table and DFlash2 Q4 file. These commands assume an x64 Visual Studio developer PowerShell with CUDA 13.5 on PATH, Python in `.venv`, and GPU 0 as the 32 GiB SM89 card. The source copy and binaries remain under `.runtime`. The patch is relative to the cache-accounting source at qwen4_fast revision `9f4f8e7915a6c1ba014269e7958241ff3fecb8ea`.

```powershell
$py = '.venv/Scripts/python.exe'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
./scripts/build-qwen4-cache.ps1
& $py -X utf8 scripts/build_profile_chunk.py
& $py -X utf8 scripts/build_prefill.py
& $py -X utf8 scripts/serve_tuned.py --check
nvcc -O3 -std=c++17 --use_fast_math -I.runtime/prefill/csrc -gencode arch=compute_89,code=sm_89 scripts/check_prefill.cu -o .runtime/prefill/check.exe
./.runtime/prefill/check.exe
```

To serve the faster expert kernels, also build with `& $py -X utf8 scripts/build_prefill.py --wide` and run `./scripts/serve.ps1 qwen4_fast -QwenBuild wide -Context 536576`. Use `-QwenBuild tuned` for the earlier profile. Stop that server before benchmarking. The standard launcher still uses the original worker by default. Wide takes `--pf-rows 2048 --pf-queries 256 --pf-moe 5 --decode-opt 0 --pf-kv 1 --pf-bf16 0` with the token cache frontend. Tuned uses `--pf-moe 0`. The context is capacity, independent of how many tokens are reused.

## Timing and accuracy

Use a clean measurement directory or archive the previous run before collecting the same tags again. Only one server runs on the 4080 at a time. Start Docker Desktop for isolated grading. The [grading protocol](../followup/README.md) uses a digest-pinned Python image. The optional `--reference-timings` flag requires the original three archived completion directories produced by the followup campaign. The checked-in reference timings support offline comparisons without them.

```powershell
& $py -X utf8 scripts/prefill_bench.py --tag main reference 0-0 64-0 256-0 512-0 0-1 0-2 0-3 0-4 256-3 256-4
& $py -X utf8 scripts/prefill_bench.py --tag main 256-0-0 256-0-1 256-0-0-4096 256-0-0-4096-1 256-0-4 256-0-2 256-0-3 256-0-0-2048-1
& $py -X utf8 scripts/prefill_bench.py --tag deep --depth 512 --tokens 128 --repeats 1 reference 256-0
& $py -X utf8 scripts/tuned_accuracy.py 256-0-0-2048-1 256-0-0-2048-1-1
./scripts/tuned_replay.ps1 -Stage deep
./scripts/tuned_replay.ps1 -Stage paired
& $py -X utf8 scripts/tuned_matrix.py
```

Cases specify `queries-moe[-decode[-rows[-packed_kv[-precision]]]]`. A third field enables frontend token reuse even if its value is zero. Query zero uses stock batching. Expert modes 1–4 change shared staging and traversal. Decode bits 1, 2 and 4 select padded experts, fixed projections and fused reduction. Missing row counts default to 2,048. The last two fields default to zero. The precision field maps to `--pf-bf16`. Mode 0 keeps the normal FP16 fast path and mode 1 falls back to BF16 on eligible prefill projections. Modes 2 and 3 and decode bit 8 require the control build below. The standalone `reference` is the earlier 2,048-row binary. Some early controls used intermediate builds with fewer opt-in modes. Recompiling can change code generation.

Each main case has one 4,096-token limit and two short 128-token runs, with a fresh prefix request before each. The pair script uses fresh servers for each 4,096-token request. The 512K short control checks exact output equality at fixed length. The separate matrix measures outputs up to 4,096 tokens at all six depths, allowing stops and context limits. Reusing an identical full program hash for grading does not reuse a completion for generation.

## Additional scheduling and precision controls

The control build applies a second patch on top of the tuned sources and writes a separate executable. The selected launcher stays unchanged. Precision mode 2 changes cuBLAS compute to FP32 for the eligible FP16 prefill operations. Mode 3 uses BF16 for the packed Q5_K GDN input projection alone. Decode bit 8 directs the existing verification readback to a 1 KiB page-locked array.

```powershell
& $py -X utf8 scripts/seppia_schedule.py
& $py -X utf8 scripts/seppia_schedule.py --tag b --cases hybrid-fixed hybrid fixed default
& $py -X utf8 scripts/prefill_bench.py --tag repeat --repeats 1 256-0-0-2048-1 reference
& $py -X utf8 scripts/build_prefill.py --controls
& $py -X utf8 scripts/tuned_accuracy.py 256-0-0-2048-1 256-0-0-2048-1-1 256-0-0-2048-1-2 256-0-0-2048-1-3
& $py -X utf8 scripts/prefill_bench.py --tag main 256-0-8-2048-1
& $py -X utf8 scripts/prefill_bench.py --tag main 256-0-0-2048-1-3 256-0-0-2048-1-2 256-0-0-2048-1-1
```

The last accuracy command includes the earlier two settings to export all four in one CSV. It reuses existing completion files for an already collected case. Use clean folders to regenerate answers.

## Wider expert tiles and GDN controls

The wide build applies the control and wide patches after the original prefill patch, including [the new kernel](../../../scripts/prefill_expert.cuh). Expert modes 5 and 6 use 16 × 128 and 32 × 64 tiles for IQ4_XS gate/up and Q4_K down. All tested workers keep the 2,048-row prefill chunk. The recurrent control compiles a separate executable that bypasses the WY branch only. The upstream `--no-wy` flag also suppresses allocation of the FP16 GEMM workspace, which would confound this comparison.

For the alternative that scored 153/164, run `./scripts/serve.ps1 qwen4_fast -QwenBuild wide -Bf16Gdn -Context 536576`. The switch changes only the eligible Q5_K GDN input projection during prefill. See [the accuracy and speed tradeoff](prefill.md#does-the-gdn-recurrence-close-the-accuracy-gap).

```powershell
& $py -X utf8 scripts/build_prefill.py --wide
nvcc -O3 -DCHECK_WIDE -std=c++17 --use_fast_math -I.runtime/prefill/csrc -gencode arch=compute_89,code=sm_89 scripts/check_prefill.cu -o .runtime/prefill/check-wide.exe
./.runtime/prefill/check-wide.exe
& $py -X utf8 scripts/prefill_bench.py --tag main 256-5-0-2048-1 256-6-0-2048-1
& $py -X utf8 scripts/prefill_bench.py --tag wideA --repeats 1 256-0-0-2048-1 256-5-0-2048-1 seppia
& $py -X utf8 scripts/prefill_bench.py --tag wideB --repeats 1 seppia 256-5-0-2048-1 256-0-0-2048-1
& $py -X utf8 scripts/tuned_matrix.py --wide
& $py -X utf8 scripts/build_prefill.py --recurrent
& $py -X utf8 scripts/tuned_accuracy.py 256-0-0-2048-1 256-0-0-2048-1-1 256-0-0-2048-1-2 256-0-0-2048-1-3 256-5-0-2048-1 256-5-0-2048-1-recurrent 256-5-0-2048-1-3 256-5-0-2048-1-3-recurrent
& $py -X utf8 scripts/prefill_bench.py --tag main 256-5-0-2048-1-recurrent 256-5-0-2048-1-3 256-5-0-2048-1-3-recurrent
& $py -X utf8 scripts/prefill_bench.py --launcher --tag launcher --repeats 1 256-5-0-2048-1-3 256-5-0-2048-1
& $py -X utf8 scripts/prefill_bench.py --tag deep --depth 512 --repeats 1 --tokens 128 256-5-0-2048-1
```

The combined accuracy command includes the eight settings through the GDN controls. The command in the next section adds the ninth. To re-export from the local caches, add `--export-only`. The sweep command also accepts that flag.

## Resident projection experiment

The diagnostic executable applies [one more patch](../../../scripts/qwen4-resident.patch) to wide. It materializes the eligible FP16 matrices once, after graph capture. The packed matrices remain available for verification. This experiment requires full expert residency and checks for 768 MiB of additional headroom after accounting for the projection cache. The production launcher never enables it.

```powershell
& $py -X utf8 scripts/build_prefill.py --resident
& $py -X utf8 scripts/prefill_bench.py --tag denseA 256-5-0-2048-1-resident 256-5-0-2048-1
& $py -X utf8 scripts/prefill_bench.py --tag denseB 256-5-0-2048-1 256-5-0-2048-1-resident
& $py -X utf8 scripts/tuned_accuracy.py 256-0-0-2048-1 256-0-0-2048-1-1 256-0-0-2048-1-2 256-0-0-2048-1-3 256-5-0-2048-1 256-5-0-2048-1-recurrent 256-5-0-2048-1-3 256-5-0-2048-1-3-recurrent 256-5-0-2048-1-resident
```

## Profilers

Use Nsight Systems 2026.5.2 with Python `nvtx` and Nsight Compute 2026.4.1 with access to GPU counters. The [previous trace commands](profile32.md#reproduction) produce `.runtime/profile32/q2.sqlite` for the 2,048-row comparison. The following commands use the current source and the standalone CUDA check. Set `-Nsight` to the full path to `nsys.exe` if needed.

```powershell
./scripts/tuned_replay.ps1 -Stage trace
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop --export=sqlite --output=.runtime/prefill/qpin $py -X utf8 scripts/prefill_bench.py --trace --tag trace 256-0-8-2048-1
ncu --kernel-name 'regex:.*s8tc.*' --launch-count 22 --section SpeedOfLight --section Occupancy --section LaunchStats --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis -o .runtime/prefill/ncu-controls .runtime/prefill/check.exe
ncu --import .runtime/prefill/ncu-controls.ncu-repz --csv --page details | Set-Content -Encoding utf8 .runtime/prefill/ncu-details.csv
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop --export=sqlite --output=.runtime/prefill/qwide $py -X utf8 scripts/prefill_bench.py --trace --tag trace 256-5-0-2048-1
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop --export=sqlite --output=.runtime/prefill/qresident $py -X utf8 scripts/prefill_bench.py --trace --tag trace 256-5-0-2048-1-resident
ncu --kernel-name 'regex:.*s8tc.*' --launch-count 14 --section SpeedOfLight --section Occupancy --section LaunchStats --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis -o .runtime/prefill/ncu-wide .runtime/prefill/check-wide.exe
ncu --import .runtime/prefill/ncu-wide.ncu-repz --csv --page details | Set-Content -Encoding utf8 .runtime/prefill/ncu-wide.csv
& $py -X utf8 scripts/prefill_results.py --export
& $py -I -S scripts/tuned_report.py
```

NCU launches 0–9 are paired gate/up and down kernels for prefill modes 0–4. Launches 10–13 compare stock and padded decode experts. Launches 14–17 and 18–21 compare stock and specialized packed projections. The Systems traces are `q2` for the 2,048-row reference, `qindex` for query batching, `qselected` for the selected profile, `qfusion` for decode mode 4 with stock KV conversion and `qpin` for pinned verification readback. The profile runs use shorter outputs and include tracing overhead.

In the separate [wide NCU capture](wide-ncu.csv), launches 0–9 repeat the original prefill controls and 10–13 cover the two wider shapes. For `qwide` in [Systems](tuned-nsys.csv), the two large prefill expert kernels share a short name. The 8,192-block grid is gate/up and 32,768 is down.
