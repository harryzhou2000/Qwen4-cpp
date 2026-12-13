# FP8 prefill and draft scheduling on the RTX 4080

**Follow-up experiments** compare [the same continuation across engines](crossed-replay.md) and [matrix loads in sparse attention with Q4 and Q8 drafts](attention.md).

![Paired Django timings and full HumanEval results](experiments.svg)

**Keep Seppia BF16 dense as the reference.** It still leads on first-token latency and HumanEval. The [measured-cost selector](verification-cost.md) with an INT8 draft reached 155/164 with 761–763 ms TTFT and 335 tok/s at 32K. The original Seppia BF16 draft also scored 155. The [wide qwen4_fast worker](prefill.md) finished the long request first at 399 tok/s, but scored 152. No configuration in this comparison reaches all three targets together.

## Does FP8 close the prefill gap?

[Paired requests](fp8-pairs.csv) · [HumanEval outcomes](fp8-humaneval.csv) · [Nsight Systems](fp8-kernels.csv) · [Nsight Compute](fp8-ncu.csv)

| Configuration | Prime A / B (s) | Backend prefill (ms) | HTTP TTFT (ms) | Decode (tok/s) | Total (s) | Peak MiB | Pass@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wide, FP16 projections | 3.55 / 3.57 | 902 / 907 | 934 / 940 | 399.0 / 399.3 | 11.20 / 11.20 | 27,188 | 152/164 |
| Wide, FP8 projections | 3.21 / 3.20 | 810 / 813 | 844 / 842 | 317.5 / 317.2 | 13.74 / 13.75 | 28,710 | 151/164 |
| Wide, FP8 with BF16 GDN input | 3.33 / 3.37 | 850 / 851 | 884 / 882 | 374.6 / 373.5 | 11.81 / 11.85 | 27,988 | 153/164 |
| Seppia BF16 dense, INT8 draft | 2.97 / 2.85 | 743 / 742 | 757 / 764 | 336.4 / 338.9 | 12.93 / 12.85 | 20,430 | 154/164 |

These are native Windows runs on the local 32 GiB SM89 card. Each pass started a new server for each row, using the order above for A and its reverse for B. Each server warmed up, primed 32K of the Django task, then received the same 40,995-token chat with high thinking and a 4,096-token limit. All eight long requests reached that limit. TTFT includes HTTP overhead and ends at the first nonempty reasoning or content delta. Output speed counts the following 4,095 tokens. Times exclude startup and prime. A second 128-token check per server re-entered the prefix. qwen4_fast reused 32,768 GPU tokens and 32,773 tokenizer IDs. Seppia reused 32,790 GPU tokens. Each case repeated its own output hash at both response lengths.

**FP8 saved 90–98 ms to first token but cost about 2.55 seconds overall.** The new prefill changed the completion. Wide advanced 3.97 tokens per round and FP8 advanced 3.12. Dividing by the measured throughput gives approximately 9.95 and 9.83 ms per round respectively. The lower acceptance explains the slower output despite similar per-round time. Keeping the GDN input projection in BF16 recovered 3.73–3.74 tokens per round and finished about a second ahead of Seppia. It still falls short of the accuracy gate. This is a performance replay of one SWE-bench Verified task. We did not grade the Django responses.

### How much text repeats?

An [additional replay](django-repetition.csv) matched the 4,096-token streamed text hash for all seven configurations below. Each percentage counts distinct overlapping character windows divided by all windows of the stated length, including reasoning. The script discards the text after counting.

| 32K cached replay | tok/s | Distinct 32 characters | Distinct 128 | Distinct 512 |
|---|---:|---:|---:|---:|
| Wide | 398.9 | 65.94% | 73.85% | 90.11% |
| Wide, FP8 | 316.9 | 96.08% | 99.84% | 100.00% |
| Wide, FP8 with BF16 GDN input | 372.9 | 71.41% | 86.91% | 100.00% |
| Seppia stock INT8 draft | 339.3 | 77.92% | 88.27% | 97.31% |
| Seppia curve INT8 draft | 335.0 | 76.17% | 86.45% | 97.45% |
| Seppia stock BF16 draft | 328.7 | 79.69% | 89.61% | 98.33% |
| Seppia curve BF16 draft | 338.4 | 75.82% | 85.24% | 97.93% |

The wide response repeats more text than Seppia's, especially over shorter windows. Repeated spans can make suffix lookup and speculative prediction easier. The 399 tok/s figure describes this particular completion. It cannot by itself identify the speed difference on identical generated tokens. Window counts also cannot distinguish repeated code from a reasoning loop. The [uncached Seppia outlier](verification-cost.md#how-the-selector-behaves-at-longer-contexts) was substantially more repetitive.

## Where arithmetic changes

The [patch](../../../scripts/qwen4-fp8.patch) applies after [wide](../../../scripts/qwen4-wide.patch). It keeps the Unsloth IQ4_XS target, Q4_K expert down projections, host IQ4_NL n-grams, INT8 KV and seven-node Q4 DFlash2 tree. No new model file is needed. At launch the worker expands eligible packed dense weights through the existing half converter, then [packs each row into E4M3](../../../scripts/prefill_fp8.cuh) with an FP32 scale. The scaled copies are additional GPU storage. Graph verification keeps the original packed weights and kernels.

* The full experiment caches 300 matrices, 1,505 MiB before workspace. These include GDN, attention, hyper-connection up and shared expert projections. It changes eligible prefill calls above the small-row dispatch. The FP32-output path and routed expert kernels stay unchanged.
* The mixed experiment excludes the 30 GDN Q5_K input matrices of shape 12,288 × 2,048. Those calls use BF16 operands and FP32 compute. The remaining 270 cached matrices take 783.6 MiB.
* Each affected call converts BF16 input rows to E4M3. The SM89 cuBLASLt operation uses FP32 compute with fast accumulation disabled and BF16 output. A separate kernel applies both row scales and rounds back to BF16. The worker reuses one plan per padded shape. There is no calibration dataset.

The [CUDA test](../../../scripts/check_fp8.cu) compares every packed byte with a host E4M3 conversion. It checks zero rows, padding, 65/128/2,048 rows and widths 512/2,048/4,096. It checks 30 independently scaled dot products per shape against an absolute tolerance of 0.0001 plus 0.8% of the reference magnitude. All nine shapes passed. These checks validate the implementation of the chosen arithmetic. They leave quantization error relative to the original model to the end-to-end comparison.

## Profiles and accuracy

The 128-token Systems capture used the same cached prompt. The wide trace had 239.6 ms of GEMM and split-K kernels. The FP8 trace had 165.9 ms, including 1,200 SM89 E4M3 GEMMs totaling 116.5 ms. Its input packs and output rescaling took 7.0 and 19.3 ms respectively, counted under Other in the CSV. The earlier Seppia trace had 168.7 ms of GEMM and split-K. The FP8 worker still spent 306.5 ms in routed experts, 200.1 ms in sparse attention and 77.5 ms in GDN WY, against 298.7, 168.0 and 60.8 ms in [Seppia](tuned.md). Separate profiled traces have different clock and tracing overhead. They should not be subtracted directly from HTTP times.

Nsight Compute measured the new kernels on a synthetic 2,048 × 2,048 input and 12,288 × 2,048 projection. One-time weight packing took 81.2 µs. Activation packing took 14.8 µs at 82% DRAM throughput. Output scaling took 90.7–90.9 µs at 95% DRAM throughput. All five captures reported zero spills. Folding output scaling into a consumer could avoid the extra BF16 read/write. Even completely removing the measured 19.3 ms of scaling would leave a substantial latency gap.

The [existing protocol](../followup/README.md) grades one nearly deterministic greedy response per task, with 8,192 context, no thinking, no cached tokens and a 512-token limit. Both variants passed the input and hash checks. The isolated Docker grader passed all five controls. The BF16 GDN input variant matched 94 of 164 stock qwen4_fast answers, gained tasks 12, 83 and 127 and lost 108 and 130. The all-eligible FP8 path matched 99, gained 83 and lost 108 and 130. Median task TTFT and decode were 58.6 ms / 713.9 tok/s and 57.2 ms / 708.2 tok/s respectively. These short-task medians are distinct from the nine timing requests at full context capacity.

## Reproduce

Run the [pinned Windows setup](tuned-reproduction.md) first. Use an x64 VS developer shell with CUDA 13.5, Nsight Systems 2026.5.2 and Nsight Compute 2026.4.1. Keep the 4080 free. The measurements and the profiler commands run separately. The first pair includes wide and Seppia as controls. The FP8 worker requires the full-residency IQ4 profile, a 2,048-row chunk and additional VRAM headroom.

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$py = '.venv/Scripts/python.exe'
& $py -X utf8 scripts/build_prefill.py --wide
& $py -X utf8 scripts/build_prefill.py --fp8
nvcc -O3 -std=c++17 --use_fast_math -arch=sm_89 scripts/check_fp8.cu -lcublasLt -o .runtime/prefill/check-fp8.exe
& .runtime/prefill/check-fp8.exe
& $py -X utf8 scripts/prefill_bench.py --tag fpA --repeats 2 256-5-0-2048-1 256-5-0-2048-1-fp8 256-5-0-2048-1-3-fp8 seppia
& $py -X utf8 scripts/prefill_bench.py --tag fpB --repeats 2 seppia 256-5-0-2048-1-3-fp8 256-5-0-2048-1-fp8 256-5-0-2048-1
& $py -X utf8 scripts/tuned_accuracy.py 256-5-0-2048-1-3-fp8 256-5-0-2048-1-fp8
ncu --kernel-name-base demangled --kernel-name 'regex:.*fp8pf::.*' --launch-count 5 --section SpeedOfLight --section Occupancy --section LaunchStats --section SchedulerStats --section WarpStateStats --section MemoryWorkloadAnalysis -o .runtime/prefill/ncu-fp8 .runtime/prefill/check-fp8.exe profile
ncu --import .runtime/prefill/ncu-fp8.ncu-repz --csv --page details | Set-Content -Encoding utf8 .runtime/prefill/ncu-fp8.csv
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop --export=sqlite --output=.runtime/prefill/e4m3 $py -X utf8 scripts/prefill_bench.py --trace --tag e4profile 256-5-0-2048-1-fp8
& $py -X utf8 scripts/prefill_results.py --export-fp8
```

The following commands work offline with only the tracked CSVs and Python 3.13. The checks include the [Seppia selector study](verification-cost.md). The chart uses the two 4,096-token runs per setting and the separate 164-task grades.

```powershell
python -I -S scripts/verify_experiments.py
python -I -S scripts/plot_experiments.py
```
