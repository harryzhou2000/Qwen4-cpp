# IQ4 coding comparison on the RTX 4080

[Methods and paired measurements](prefill.md) · [All controls](prefill-tables.md) · [Tuned requests](tuned-matrix.csv) · [Wide requests](wide-matrix.csv)

![Time to first delta and output throughput across prefix lengths](tuned.svg)

## HumanEval

The accuracy gate uses all 164 tasks at 8K capacity. Timings here follow the original coding matrix at 536,576 capacity, with three repeats each of tasks 0, 32 and 161. TTFT is the median. Decode is the sum of tokens after the first divided by the corresponding total response time after the first delta.

| Profile | Pass@1 | TTFT (ms) | Decode (tok/s) |
|---|---:|---:|---:|
| Stock qwen4_fast | 152/164 | 66.5 | 684.1 |
| Tuned qwen4_fast | 152/164 | 76.8 | 683.4 |
| Wide qwen4_fast | 152/164 | 71.1 | 682.7 |
| Seppia BF16 dense | 154/164 | 81.3 | 508.0 |

## SWE Django

Cells give TTFT in seconds, decode tokens/s and output token count. Each row uses the same prompt across engines. qwen4_fast reuses the stated multiple of 1,024. Seppia reuses 22 more tokens on cached requests. The 0K case has no prime. A stop or the remaining context budget can shorten the response.

| Cached | Stock qwen4_fast | Tuned qwen4_fast | Wide qwen4_fast | Seppia BF16 dense |
|---:|---:|---:|---:|---:|
| 0K | 1.496 / 376.7 / 4096 | 1.006 / 361.1 / 4096 | 0.894 / 360.8 / 4096 | 2.403 / 230.5 / 4096 |
| 32K | 1.616 / 375.6 / 4096 | 1.050 / 398.9 / 4096 | 0.940 / 399.3 / 4096 | 0.768 / 311.2 / 4096 |
| 64K | 1.709 / 345.0 / 4096 | 1.089 / 364.7 / 4096 | 0.970 / 363.8 / 4096 | 0.809 / 288.2 / 4096 |
| 128K | 1.946 / 325.6 / 4096 | 1.119 / 340.8 / 4096 | 1.034 / 338.8 / 4096 | 0.819 / 288.7 / 4096 |
| 256K | 2.430 / 332.1 / 4096 | 1.230 / 352.1 / 4096 | 1.108 / 352.6 / 4096 | 0.914 / 309.0 / 4096 |
| 512K | 3.161 / 326.4 / 4045 | 1.458 / 306.3 / 4045 | 1.305 / 306.3 / 4045 | 1.076 / 278.2 / 4053 |

The [stock](measurements.csv) and [BF16 dense Seppia](precision-speed.csv) rows are archived runs. Seppia uses FP8 KV and an INT8 draft. All qwen4_fast paths use INT8 KV and the same Q4 draft. Wide changes the prefill expert kernels on top of tuned. The dashed line overlaps tuned where decode speeds agree. These single trajectories can differ in content and acceptance. Compare the [fresh 32K pairs](prefill.md) for interleaved timings.

## 32K prefill in Nsight Systems

Summed GPU kernel durations in milliseconds through the first target token selection. These separate traces include profiling overhead. Concurrent kernels can overlap. See the [original](profile32-kernels.csv) and [new](prefill-kernels.csv) per-kernel counters.

| Group | Stock (q1) | Tuned (qselected) | Wide (qwide) | Seppia (s2) |
|---|---:|---:|---:|---:|
| Routed expert GEMMs | 772.6 | 448.7 | 289.0 | 298.7 |
| Sparse attention | 216.2 | 188.4 | 190.7 | 168.0 |
| GEMM and split-K | 260.3 | 245.0 | 239.6 | 168.7 |
| Projection conversions | 125.3 | 61.8 | 57.8 | 74.1 |
| Index scoring and selection | 108.1 | 25.3 | 24.4 | 22.6 |
| GDN WY | 70.9 | 75.9 | 74.2 | 60.8 |
| Other | 116.4 | 168.6 | 156.6 | 143.9 |
| Sum | 1,670.0 | 1,213.6 | 1,032.5 | 936.7 |
| Launches | 48,961 | 10,645 | 10,645 | 12,346 |
