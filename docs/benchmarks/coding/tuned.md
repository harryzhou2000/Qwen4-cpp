# IQ4 coding comparison on the RTX 4080

[Methods and paired measurements](prefill.md) · [All controls](prefill-tables.md) · [Tuned requests](tuned-matrix.csv)

![Time to first delta and output throughput across prefix lengths](tuned.svg)

## HumanEval

The accuracy gate uses all 164 tasks at 8K capacity. Timings here follow the original coding matrix at 536,576 capacity, with three repeats each of tasks 0, 32 and 161. TTFT is the median. Decode is the sum of tokens after the first divided by the corresponding total response time after the first delta.

| Profile | Pass@1 | TTFT (ms) | Decode (tok/s) |
|---|---:|---:|---:|
| Stock qwen4_fast | 152/164 | 66.5 | 684.1 |
| Tuned qwen4_fast | 152/164 | 76.8 | 683.4 |
| Seppia BF16 dense | 154/164 | 81.3 | 508.0 |

## SWE Django

Cells give TTFT in seconds, decode tokens/s and output token count. Each row uses the same prompt across engines. qwen4_fast reuses the stated multiple of 1,024. Seppia reuses 22 more tokens on cached requests. The 0K case has no prime. A stop or the remaining context budget can shorten the response.

| Cached | Stock qwen4_fast | Tuned qwen4_fast | Seppia BF16 dense |
|---:|---:|---:|---:|
| 0K | 1.496 / 376.7 / 4096 | 1.006 / 361.1 / 4096 | 2.403 / 230.5 / 4096 |
| 32K | 1.616 / 375.6 / 4096 | 1.050 / 398.9 / 4096 | 0.768 / 311.2 / 4096 |
| 64K | 1.709 / 345.0 / 4096 | 1.089 / 364.7 / 4096 | 0.809 / 288.2 / 4096 |
| 128K | 1.946 / 325.6 / 4096 | 1.119 / 340.8 / 4096 | 0.819 / 288.7 / 4096 |
| 256K | 2.430 / 332.1 / 4096 | 1.230 / 352.1 / 4096 | 0.914 / 309.0 / 4096 |
| 512K | 3.161 / 326.4 / 4045 | 1.458 / 306.3 / 4045 | 1.076 / 278.2 / 4053 |

The [stock](measurements.csv) and [BF16 dense Seppia](precision-speed.csv) rows are archived runs. Seppia uses FP8 KV and an INT8 draft. Both qwen4_fast paths use INT8 KV and the same Q4 draft. These single trajectories can differ in content and acceptance. Compare the [fresh 32K pairs](prefill.md) for interleaved timings.
