# IQ4 coding measurements

SWE cells show seconds to first generated delta / decode tokens per second. HumanEval aggregates three trials per task across IDs 0, 32 and 161. TTFT is the median. Rates divide total tokens after the first by total streaming seconds after the first delta.

## Windows, 524K capacity

| Engine | Mode | HE tok/s | HE TTFT ms | 0K | 32K | 64K | 128K | 256K | 512K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Seppia | plain | 173.7 | 66.0 | 0.73 / 165 | 0.76 / 163 | 0.77 / 161 | 0.81 / 158 | 0.87 / 155 | 1.06 / 150 |
| Seppia | mtp | 436.1 | 63.2 | 0.74 / 297 | 0.77 / 210 | 0.77 / 170 | 0.79 / 178 | 0.87 / 153 | 1.03 / 143 |
| Seppia | dflash2 | 517.7 | 66.4 | 2.39 / 276 | 0.75 / 320 | 0.78 / 318 | 0.81 / 303 | 0.90 / 291 | 1.07 / 297 |
| llama.cpp | plain | 121.1 | 136.5 | 1.46 / 115 | 1.61 / 113 | 1.72 / 110 | 1.99 / 105 | 2.53 / 97 | 3.91 / 82 |
| llama.cpp | mtp | 210.3 | 164.4 | 1.77 / 150 | 1.78 / 144 | 1.93 / 147 | 2.28 / 135 | 2.88 / 120 | 4.34 / 93 |
| llama.cpp | dflash2 | 194.6 | 172.9 | 1.77 / 119 | 1.77 / 105 | 1.84 / 114 | 2.13 / 113 | 2.67 / 111 | 4.05 / 102 |
| qwen4_fast | plain | 174.0 | 65.7 | 1.49 / 166 | 1.63 / 164 | 1.72 / 163 | 1.96 / 157 | 2.38 / 150 | 3.34 / 138 |
| qwen4_fast | dflash2 | 684.1 | 66.5 | 1.50 / 377 | 1.62 / 376 | 1.71 / 345 | 1.95 / 326 | 2.43 / 332 | 3.16 / 326 |
| Strata | plain | 177.1 | 129.9 | 1.11 / 169 | 1.14 / 164 | 1.21 / 160 | 1.35 / 151 | 1.62 / 137 | 2.20 / 116 |
| Strata | mtp | 361.8 | 135.4 | 1.12 / 256 | 1.15 / 255 | 1.21 / 246 | 1.35 / 239 | 1.61 / 226 | 2.21 / 207 |
| Strata | dflash2 | 534.2 | 133.6 | 1.13 / 319 | 1.17 / 307 | 1.22 / 316 | 1.35 / 282 | 1.63 / 266 | 2.21 / 220 |

## 512K cache and memory

Prefill rates use backend counters. Stream end includes TTFT and excludes priming. Memory includes other board usage.

| Engine | Mode | Hit | New | Prefill tok/s | Generated | Stream end (s) | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| llama.cpp | dflash2 | 524310 | 8205 | 2152 | 4061 | 43.96 | 29084 |
| llama.cpp | mtp | 524310 | 8205 | 2005 | 4061 | 48.14 | 30194 |
| llama.cpp | plain | 524310 | 8205 | 2245 | 4061 | 53.45 | 27674 |
| qwen4_fast | dflash2 | 524288 | 8227 | 3787 | 4045 | 15.55 | 26988 |
| qwen4_fast | plain | 524288 | 8227 | 3788 | 4045 | 32.63 | 26988 |
| Seppia | dflash2 | 524310 | 8205 | 8330 | 4053 | 14.73 | 25740 |
| Seppia | mtp | 524310 | 8205 | 8424 | 4053 | 29.31 | 25866 |
| Seppia | plain | 524310 | 8205 | 8415 | 4061 | 28.20 | 24940 |
| Strata | dflash2 | 524310 | 8205 | 3942 | 4053 | 20.66 | 28470 |
| Strata | mtp | 524310 | 8205 | 3949 | 4053 | 21.75 | 29072 |
| Strata | plain | 524310 | 8205 | 3951 | 4053 | 36.98 | 27824 |

## Matched 80K capacity

| Engine | Mode | HE tok/s | HE TTFT ms | 0K | 64K |
|---|---|---:|---:|---:|---:|
| qwen4_fast | dflash2 | 681.7 | 66.9 | 1.02 / 361 | 1.21 / 364 |
| WSL2 | dflash2 | 681.2 | 67.1 | 1.01 / 361 | 1.18 / 363 |

## Speculation calibration

Median output tokens/s at 64K cached plus 8K fresh. Parentheses show trial counts. A cap excludes the anchor.

| Method | Cap | Seppia | llama.cpp | Strata | qwen4_fast | Relative speed¹ |
|---|---:|---:|---:|---:|---:|---:|
| plain | 0 | 141.8 (2) | 113.9 (1) | 162.9 (1) | 161.3 (1) | 1.000× |
| mtp | 1 | 149.0 (1) | 132.8 (1) | 214.1 (1) | — | 1.172× |
| mtp | 2 | 151.1 (1) | 141.8 (1) | 246.7 (3) | — | 1.262× |
| mtp | 3 | 158.2 (3) | 159.0 (3) | 253.2 (3) | — | 1.343× |
| mtp | 4 | 152.4 (3) | 156.3 (3) | 236.4 (1) | — | 1.289× |
| mtp | 6 | 161.3 (1) | 148.1 (1) | — | — | — |
| dflash2 | 3 | 233.8 (1) | 128.8 (1) | 285.4 (1) | — | 1.484× |
| dflash2 | 5 | 242.1 (3) | 118.4 (1) | 306.7 (1) | — | 1.495× |
| dflash2 | 7 | 238.6 (3) | 115.7 (1) | 290.4 (1) | 286.5 (1) | 1.450× |

¹ Geometric mean of speedups over plain on the three engines with adjustable caps. Six-step MTP is exploratory. qwen4_fast has a fixed DFlash2 block.
