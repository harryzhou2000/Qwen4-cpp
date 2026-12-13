# qwen4_fast prefill and decode controls

[Method and interpretation](prefill.md) · [Per-request counters](prefill.csv) · [Kernel counters](prefill-kernels.csv)

Cases list query limit, prefill expert mode and optional decode mode, chunk size, packed KV conversion and [projection precision](tuned-reproduction.md#additional-scheduling-and-precision-controls). A decode field enables frontend token reuse even for mode 0. The default chunk here is 2,048. Medians exclude profiler runs. Text matches compare SHA-256 against the reference at the same depth and output length.

## 32K cached + 8K input

| Case | Median prime (s) | Backend prefill (ms) | TTFT (ms) | Decode (tok/s) | Peak board (MiB) | Text matches |
|---|---:|---:|---:|---:|---:|---:|
| reference | 4.345 | 1106.6 | 1185.0 | 398.8 | 27,775 | 6/6 |
| 0-0 | 4.330 | 1101.2 | 1181.7 | 399.3 | 27,775 | 3/3 |
| 0-1 | 4.575 | 1168.7 | 1257.4 | 399.0 | 27,775 | 3/3 |
| 0-2 | 4.832 | 1231.6 | 1314.2 | 399.1 | 27,775 | 3/3 |
| 0-3 | 4.275 | 1090.1 | 1174.4 | 396.9 | 27,775 | 3/3 |
| 0-4 | 4.267 | 1095.2 | 1169.0 | 398.5 | 27,775 | 3/3 |
| 256-0 | 4.045 | 1024.7 | 1102.3 | 400.0 | 27,799 | 3/3 |
| 256-0-0 | 4.040 | 1028.6 | 1065.0 | 399.1 | 27,188 | 3/3 |
| 256-0-0-2048-1 | 4.012 | 1017.2 | 1052.7 | 400.0 | 27,188 | 6/6 |
| 256-0-0-2048-1-1 | 3.924 | 1001.1 | 1038.4 | 350.2 | 27,188 | 0/3 |
| 256-0-0-2048-1-2 | 4.203 | 1039.1 | 1075.2 | 361.3 | 27,194 | 0/3 |
| 256-0-0-2048-1-3 | 3.987 | 1009.9 | 1046.3 | 369.2 | 27,188 | 0/3 |
| 256-0-0-4096 | 4.034 | 1023.5 | 1058.1 | 350.6 | 27,966 | 0/3 |
| 256-0-0-4096-1 | 3.988 | 1011.8 | 1056.1 | 350.4 | 27,966 | 0/3 |
| 256-0-1 | 4.038 | 1030.2 | 1068.0 | 398.8 | 27,188 | 3/3 |
| 256-0-2 | 4.091 | 1032.7 | 1069.1 | 392.5 | 27,188 | 3/3 |
| 256-0-3 | 4.054 | 1034.5 | 1086.1 | 393.7 | 27,188 | 3/3 |
| 256-0-4 | 4.061 | 1031.9 | 1067.8 | 401.0 | 27,188 | 4/4 |
| 256-0-8-2048-1 | 4.006 | 1023.2 | 1062.8 | 399.0 | 27,188 | 3/3 |
| 256-3 | 3.966 | 1003.2 | 1110.8 | 396.6 | 27,799 | 3/3 |
| 256-4 | 4.019 | 1014.8 | 1125.9 | 397.1 | 27,685 | 3/3 |
| 512-0 | 4.022 | 1022.8 | 1120.9 | 397.9 | 27,799 | 3/3 |
| 64-0 | 4.078 | 1037.5 | 1125.4 | 397.5 | 27,799 | 3/3 |
| seppia | 5.503 | 912.0 | 951.2 | 311.7 | 20,430 | — |

Decode uses the 4096-token runs only.

## 512K cached + 8K input

| Case | Median prime (s) | Backend prefill (ms) | TTFT (ms) | Decode (tok/s) | Peak board (MiB) | Text matches |
|---|---:|---:|---:|---:|---:|---:|
| reference | 88.627 | 1738.0 | 2783.4 | 250.1 | 27,775 | 1/1 |
| 256-0 | 72.817 | 1293.8 | 2573.4 | 255.7 | 27,188 | 1/1 |
| 256-0-0-2048-1 | 71.870 | 1277.8 | 1427.1 | 256.3 | 27,188 | 1/1 |

Decode uses the 128-token runs only.

## HumanEval pass@1

One greedy completion per task. Latency and decode are task medians. Gains and losses list task numbers against stock qwen4_fast.

| Case | Passed | Same answers | Gained | Lost | TTFT (ms) | Decode (tok/s) |
|---|---:|---:|---|---|---:|---:|
| 256-0-0-2048-1 | 152/164 | 164/164 | — | — | 71.9 | 714.8 |
| 256-0-0-2048-1-1 | 151/164 | 104/164 | 12, 81, 93 | 75, 108, 147, 157 | 69.1 | 712.0 |
| 256-0-0-2048-1-2 | 152/164 | 105/164 | 12, 83 | 75, 130 | 69.8 | 712.3 |
| 256-0-0-2048-1-3 | 153/164 | 112/164 | 83, 132 | 108 | 70.4 | 705.5 |
