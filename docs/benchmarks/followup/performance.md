# Measured 16 GiB budget

SWE cells show first generated delta in seconds / decode tokens per second. K = 1,024 cached tokens before the fixed 8,192-token message. HE uses three passes per task, pooled decode speed and median TTFT. Peak includes startup and other board use.

| Profile | Peak MiB | HE tok/s | HE ms | 0K | 32K | 64K | 128K | 256K | 512K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen4_fast-plain-0 | 14998 | 103.5 | 283.7 | 2.43 / 112.3 | 2.53 / 106.0 | 2.62 / 110.9 | 2.89 / 109.6 | 3.29 / 101.9 | 4.28 / 101.6 |
| qwen4_fast-dflash2-7 | 14998 | 256.1 | 277.5 | 2.42 / 211.3 | 2.50 / 216.1 | 2.60 / 213.0 | 2.85 / 202.0 | 3.35 / 204.7 | 4.14 / 192.4 |
| seppia-plain-0 | 15020 | 128.2 | 272.9 | 2.13 / 126.5 | 2.13 / 130.5 | 2.16 / 125.8 | 2.18 / 124.8 | 2.25 / 122.9 | 2.43 / 119.1 |
| seppia-mtp-3 | 15226 | 205.4 | 295.8 | 2.28 / 175.3 | 2.26 / 140.4 | 2.29 / 129.9 | 2.33 / 131.2 | 2.39 / 115.1 | 2.57 / 108.3 |
| seppia-dflash2-7 | 15100 | 232.5 | 287.4 | 2.28 / 175.0 | 2.30 / 177.4 | 2.29 / 177.4 | 2.34 / 174.4 | 2.41 / 167.5 | 2.58 / 170.5 |
| strata-plain-0 | 13620 | 40.0 | 1004.1 | 3.68 / 51.0 | 3.62 / 45.4 | 3.55 / 44.9 | 3.70 / 46.2 | 4.01 / 48.3 | 4.47 / 44.2 |
| strata-mtp-3 | 13624 | 40.4 | 1065.7 | 3.83 / 43.9 | 3.72 / 46.2 | 3.82 / 44.6 | 3.91 / 42.9 | 4.18 / 43.5 | 4.73 / 41.0 |
| strata-dflash2-7 | 13652 | 43.4 | 1041.4 | 3.98 / 49.5 | 3.77 / 45.1 | 3.75 / 45.6 | 3.87 / 49.1 | 4.17 / 47.9 | 4.71 / 43.9 |
| llama-plain-0 | 15322 | 51.2 | 796.1 | 12.94 / 48.3 | 13.09 / 48.7 | 12.98 / 48.0 | 13.11 / 47.9 | 13.36 / 45.4 | 15.65 / 40.8 |
| llama-mtp-3 | 15369 | 69.8 | 991.2 | 15.41 / 49.9 | 15.26 / 47.3 | 15.42 / 49.0 | 16.07 / 55.8 | 16.25 / 44.7 | 18.37 / 43.3 |
| llama-dflash2-7 | 15060 | 46.4 | 889.5 | 14.87 / 31.0 | 13.83 / 27.8 | 13.83 / 26.6 | 14.49 / 25.3 | 15.38 / 26.1 | 16.41 / 25.7 |

## Comparison with the 32 GiB run

Both configurations reserve 536,576 positions. Each cell is budgeted decode speed as a percentage of full-memory speed. The last column gives budgeted 512K priming seconds, which can include earlier prefix reuse.

| Profile | HE | 0K | 32K | 64K | 128K | 256K | 512K | Prime s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen4_fast-plain-0 | 59% | 68% | 65% | 68% | 70% | 68% | 74% | 90.3 |
| qwen4_fast-dflash2-7 | 37% | 56% | 58% | 62% | 62% | 62% | 59% | 90.5 |
| seppia-plain-0 | 74% | 77% | 80% | 78% | 79% | 79% | 80% | 137.4 |
| seppia-mtp-3 | 47% | 59% | 67% | 76% | 74% | 75% | 76% | 145.5 |
| seppia-dflash2-7 | 45% | 63% | 55% | 56% | 57% | 58% | 57% | 143.6 |
| strata-plain-0 | 23% | 30% | 28% | 28% | 31% | 35% | 38% | 113.3 |
| strata-mtp-3 | 11% | 17% | 18% | 18% | 18% | 19% | 20% | 120.5 |
| strata-dflash2-7 | 8% | 16% | 15% | 14% | 17% | 18% | 20% | 118.3 |
| llama-plain-0 | 42% | 42% | 43% | 44% | 45% | 47% | 50% | 849.2 |
| llama-mtp-3 | 33% | 33% | 33% | 33% | 41% | 37% | 47% | 1042.6 |
| llama-dflash2-7 | 24% | 26% | 26% | 23% | 22% | 24% | 25% | 927.0 |
