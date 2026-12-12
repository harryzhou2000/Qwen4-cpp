# HumanEval correctness

One greedy completion per task. Changes count different raw text hashes versus the same engine in plain mode. Wins and losses compare test outcomes on the same task.

| Engine | Mode | Passed / 164 | Pass@1 | Changed | Wins | Losses | At limit |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen4_fast | plain-0 | 152 | 92.68% | 0 | 0 | 0 | 2 |
| qwen4_fast | dflash2-7 | 152 | 92.68% | 5 | 0 | 0 | 2 |
| Strata | plain-0 | 151 | 92.07% | 0 | 0 | 0 | 1 |
| Strata | mtp-3 | 153 | 93.29% | 47 | 2 | 0 | 1 |
| Strata | dflash2-7 | 153 | 93.29% | 44 | 2 | 0 | 1 |
| Seppia | plain-0 | 149 | 90.85% | 0 | 0 | 0 | 2 |
| Seppia | mtp-3 | 149 | 90.85% | 47 | 2 | 2 | 2 |
| Seppia | dflash2-7 | 148 | 90.24% | 45 | 2 | 3 | 1 |
| llama.cpp | plain-0 | 152 | 92.68% | 0 | 0 | 0 | 1 |
| llama.cpp | mtp-3 | 150 | 91.46% | 36 | 1 | 3 | 1 |
| llama.cpp | dflash2-7 | 150 | 91.46% | 39 | 2 | 4 | 2 |

All profiles passed 142 tasks. Shared failures were 81, 91, 93, 97, 118, 120, 127, 132, 145.

## Failures by profile

| Profile | Assertion | Syntax | Exception | Timeout | Additional failed IDs beyond shared failures |
|---|---:|---:|---:|---:|---|
| qwen4_fast-dflash2-7 | 10 | 1 | 1 | 0 | 12, 83, 101 |
| qwen4_fast-plain-0 | 10 | 1 | 1 | 0 | 12, 83, 101 |
| seppia-dflash2-7 | 14 | 1 | 1 | 0 | 12, 75, 83, 101, 108, 130, 147 |
| seppia-plain-0 | 13 | 0 | 2 | 0 | 83, 101, 108, 113, 129, 130 |
| seppia-mtp-3 | 13 | 1 | 1 | 0 | 12, 75, 83, 101, 108, 130 |
| strata-dflash2-7 | 9 | 1 | 1 | 0 | 12, 130 |
| strata-plain-0 | 10 | 1 | 2 | 0 | 12, 75, 83, 130 |
| strata-mtp-3 | 9 | 1 | 1 | 0 | 12, 130 |
| llama-dflash2-7 | 11 | 2 | 1 | 0 | 4, 12, 32, 69, 130 |
| llama-plain-0 | 9 | 2 | 1 | 0 | 12, 83, 157 |
| llama-mtp-3 | 11 | 2 | 1 | 0 | 12, 101, 108, 130, 157 |

## Published RTX 3090 IQ4 comparison

Both published runs passed 151. Gains and losses list task IDs relative to that engine’s published result. See the [protocol notes](README.md) before interpreting differences.

| Local profile | Gains | Losses |
|---|---|---|
| qwen4_fast-dflash2-7 | 75, 108, 129, 130 | 12, 83, 127 |
| qwen4_fast-plain-0 | 75, 108, 129, 130 | 12, 83, 127 |
| strata-dflash2-7 | 75, 108, 157 | 81 |
| strata-plain-0 | 108, 157 | 81, 83 |
| strata-mtp-3 | 75, 108, 157 | 81 |
