# Qwen4 IQ4 correctness and low-memory performance

[HumanEval results](scores.md) · [All pairs](pairs.csv) · [Quantized paths and online reports](paths.md) · [Reproduction](reproduce.md) · [Original 32 GiB campaign](../coding/README.md)

## HumanEval-164

On 12 December 2026 we collected one greedy attempt per task per supported Windows profile, 1,804 in total, on the 32 GiB RTX 4080. All requests used fresh prompts with thinking off. Scores below are original HumanEval tests passed out of 164. The [task data](humaneval.csv) include output and program hashes. No generated code is published.

| Engine | Plain | MTP-3 | DFlash2-7 |
|---|---:|---:|---:|
| qwen4_fast | 152 | unavailable | 152 |
| Seppia | 149 | 149 | 148 |
| Strata | 151 | 153 | 153 |
| llama.cpp | 152 | 150 | 150 |

All 11 profiles passed the same 142 tasks and failed the same nine. The other 13 tasks determined the ranking. A single task moves pass@1 by 0.61 percentage points. Strata recorded the highest observed score, but the differences are too small to establish a general quality advantage.

Greedy decoding here is **nearly deterministic**. There was no repeated accuracy run. Concurrency one still allows different internal verification batch sizes. Relative to plain, qwen4_fast DFlash2 changed five answers and zero verdicts. Seppia MTP changed 47 answers, gained two passes and lost two. Both Strata speculative profiles gained tasks 75 and 83. llama.cpp DFlash2 gained two and lost four. A raw change includes formatting. Each comparison combines the engine's kernels, rounding, packing and verification behavior.

The closest published RTX 3090 IQ4 runs scored 151 for both qwen4_fast and Strata. Local DFlash2 gained four and lost three tasks for qwen4_fast, and gained three and lost one for Strata. See the [published task data](online.csv) and [protocol differences](paths.md#external-results).
