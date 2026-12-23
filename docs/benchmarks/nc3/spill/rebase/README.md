# Cascade 3 on a single RTX 4080 with Seppia 0.8.2

**[See the new 0.8.3 measurements](final/README.md).** The memory planner changed how many experts stay on the GPU during speculative decoding.

**Hybrid drafting led at 32K and on HumanEval. Target-only was the fastest Seppia mode at 64K.** Among resident Seppia modes, hybrid reached 178.2 tok/s at 32K and 388.2 tok/s on HumanEval. DFlash2 by itself gained 2.6% at 32K and lost 1.8% at 64K. Under a 15 GiB model placement limit, target-only decoding was faster at both lengths. ExLlamaV3 reached the first token sooner in all four matched resident comparisons.

**For a constrained card, try target-only with a full host copy first.** With 15 GiB of model placement, using 4.71 GiB of pinned host memory for experts delivered 82.2 tok/s at 64K, up from 51.9 tok/s with a 1 GiB host limit. Both generated the same answer.

[Measured revision](https://github.com/harryzhou2000/seppia/tree/ae2c572ec430772a61f46f387023e8c77e1b98e3) · [Reproduce](../reproduce.md) · [Test results and limitations](validation.md) · [Why the rebase changed the answers](router.md) · [Previous measurements](../README.md)

![Time to first token and decode speed for the 32K and 64K Django prompts](coding.svg)

The [rollback telemetry fix](https://github.com/harryzhou2000/seppia/commit/b453b05bc186cddab92df5bcc785580fb6509722) followed this measurement. A later integration also changed startup, checkpoint transfers and draft headroom. [The follow-up campaign](final/README.md) reports its own timings and HumanEval results.

## Setup

The target was [Nemotron-Labs Cascade 3 30B-A3B EXL3 4.50 bpw SC-H8](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8/tree/e776cfd4361a83563554633360e9875053786152). The [DFlash2 drafter](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw/tree/1db54525569d42d426526d58fb274b5eda44338e) used 8.0 bpw EXL3 files. Both engines used one active request, 8-bit target KV, greedy decoding, a closed thinking block, and adaptive proposals up to seven tokens. Seppia expanded the draft projections to BF16 at load. Hybrid combines Seppia’s suffix matcher with DFlash2. Suffix-only uses the matcher without the neural drafter. The [ExLlamaV3 1.7.5 comparison](../exllama.md) used its native Q8 cache and dynamic drafting settings.

Inference ran on a **modified 31.99 GiB RTX 4080** under Windows. A stock 16 GiB 4080 cannot fit the fully resident target. The constrained results simulate a placement limit on the larger card. All expert arithmetic stayed on the same GPU. The CPU supplied compressed weight data on cache misses.

## Live coding measurements

Each cell gives **TTFT in seconds / output tok/s**. The last column lists the separate 32K and 64K priming times in seconds. Every row in this table uses the median of three fresh processes per case. The chart above shows the first eight rows. Load, warmup, the primer and an intervening unrelated request are excluded from scored latency.

| Engine and placement | Draft | 32K + 8K | 64K + 8K | Prime 32K / 64K |
|---|---|---:|---:|---:|
| Seppia resident | Off | 2.01 / 161.0 | 2.45 / 154.3 | 6.91 / 15.36 |
| Seppia resident | DFlash2 | 2.02 / 165.2 | 2.47 / 151.5 | 6.94 / 15.50 |
| Seppia resident | Suffix | 2.00 / 175.4 | 2.45 / 153.1 | 6.89 / 15.36 |
| Seppia resident | Hybrid | 2.01 / 178.2 | 2.46 / 152.2 | 6.90 / 15.38 |
| ExLlamaV3 resident | Off | 1.35 / 161.2 | 1.52 / 156.8 | 4.52 / 9.70 |
| ExLlamaV3 resident | DFlash2 | 1.36 / 166.4 | 1.56 / 145.9 | 4.57 / 9.80 |
| Seppia 15 GiB, 1 GiB host limit | Off | 5.60 / 51.8 | 6.47 / 51.9 | 20.06 / 40.76 |
| Seppia 15 GiB, 1 GiB host limit | DFlash2 | 7.06 / 41.4 | 8.08 / 40.5 | 25.65 / 51.49 |
| Seppia 15 GiB, full host copy | Off | 3.63 / 82.9 | 4.28 / 82.2 | 12.81 / 26.84 |
| Seppia 15 GiB, full host copy | DFlash2 | 4.32 / 69.8 | 5.04 / 67.3 | 15.30 / 31.73 |

The [input builder](../../../../../scripts/coding_inputs.py) uses Django repository files at [14d026c](https://github.com/django/django/commit/14d026cccb144c6877294ba4cd4e03ebf0842498), a fixed acknowledgement and source excerpts for SWE-bench Verified issue `django__django-10554`. The size labels come from the original Qwen4 workload. **NC3 generated every answer live.** No other model provided the continuation. The requests asked for a diagnosis, patch and regression test. No SWE-bench tests were executed.

| Prompt | Actual NC3 IDs | Seppia hit / fresh | ExLlamaV3 hit / fresh | Seppia output | ExLlamaV3 output |
|---|---:|---:|---:|---:|---:|
| 32K + 8K | 39,904 | 31,824 / 8,080 | 31,744 / 8,160 | 1,024 | 1,024 |
| 64K + 8K | 72,319 | 64,240 / 8,079 | 64,000 / 8,319 | 686 | 1,024 |

An unrelated turn displaced the live state between the primer and follow-up. Both engines restored a real checkpoint. The different hit lengths reflect 16-token and 256-token boundaries. All 24 resident Seppia continuations and all 24 at 15 GiB in this table matched the resident target token for token within each length. The longest non-overlapping repeated spans were 94 and 162 characters. Neither answer repeated a 512-character window. The external engine used the same prompts but generated different answers, so comparisons between engines include differences in output length, text, KV math and timing boundaries.

Across three launches, resident Seppia decode ranged from 160.77 to 161.15 tok/s without drafting and 165.17 to 165.22 with DFlash2 at 32K. At 64K the ranges were 153.6–154.3 and 151.0–151.9 tok/s. Each comparison covers just one coding prompt.

DFlash2 accepted 539 tokens in 454 proposal rounds at 32K and 350 in 318 at 64K, about 1.19 and 1.10 accepted tokens per round. Verification, rollback and draft execution still consume time. With less memory the drafter also displaces routed experts. At 15 GiB the 64K case retained 2,024 of 2,944 slots without drafting and 1,806 with drafting.

As in the [earlier campaign](../README.md), the external reference is based on the same three runs per mode. The external measurements use the same input IDs as Seppia. The comparison was rebuilt to score token agreement against the current Seppia reference. ExLlamaV3's first 64K speculative TTFT was 4.51 seconds. Both later runs took about 1.56 seconds. The first run wrote two new Triton binaries. All timings are retained.

[Seppia coding rows](coding.csv) · [ExLlamaV3 coding rows](exllama-coding.csv) · [Placement and transfer counters](placement.csv)

## What the memory limit changes

![TTFT and decode rate for the same 64K cached answer at each placement](placement.svg)

Each pair is **target only / DFlash2**. CUDA memory is the device-wide reading reported on the first scored 64K turn. The pinned column covers only expert backing. These figures exclude the operating system’s file cache and other host allocations. Resident and 15 GiB rates are medians of three runs. The 8, 11 and 16 GiB rows are single runs.

| Model placement | Backing | Pinned GiB | GPU expert slots | CUDA GiB | 32K tok/s | 64K tok/s |
|---|---|---:|---:|---:|---:|---:|
| 8 GiB | Window | 0.77 / 0.77 | 710 / 564 | 8.74 / 8.80 | 24.8 / 19.6 | 25.1 / 19.5 |
| 11 GiB | Window | 0.77 / 0.77 | 1,218 / 1,087 | 11.75 / 11.81 | 31.8 / 26.9 | 32.4 / 26.1 |
| 15 GiB | Window | 0.77 / 0.77 | 2,024 / 1,806 | 15.70 / 15.76 | 51.8 / 41.4 | 51.9 / 40.5 |
| 15 GiB | Copy | 4.71 / 6.64 | 2,024 / 1,806 | 15.70 / 15.76 | 82.9 / 69.8 | 82.2 / 67.3 |
| 16 GiB | Window | 0.77 / 0.77 | 2,232 / 2,015 | 16.71 / 16.77 | 59.4 / 47.5 | 59.0 / 46.7 |
| 16 GiB | Copy | 3.47 / 5.40 | 2,232 / 2,015 | 16.71 / 16.77 | 91.2 / 77.7 | 89.5 / 75.0 |
| Resident | None | 0.00 / 0.00 | 2,944 / 2,944 | 19.62 / 20.82 | 161.0 / 165.2 | 154.3 / 151.5 |

**Copy** is the default on this machine with enough host memory. For 15 GiB, use `--vram-budget 15360mb --spill-mode gpu` and omit `--moe-host-budget`. The loader pins the compressed weights needed to refill partially resident layers. The GPU can read this pinned backing directly when it needs a missing expert.

**Window** adds `--moe-host-budget 1024mb`. The loader maps the checkpoint and reuses about 790 MiB of pinned staging space. For a small step the GPU sends a list of missing expert IDs to the host. A [stream-ordered host callback](https://github.com/harryzhou2000/seppia/blob/ae2c572ec430772a61f46f387023e8c77e1b98e3/src/models/nemotronh/window.cpp) copies those rows into the window before the GPU fetch. Large prefill batches stage a whole layer. The window trades extra transfers and synchronization for lower pinned memory.

At 15 GiB, the full copy improved 64K decode by **58%** without drafting and **66%** with drafting. The number of slots and the cache hits and misses were unchanged between backing methods. For instance, both target-only 64K processes recorded 12,379 hits and 21,173 misses across all requests. Drafting reduced the available slots and changed the access pattern to 30,978 hits and 30,246 misses.

**Budget for overhead.** The literal 16 GiB setting reached 16.71–16.77 GiB according to CUDA. Even the 8 GiB plan used more than 8 GiB. The 15 GiB setting is a starting point to test on a 16 GiB card. Windows, display usage and other contexts can change the available space. The separate [device samples](vram.csv) and [memory measurements](validation.md#memory-readings) explain the different CUDA and NVML readings.

[Complete data](summary.json) · [Cache counters by process](placement.csv) · [First-run log lines](telemetry.md)

## HumanEval

One nearly deterministic greedy pass per mode used 164 prompts, 512 output tokens per problem and the same extractor. A pinned, networkless Docker image ran the public tests in disposable containers. The grader reused results only for identical test programs and the same image. TTFT is the median across problems. Weighted decode divides the sum of tokens after the first returned chunk by the sum of decode times.

| Engine and placement | Draft | Pass@1 | Capped | TTFT ms | Output tok/s | Same output IDs as PR target |
|---|---|---:|---:|---:|---:|---:|
| Seppia resident | Off | 144/164 | 5 | 70 | 170.7 | 164 |
| Seppia resident | DFlash2 | 144/164 | 5 | 71 | 324.2 | 164 |
| Seppia resident | Hybrid | 144/164 | 5 | 71 | 388.2 | 164 |
| ExLlamaV3 resident | Off | 137/164 | 4 | 68 | 160.7 | 104 |
| ExLlamaV3 resident | DFlash2 | 139/164 | 4 | 78 | 314.8 | 111 |
| Seppia 15 GiB, 1 GiB host limit | Off | 144/164 | 5 | 781 | 52.6 | 164 |
| Seppia 15 GiB, 1 GiB host limit | DFlash2 | 144/164 | 5 | 1,219 | 64.5 | 164 |
| Seppia 8 GiB, 1 GiB host limit | Off | 144/164 | 5 | 2,088 | 24.0 | 164 |
| Seppia 8 GiB, 1 GiB host limit | DFlash2 | 144/164 | 5 | 2,687 | 27.9 | 164 |

All 1,148 Seppia completions matched the corresponding resident target IDs and extracted program hashes. The 8 GiB value caps the model plan. The device itself used more than 8 GiB. The resident Seppia drafter accepted 23,199 tokens in 6,048 rounds, or **3.84 per round**. This helps explain the 1.90× speedup on short programming problems. Hybrid accepted 24,023 tokens in 5,225 rounds, or 4.60 per round, and reached 2.27× target-only throughput. The Django prompts had much lower acceptance. This pair of workloads cannot isolate whether the difference came from context length or task content.

The [earlier Seppia build](../README.md) passed 147/164. A change in the upstream [BF16 router computation](router.md) affected 54 answers. The rebased build gained tasks 95 and 103 and lost 81, 101, 114, 119 and 124. With **only** the five capped responses rerun at 1,536 tokens in both resident modes, 32, 124 and 132 passed and 81 and 129 still failed. Both modes preserved the original 512-token prefixes and generated identical longer answers. This is a cap sensitivity check. The reported pass@1 uses the original 512-token limit throughout.

[Seppia per-task records](tasks.csv) · [ExLlamaV3 per-task records](exllama-tasks.csv) · [Longer responses and checksums](extended-grade.json) · [Grader](../../../../../scripts/he_grade.py)

## Draft policy and precision

The two latency columns give **TTFT in seconds / output tok/s** on the same Django answers. The last column counts accepted tokens and rounds on the 32K request. Each row uses the same target and INT8 KV. INT8 draft changes how Seppia stores the drafter’s projections at runtime. The source drafter remains the same EXL3 checkpoint.

| Placement | Draft policy | Runs per case | 32K + 8K | 64K + 8K | 32K accepted / rounds |
|---|---|---:|---:|---:|---:|
| Resident | Hybrid | 3 | 2.01 / 178.2 | 2.46 / 152.2 | 581 / 419 |
| Resident | Suffix | 3 | 2.00 / 175.4 | 2.45 / 153.1 | 246 / 151 |
| Resident | Fixed seven | 1 | 2.00 / 116.8 | 2.46 / 101.3 | 565 / 457 |
| Resident | INT8 draft | 1 | 2.01 / 162.6 | 2.48 / 148.3 | 538 / 455 |
| 15 GiB copy | INT8 draft | 1 | 4.10 / 72.5 | 4.81 / 69.4 | 538 / 455 |
| 15 GiB window | INT8 draft | 1 | 6.82 / 42.0 | 7.82 / 41.0 | 538 / 455 |
| 15 GiB window | INT8 draft, host selectors | 1 | 6.75 / 41.9 | 7.72 / 41.0 | 538 / 455 |
| 15 GiB window | Hybrid | 1 | 7.31 / 41.3 | 8.40 / 38.8 | 581 / 419 |
| 11 GiB window | INT8 draft | 1 | 11.04 / 30.1 | 12.47 / 29.0 | 538 / 455 |
| 11 GiB window | Hybrid | 1 | 10.99 / 28.3 | 12.53 / 26.7 | 581 / 419 |
| 11 GiB window | Suffix | 1 | 10.22 / 33.7 | 11.67 / 33.2 | 246 / 151 |
| 8 GiB window | INT8 draft | 1 | 13.64 / 20.7 | — | 538 / 455 |

The fastest resident setting here depended on the prompt. Hybrid used Seppia's suffix matcher with the DFlash2 drafter. At 32K it reached **178.2 tok/s**, about 10.7% above target-only and 7.9% above adaptive DFlash2. Suffix alone reached 175.4 tok/s. At 64K the target alone led at **154.3 tok/s**, versus 153.1 for suffix and 152.2 for hybrid. All 12 hybrid and suffix continuations matched the corresponding target response exactly. Three launches of a single prompt do not establish an advantage across coding tasks.

Forcing seven proposals increased 32K accepted tokens from 539 to 565 but also increased the number of rounds from 454 to 457. Processing a longer proposal in every round was costly. The fixed-width run achieved just 116.8 tok/s. On the 11 GiB budget, suffix-only was slightly ahead of the target alone in decode but took longer to reach the first token. The 8 GiB INT8 control covered only the shorter Django prompt. All single observations are exploratory.

## Correctness beyond task scores

The [independent INT8](ref-int8.json) and [BF16](ref-bf16.json) replays each agreed on 54/54 greedy choices. The numerical reference uses the same quantized checkpoints. It measures implementation agreement, with no claim about loss against the unquantized model. All six target-only placements reproduced the INT8 KV trace used by the independent reference byte for byte. At zero margin, the [greedy replay](summary.json) of the four-request pilot had zero deviations across 657 tokens per placement.

The [last-page test](boundary.json) restored 4,064 tokens, processed 16 new input tokens and generated 15 tokens through the final page. A cold run with the same grouping produced the same tokens. The [native checkpoint tests](../reproduce.md#match-every-numerical-check-in-the-report) include a 2,080-token prefix, a wrapped draft ring and a 32-token continuation after reopening the disk cache. Switching draft precision forced a cache miss. [Validation notes and known failures](validation.md) cover the regression checks and limitations.

The [implementation notes](../implementation.md) describe the earlier cache and scheduling experiments. The [model guide](https://github.com/harryzhou2000/seppia/blob/ae2c572ec430772a61f46f387023e8c77e1b98e3/docs/NEMOTRONH.md) covers the current single-request limits.
