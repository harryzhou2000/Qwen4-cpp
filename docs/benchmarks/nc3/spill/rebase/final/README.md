# Nemotron Cascade 3 on Seppia 0.8.3

**Among Seppia modes, hybrid drafting led at 32K and the target alone led at 64K.** On this RTX 4080, hybrid reached 177.7 tok/s at 32K, 10.1% faster than target alone. At 64K the target reached 154.6 tok/s. Plain DFlash2 changed decode by +2.2% and -2.1% respectively. On short HumanEval programs it reached 325.4 tok/s versus 170.9 for target alone.

**With limited VRAM, use a full pinned copy of spilled experts if system RAM permits.** With a 15 GiB placement budget, target-only decoding reached 82.9 / 82.2 tok/s. Limiting the host buffer to 1 GiB reduced that to 50.8 / 51.1. Expert computation stayed on the same GPU in every run.

[Engine revision](https://github.com/harryzhou2000/seppia/tree/340eea7deaa81da63315c00b943b6ae177df3a52) · [Reproduce](reproduce.md) · [Validation and limitations](validation.md) · [A5000 cross-check](sm86/README.md) · [Previous 0.8.2 results](../README.md)

![TTFT in seconds and output speed in tokens per second at 32K and 64K for each inference configuration](coding.svg)

## Cached Django coding

The GPU is a **modified RTX 4080 with 31.99 GiB**, running native Windows. One active request used the pinned [4.50 bpw EXL3 SC-H8 target](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8/tree/e776cfd4361a83563554633360e9875053786152) and optional [8.0 bpw EXL3 DFlash2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw/tree/1db54525569d42d426526d58fb274b5eda44338e). Seppia used INT8 KV, BF16 draft projections unless marked, four checkpoint slots, an 81,920-token context and 1,024-token prefill chunks. The drafter proposed up to seven tokens. Hybrid adds suffix matching. Every scored call used greedy decoding with thinking closed.

The [Django input builder](../../../../../../scripts/coding_inputs.py) uses files from [Django 14d026c](https://github.com/django/django/commit/14d026cccb144c6877294ba4cd4e03ebf0842498) and SWE-bench Verified issue `django__django-10554`. NC3 generated the responses live. The 32K and 64K names come from the Qwen4 tokenizer used to assemble the workload. The exact NC3 counts appear below. Every process warmed up, primed the prefix, answered an unrelated question, then received the follow-up. No SWE-bench test suite was run.

**Each workload cell gives TTFT in seconds / output tok/s.** The last column shows the 32K / 64K priming times in seconds. Reported medians exclude model loading, warmup, priming and the unrelated turn. Repeats are new processes on the same prompt. TTFT includes restoring the checkpoint and processing the fresh input. Decode counts tokens after the first divided by decode time. The measurements describe these two prompts on one machine.

| Engine and mode | Runs per case | 32K + 8K | 64K + 8K | Prime 32K / 64K |
|---|---:|---:|---:|---:|
| Seppia, target only | 3 | 2.01 / 161.4 | 2.46 / 154.6 | 6.87 / 15.34 |
| Seppia, DFlash2 | 3 | 2.01 / 164.9 | 2.46 / 151.5 | 6.99 / 15.44 |
| Seppia, suffix | 3 | 2.01 / 175.1 | 2.45 / 152.7 | 6.89 / 15.37 |
| Seppia, hybrid | 3 | 2.01 / 177.7 | 2.46 / 151.9 | 6.90 / 15.46 |
| ExLlamaV3, target only | 3 | 1.35 / 161.2 | 1.52 / 156.8 | 4.52 / 9.70 |
| ExLlamaV3, DFlash2 | 3 | 1.36 / 166.4 | 1.56 / 145.9 | 4.57 / 9.80 |

All 72 Seppia follow-ups matched the resident target response token for token at each length. The longest non-overlapping repeats were 94 and 162 characters. The 32K answer hit its output cap. The 64K answer ended earlier.

| Workload | NC3 prompt | Seppia reused / fresh | Seppia output | ExLlamaV3 reused / fresh | ExLlamaV3 output |
|---|---:|---:|---:|---:|---:|
| 32K + 8K | 39,904 | 31,824 / 8,080 | 1,024 | 31,744 / 8,160 | 1,024 |
| 64K + 8K | 72,319 | 64,240 / 8,079 | 686 | 64,000 / 8,319 | 1,024 |

The external comparison rechecks the [previous local ExLlamaV3 1.7.5 runs](../../exllama.md) against this build's rendered input IDs, caps and reference outputs. Their timing samples are unchanged. ExLlamaV3 reached the first token sooner in all four matched resident cases. It used its own Q8 KV and dynamic draft policy. The cache boundaries and generated answers differed, so the external comparison includes those effects.

## Expert spill and VRAM

![64K cached TTFT and decode speed by model budget and host memory policy](placement.svg)

The GPU cache holds up to 2,944 routed expert slots across 23 layers. On a miss the host supplies compressed weights. The full copy keeps the spilled payload in pinned RAM. The window maps the source files and reuses about 790 MiB of pinned memory. The 1 GiB host setting applies to expert staging. Other allocations and file-backed pages also take RAM.

| Budget and backing | Runs per case | 32K + 8K | 64K + 8K | GPU slots | Pinned GiB | CUDA GiB |
|---|---:|---:|---:|---:|---:|---:|
| 15 GiB, full copy | 3 | 3.63 / 82.9 | 4.27 / 82.2 | 2,024 | 4.71 | 15.70 |
| 15 GiB, full copy + draft | 3 | 4.73 / 66.8 | 5.49 / 64.1 | 1,637 | 7.80 | 15.01 |
| 15 GiB, window | 3 | 5.64 / 50.8 | 6.48 / 51.1 | 2,024 | 0.77 | 15.70 |
| 15 GiB, window + draft | 3 | 8.45 / 37.7 | 9.29 / 37.0 | 1,637 | 0.77 | 15.01 |
| 16 GiB, full copy | 1 | 3.18 / 91.1 | 3.78 / 89.5 | 2,232 | 3.47 | 16.71 |
| 16 GiB, full copy + draft | 1 | 4.30 / 72.7 | 5.01 / 69.7 | 1,846 | 6.56 | 16.01 |
| 16 GiB, window | 1 | 4.63 / 58.8 | 5.39 / 58.6 | 2,232 | 0.77 | 16.71 |
| 16 GiB, window + draft | 1 | 7.10 / 42.6 | 8.12 / 41.4 | 1,846 | 0.77 | 16.01 |
| 11 GiB, window | 1 | 9.16 / 31.9 | 10.44 / 32.6 | 1,218 | 0.77 | 11.75 |
| 11 GiB, window + draft | 1 | 11.80 / 25.2 | 13.24 / 25.1 | 970 | 0.77 | 11.06 |
| 8 GiB, window | 1 | 11.53 / 24.8 | 13.20 / 24.9 | 710 | 0.77 | 8.74 |
| 8 GiB, window + draft | 1 | 13.94 / 20.0 | 15.82 / 19.6 | 564 | 0.77 | 8.80 |

DFlash2 accepted 3.84 draft tokens per round on HumanEval, but only 1.19 and 1.10 on these two Django answers. At 15 GiB, the 32K process recorded 48,775 expert misses with the draft and 32,249 without it. The counts include the primer and auxiliary turns. At each draft setting, the full copy and window saw identical miss counts. The window must also stage weights from mapped files into its reusable pinned buffer.

The run counts are per prompt. The placement chart prints target-only / DFlash2 counts.

**These are software placement budgets.** CUDA GiB is the runtime's device-wide memory reading from the first 32K follow-up. For a stock 16 GiB board, start below the nominal capacity. With `--vram-budget 15360mb --spill-mode gpu`, the CUDA reading stayed below 16 GiB. A literal 16 GiB placement budget exceeded 16 GiB by that measure. The separate [driver readings](validation.md#windows-device-memory) were lower. A physical 16 GiB board may have different headroom.

### What changed on rebase

The [upstream planner](https://github.com/sfumato-ai/seppia/blob/2db56b2d330acfe5388029bdbba344bc5858c920/src/gpu/memory_plan.cpp#L1539-L1568) tries to leave an extra 768 MiB when drafting with spilled experts. With the same 15 GiB budget, DFlash2 went from 1,806 slots across the model to 1,637. Thirteen layers now spill instead of eleven. A full pinned copy increased from 6.64 to 7.80 GiB. [Adding exactly 768 MiB to the budget](planner.json) restored the earlier 1,806-slot plan. The planner totals cover the 81,920-token context. Target-only retained 2,024 slots. The [placement records](placement.csv) also show the hit and miss totals for each process, including its primer.

Relative to the [previous campaign](../README.md), the 32K / 64K changes in median tok/s were +0.2% / +0.2% resident, -0.1% / 0.0% resident with DFlash2, -9.0% / -8.6% for DFlash2 with the window, and -4.4% / -4.8% for DFlash2 with a full copy. These are measurements on two integrated builds. Changes to other components and system load can also affect timing.

The control below holds the number of GPU expert slots equal to the earlier build. The extra budget restores most of the measured throughput. The 16,128 MiB controls have one observation per prompt. Identical output IDs, draft round counts and acceptance counts rule out a shorter answer or better speculation as the explanation here.

| DFlash2 placement | Runs per case | 32K TTFT s / tok/s | 64K TTFT s / tok/s |
|---|---:|---:|---:|
| Full copy, 0.8.2 at 15 GiB | 3 | 4.32 / 69.8 | 5.04 / 67.3 |
| Full copy, 0.8.3 at 15 GiB | 3 | 4.73 / 66.8 | 5.49 / 64.1 |
| Full copy, 0.8.3 at 16,128 MiB | 1 | 4.33 / 69.8 | 5.06 / 67.3 |
| Window, 0.8.2 at 15 GiB | 3 | 7.06 / 41.4 | 8.08 / 40.5 |
| Window, 0.8.3 at 15 GiB | 3 | 8.45 / 37.7 | 9.29 / 37.0 |
| Window, 0.8.3 at 16,128 MiB | 1 | 7.17 / 40.8 | 8.22 / 40.0 |

## HumanEval pass@1

One nearly deterministic greedy pass per listed mode used all 164 problems with a 512-token cap. The same extractor and standard tests ran in network-isolated Docker containers. Identical programs reused a grade only with the same image digest. The identical-ID count compares each output to the resident Seppia target. TTFT is the median across tasks. Decode divides total tokens after the first by total decode time.

| Engine and mode | Passed | Identical IDs | At cap | TTFT ms | Output tok/s |
|---|---:|---:|---:|---:|---:|
| Seppia, resident | 144/164 | 164 | 5 | 68 | 170.9 |
| Seppia, DFlash2 | 144/164 | 164 | 5 | 70 | 325.4 |
| Seppia, hybrid | 144/164 | 164 | 5 | 70 | 388.0 |
| Seppia, 15 GiB window | 144/164 | 164 | 5 | 794 | 51.2 |
| Seppia, 15 GiB window + draft | 144/164 | 164 | 5 | 1344 | 54.2 |
| Seppia, 11 GiB window + draft | 144/164 | 164 | 5 | 2258 | 36.4 |
| ExLlamaV3 | 137/164 | 104 | 4 | 68 | 160.7 |
| ExLlamaV3, DFlash2 | 139/164 | 111 | 4 | 78 | 314.8 |

All six Seppia runs scored **144/164 (87.8%)** and produced the same 29,299 tokens per run. Each had 19 assertion failures and one exception. The resident, 15 GiB window and 11 GiB window DFlash2 passes each accepted 23,199 tokens in 6,048 rounds. This agreement holds for these weights, prompts and decoding settings. The [cross-device replay](sm86/README.md#why-the-replay-shape-matters) shows sensitivity to prefill boundaries and hardware. The test does not establish quality relative to the unquantized model.

## Draft controls

On the 32K follow-up, adaptive DFlash2 accepted 539 tokens in 454 rounds. Forcing seven proposals accepted 565 in 457 rounds and reduced decode to 116.8 tok/s. The INT8 draft setting changes runtime projection storage for the same EXL3 file.

| Resident policy | Runs per case | 32K + 8K | 64K + 8K | 32K accepted / rounds |
|---|---:|---:|---:|---:|
| Adaptive BF16 | 3 | 2.01 / 164.9 | 2.46 / 151.5 | 539 / 454 |
| Fixed seven, BF16 | 1 | 1.99 / 116.8 | 2.46 / 101.2 | 565 / 457 |
| Adaptive INT8 | 1 | 2.01 / 162.9 | 2.47 / 148.7 | 538 / 455 |
| Suffix | 3 | 2.01 / 175.1 | 2.45 / 152.7 | 246 / 151 |
| Hybrid | 3 | 2.01 / 177.7 | 2.46 / 151.9 | 581 / 419 |

## Evidence

[Raw performance lines](perf.txt) · [Machine-readable summary](summary.json) · [Control and Django requests](coding.csv) · [984 scored HumanEval completions](tasks.csv) · [Model placement](placement.csv) · [ExLlamaV3 comparison](exllama.json) · [Graph, numerical and release checks](validation.md)

The tables include 1,414 Seppia request records across 37 trial directories. They retain hashes, lengths and timing counters. Generated code, weight files and machine paths stay out of the repository.
