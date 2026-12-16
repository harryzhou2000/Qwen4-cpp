# Seppia expert offload on an RTX 4080

**Current #223 scope** · [RTX 4080 after #284](../semantic-checkpoints/after-284.md) measures double-buffered prefill alone. The [#282](../semantic-checkpoints/after-282.md), [#278](../semantic-checkpoints/rtx4080.md) and [A5000](../semantic-checkpoints/a5000-perf-278.md) results cover earlier revisions. The historical study below tested the original four changes together and in stages.

[Reproduce](reproduce.md) · [Source comparison](https://github.com/harryzhou2000/seppia/compare/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8...2e3fec58979086c6c13e09b1922a237bc07e0716) · [Paired trials](pairs.csv) · [Public benchmark](public.csv) · [HumanEval](humaneval.csv) · [Validation](validation.csv) · [Telemetry](perf.txt)

**Earlier [#223](https://github.com/sfumato-ai/seppia/pull/223) submission** · [Four-feature measurements](submission/README.md) · [Build checks](integration.md). The 59 runs below compare `6156af6` with `2e3fec5`. The initial submission carried the same four patches on `40ce074`. Its updated serving code, draft placement and telemetry warrant separate results.

**The largest repeatable benefit came from faster decoding when all 40 expert layers had partial GPU caches.** With a 12 GiB software target, the candidate saved 2.71 s at 32K and 2.79 s at 64K on the same 4,096 output tokens, including time to first token. Three pairs per depth all improved. The first token arrived slightly later. The full 16 GiB public suite gained 7.1% across short and code prompts and 1.3% on agent turns.

**Keep the feature opt-in.** Both engines passed 152/164 on the 12 GiB greedy HumanEval comparison. Every answer, extracted program and verdict matched. Both missed this study's 153-pass threshold. The measurements are evidence for a draft, with no claim of accuracy qualification or guaranteed fit on smaller cards.

![Matched decode by software target and cached depth](decode.svg)

## Matched Django continuations

The [inputs](../pilot.json) are from the Django SWE-bench workload. Each measured extension reused exactly 32,790 or 65,558 prompt tokens and prefetched no part of the following 8,205 new tokens. Each replay used one fixed 4,096-token continuation per depth, with identical token ID and text hashes across engines. The [diagnostic adapter](../../../../scripts/main_replay.py) supplies target choices during verification. It preserves draft-dependent acceptance, verifier work and cache movement. Use this comparison to isolate runtime cost. It cannot measure answer quality.

| Software target | Cached | Pairs | Decode tok/s, main → PR | Paired gain [range] | TTFT ms, main → PR | Seconds saved |
|---|---:|---:|---:|---:|---:|---:|
| 8 GiB | 32K | 1 | 92.0 → 97.8 | +6.3% | 3,290 → 3,213 | 2.71 |
| 12 GiB | 32K | 3 | 217.1 → 252.8 | +16.8% [16.2, 17.7] | 1,441 → 1,456 | 2.71 |
| 12 GiB | 64K | 3 | 220.9 → 260.4 | +17.9% [16.8, 18.7] | 1,459 → 1,470 | 2.79 |
| 16 GiB | 32K | 3 | 275.9 → 301.2 | +8.5% [8.1, 9.2] | 1,118 → 1,071 | 1.19 |
| 16 GiB | 64K | 3 | 286.3 → 311.2 | +9.2% [8.7, 9.8] | 1,131 → 1,099 | 1.23 |
| Resident | 32K | 1 | 356.6 → 359.5 | +0.8% | 662 → 667 | 0.09 |
| Resident | 64K | 1 | 371.3 → 372.9 | +0.4% | 690 → 689 | 0.05 |

Each arm starts a fresh process. For three-pair rows the order was main first, candidate first, main first. The table shows medians per arm, the median and range of within-pair percentage changes, and the median within-pair reduction in elapsed time. Elapsed time is client TTFT plus `4,095 / decode tok/s`, excluding the separate prime. One pair is a screen. Repetitions reuse the same text, so the ranges describe run variation on these prompts. [Per-run data](django.csv) includes prime seconds, prefill rate from server timing, verification widths, acceptance, ms per round and memory.

At 12 GiB, median round time fell from **13.70 to 11.71 ms** at 32K and **14.28 to 12.13 ms** at 64K. Median round counts changed by only two and one respectively. Prime time went from 5.334 to 5.374 s at 32K and 10.645 to 10.680 s at 64K. The first qualifying prime includes the one-time allocation work.

At 16 GiB, the first three features ran on 25 cached layers. Median verification time fell from 10.76 to 9.87 ms and from 11.08 to 10.14 ms. The primes also improved, from 4.072 to 3.919 s and from 8.137 to 7.823 s. Neither engine had to evict experts from the other 15 layers.

## Which components helped

The [four commits](https://github.com/harryzhou2000/seppia/commits/codex/qwen4-expert-offload) share one cumulative switch, `SEPPIA_QWEN4_OFFLOAD`. Unset or `off` keeps the existing behavior. Only the packed IQ4_XS gate/up and Q4_K down layout for Qwen4-35B-A3B is eligible. Shared overflow, fixed workload offsets, custom tree verification and precision changes are outside this series.

| Cumulative mode | What it adds | 32K prime s | Extension TTFT ms | Decode tok/s | Extension s |
|---|---|---:|---:|---:|---:|
| Unmodified main | Reference | 5.338 | 1,432 | 217.1 | 20.29 |
| `prefill` | Stage missing expert batches into alternating scratch buffers while the previous batch runs | 5.018 | 1,370 | 214.0 | 20.51 |
| `overlap` | Run cached gate/up while misses transfer, then missing gate/up while down weights transfer | 5.021 | 1,372 | 231.5 | 19.06 |
| `frequency` | Use decayed recent demand and age to choose victims while protecting the current routes | 5.017 | 1,361 | 249.9 | 17.75 |
| `adaptive` | Reallocate slots from actual route counts in the first eligible prefill chunk | 5.366 | 1,456 | 255.5 | 17.49 |

This is **one 12 GiB, 32K block**. The middle three modes ran after the main and adaptive pair, so small deltas need independent repeats. Prefill alone reduced prime time by 320 ms and extension TTFT by 62 ms. Overlap and frequency contributed the largest decode gains. Relative to frequency alone, adaptive saved about 260 ms on the warm extension but spent about 349 ms more on the prime. For a single prime plus one extension, frequency finished about 90 ms sooner in this block. The adaptive result is more attractive for repeated long outputs. Its lower prefill rate after calibration merits investigation.

The allocation step uses 40 × 256 route counts from the first chunk of at least 512 tokens. It reads them back once, clears captured graphs, and ranks the expected marginal hits per layer with at most 16 slots of movement in either direction. Both total slots and the page-rounded budget for the two weight planes are bounded. The 12 GiB Django run mapped 7,428,112,384 of 7,465,861,120 bytes. Metadata, reserved virtual addresses and measured scratch are separate. KV demand can reclaim slots down to 64. There was no recorded reclaim transition in these timed cases. Short requests alone do not calibrate the policy. A permanent shift in workload after calibration can make the allocation stale.

## Live generation and repetition

Both servers used the same prompt sequence and seed per pair, with high reasoning effort, temperature 1, top-p 0.95, top-k 20, min-p 0, no frequency or presence penalty and repetition penalty 1. The live executables had no tape adapter. Repetition is the longest non-overlapping repeated substring, in characters, within each completion. These rates include reasoning tokens.

| Target | Seed | Cached | Decode tok/s, main → PR | TTFT ms, main → PR | Repeated chars, main → PR |
|---|---:|---:|---:|---:|---:|
| 12 GiB | 42 | 32K | 206.3 → 233.6 | 1,429 → 1,434 | 398 → 80 |
| 12 GiB | 42 | 64K | 206.3 → 233.2 | 1,431 → 1,393 | 1,449 → 201 |
| 16 GiB | 42 | 32K | 263.9 → 270.2 | 1,114 → 1,061 | 810 → 87 |
| 16 GiB | 42 | 64K | 247.5 → 309.2 | 1,107 → 1,074 | 269 → 1,370 |
| 16 GiB | 43 | 32K | 261.0 → 284.1 | 1,105 → 1,051 | 232 → 120 |
| 16 GiB | 43 | 64K | 248.1 → 281.2 | 1,098 → 1,093 | 383 → 266 |
| Resident | 42 | 32K | 372.7 → 334.1 | 666 → 648 | 275 → 544 |
| Resident | 42 | 64K | 342.0 → 329.4 | 682 → 683 | 1,315 → 488 |

At 16 GiB and 64K, the seed-42 candidate accepted 2.38 draft tokens per round versus 1.65 for main, while a round cost 10.92 versus 10.71 ms. Its 24.9% live throughput gain includes much easier-to-predict text. A second seed, added after seeing that repetition, gave a 13.4% gain with a shorter repeated passage than main. The paired replay is the more useful estimate of the scheduling gain.

Resident live decode fell 10.4% at 32K and 3.7% at 64K. Both builds used the original schedule. At 32K the candidate took 8.60 versus 9.10 ms per round but accepted only 1.87 versus 2.39 tokens per round. This one seed cannot distinguish output variability from a systematic effect. All 16 live responses exhausted 4,096 tokens in reasoning without a visible final answer. These are throughput and repetition measurements. There is no Django solve-rate result.

## Upstream public benchmark

The unmodified [Seppia HTTP driver](https://github.com/sfumato-ai/seppia/blob/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8/benchmark/bench.py) ran [llm-serving-bench v3.3](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3) at temperature zero. The 16 GiB run included 60 short prompts, 20 code prompts and 24 turns from three agent sessions. Both arms produced 17,135 short and code tokens. Agent output counts were 3,126 and 3,125. These are driver throughput aggregates. The code subset is distinct from the graded 164-task HumanEval run.

| Target | Short and code tok/s | Code tok/s | Agent tok/s | Median agent follow-up TTFT ms |
|---|---:|---:|---:|---:|
| 16 GiB, all | 339.4 → 363.5 | 424.1 → 483.8 | 282.8 → 286.5 | 259 → 260 |
| 12 GiB, limited | 248.9 → 265.5 | 294.3 → 261.8 | 225.1 → 246.3 | 240 → 225 |
| 8 GiB, limited | 100.7 → 103.6 | 136.8 → 131.9 | 87.9 → 104.7 | 408 → 394 |
| Resident, limited | 391.2 → 390.5 | 713.0 → 713.4 | 350.8 → 380.8 | 88 → 96 |

The limited screens took only the first example in each short category and the first agent session. Code throughput fell on both smaller screens. Agent output lengths differed substantially at 8 and 12 GiB. Each row below uses three long trials. The driver sizes input by character estimates with 2,048 tokens reserved, computes prefill as prompt tokens divided by client TTFT and measures decode on a separate follow-up. Reported ± values are the driver's sample standard deviations. Output and speculative acceptance can vary even at temperature zero.

| Target | Window | Actual input | Prefill tok/s | TTFT s | Follow-up decode tok/s |
|---|---|---:|---:|---:|---:|
| 16 GiB | 4K | 2,055 | 5,554 → 5,739 | 0.370 → 0.358 | 281.7 ± 13.0 → 298.3 ± 22.0 |
| 16 GiB | 8K | 6,168 | 7,088 → 7,400 | 0.870 → 0.834 | 317.6 ± 41.3 → 317.5 ± 17.8 |
| 16 GiB | 16K | 13,520 | 7,533 → 7,770 | 1.795 → 1.740 | 344.3 ± 34.9 → 335.5 ± 27.6 |
| 16 GiB | 32K | 29,380 | 7,797 → 8,036 | 3.768 → 3.656 | 284.1 ± 19.6 → 336.2 ± 39.9 |
| 12 GiB | 32K | 29,380 | 5,937 → 6,199 | 4.948 → 4.739 | 234.2 ± 4.8 → 278.7 ± 22.6 |
| 8 GiB | 4K | 2,055 | 2,428 → 2,470 | 0.847 → 0.832 | 89.9 ± 4.5 → 101.2 ± 2.9 |
| 8 GiB | 8K | 6,168 | 2,536 → 2,583 | 2.433 → 2.388 | 96.0 ± 4.4 → 102.3 ± 8.1 |
| Resident | 32K | 29,380 | 12,798 → 12,728 | 2.296 → 2.308 | 370.8 ± 4.6 → 382.8 ± 50.5 |

The 16 GiB prefill rate rose at all four windows. Follow-up decode was flat at 8K and down 2.6% at 16K. At 16K the driver's first long answer also differed, with no visible answer by the limit on main and a correct B on the candidate. Follow-up input can therefore differ. At 32K both first answers were B, but the spread in decode remains large. The [native measurements](runs.json) include the individual short timings and the long-window summaries.

## Correctness and limits

The main accuracy test uses [all 164 HumanEval tasks](humaneval.csv) once per build, greedy decoding, thinking off, 8K context, a 512-token output cap and DFlash2 enabled. This is nearly deterministic. Batch shape and verifier arithmetic can affect output. [Program hashes and sandboxed grading](reproduce.md#use-the-unmodified-executables) cover the extracted code plus the tests.

* **12 GiB, mmap PLE.** Both builds passed 152/164 (92.7%). There were zero changed answers, programs or verdicts. Aggregate decode was 330.7 → 405.9 tok/s. No prompt reached the 512-token calibration threshold. HumanEval here exercises the decode policy but gives no direct assurance about changed allocations after a long prime.
* **Pinned PLE.** The [older packed study](../fork-4080-packed.md) passed 153/164 using pinned PLE, tree verification and an earlier upstream revision. Compared with that main run, 25 answer hashes differ here. Only task 147 changed verdict, from pass to assertion failure. This comparison mixes multiple changes. The current 12 GiB and resident pinned-PLE attempts hit the Windows commit guard at startup. Neither yielded a score.
* **Target validation.** Three public code inputs of 160, 2,376 and 142 tokens gave 51 comparisons over the 248,320-way output. [Every mode](validation.csv) matched the top choice in all 51 stages. Main compared with a new main run had mean KL 0.003771. The adaptive repeats measured 0.003596 and 0.001920, with maxima 0.073244 and 0.021124. Only the concatenated input had nonzero differences. This provides a baseline for variability and leaves full-logit equality unproven.
* **Direct checks.** All 26 SM89 GPU tests and both Windows CPU suites passed. The focused tests compare both output values and route counts against the original schedule and resident weights. Nsight Systems recorded overlapping copies and arithmetic during prefill and decode. The [verification report](checks.md) gives the sanitizer results, build coverage and remaining checks.

## Hardware and memory accounting

One modified **32 GiB RTX 4080** (SM89, 320 W), Ryzen 9 7900X, 64 GiB RAM, native Windows 11 Pro, driver 610.88, CUDA toolkit 13.5.79, unlocked clocks. The server reported runtime 13.3, so its optional L2 hints stayed off. Both decoders replayed CUDA graphs. The model is the canonical Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF pair with host token embeddings and a 10.73 GiB IQ4_NL n-gram table. Vision and host KV parking were off. The public suite uses default FP8 dense, Seal2 KV and 131,072 context. Django uses BF16 dense, FP8 KV and 536,576 context with growing KV. The INT8 DFlash2 loader reports a block size of eight. Memory-mapped PLE disables [tree verification](https://github.com/sfumato-ai/seppia/blob/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8/src/models/qwen4/spec.cpp#L499-L504). The timed replays verified a variable number of rows with zero tree rounds or suffix lookups. Do not compare absolute rates with the [earlier pinned-PLE study](../fork-4080-packed.md) as if only this patch changed.

| Django placement | Planner MiB | Expert placement at load | PR action | Max board MiB, main → PR | Max CUDA GiB, main → PR |
|---|---:|---|---|---:|---:|
| 8 GiB | 6,656 | 28 layers × 64 slots, 12 zero-copy | First three on cached layers | 6,932 → 6,932 | 14.44 → 14.44 |
| 12 GiB | 10,752 | 40 × 108 | All four, 92–124 slots | 11,736 → 11,706 | 18.80 → 19.75 |
| 16 GiB | 14,848 | 25 × 120, 15 fully resident | First three on cached layers | 15,756 → 15,756 | 16.33 → 16.33 |
| Resident | Auto | All 40 layers fully resident | Offload path idle | 21,000 → 21,000 | 21.45 → 21.45 |

The pin ceiling for both 16 GiB arms was 11,264 MiB after the original placement exhausted available Windows commit. The public profile used 25 × 124 at 16 GiB, 40 × 110 at 12 GiB and 29 × 64 plus 11 zero-copy layers at 8 GiB. Adaptive allocation needs uniform partial caches backed by CUDA virtual memory across all layers. It falls back to frequency on mixed placement. The reported peaks cover the process lifetime sampled on the board, including startup. The sampler interval was 100 ms for capped Django and the public suite, 500 ms for resident replay and HumanEval. Peaks may miss brief allocations.

**These are software placement targets on one larger card.** Seppia's CUDA accounting and Windows board readings disagree. The 8 GiB public run, for example, peaked at 6,702 MiB sampled and 9.80 GiB in CUDA telemetry. Windows also accounts for shared GPU-accessible host allocations. These measurements do not establish the cause of the gap, exclude paging or guarantee a physical card will fit. The 32 GiB device still had room for KV growth. A physical low-memory card can reclaim expert slots sooner. Earlier aborted host-memory trials and a replay rejected for assuming eight verifier rows are excluded. The [raw numerical record](runs.json) and [server telemetry](perf.txt) retain the two memory readings separately. No result here demonstrates a fix for the [RTX 3080 report](https://github.com/sfumato-ai/seppia/issues/192).
