# Seppia PR #223 · Qwen4 expert offload on the RTX 4080

[Draft PR](https://github.com/sfumato-ai/seppia/pull/223) · [Source diff](https://github.com/harryzhou2000/seppia/compare/40ce0740cc988f578a4ccd7182c0555a5b7420e0...c502159b74bb0840304ec46303c1419e15480878) · [Reproduce](../reproduce.md#reproduce-the-submission-series) · [Build and GPU checks](../integration.md) · [Trial records](runs.json) · [Server timings](perf.txt)

These measurements compare upstream `40ce074` with the submitted `c502159` on one modified 32 GiB RTX 4080. The [earlier series](../README.md) uses two different revisions. This page keeps their results separate.

**The PR improved decode in all 12 primary matched pairs.** On the same 4,096-token continuation, median decode gains were **18.3% / 18.4%** with 32K / 64K cached at the 12 GiB software target and **8.6% / 9.4%** at 16 GiB. That saved about 2.9 seconds and 1.2–1.3 seconds respectively, including the wait for the first token. With resident experts the two screens were within 1%.

**Keep the changes opt-in.** Both builds passed 152/164 HumanEval tasks with and without a calibration request. Every answer and verdict matched, but all four runs missed this study's 153-pass threshold. The 8 GiB public screen also showed regressions. The [64 trial records](runs.json) include 1,385 server timing lines.

![Paired Django decode throughput at each software target](decode.svg)

## Same 4,096 output tokens

The [Django SWE-bench workload](../../pilot.json) primes a coding prompt in a fresh server, then adds 8,205 tokens. Server logs confirm that exactly 32,790 or 65,558 tokens were reused. Each depth has a fixed output with identical token ID and text hashes across arms and trials. The [replay adapter](../../../../../scripts/main_replay.py) supplies target choices during verification. Draft proposals, acceptance, verification and cache traffic still run. Only this section and the component timings use a diagnostic executable.

| Software target | Cached | Pairs | Decode tok/s, main → PR | Paired gain [range] | TTFT ms, main → PR | Seconds saved |
|---|---:|---:|---:|---:|---:|---:|
| 8 GiB | 32K | 1 | 91.5 → 97.0 | +6.0% | 3,277 → 3,191 | 2.61 |
| 12 GiB | 32K | 3 | 215.8 → 254.3 | +18.3% [16.7, 18.5] | 1,444 → 1,448 | 2.94 |
| 12 GiB | 64K | 3 | 219.0 → 259.4 | +18.4% [18.1, 19.0] | 1,461 → 1,468 | 2.91 |
| 16 GiB | 32K | 3 | 277.1 → 301.4 | +8.6% [7.7, 9.3] | 1,112 → 1,064 | 1.21 |
| 16 GiB | 64K | 3 | 286.2 → 312.9 | +9.4% [8.5, 10.1] | 1,139 → 1,088 | 1.27 |
| Resident | 32K | 1 | 362.2 → 362.8 | +0.2% | 653 → 662 | 0.01 |
| Resident | 64K | 1 | 376.8 → 374.0 | −0.8% | 682 → 691 | −0.09 |

For the primary rows the order alternated over three pairs. Main ran first twice at 32K and once at 64K. Each rate and client time to first token (TTFT) is a median per arm. The paired change and range use ratios within each pair. Seconds saved is the median within-pair difference in TTFT plus `4,095 / decode rate`, excluding the separate prime. These repetitions measure run variation on two fixed continuations. A single pair is a screen.

[Per-run times and round counts](django.csv) · [Within-pair changes](pairs.csv) · [How to record a new continuation](../reproduce.md#record-an-independent-comparison)

The gain came mainly from **cheaper verification rounds**. At 12 GiB the median number of rounds changed from 1,381 to 1,379 at 32K and from 1,303 to 1,304 at 64K. The following medians include the one-time allocation work in each fresh prime. Prefill rate covers the 8,205-token extension using the server's prefill timer.

| Target | Cached | Prime s | Extension prefill tok/s | Accepted per round | ms per round |
|---|---:|---:|---:|---:|---:|
| 12 GiB | 32K | 5.333 → 5.371 | 5,742 → 5,730 | 1.97 → 1.97 | 13.74 → 11.73 |
| 12 GiB | 64K | 10.631 → 10.669 | 5,682 → 5,662 | 2.14 → 2.14 | 14.32 → 12.11 |
| 16 GiB | 32K | 4.061 → 3.909 | 7,507 → 7,814 | 1.97 → 1.97 | 10.68 → 9.86 |
| 16 GiB | 64K | 8.122 → 7.818 | 7,379 → 7,668 | 2.15 → 2.16 | 11.05 → 10.15 |

## Which changes helped

The four commits add cumulative settings of `SEPPIA_QWEN4_OFFLOAD`. Unset or `off` keeps the upstream schedule. They apply to the packed IQ4_XS gate/up and Q4_K down layout on Qwen4-35B-A3B.

The following five runs share the same 12 GiB placement, 32K tape and block number 15. Main and adaptive ran first. The three intermediate modes followed the last primary pair. This is a single comparison per step. Small differences need repeats.

| Mode | Prime s | Extension TTFT ms | Decode tok/s | Extension s | Prime + extension s |
|---|---:|---:|---:|---:|---:|
| Unmodified main | 5.337 | 1,444 | 214.9 | 20.498 | 25.835 |
| `prefill` | 5.023 | 1,351 | 216.7 | 20.246 | 25.269 |
| `overlap` | 5.019 | 1,376 | 233.8 | 18.888 | 23.907 |
| `frequency` | 5.021 | 1,382 | 250.0 | 17.760 | 22.781 |
| `adaptive` | 5.371 | 1,461 | 254.3 | 17.561 | 22.932 |

Prefill alone saved 314 ms on the prime and 94 ms on extension TTFT. Overlap added 7.9% decode throughput over prefill, and frequency added another 6.9%. Adaptive raised decode a further 1.7%. It saved 199 ms on the warm extension but spent 350 ms more on the prime. **Frequency finished the entire cold turn 151 ms sooner than adaptive.** The same ordering appeared in the [earlier study](../README.md#which-components-helped). For long-running sessions the best choice depends on how long the initial route distribution stays useful.

* [Prefill](https://github.com/harryzhou2000/seppia/commit/a6d064b934ccfd6cafc3fe575db02dd5b7faed8e) overlaps the next batch of missing experts with the previous batch's grouped multiplication. Events protect the two scratch buffers from premature reuse. Small chunks stay on the serial path.
* [Overlap](https://github.com/harryzhou2000/seppia/commit/8ea2f34368906c75112db539a4af1e6b9d9238cc) starts gate/up work on cached routes while missing gate/up weights transfer. The remaining gate/up work can run during down-weight transfers. Down reduction order stays the same.
* [Frequency](https://github.com/harryzhou2000/seppia/commit/c42b56aa359c605bae4609aa5b546c7f740624ec) protects the current routes and ranks eviction candidates by decayed demand and age.
* [Adaptive](https://github.com/harryzhou2000/seppia/commit/c502159b74bb0840304ec46303c1419e15480878) collects 40 × 256 expert counts from the first eligible prefill chunk of at least 512 tokens. It clears captured graphs and reads the counts back once. It ranks the expected benefit of the next slot in each layer, bounding movement to 16 slots in either direction and respecting the original slot and page-rounded weight budgets. A later change in workload can make this estimate stale.

## Public benchmark

The [upstream HTTP driver](https://github.com/sfumato-ai/seppia/blob/40ce0740cc988f578a4ccd7182c0555a5b7420e0/benchmark/bench.py) ran [llm-serving-bench v3.3](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3) at temperature zero with Seal2 KV, 131,072 context and the driver's standard prompt order. Both full runs include 60 short prompts, 20 code prompts and 24 turns across three agent sessions. The two limited screens take the first prompt per category and the first agent session. Each arm ran the suite once. The code subset measures throughput. HumanEval correctness uses a separate 164-task run.

| Software target | Short + code tok/s | Code tok/s | Agent tok/s | Median agent follow-up TTFT ms |
|---|---:|---:|---:|---:|
| 12 GiB, full | 262.3 → 299.0 (+14.0%) | 296.6 → 352.5 (+18.8%) | 215.4 → 247.1 (+14.7%) | 391 → 395 |
| 16 GiB, full | 339.2 → 363.3 (+7.1%) | 423.5 → 484.3 (+14.4%) | 284.4 → 303.5 (+6.7%) | 257 → 260 |
| 8 GiB, limited | 98.8 → 101.6 (+2.8%) | 125.6 → 121.3 (−3.4%) | 100.3 → 94.5 (−5.8%) | 411 → 390 |
| Resident, limited | 383.0 → 385.7 (+0.7%) | 636.2 → 638.4 (+0.3%) | 323.9 → 380.2 (+17.4%) | 79 → 85 |

All four full-suite arms generated 17,131 short and code tokens, including 3,417 code tokens. Agent counts varied from 3,171 to 3,132 at 12 GiB and from 2,775 to 2,967 at 16 GiB. At 8 GiB the one code example slowed down, and the agent session shrank from 677 to 581 tokens. The resident control used the original schedule on both arms. Its agent session shrank from 736 to 611 tokens. The large swings on one session illustrate why fixed-output comparisons matter.

### Long prompts

Each window has three trials. The driver uses a character estimate with 2,048 tokens reserved, so the actual inputs are smaller than the named windows. It divides prompt tokens by client TTFT for prefill throughput and measures decode in a follow-up that includes the first answer. The spread is the driver's sample standard deviation. [All window data](public.csv) includes follow-up TTFT and prefill spread.

| Target | Window | Input tokens | Prefill tok/s | TTFT s | Follow-up decode tok/s |
|---|---|---:|---:|---:|---:|
| 12 GiB | 32K | 29,380 | 5,934 → 6,195 | 4.951 → 4.742 | 238.1 ± 26.6 → 283.1 ± 18.4 |
| 16 GiB | 4K | 2,055 | 5,704 → 5,850 | 0.360 → 0.351 | 277.8 ± 9.0 → 327.2 ± 10.4 |
| 16 GiB | 8K | 6,168 | 7,243 → 7,393 | 0.852 → 0.834 | 324.2 ± 22.8 → 338.8 ± 21.6 |
| 16 GiB | 16K | 13,520 | 7,581 → 7,796 | 1.783 → 1.734 | 343.5 ± 59.9 → 390.7 ± 27.2 |
| 16 GiB | 32K | 29,380 | 7,832 → 8,061 | 3.751 → 3.645 | 303.8 ± 10.1 → 312.9 ± 21.0 |
| 8 GiB | 4K | 2,055 | 2,422 → 2,506 | 0.848 → 0.820 | 94.5 ± 12.3 → 103.6 ± 7.9 |
| 8 GiB | 8K | 6,168 | 2,515 → 2,602 | 2.453 → 2.370 | 100.5 ± 8.5 → 104.2 ± 4.1 |
| Resident | 32K | 29,380 | 12,752 → 12,815 | 2.304 → 2.293 | 422.7 ± 80.3 → 381.2 ± 25.6 |

The public warm-up includes a 4,310-token request. That request already paid for redistribution at 12 GiB. The Django replay primes include calibration in the first long request. During the public 8 GiB / 4K screen the driver reported B, the correct first answer, for main and no visible answer within 256 tokens for the PR. The other windows reported no visible first answer on either arm. This suite gives limited evidence about response quality.

## Live Django

Both unmodified serving binaries used high reasoning effort, temperature 1, top-p 0.95, top-k 20, min-p 0, seed 42, zero frequency and presence penalties and repetition penalty 1. Each server ran 32K then 64K. Each depth had a fresh prefix, but adaptive allocation, if active, carried over from 32K. Repetition is the length in characters of the longest non-overlapping repeated substring within a response.

| Target | Cached | Decode tok/s | Change | TTFT ms | Repeated characters |
|---|---|---:|---:|---:|---:|
| 12 GiB | 32K | 213.9 → 235.5 | +10.1% | 1,447 → 1,429 | 413 → 125 |
| 12 GiB | 64K | 201.2 → 248.9 | +23.7% | 1,401 → 1,396 | 322 → 177 |
| 16 GiB | 32K | 255.1 → 291.8 | +14.4% | 1,112 → 1,069 | 614 → 343 |
| 16 GiB | 64K | 264.3 → 276.1 | +4.5% | 1,084 → 1,073 | 374 → 80 |

**All eight responses reached 4,096 tokens in reasoning, with no visible final answer.** One seed cannot establish a repetition trend or a Django solve rate. At 12 GiB / 32K the PR needed 1,497 verification rounds versus 1,158 on main. Time per round fell from 16.53 to 11.62 ms. Output differences can either mask or amplify the scheduling gain.

## Accuracy

### HumanEval pass@1

We used all 164 tasks once per build per condition. Requests were greedy with temperature zero, thinking off, DFlash2 on, an 8,192-token context and a 512-token completion cap. This is nearly deterministic. Batch shape and small logit differences can change a token. The 12 GiB profile kept draft codebooks in VRAM. The [task records](humaneval.csv) include hashes for prompts, completions and extracted programs with tests. The [grader](../../../../../scripts/he_grade.py) uses exact program hashes to reuse previous verdicts and runs new programs in isolated, network-disabled containers.

The primary prompts ranged from 101 to 465 tokens. None reached the 512-token calibration threshold. A separate comparison added one ungraded 2,952-token public code request before task zero on each build. This moved the PR from 109 slots per layer to 94–125, within the original 7,465,861,120 mapped weight bytes. The prime has its own request and contributes no tokens to the graded prompts. Both tests use the same HumanEval task order.

| Condition | Main pass@1 | PR pass@1 | Changed answers / programs / verdicts | Decode tok/s | Median TTFT ms |
|---|---:|---:|---:|---:|---:|
| Primary | 152/164 | 152/164 | 0 / 0 / 0 | 329.5 → 404.9 | 242 → 230 |
| After public code prime | 152/164 | 152/164 | 0 / 0 / 0 | 329.5 → 408.3 | 240 → 231 |

All four runs produced exactly the same answers, extracted programs and verdicts, with 27,308 generated tokens per run and zero prompt reuse on every graded task. The 12 failures comprise ten assertions, one syntax error and one exception. Compared with the [earlier revision pair](../humaneval.csv), ten answer and program hashes changed across revisions (tasks 32, 38, 89, 93, 105, 115, 130, 134, 141 and 156). No verdict changed. The two new program hashes without cached grades, tasks 32 and 93, both passed in Docker. These checks cover short generations following a change in expert placement. They leave quality on long-context generations open.

### Target logits

We recorded the upstream target logits once, without speculation. Every comparison replayed those same token choices against the full 248,320-token vocabulary. The three prompts were the first public code task, all 20 tasks concatenated, and the final task. Each has one prefill and 16 decode comparisons. The initial adaptive run matched 51/51 top choices. A repeat matched 50/51. We extended upstream self-comparisons and adaptive comparisons to five fresh processes each against the original file.

| Build or mode | Runs | Matching top choices | Median of run mean KL | Largest single-stage KL |
|---|---:|---:|---:|---:|
| Main vs recorded main | 5 | 254/255 | 0.002939 | 0.060302 |
| PR default, unset | 1 | 51/51 | 0.002864 | 0.089627 |
| `prefill` | 1 | 51/51 | 0.004653 | 0.099173 |
| `overlap` | 1 | 51/51 | 0.003108 | 0.048224 |
| `frequency` | 1 | 51/51 | 0.002778 | 0.047762 |
| `adaptive` | 5 | 254/255 | 0.004444 | 0.127436 |

All [14 comparisons](validation.csv) passed [Seppia's aggregate limits](../reproduce.md#reproduce-the-submission-series). Both short cases had zero maximum absolute difference throughout. The 2,376-token concatenation produced one top-choice miss on main (block 14) and one with adaptive (block 12). Seppia reports counts per case, so the exact differing positions are unknown. Adaptive's largest divergence exceeded the largest upstream self-comparison. The repeats demonstrate variability within main and leave the cause of the differences unresolved. They cannot establish identical logits. The 255 comparisons reuse the same 51 positions.

## Memory and applicability

Native Windows 11 Pro, Ryzen 9 7900X, 64 GiB RAM, modified 32 GiB RTX 4080 (SM89, 320 W), driver 610.88, CUDA toolkit 13.5.79, unlocked clocks. Runtime 13.3 left optional L2 hints off. Both builds used the same Unsloth UD-IQ4_XS GGUF pair, host token embeddings, memory-mapped 10.73 GiB IQ4_NL PLE table, graphs on, vision off and host KV parking off.

The public run used `--quant kv=seal2`. Django used `dense=bf16,kv=fp8,draft=int8`, growing KV and 536,576 context. The banner prints the first projection's Q5_K storage format on both. Each used the INT8 DFlash2 drafter with an eight-token block. We disabled suffix lookup on both builds. Memory-mapped PLE prevents [tree verification](https://github.com/sfumato-ai/seppia/blob/40ce0740cc988f578a4ccd7182c0555a5b7420e0/src/models/qwen4/spec.cpp#L500-L505). The matched runs recorded variable verification widths and zero tree or suffix rounds. DFlash2 codebooks were in host memory for capped Django and in VRAM for resident Django and the public suite.

| Django replay | Planner MiB | Placement at load | PR action | Peak board MiB | Peak CUDA GiB |
|---|---:|---|---|---:|---:|
| 8 GiB | 6,656 | 28 × 64 slots, 12 zero-copy layers | First three on cached layers | 6,932 → 6,932 | 14.44 → 14.44 |
| 12 GiB | 10,752 | 40 × 108 | All four, 92–124 slots | 11,751 → 11,704 | 18.80 → 19.75 |
| 16 GiB | 14,848 | 25 × 120, 15 resident layers | First three on cached layers | 15,756 → 15,756 | 16.33 → 16.33 |
| Resident | Auto | All 40 layers resident | No offload | 21,124 → 21,124 | 21.57 → 21.57 |

The public placement differed slightly. At 12 GiB, 40 × 110 slots became 94–126 per layer, mapping exactly 7,549,747,200 of 7,549,747,200 weight bytes. At 16 GiB, 25 layers had 124 slots and 15 were resident. At 8 GiB, 29 layers had 64 slots and the other 11 read pinned host weights directly. These last two placements used only the first three features on cached layers. There is no shared overflow pool.

Only the 16 GiB arms used an 11,264 MiB host pin ceiling. The 8 GiB runs used 2,048-token prefill chunks, 12 and 16 GiB used 4,096, and resident used automatic sizing. The board sampler ran every 100 ms except for resident replay and HumanEval, which used 500 ms. It may miss short peaks. At 12 GiB the public run peaked at 11,370 → 11,382 MiB on the board while CUDA reported 14.06 → 15.07 GiB. The weight budget excludes metadata, scratch and other allocations.

The runner rejected an initial 12 GiB replay because the server selected DFlash2 with suffix lookup. All serving arms in this series explicitly set `SEPPIA_DFLASH2_SUFFIX=0`. No timing from that attempt enters the comparison.

**These software targets do not establish physical fit.** Windows board and CUDA accounting disagree, and these runs cannot exclude paging. The larger card still had room for growing KV. No timed trial exercised sustained KV pressure reclaiming expert slots. Independent tests on physical low-memory cards remain open, including the scenario in [issue #192](https://github.com/sfumato-ai/seppia/issues/192).
