# Qwen4 coding on the RTX 4080 with packed experts

[Run the fork](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-moe89/docs/QWEN4_CODING.md) · [Reproduce](fork-4080-reproduction.md#packed-expert-comparison) · [Matched and live pairs](fork-4080-packed-paired.csv) · [Component changes](fork-4080-packed-components.csv) · [HumanEval](fork-4080-packed-accuracy.csv) · [Every extension](fork-4080-packed-trials.csv)

**With growing KV under the software 16 GiB ceiling, the fork decoded identical Django continuations 9.2% faster at 32K and 6.3% faster at 64K.** It saved 1.11 and 0.74 seconds per extension including TTFT. When the experts fit on the GPU, the improvement was 2.0% and 1.0%. All 164 greedy HumanEval answers matched upstream for the selected resident and growing configurations, with **153 passes**.

![Matched decode rates in tokens per second at 32K and 64K for each placement](fork-4080-packed.svg)

## Matched 4,096-token continuations

| Experts and KV | Cached | Main tok/s | Fork tok/s | Median paired change | Range | Main → fork TTFT | Change in rounds/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Resident | 32K | 372.8 | 380.3 | +2.00% | +1.97 to +2.65% | 682 → 678 ms | +1.97% |
| Resident | 64K | 380.8 | 384.5 | +0.97% | +0.83 to +1.69% | 708 → 712 ms | +1.74% |
| Growing KV | 32K | 310.8 | 340.1 | +9.20% | +8.57 to +11.86% | 1,115 → 1,109 ms | +9.42% |
| Growing KV | 64K | 322.1 | 343.8 | +6.30% | +5.72 to +7.12% | 1,130 → 1,151 ms | +7.08% |
| Fixed KV | 32K | 178.5 | 225.5 | +26.35% | One pair | 1,545 → 1,456 ms | +25.69% |
| Fixed KV | 64K | 176.9 | 223.6 | +26.37% | One pair | 1,557 → 1,475 ms | +27.06% |

Resident and growing KV each have three pairs per depth. The fork won all twelve. The first growing pair comes from a component screen. Its two arms were separated in time. In [the two subsequent blocks](fork-4080-packed-confirmation.csv) each comparison used adjacent servers and reversed the order between blocks. Excluding the screening pair, the growing gains were **8.88% / 6.71%**. Upstream needed a median 1,141 / 1,102 verification rounds across all three blocks and the fork needed 1,142 / 1,107. The gain came from faster rounds even though the fork did slightly more work.

**Use growing KV for these prefixes.** Reserving all 536,576 positions up front leaves only 90 expert slots per layer on average. The fork saves 4.87 / 4.91 seconds against the same fixed policy, yet upstream with growing KV still finishes sooner. This fixed check used one matched pair at each depth. The resident choice is `speed`. Both constrained modes use `spipe`, with elastic mapping enabled only for growing KV. Each measurement is for a single active request. The [earlier concurrent measurements](fork-4080.md#independent-64k-requests) use a different revision.

## Live high-effort generation

We paired seeds 42, 97 and 1234 for temperature 1 on resident and growing KV. Fixed KV has only seed 42. Greedy has one pair per depth. The last column is the longest exact non-overlapping repeated passage, in characters, across each arm's outputs for that row.

| Placement and mode | Cached | Main → fork tok/s | Median paired change | Fork wins | Main → fork TTFT | Max repeat, main → fork |
|---|---:|---:|---:|---:|---:|---:|
| Resident, temperature 1 | 32K | 298.2 → 308.3 | +0.86% | 2/3 | 674 → 690 ms | 2,568 → 516 |
| Resident, temperature 1 | 64K | 305.4 → 311.3 | +0.63% | 2/3 | 712 → 712 ms | 376 → 507 |
| Growing, temperature 1 | 32K | 262.1 → 279.5 | +6.65% | 3/3 | 1,111 → 1,083 ms | 286 → 577 |
| Growing, temperature 1 | 64K | 279.8 → 293.0 | +8.76% | 2/3 | 1,076 → 1,129 ms | 929 → 650 |
| Fixed, temperature 1 | 32K | 157.5 → 207.7 | +31.85% | 1/1 | 1,519 → 1,458 ms | 439 → 114 |
| Fixed, temperature 1 | 64K | 154.7 → 203.0 | +31.21% | 1/1 | 1,529 → 1,451 ms | 489 → 520 |
| Resident, greedy | 32K | 354.4 → 366.0 | +3.28% | 1/1 | 681 → 689 ms | 914 → 161 |
| Resident, greedy | 64K | 353.3 → 348.9 | −1.24% | 0/1 | 724 → 724 ms | 102 → 163 |
| Growing, greedy | 32K | 304.9 → 326.0 | +6.91% | 1/1 | 1,111 → 1,101 ms | 189 → 491 |
| Growing, greedy | 64K | 304.3 → 337.6 | +10.96% | 1/1 | 1,077 → 1,134 ms | 516 → 400 |
| Fixed, greedy | 32K | 175.1 → 217.4 | +24.15% | 1/1 | 1,543 → 1,452 ms | 499 → 1,240 |
| Fixed, greedy | 64K | 188.2 → 224.0 | +18.99% | 1/1 | 1,518 → 1,452 ms | 951 → 1,743 |

The sampled growing changes range from +4.8% to +18.4% at 32K and −0.5% to +10.7% at 64K. The 64K greedy fork completed 5.65% more rounds per second and used 1,155 rounds versus 1,213. Acceptance and response content matter. Repetition went in both directions. In the resident upstream 32K seed-42 stream, 1,138 of the 2,125 duplicate 512-character windows also matched prompt text. Quoted source can contribute to repeats and make drafting easier. We kept these samples.

**Fixed KV needs particular care with greedy output.** The fork's longest repeats reached 1,240 / 1,743 characters. None of its repeated 512-character windows in these two outputs matched the input. At 32K it needed 1,068 verification rounds versus 1,261 on main. Rounds per second increased 5.15%, while tok/s increased 24.15%. The fixed replay speedup is stronger evidence of a computational gain.

**Time to visible content is a separate measurement.** All 40 unbudgeted streams above consumed all 4,096 tokens on reasoning. For a separate check we kept seed 42 and the same output limit, then capped thinking at 2,048 tokens. All eight streams returned answer text. Their lengths differ, so the elapsed times do not measure the cost of identical output.

| Placement | Cached | First answer text, main → fork | Total tokens, main → fork | Finish, main → fork |
|---|---:|---:|---:|---|
| Resident | 32K | 7.61 → 6.79 s | 3,632 → 4,096 | stop → limit |
| Resident | 64K | 6.87 → 7.30 s | 2,943 → 3,407 | stop → stop |
| Growing | 32K | 8.47 → 8.68 s | 3,384 → 3,709 | stop → stop |
| Growing | 64K | 8.32 → 8.59 s | 4,096 → 3,828 | limit → stop |

## What changed

We pinned [upstream main `b144227`](https://github.com/sfumato-ai/seppia/commit/b1442270268de1f419895c15f7dd8edd03e02ba9) at the start of the campaign on 15 December 2026. It includes wide commit graphs and [packed 16×256 S8TC experts](https://github.com/sfumato-ai/seppia/pull/212). Both builds repack compatible experts during loading from the original GGUF. The [earlier `df833db` results](fork-4080.md) use a different expert path. Upstream merged [a suffix proposal fix and tests](https://github.com/sfumato-ai/seppia/pull/213) after the pin. All the matched runs here used tree verification with zero suffix lookups.

The [measured fork `d717334`](https://github.com/harryzhou2000/seppia/commit/d717334e7f50fa70a7faf5e9e254408e2bec55d8) keeps upstream defaults. It adds opt-in controls for eight-row projections and mixing, mapped verifier results, cache placement and the overlap of expert transfers with computation. It retains the upstream layout and accumulation order for the packed down projection. The old row-major branch-order experiment is incompatible with this layout. [Guarded FullTree](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce) remains separate.

## Workload and timing

* The card is a modified 32 GiB RTX 4080 on Windows with a Ryzen 9 7900X. The 16 GiB ceiling is checked in software. The [build instructions and file hashes](fork-4080-reproduction.md#prepare-binaries-and-inputs) identify the hardware, driver, toolkit, tokenizer, both Unsloth Qwen4-35B-A3B UD-IQ4_XS GGUF shards and the DFlash2 drafter.
* Both sides use `dense=bf16,kv=fp8,draft=int8`, IQ4_XS routed gate/up and Q4_K down, seven proposals plus one anchor, and the IQ4_NL n-gram table in GPU-accessible pinned host memory. Host prefix parking is disabled. All coding processes allow 536,576 positions. This is a reservation limit. We measured the two prefixes below.
* The [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) prompt uses source from `django__django-10554`. A prime populates the cache. Each timed request reuses 32,790 or 65,558 tokens and appends 8,205 tokens including formatting. The runner checks [input hashes](pilot.json), actual reuse and speculative graph counts. TTFT includes the extension through the first streamed reasoning or answer text. It excludes startup and priming. Decode rate excludes the first token.
* Matched trials run a fresh instrumented server for each depth. They check the token IDs and text hash of the same 4,096-token continuation at each depth. The drafter and verifier still run. The acceptance pattern can change, so we also report verification rounds per second. All matched rounds verify eight rows. Elapsed time in seconds is TTFT plus 4,095 divided by decode tok/s.
* Live trials run the normal server at 32K then 64K in one process. High reasoning effort is enabled. Greedy uses temperature 0. Sampled requests use temperature 1, top-p 0.95, top-k 20, min-p 0, no penalties and paired seeds. A shared seed does not guarantee the same stream. The output limit is 4,096 tokens including reasoning. We did not grade the Django fixes.
* Each rate and TTFT is an arm median. Percentage changes are medians of **within-pair ratios**, so dividing displayed medians can give a different number. Ranges are observed extrema. The small number of blocks, unlocked clocks, one machine and one coding task limit generalization.

## HumanEval qualification

For this comparison, **153/164** qualifies an improvement over this particular upstream build. We still prefer 154 or higher. Each row is one nearly deterministic greedy pass@1 run, with speculation on, thinking off, an 8,192-token context and a 512-token output limit. Only the isolated grader executes generated programs. Identical program hashes reuse earlier verdicts. The [manifest](fork-runs.json) retains task-level hashes and outcomes. The 8K gate tests the same switches with a much smaller KV allocation than the coding runs.

| Placement | Main pass@1 | Fork pass@1 | Changed answers | Main → fork decode tok/s |
|---|---:|---:|---:|---:|
| Resident, `speed` | 153/164 | 153/164 | 0 | 717.2 → 727.2 |
| Growing KV, `spipe` | 153/164 | 153/164 | 0 | 538.3 → 653.7 |
| Fixed KV, `spipe` | 153/164 | 153/164 | 0 | 554.6 → 654.5 |

The disabled resident fork and the `stage` growing control also reproduced every upstream answer. All of the constrained 14,848 MiB HumanEval runs started at 172 expert slots per layer on average. At 8K, growing KV needs no expansion. These scores do not validate correctness at the 90 slots used with a full fixed coding reservation.

The old numerical controls each scored 153. Single-stage Gated DeltaNet changed 56 answers, gaining tasks 12, 75 and 130 and losing 93, 101 and 129. Adding grouped ordered sparse prefill had the same task changes. Adding four-warp hyper-connection reduction to both changed 57 answers versus main, gaining 12 and 75 and losing 93 and 101. Four warps alone changed 27 answers with no verdict changes. We kept upstream arithmetic for the timing study. [The earlier guarded 157 result](fork-hybrid.md#humaneval) used another build.

## Which changes helped under the 16 GiB ceiling

These are **individual screening runs** at both depths. Each comparison uses the same token tape. The first column is also the arm name used in the data. The rightmost column is the change against the named parent in that block. Percentages do not add, and one run per setting cannot establish the size of a small effect.

| Arm | Change | 32K / 64K tok/s | Parent | Δ vs parent, 32K / 64K |
|---|---|---:|---|---:|
| `main` | Upstream | 305.1 / 321.5 | | |
| `off` | Fork, all experiments off | 300.9 / 319.2 | main | −1.40% / −0.71% |
| `speed` | Eight-row projections, mixing and direct verifier output | 304.9 / 317.8 | off | +1.33% / −0.44% |
| `elastic` | Trade expert slots for newly mapped KV pages | 300.4 / 296.6 | speed | −1.48% / −6.66% |
| `freq` | Use both recent use and decaying frequency for eviction | 307.2 / 311.6 | elastic | +2.27% / +5.03% |
| `bias` | Redistribute expert slots across 40 layers | 314.8 / 318.8 | freq | +2.47% / +2.32% |
| `plane` | Copy down weights during gate/up computation | 320.7 / 328.7 | bias | +1.89% / +3.12% |
| `split` | Also run cached gate/up routes while misses transfer | 329.4 / 337.9 | plane | +2.69% / +2.80% |
| `stage` | Also compute cached down contributions early | 328.3 / 337.8 | split | −0.31% / −0.05% |
| `pipe` | Pipeline expert transfers in prefill, with staged down | 331.8 / 332.6 | stage | +1.05% / −1.52% |
| **`spipe`** | **Pipeline prefill, with split gate/up only** | **341.3 / 339.9** | split | **+3.63% / +0.58%** |

**Cache management recovers the cost of bounding memory.** The fork started with 171 expert slots per layer on average. With bounded growth and uniform slots it finished at 165 / 158. The [40 signed offsets](../../../scripts/route_cache.py) from the [earlier calibration](fork-coding-costs.csv) sum to zero. They change page rounding as well as allocation by layer, leaving 165 / 159 slots on average. This was calibrated on coding data, so gains can change with the routing distribution.

**Transfer overlap accounts for the clearest speedup beyond upstream.** Moving from `bias` to `split` lifted throughput at both depths. Early down computation added scratch and was slightly slower. With `split` held constant, pipelining prefill cut TTFT from 1,160 to 1,111 ms at 32K and from 1,225 to 1,154 ms at 64K. The pipeline changes prefill scheduling and the state of the cache entering decode. Its single-run decode difference is less conclusive. The repeated comparison tests the entire selected configuration.

## Resident component checks

Each row below compares a single matched block with the **same fork executable with all experiments disabled**. This isolates each switch from build differences. The disabled fork delivered 371.85 / 381.77 tok/s. It finished 1.81% / 0.26% ahead of upstream in that block, despite having no switches enabled. Treat small individual differences as directional.

| Fork setting | Δ tok/s at 32K / 64K | Δ rounds/s at 32K / 64K |
|---|---:|---:|
| `fixed` specializes eight-row Q5_K and Q8_0 projections | +1.00% / +0.88% | +1.18% / +1.06% |
| `hc8` specializes hyper-connection mixing | −0.14% / −0.23% | +0.82% / +0.85% |
| `io` writes verifier output to mapped pinned memory | +0.45% / +0.11% | +0.45% / +0.48% |
| `speed` enables all three | +0.83% / +0.57% | +1.27% / +1.75% |

The projection specialization is the clearest individual win. Hyper-connection mixing completed more rounds per second but needed 1,150 / 1,112 rounds versus 1,139 / 1,100 with the switches off. This explains how a faster round can still produce fewer tokens per second. The host still waits for verifier completion with direct output.

## How to read the memory and kernel logs

The placement planner receives 14,848 MiB for both constrained comparisons. We separately reject total board samples above 16,384 MiB. The 32 GiB board still supplies physical headroom between samples. The planner, the sampled board total and the driver's virtual address reservations measure different things. A factory 16 GiB GPU could behave differently.

| Coding placement | Main peak | Fork peak | Fork mean expert slots at 32K / 64K |
|---|---:|---:|---:|
| Resident | 20,950 MiB | 20,950 MiB | 256 / 256 |
| Growing KV | 15,764 MiB | 15,098 MiB | 165 / 159 |
| Fixed KV | 15,058 MiB | 15,060 MiB | 90 / 90 |

These are the largest observed totals across matched and live coding runs for the selected settings. We recorded 26,800 board samples across 94 processes, including 13 HumanEval suites, 57 replays and 24 live servers. The largest sampling gap on constrained coding runs was 125 ms. HumanEval and resident replay used a slower polling interval. The [per-extension records](fork-4080-packed-trials.csv) report process peaks, sampling gaps and slot counts.

**A larger bounded cache is worth testing when the board has room.** With a 15,498 MiB planner budget, the same fork retained 174 / 170 slots and reached 345.3 / 352.6 tok/s with TTFT of 1,053 / 1,125 ms. The sampled peak was 15,730 MiB and the 8K HumanEval run reproduced the 153-pass suite. This is one replay per depth with a different budget. We did not use it to calculate the gains above. A separate 13,312 MiB upstream pilot at 32K had 147 slots, a 13,896 MiB peak and 270.52 tok/s. It is also excluded from the pairs.

Growing KV initially maps 16,384 positions. The fork's optional bounded policy lets KV and the sparse index reclaim expert slots as the prefix grows. Upstream uses actual free memory on the 32 GiB card to decide when to evict slots. This gives upstream more headroom in the growing comparison. Fixed KV reserves the full context at startup. The expert weights needed on a miss move over PCIe. The GPU still evaluates the experts.

Windows also has to back pinned memory and GPU mappings. The system-managed pagefile expanded during engine startup and shrank at exit. We saw brief periods with less than 0.5 GiB of free commit even while physical RAM remained available. Allow headroom for other programs. A smaller GPU placement budget alone did not eliminate this behavior.

The log field `moe_mma=OFF(bf16 dequant MMA)` [tests the SM120a block-scaled path](https://github.com/harryzhou2000/seppia/blob/d717334e7f50fa70a7faf5e9e254408e2bec55d8/src/models/qwen4/qwen4.cpp#L364). It cannot identify every tensor instruction in an expert kernel. The [packed SM89 code](https://github.com/harryzhou2000/seppia/blob/d717334e7f50fa70a7faf5e9e254408e2bec55d8/src/kernels/moe/s8tc.cu#L86-L128) unpacks weight tiles and calls signed INT8 `m16n8k32` MMA. The staged route computes cached down terms early, stores the weighted BF16-rounded terms in 512 KiB of FP32 scratch, then computes misses and reduces in original route order. The launcher checks the packed format and both cache planes. No on-disk conversion is required.

## Implementation checks

Both builds passed 38 CPU tests and the same 14 focused GPU tests. The fork also passed the packed expert prefill fixture. It covers mapped host weights with a production-size router, mixed hits, all hits and all misses, duplicate routes across the 32-slot boundary, poisoned inactive data, eager and graph execution, changing masks on replay, shrinking and regrowing the cache, and a serial resident oracle.

Strict performance lint and style checks passed. Six SM89 objects per build had zero local or stack use and no SASS `STL` or `LDL` in the spill audit across 5,749 upstream and 5,777 fork kernel entries. Compute Sanitizer reported zero errors on the fork fixture under memcheck and synccheck, zero leaks and zero hazards on the first two selected launches of each staged down kernel under racecheck. This is targeted Windows CUDA 13.5 testing. Other architectures, CUDA toolkits and untested graph shapes remain open.
