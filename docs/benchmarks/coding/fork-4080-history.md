# How prefill changes affected Seppia decode on the RTX 4080

[Current results](fork-4080.md) · [Reproduce](fork-4080-reproduction.md) · [Accuracy investigation](fork-4080-numerics.md) · [Single requests](fork-runs.json)

**The continuation affects throughput.** This study isolates the speed of the verifier by pairing each optimized run with the same prefill calculations and the same output. It also measures what a user would see after changing upstream versions. The two comparisons give very different results.

## The first comparison on upstream `a6af8e6`

All three configurations use Unsloth Qwen4-35B-A3B UD-IQ4_XS on the same modified 32 GiB RTX 4080. Gate and up experts are IQ4_XS and down experts Q4_K. The GPU looks up the IQ4_NL n-gram table in pinned host memory. Seven proposals plus one anchor use eight target rows. The [fork](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-hybrid) keeps the upstream defaults.

The runtime policy is `dense=bf16,kv=fp8,draft=int8`. These are policy names. The GGUF dense projections retain their specialized quantized paths. For this draft shape the [loader](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/models/common/dflash2.cpp#L1389-L1445) also uses group-32 INT4 for attention output and the feed-forward projections. Each [profiled round](fork-4080-current-nodes.csv) contained 15 of those INT4 launches, one compact Q4 draft head and one Q6_K target head.

| Configuration | Change | Greedy HumanEval pass@1 |
|---|---|---:|
| [Main](https://github.com/sfumato-ai/seppia/commit/a6af8e60ddd299731595009cd28ec717bf28f015) | Unmodified upstream snapshot | 153/164 |
| [Control](https://github.com/harryzhou2000/seppia/commit/2a89d48ce2ab2daf35d0a2aedae8ecd4761fb7e2) | Single-stage Gated DeltaNet and ordered sparse prefill | 154/164 |
| Fast | Same fork executable and prefill arithmetic as Control, plus the speed switches | 154/164 |

**The qualification threshold is 154.** Main is a performance reference. The default fork reproduced all 164 of its resident HumanEval responses. The single-stage scan recovered tasks 75 and 108 and lost 129. Ordered sparse prefill made the repeated long-context comparisons stable here. Neither fast decode nor the change in sparse attention explains the score improvement. See the [task changes](fork-4080-verdicts.csv) and [controlled tests](fork-4080-numerics.md). Each score uses one nearly deterministic greedy pass, with speculation enabled and thinking disabled. Guarded [FullTree at 157](fork-hybrid.md#humaneval) remains on [its own branch](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce).

The input is [SWE-bench Verified `django__django-10554`](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified). A live extension reuses 32,790 or 65,558 tokens, then adds 8,205 including chat formatting. **TTFT** measures the interval from sending that extension to the first streamed reasoning or answer text. Decode throughput divides output tokens after the first by the remaining client time. The first visible answer can arrive much later. The speed test does not grade the Django fix.

## Resident decode under a fixed output budget

Each cell is a median of three fresh processes. We rotated which configuration ran first for each workload. Reported gains are medians of the three within-block ratios. The [individual blocks](fork-4080-current-blocks.csv) include the number of verification rounds and the time per round.

| 4,096 tokens | Main tok/s | Control | Fast | Fast vs Main | Fast vs Control | Main → Fast TTFT |
|---|---:|---:|---:|---:|---:|---:|
| Matched 32K | 372.9 | 374.4 | 381.4 | +2.14% | +1.72% | 772 → 823 ms |
| Matched 64K | 383.8 | 385.0 | 391.8 | +1.99% | +1.69% | 805 → 850 ms |
| Greedy live 32K | 356.7 | 391.6 | 397.6 | +11.38% | +1.70% | 775 → 815 ms |
| Greedy live 64K | 371.5 | 406.6 | 414.5 | +11.65% | +1.95% | 798 → 834 ms |

**Use Fast vs Control to isolate decode speed.** In replay a separate executable forces the same 4,096 token IDs through the actual drafter and verifier. At 32K, Main needed a median 1,147 rounds and both fork configurations needed 1,144. At 64K the counts were 1,103 and 1,101. Even with fixed tokens, different hidden states can change the proposals. Control and Fast produced the same stream and work counts in every pair here.

Greedy live generation illustrates a larger confound. At 64K, Main needed a median 1,140 rounds and the fork needed 1,036. Both fork configurations repeated a **1,477-character** passage in the same response. The longest non-overlapping repeat on Main was 1,042 characters across the three blocks. A repetitive stream can be easier to draft, so the 11.65% increase cannot be attributed to the kernel changes alone.

### Unrestricted thinking on the first upstream snapshot

These [sampled extensions](fork-4080-seeds.csv) use high thinking effort, temperature 1, top-k 20, top-p 0.95 and no penalties. Each pair uses the same seed. Main can produce different text even when repeated with the same seed. We use a fresh server for each configuration and seed, with the two depths run in sequence.

| Output limit | Depth | Seeds | Main tok/s | Control | Fast | Fast vs Main | Fast vs Control | Main → Fast TTFT |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 32K | 8 | 306.8 | 302.9 | 308.1 | +0.04% | +1.74% | 773 → 806 ms |
| 4,096 | 64K | 8 | 313.7 | 310.8 | 316.5 | −0.24% | +1.80% | 801 → 830 ms |
| 32,768 | 32K | 3 | 313.2 | 306.9 | 312.5 | −0.42% | +1.82% | 775 → 814 ms |
| 32,768 | 64K | 3 | 312.5 | 308.9 | 314.2 | +3.61% | +1.80% | 818 → 861 ms |

With 4,096 tokens Fast won 8/8 pairs against Control at each depth and 4/8 against Main. Versus Main, Fast ran about 2.3% more verification rounds per second but emitted fewer tokens per round. The stream and verification counts matched Control in all 22 pairs across both limits. A seed fixes the random number stream. Its proposals and target choices still depend on the model state.

![Resident decode gains for eight seeds. Fast beats the arithmetic control on all 16 prompts. Gains against upstream vary in both directions.](fork-4080-current-seeds.svg)

**None of the 66 responses reached visible answer text.** These rates measure generated reasoning. At 4,096 tokens, Main repeated at least one 512-character window in two of eight responses at each depth. Fast did so in zero of eight at 32K and two of eight at 64K. Every 32,768-token response had such a repeat. The longest exact non-overlapping passage measured 2,932 characters for Main and 2,262 for Fast. A repeated passage can include code quoted from the input. The [per-seed records](fork-4080-seeds.csv) also count repeated windows absent from the prompt. Neither statistic establishes that the reasoning was useful.

## Repeating on pipelined upstream `9123773`

[Upstream](https://github.com/sfumato-ai/seppia/commit/9123773462f7c851f601300179e1ef72cfe14e52) changed the Gated DeltaNet scan and the sparse attention pipeline. Its plain and hybrid drafters both scored **151/164** on this suite. The [fork](https://github.com/harryzhou2000/seppia/commit/4172a7a24c5a37a4be8f875bb993bb14155e5857) with all switches off matched the plain upstream answers. Both Control and Fast scored **154/164**. They gained tasks 75, 81, 93 and 108 and lost 129. Here both use single-query sparse attention. The newer ordered grouping experiment is separate.

| Resident, 4,096-token limit | Main tok/s | Control | Fast | Fast vs Main | Fast vs Control | Main → Fast TTFT |
|---|---:|---:|---:|---:|---:|---:|
| Matched 32K | 373.3 | 374.1 | 381.5 | +2.20% | +1.95% | 743 → 824 ms |
| Matched 64K | 383.0 | 385.3 | 392.1 | +2.35% | +1.74% | 769 → 835 ms |
| Greedy live 32K | 346.3 | 391.2 | 398.6 | +15.19% | +1.90% | 741 → 816 ms |
| Greedy live 64K | 365.2 | 406.6 | 413.9 | +13.31% | +1.80% | 758 → 845 ms |
| Sampled live 32K | 304.0 | 301.1 | 306.4 | +0.80% | +1.82% | 736 → 819 ms |
| Sampled live 64K | 310.6 | 310.4 | 316.1 | +2.11% | +1.75% | 755 → 825 ms |

The [individual trials](fork-4080-update-blocks.csv) and [medians](fork-4080-update.csv) show three rotated blocks for matched and greedy results and eight seeds for sampling. The fork paid an extra 66–83 ms before the first token on matched and sampled work. That cost motivated a grouped implementation with a stable reduction order.

At 64K, median greedy verification rounds fell from 1,165 to 1,036. Main produced a 3,655-character repeat in one run. The fork repeated the same 1,477-character passage in all three. In the sampled comparison Fast beat Control in all 16 pairs, with identical responses and verification work. It beat Main in nine. Removing pairs where either response repeated a 512-character window leaves seven pairs at 32K and six at 64K. Their median changes against Main were −0.38% and +0.04%. Filtering after generation changes the population, so we keep the full set in the table.

![The per-seed results show consistent gains at fixed work and mixed results against upstream.](fork-4080-update-seeds.svg)

### How long did a visible answer take?

The unrestricted samples consumed the 4,096-token allowance in reasoning. The [separate answer trials](fork-4080-answers.csv) set a 2,048-token thinking budget and kept the same total cap. All 48 responses used exactly 2,048 reasoning tokens. These are per-arm medians over eight seeds, with first answer measured only when non-whitespace answer text arrived.

| Cached | Build | Decode tok/s | First token | First answer | Any answer | End of stream |
|---|---|---:|---:|---:|---:|---:|
| 32K | Main | 303.1 | 741 ms | 7.55 s | 8/8 | 11.92 s |
| 32K | Control | 303.7 | 810 ms | 7.75 s | 8/8 | 11.59 s |
| 32K | Fast | 308.4 | 802 ms | 7.59 s | 8/8 | 11.40 s |
| 64K | Main | 302.9 | 765 ms | 7.69 s | 8/8 | 11.73 s |
| 64K | Control | 306.8 | 840 ms | 7.66 s | 7/8 | 11.39 s |
| 64K | Fast | 311.8 | 843 ms | 7.55 s | 7/8 | 11.21 s |

At 64K, seed 17 returned a tool call on both fork configurations after 2,094 tokens. It had no visible answer and the harness did not execute it. One upstream response reached the length cap after emitting text. All others stopped normally. There were no repeated 512-character windows in the answer text. Control and Fast matched on reasoning and answer text hashes, lengths and verification counts on all 16 requests. Fast gained 1.69% / 1.82% in paired decode rate. Lengths differed across builds. We did not grade the patch or run the Django tests.

## Native projection fusion on upstream `bfb216e`

[Main](https://github.com/sfumato-ai/seppia/commit/bfb216e9b404b3c668897a6315e27d534f518f62) added native projection fusion and request-level graph counters. The [fork](https://github.com/harryzhou2000/seppia/commit/17d4bc39260bbb04cb35a129b06c0e489593073b) added ordered sparse attention for groups of four neighboring queries. Control used that schedule and the single-stage Gated DeltaNet scan. Fast added the three resident decode switches. Main and the fork with all switches off scored 151/164. Control and Fast both scored 154/164, with identical HumanEval answers.

These are [three rotated blocks and the first eight sampled seeds](fork-4080-native-blocks.csv) with resident experts. Both sampled depths use 4,096 output tokens. Percentages are medians of paired changes, which can differ from ratios of the column medians.

| Workload | Main tok/s | Control | Fast | Fast vs Main | Fast vs Control | Main → Fast TTFT |
|---|---:|---:|---:|---:|---:|---:|
| Matched 32K | 376.4 | 375.8 | 382.2 | +1.55% | +1.76% | 728 → 755 ms |
| Matched 64K | 381.6 | 383.4 | 390.4 | +2.28% | +1.88% | 767 → 782 ms |
| Greedy 32K | 393.7 | 377.1 | 383.6 | −2.64% | +1.72% | 733 → 746 ms |
| Greedy 64K | 374.4 | 347.9 | 353.9 | −5.32% | +1.77% | 766 → 760 ms |
| Temperature 1, 32K | 309.6 | 301.6 | 306.6 | 0.00% | +1.74% | 739 → 754 ms |
| Temperature 1, 64K | 315.7 | 305.5 | 311.1 | −0.69% | +1.77% | 757 → 775 ms |

Fast won all six matched comparisons against Main. The forced output was identical across all three arms. At 32K, Main took a median 1,135 verification rounds and both fork arms took 1,141. At 64K the counts were 1,109 and 1,105. On unconstrained sampled text, Fast completed about 2% more rounds per second than Main, but generated fewer tokens per round. It won four of eight seeds at each depth against Main and all 16 against Control.

![Paired changes on the eight seeds against upstream bfb216e and the arithmetic control.](fork-4080-native-seeds.svg)

All 48 sampled generations used the output budget on reasoning. Main repeated a 512-character window in 2/8 sampled responses at 32K and 0/8 at 64K. Fast repeated one in 1/8 at each depth. At 32K the longest greedy repeat was 2,166 characters for Main and 925 for Fast. At 64K neither greedy arm repeated a full 512-character window.

In [Nsight Systems](fork-4080-native-graphs.csv), the median Control → Fast round period fell from 9.616 to 9.460 ms at 32K and from 9.821 to 9.615 ms at 64K. Each comparison covers the same 90 successive committed lengths and matching response hashes. The [node traces](fork-4080-native-nodes.csv) saw 120 specialized dense and 160 specialized hyper-connection calls per Fast round. The two explicit decision downloads disappeared. The CPU still waits for the GPU. At 64K the routed gate/up and down kernels spent 1.358 and 1.242 ms per Fast round running alone. The shared gate spent 551 µs running, but only 1.57 µs running alone. Adding raw kernel durations would double count much of its cost.

## A qualifying upstream comparison

The last plain upstream build we measured before the GDN change, [`affaaa7`](https://github.com/sfumato-ai/seppia/commit/affaaa734dd0f97520c36217207f9d1e2d784b68), passed 154/164. Its [contemporary fork](https://github.com/harryzhou2000/seppia/commit/db03a3fe209145eeb1c4ceb2be12af65f7f22c70) had the three resident speed switches. All three arms produced identical HumanEval responses, both greedy live responses and the same replay work. The optimized path won all 12 [paired comparisons](fork-4080-paired.csv) against each control. The two live depths share a process.

| Three resident blocks | Upstream tok/s | Fork off | Fork on | On vs upstream | On vs off |
|---|---:|---:|---:|---:|---:|
| Matched 32K | 374.5 | 374.5 | 381.3 | +1.84% | +1.75% |
| Matched 64K | 385.7 | 386.2 | 393.3 | +2.02% | +1.85% |
| Greedy live 32K | 364.4 | 365.5 | 371.9 | +2.07% | +1.75% |
| Greedy live 64K | 352.1 | 351.8 | 358.4 | +1.80% | +1.89% |

## Where the time went

The three resident switches specialize eight-row Q5_K and Q8_0 projections, specialize hyper-connection mixing and have the GPU write verification decisions and output IDs directly to mapped host buffers. The CPU still waits before reading them. The [Nsight Systems graph captures](fork-4080-current-graphs.csv) cover seed 42 at temperature 1. Each comparison uses the same 90 consecutive committed lengths and a matching full-response hash at that depth.

| Mean per round, Control → Fast | 32K | 64K |
|---|---:|---:|
| Whole round | 9.646 → 9.424 ms | 9.802 → 9.595 ms |
| Target execution | 8.587 → 8.425 ms | 8.720 → 8.585 ms |
| Gap after verification | 79.7 → 46.0 µs | 77.8 → 51.8 µs |
| Small output copies | 2 → 0 | 2 → 0 |

The [node captures](fork-4080-current-nodes.csv) show why summing kernel durations can mislead. At 64K on Fast, the shared-expert gate and up projection with SwiGLU occupied 550 µs, but only 1.55 µs ran without another kernel active. The routed up and down kernels ran alone for 1.37 and 1.25 ms respectively. Reducing their memory traffic offers more opportunity than their call counts suggest. Overlap can still cause bandwidth contention. The node and graph traces use different instrumentation. All throughput tables use unprofiled runs.

The [earlier kernel study](fork-coding-kernels.md) covers Nsight Compute, cache misses, transfer overlap, staged Q4_K accumulation and the workspace for prefilling with host-backed experts. The [earlier long-context study](fork-coding.md) tested growing KV through a 512K prime on older builds.

### Can we reduce the number of verification rounds?

The sampled DFlash2 tree uses a proposal temperature of 1.60, a depth decay of 0.95 and a limit of four siblings. Those settings determine which seven nodes to propose. The target sampler separately uses temperature 1. In an [isolated replay](fork-4080-rank.csv) we first recorded six sampled continuations from three seeds at both depths. We tried seven alternative rankings and selected the one with the fewest total rounds, changing only the proposal temperature to 1.25. Then we compared that one candidate with the default on ten continuations from five other seeds.

| Held-out sampled continuations | Default rounds | Candidate rounds | Fewer rounds | Tied | More rounds |
|---|---:|---:|---:|---:|---:|
| 32K | 7,088 | 7,074 | 2 | 0 | 3 |
| 64K | 6,912 | 6,884 | 3 | 1 | 1 |

The candidate saved **42 of 14,000 rounds** on the held-out seeds. Forcing the recorded IDs keeps each 4,096-token stream identical. It cannot establish how long a sampled request will take, since the routes and per-round costs can change. All measured continuations came from the same Django task.

### Why the gate and up projections still use 20 warps

We isolated the IQ4_XS routed gate/up kernel using real weights, expert assignments from two Django continuations and synthetic BF16 input. Reducing the block from 20 to 16 warps saved about **8 µs across 40 layers**. That is less than 0.1% of a complete decode round even if the saving carries over. The [eight rotated timings](fork-4080-up.csv) gave 2,146.5 → 2,138.3 µs at 32K and 2,374.6 → 2,366.9 µs at 64K. Doubling the grid hurt both variants. At 22 and 24 warps the compiler used eight bytes of local memory per thread.

With 20, 28 and 41 distinct experts in one layer, [Nsight Compute](fork-4080-up-ncu.csv) measured 22.34, 31.26 and 45.74 MB of DRAM reads for **both** shapes. The original kernel used 76%, 85% and 88% of peak sustained DRAM throughput. Each routed gate/up pair needs 1,114,112 bytes per distinct expert. The observed reads were already within 0.3% of that weight volume. The kernel uses integer dot products and registered no Tensor Core activity here. We kept the geometry experiment in the [standalone probe](fork-4080-reproduction.md#sweep-iq4_xs-expert-launch-shapes).

### Does retuning the expert cache help both budgets?

We kept the earlier [frequency policy and layer offsets](fork-coding-kernels.md). Using 256 rounds from the existing 32K trace, we screened [90 combinations](fork-4080-eviction.csv) of decay rate and smoothing and tested two alternative allocations. The table counts simulated expert loads on **unseen rounds**. The two capacities represent average slots per layer. Lower is better.

| Policy | 32K remainder, 90 | 64K, 90 | 32K remainder, 161 | 64K, 161 |
|---|---:|---:|---:|---:|
| Existing | 118,872 | 149,485 | 23,790 | 29,810 |
| Best eviction setting on the calibration prefix | 120,735 | 153,362 | 22,910 | 29,487 |
| Allocate for 161 slots | 120,179 | 151,353 | 23,756 | 29,586 |
| Allocate for both budgets | 119,133 | 149,767 | 23,680 | 29,715 |

The chosen eviction setting moved the decay shift from 7 to 8 and changed the priority from `(heat + 32) / (age + 8)` to `heat / (age + 32)`. At 64K it saved 323 loads at the larger capacity while adding 3,877 at the smaller capacity. Neither allocation improved both budgets. The [transfer table](fork-4080-cache-transfer.csv) gives each candidate's 40 offsets. The [simulation](fork-4080-reproduction.md#screen-expert-cache-settings) uses recorded Django expert choices from the earlier build. It measures misses only and cannot predict the effect of PCIe overlap on tok/s.
