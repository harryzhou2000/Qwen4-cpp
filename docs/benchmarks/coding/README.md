# IQ4 and ISTA IQ3 coding performance on one 32 GiB RTX 4080

The [latest Seppia comparison](fork-4080.md) found a **10.7% / 8.2%** matched decode gain at 32K / 64K with growing KV under a 16 GiB software limit and about **1.6%** at either depth with resident experts. The fork scored **154/164** against upstream's **151/164**. The study includes sampled live replies, [HumanEval score changes](fork-4080-numerics.md), [per-client queue and decode times](fork-4080-requests.csv), [host cache fragmentation](fork-4080-parking.md), [earlier upstream snapshots](fork-4080-history.md) and [reproduction commands](fork-4080-reproduction.md).

![Matched and sampled decode on the 4080 with resident experts or a 16 GiB software limit](fork-4080-stacked.svg)

The [Seppia coding study](fork-coding.md) compares upstream plain DFlash2, upstream hybrid and the opt-in fork on cached 32K and 64K Django with 8,205 new input tokens. With a 16 GiB software ceiling, the fork improved live decode by 32–34% at the full fixed reservation and 8–9% with growing KV. It kept the plain upstream replies and **154/164 HumanEval**. See [prefill overlap](fork-coding-prefill.svg), [KV and expert capacity to 512K](fork-coding-depth.svg), [accuracy changes](fork-coding-accuracy.csv), [kernel measurements](fork-coding-kernels.md) and [reproduction](fork-coding-reproduction.md).

![Live versus matched Django throughput at two budgets and four placement policies](fork-coding.svg)

The [PLE walkthrough](../../ple.md) shows how the same 16 hash heads select n-gram rows across these checkpoints. It distinguishes on-disk table precision, the sidecar used by qwen4_fast and Seppia's BF16 projections.

The [DFlash2 hybrid comparison](fork-hybrid.md) measures plain and hybrid Seppia main against guarded FullTree. It includes [HumanEval and 32K and 64K Django results](fork-hybrid.svg) for resident weights and the software 16 GiB ceiling, plus [isolated changes on the upstream base](fork-hybrid.md#experiments-on-the-upstream-base).

The [FullTree draft study](fork-shortlist.md) compares upstream Seppia at 80587d0 with guarded FullTree, a Q4 draft shortlist, smaller draft tiers, split attention and a new history policy. It separates [live and matched 32K and 64K results](fork-shortlist.svg) at both VRAM budgets and reports [all HumanEval controls](fork-shortlist.md#humaneval).

The [Seppia fork measurements](fork.md) cover upstream parity, TreeConv, FullTree, device-side decisions and memory placement.

The [fixed branch-order comparison](branch-match.md) measures Seppia and qwen4_fast hybrid on the same 4,096 IDs and streamed bytes. It separates live repetition, HumanEval and latency from forced-continuation timing. [Reproduction and profiling](branch-match-reproduction.md).

The [Seppia hybrid experiment](hybrid.md) reached **760 ms TTFT and 404.5 live tok/s** across six paired runs and scored **157/164 on HumanEval**. Its 4,096-token reasoning stream contained a 2,818-character repetition. On the original qwen4_fast and Seppia streams the same worker decoded at 406.9 and 361.8 tok/s. [Reproduce the runs](hybrid-reproduction.md).

![Live throughput, matched continuations, latency, accuracy and repetition](hybrid.svg)

In the earlier comparison the [branch-specific expert kernel](branch-order.md) scored 156/164 on HumanEval. At 32K cached + 8K Django it reached 754 ms TTFT and 343.5 tok/s. The [two-stream linear worker](qsa-tail.md) reached 367.4 tok/s at 155/164. [qwen4_fast hybrid](attention.md) led live decode at 445.2 tok/s and 152/164. [Reproduce the measurements](branch-order-reproduction.md) or [inspect CUDA graph overhead](graph-overhead.md).

![Paired Django timings and full HumanEval results](tree-path.svg)

The [tuned IQ4 follow-up](prefill.md) includes [new paired runs and kernel measurements](prefill-tables.md), [all six Django depths](tuned.md) and [reproduction commands](tuned-reproduction.md).

The [expanded comparison](tables.md) places HumanEval pass counts beside throughput, including [Seppia BF16 dense and qwen4_fast BF16 attention](variants.md). The original IQ4 conclusions below use the initial engine defaults.

![Throughput comparison by weight and dense precision](variants-tps.svg)

![First delta by weight and dense precision](variants-ttft.svg)

12 December 2026 · [Full tables](tables.md) · [Request data](measurements.csv) · [Reproduction](reproduce.md) · [Pilot manifest](pilot.json) · [Plan](../../plans/2026-12-12-coding-performance.md)

## Which engine to use

**Choose qwen4_fast DFlash2 for sustained decoding and Seppia DFlash2 for a quick first response on a long cached repository.** qwen4_fast led decode at every depth of the main SWE run and reached 684 tok/s across the nine HumanEval requests. Seppia returned its first generated delta in 0.75–1.07 s across the five positive depths, versus 1.62–3.16 s for qwen4_fast. Their total streaming times were much closer.

| DFlash2 at 512K + 8K | First delta | Decode tok/s | End of stream | Board peak |
|---|---:|---:|---:|---:|
| Seppia | 1.07 s | 297 | 14.73 s | 25,740 MiB |
| qwen4_fast | 3.16 s | 326 | 15.55 s | 26,988 MiB |
| Strata | 2.21 s | 220 | 20.66 s | 28,470 MiB |
| llama.cpp | 4.05 s | 102 | 43.96 s | 29,084 MiB |

All 11 profiles fit the 32 GiB card, including the 30,194 MiB llama.cpp MTP run. This does not imply that the same placements fit a standard 16 GiB 4080. All 55 positive-depth main requests reused the full requested token count or 22 more template tokens. **All 66 SWE windows ended at a length limit while still reasoning.** First visible answer time is unknown. Each main cell is one timed SWE request, so small differences are inconclusive.

Strata led MTP at every positive depth and reached 207 tok/s at 512K. Seppia MTP declined from 1.72 accepted drafts per round at 0K to 0.13 at 512K, where it trailed plain decoding (143 vs 150 tok/s). On llama.cpp, MTP beat DFlash2 through 256K. At 512K DFlash2 won despite accepting only 2,399 of 11,592 proposals. The fraction accepted at each position fell from 63.5% at position one to 1.6% at seven. Extra draft work frequently went unused. Isolating the cost of the BF16 draft or verification kernels would require profiling.

The Seppia DFlash2 0K point includes a first-use slowdown. On two independent restarts TTFT fell from 2.389 s to 0.723 and 0.725 s and decode rose from 276 to 324 and 349 tok/s. We kept the original point in the chart. The cause was not isolated.

At 64K the two DFlash2 leaders originally finished just 65 ms apart. Two further starts per engine with direct 64K priming put qwen4_fast at 13.60 s both times and Seppia at 14.17 and 13.99 s. Seppia still started first in 0.78–0.85 s versus 1.71 s. The CSV includes 232 primary requests (165 matrix, 45 calibration, 22 OS comparison) and 87 diagnostics (27 superseded llama.cpp HumanEval requests plus 60 restart checks).

## What the requests measure

First, qwen4_fast with DFlash2 investigated SWE-bench Verified issue `django__django-10554` on its actual base revision. It chose 11 searches and source reads, then returned a proposed patch on turn 12. The trajectory generated 19,560 tokens, including 15,142 on the final turn. We did not apply or grade the patch.

The timed SWE workload freezes the issue and investigation excerpts in one 8,192-token user message. Each positive depth adds a primed Django source prefix. K means 1,024 tokens. The 512K prefix reaches into the 312th source file. The smaller prefixes use the same order. All nine user inputs regenerated with identical SHA-256 hashes. We checked reported counts and reasoning channels. We did not capture every backend's serialized token IDs or require identical generated text.

![Time to first generated delta](ttft.svg)

![Decode throughput](tps.svg)

TTFT includes the HTTP request and ends at the first nonempty generated delta, including reasoning. Priming time is separate. Output speed uses actual completion counts and elapsed time after that delta. The high-effort 4,096-token window measures only part of a coding turn. The longest prompt leaves slightly less room after template tokens and engine reserves. See the [512K table](tables.md#512k-cache-and-memory) for actual counts. No end-to-end task success or accuracy is inferred.

HumanEval uses three interleaved passes of 0, 32 and 161, with thinking off and natural stopping up to 512 tokens. These short responses amplify first-use costs. For example, Seppia DFlash2 generated 52 tokens on task 161 while qwen4_fast plain generated 160. Decode rates aggregate all three passes by time.

## Speculation choices

The [64K calibration](tables.md#speculation-calibration) uses a shorter 1,024-token generation window. Three MTP proposals gave the best common geometric mean speedup (1.343×). Seppia's adaptive six-proposal result was slightly faster in one trial. qwen4_fast's native IQ4 pack lacks the MTP head.

DFlash2 with five proposals led the three adjustable engines at 1.495×. Three came within 1% and would win the plan's shorter-cap tie break on that subset. We chose seven because qwen4_fast uses a fixed eight-position block including the anchor. The cap limits proposals, and actual work can differ with confidence thresholds, verification and implementation. The adjustable engines' fastest observed DFlash2 settings were five for Seppia and Strata and three for llama.cpp.

| Engine | Target cache | DFlash2 draft |
|---|---|---|
| qwen4_fast cached | INT8 | Q4 |
| Seppia | FP8 | INT8 |
| Strata | INT8 | Q4_0 with English draft vocabulary |
| llama.cpp | Q8_0 K/V and indexer | BF16 |

All profiles use the canonical Unsloth UD-IQ4_XS source and host PLE. These are deployed engine comparisons. Runtime projection conversions, cache scales, draft formats, output sequences and streaming behavior differ. The reported 8-bit setting applies to the target KV cache. We did not independently verify every auxiliary buffer's precision.

## Native Windows and WSL2

At the same 80K capacity with qwen4_fast DFlash2, Windows and Ubuntu WSL2 reached **681.7 and 681.2 tok/s** on HumanEval. At 64K cached plus 8K fresh, Windows gave 1.208 s and 364.4 tok/s, WSL2 gave 1.181 s and 362.8 tok/s. Both reused exactly 65,536 tokens. The 8K-only request differed by less than 1% in both metrics. There is no clear performance winner in this small sample.

Use either environment for a resident server. This comparison includes Windows-to-WSL networking and excludes startup, weight loading and Docker. It does not establish parity at 512K. Capacity matters here. The same Windows worker at 524K capacity took 1.71 s to start the 64K follow-up, versus 1.21 s with 80K reserved. Keep the configured capacity fixed for OS comparisons.
