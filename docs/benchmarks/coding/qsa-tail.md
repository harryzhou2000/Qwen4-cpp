# Seppia speculative rollback and shared expert scheduling on RTX 4080

[Reproduce the experiments](qsa-reproduction.md) · [Timing pairs](qsa-tail.csv) · [HumanEval](qsa-tail-he.csv) · [Depth sweep](qsa-tail-matrix.csv) · [Fixed continuations](qsa-tail-replay.csv)

**The two-stream Seppia experiment reached 758 ms TTFT, 367 tok/s and 155/164 HumanEval.** Running the shared expert alongside the routed experts gained 2.9% on identical live output. The same change gained 2.7% and 3.0% on two fixed continuations. It preserves Seppia's first-token and accuracy advantages. [qwen4_fast wide hybrid](attention.md) remains faster at decode, averaging 445 tok/s with 913 ms TTFT and 152/164.

Use `./scripts/serve.ps1 seppia -SeppiaBuild tailfork -Context 536576` to try the experimental build. The default stays on release Seppia BF16 dense. The [build guide](qsa-reproduction.md) also covers the single-stream controls.

![Paired throughput of the two Seppia schedules on live and replayed Django answers](qsa-schedule.svg)

## Which changes helped?

All Seppia rows use the same Unsloth UD-IQ4_XS target with Q4_K down projections, BF16 dense policy, FP8 KV and INT8 DFlash2 draft with seven slots. The GPU is the local 32 GiB RTX 4080, SM89. We timed a single high-thinking request from the [SWE-bench Verified Django trajectory](pilot.json), following a separate prime on each fresh server. All ten follow-ups reused 32,790 of 40,995 tokens and generated 4,096. TTFT ends at the first nonempty delta. Throughput counts 4,095 tokens over the remainder of the response.

| Pair | Build | TTFT (ms) | Output tok/s | Total (s) | Rounds | Pass@1 |
|---|---|---:|---:|---:|---:|---:|
| A/B | Stock with counters | 758 | 338.6 | 12.85 | 1,279 | 154 |
| A/B | Repaired rollback | 740 | 332.0 | 13.07 | 1,300 | 154 |
| A/B | Repair + cost-aware widths | 747 | 356.1 | 12.25 | 1,167 | 155 |
| C/D | Repair + cost-aware widths | 762 | 356.7 | 12.24 | 1,167 | 155 |
| C/D | Same + shared expert on second stream | **758** | **367.0** | **11.92** | **1,167** | **155** |

Within each group the second trial reversed the order. Each pair reproduced its own output hash. The first three builds generated different continuations. The original stock answer matched the [earlier capture](django-repetition.csv). The repair changes sparse attention state, and the [cost-aware selector](verification-cost.md) changes how many rows run together. The [repetition check](qsa-tail-repetition.csv) found 97.31%, 99.08% and 99.05% distinct 512-character windows respectively. We did not grade Django solutions.

**Only the C/D comparison isolates the stream change.** Each treatment used the same number of rounds, partial rejections and vulnerable alignments. Both reproduced the A/B cost-aware answer. The 4 ms difference in mean TTFT is small relative to run-to-run variation and the prefill code is unchanged. Average total time fell by 0.33 seconds. The live gap to qwen4_fast wide hybrid is still 78 tok/s, with different continuations.

### HumanEval is the primary gate

We generated one nearly deterministic, greedy, non-thinking completion per problem on each build. All 656 requests had zero cached prompt tokens, an 8,192-token context and a 512-token output cap. The isolated Docker grader passed its five controls. All complete program hashes already had verdicts. The local measurement harness never executes generated code on the host.

| Build | Pass@1 | Identical to earlier scheduler | Median TTFT (ms) | Median task tok/s |
|---|---:|---|---:|---:|
| Stock with counters | 154/164 | 164/164 stock | 68.1 | 684.6 |
| Repair | 154/164 | 164/164 stock | 65.6 | 686.2 |
| Repair + cost-aware widths | 155/164 | 164/164 cost-aware | 67.9 | 685.8 |
| Two streams + same selector | **155/164** | **164/164 cost-aware** | 68.0 | 701.4 |

The single pass gained over stock remains HumanEval/132. It came from the width policy. HumanEval prompts and outputs here fit inside the 2,048-token dense attention budget, so this suite cannot detect incorrect sparse selection at long context. The CUDA test below covers that missing state check. A one-problem difference on the same repeatedly studied benchmark offers limited evidence of general accuracy.

## Does the gain survive a longer cache?

The [45-request sweep](qsa-tail-matrix.csv) contains three builds, each with nine short HumanEval timing requests and six Django requests. The two cost-aware builds produced identical text hashes on **all 15 requests**. Each positive depth reused the requested number of positions plus 22 template tokens, leaving 8,205 new tokens. The 512K requests stopped after 4,053 output tokens at the capacity limit. Times below are single observations, separate from the paired 32K results.

| Cached prefix | Serial TTFT (ms) | Two-stream TTFT (ms) | Serial tok/s | Two-stream tok/s | Decode gain |
|---|---:|---:|---:|---:|---:|
| None | 717 | 703 | 314.1 | 324.2 | 3.2% |
| 32K | 768 | 760 | 357.2 | 367.1 | 2.8% |
| 64K | 787 | 804 | 320.5 | 330.7 | 3.2% |
| 128K | 814 | 813 | 309.1 | 318.2 | 2.9% |
| 256K | 900 | 884 | 308.1 | 316.3 | 2.7% |
| 512K | 1,032 | 1,052 | 281.6 | 289.0 | 2.6% |

The two-stream 512K prime took 51.72 seconds. At this depth the earlier [unmodified Seppia sweep](seppia-curve-matrix.csv) reached 292.0 tok/s on different text. The repair and cost-aware selector have no consistent live speed advantage over the original engine at every depth. The 2.6–3.2% result isolates adding a second stream to the repaired cost-aware build.

## The missing state after draft rejection

In [the pinned indexer](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/kernels/attn/qsa_indexer.cu#L53-L136), each four-position group of raw 128-dimensional indexer keys produces one normalized, rotated FP8 key for sparse selection. An incomplete group lives in a small FP32 buffer. A narrow speculative verifier appends the full candidate chain before it knows how many tokens will survive. The [original rollback regions](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/qwen4.cpp#L405-L472) cover GDN, its convolution and PLE. They omit that partial group.

For example, verify eight rows starting on a group boundary and keep only the anchor and one draft. The eight-row append ends on a boundary, so it leaves no new partial group. When two later rows finish the first group, the original kernel reads stale slots for the two accepted rows. An append ending partway into a later group can instead leave rejected rows there. Completed future groups are overwritten on subsequent append. The defect concerns which raw rows enter the next completed group.

* **Reproduction.** The [CUDA differential test](../../../scripts/check_qsa_tail.cpp) exercised the fused kernel at four alignments, widths two through eight and every shorter positive retained length. For each case it compared the valid raw slots and all completed FP8 pool bytes after a fresh continuation with the accepted-only append. The original save behavior failed 64/112 cases per KV type, both FP8 and BF16. The repair passed [all 224](qsa-tail-test.csv). The test copies the selected snapshot directly. Live tests use the actual batched rollback.
* **Exposure.** Among the 1,279 stock rounds, 785 retained fewer rows than verified. In 386 rounds the retained prefix ended inside a group and the proposal reached a later group. This counts opportunities for stale state. It cannot establish how many top-k sets or generated tokens changed.
* **Implementation.** The [experimental kernel](../../../scripts/build_qsa_tail.py) writes up to seven prefix buffers before the existing block barrier. Each warp reads preceding slots from the old tail and current rows from the projected BF16 keys. The full proposal still updates live state. The existing rollback grid restores one extra region per full-attention layer, indexed by the number of kept rows minus one. This adds 140 KiB of snapshot payload across ten layers, ten descriptors and no additional GPU launch. The build requires the fused ratio-four path for speculative snapshots. Wide verification has a separate checkpoint and replay path.
* **Cost.** In [Nsight Compute](qsa-ncu.csv) the same width-eight FP8 test took 5.66 µs with prefix saving disabled and 5.86 µs enabled. Both launches used one 128-thread block, 40 registers per thread and zero spill requests. This is one profiled launch each. The two compiled KV variants had zero stack and local bytes, with no SASS local loads or stores. The builds passed strict performance lint, 37 upstream CPU tests, the CUDA selector test and the CUDA attention suite.

## What overlapped on the 4080?

[Verifier spans](qsa-schedule.csv) · [CUDA API time](qsa-runtime.csv) · [Profiling commands](qsa-reproduction.md#cuda-kernel-graph-and-stream-timing)

Seppia's [existing shared-expert schedule](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/qwen4_forward.cpp#L1301-L1356) checks for at least 100 SMs. The experimental build enables it at 76. An event makes the input ready on an auxiliary stream. The main stream runs routing, expert gate/up and down projections. The auxiliary stream computes the shared expert. The streams rejoin before combining outputs. This reuses existing events and leaves the precision, math and dependency on the router's shared gate unchanged.

Both Nsight Systems traces generated 128 tokens with the same sequence of 36 verification widths. Each verifier launched 727 kernels. After excluding the first occurrence of each width, the mean first-to-last GPU span over 29 rounds fell **3.8%**. More concurrency made individual kernels slower in aggregate, but the overlapped work saved more time.

| Mean per warm verifier (ms) | One stream | Two streams |
|---|---:|---:|
| Elapsed GPU span | 8.739 | 8.407 |
| Summed kernel durations | 8.607 | 9.231 |
| Concurrent kernel time counted twice | 0.0002 | 0.848 |
| No kernel active | 0.132 | 0.024 |
| Routed experts, summed | 3.057 | 3.191 |
| Ten fused KV and index appends | 0.033 | 0.032 |

Both traces had 108 CUDA graph launches, seven instantiations and 73 stream synchronizations. The sum of CPU time inside stream synchronization grew from 296 to 332 ms. That time includes concurrent GPU execution. It cannot be added to GPU time or used alone to infer launch overhead. The graphs stayed enabled. The server logged disabled host KV parking, occasional pageable host transfers and unavailable L2 hints. Results apply to this GPU and driver setup.

## Identical continuations separate cost from acceptance

The [16 forced requests](qsa-tail-replay.csv) each reproduce all 4,096 token IDs and the exact streamed UTF-8 hash of one original continuation. We used the [same crossed replay method](crossed-replay.md) with the real GPU proposal and verifier, substituting the next token only at the acceptance decision. Each cell averages two runs. The columns give results on the qwen4_fast text and Seppia text in that order.

| Build | Output tok/s | Tokens advanced per round | ms per round |
|---|---:|---:|---:|
| Stock | 363.6 / 339.2 | 3.50 / 3.20 | 9.63 / 9.44 |
| Repair | 366.7 / 338.3 | 3.54 / 3.19 | 9.65 / 9.44 |
| Repair + cost-aware widths | 363.3 / 338.1 | 3.59 / 3.29 | 9.88 / 9.74 |
| Two streams + same selector | **373.2 / 348.3** | **3.59 / 3.29** | **9.62 / 9.45** |
| Earlier qwen4_fast full tree | 398.2 / 370.2 | 3.97 / 3.66 | 9.96 / 9.89 |
| Earlier qwen4_fast hybrid | 445.5 / 391.0 | 4.67 / 3.99 | 10.49 / 10.19 |

The cost-aware repair alone landed within 0.4% of stock on both fixed texts. Its higher live throughput is continuation-dependent. The second stream reduced round time with unchanged advance. Seppia now takes less time per round than the earlier qwen4_fast tree on either stream. The remaining gap is how many tokens each round commits. The earlier qwen4_fast rows come from a [separate campaign](crossed-replay.csv) on this card.

### Would one extra branch close the gap?

The [follow-up experiment](tree.md) implemented a full seven-node tree and measured both free generation and matched replay.

The [selector probe](../../../scripts/branch_probe.py) recorded greedy candidate scores for the two replay streams. For each possible fork, it multiplied the probabilities of reaching that slot along the main chain by the second candidate's probability. It picked the largest product before evaluating whether that alternative matched the first rejected token. We excluded rounds with fewer than seven draft positions left in the request. No proposal uses future IDs. The diagnostic copies and logging are excluded from the timing tables.

For chains of one through six draft tokens, one alternate leaf fits inside the eight-row verifier including the anchor. The [observed hit counts](qsa-leaves.csv) were 159 on the qwen4_fast stream and 203 on the Seppia stream. Crediting one extra advance per hit gives 3.89% and 4.96% more tokens across all probed rounds. Charging the extra row using the [measured width medians](seppia-widths.csv) adds 4.17% and 4.47% to estimated time. This predicts **−0.27% and +0.47%** net throughput before any branch bookkeeping.

This estimate holds round boundaries fixed and uses the earlier serial cost model. It does not measure an implemented tree. The single-leaf idea has little margin. A more promising design would redistribute the same verification budget across multiple plausible continuations and handle their GDN, PLE, KV and pooled indexer state correctly. Copying a rejected sibling's KV or recurrent history would invalidate the comparison.
