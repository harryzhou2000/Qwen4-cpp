# Tree verification in Seppia on the 32 GiB RTX 4080

The [follow-up kernel](branch-order.md) reproduced linear expert addition order per branch and scored 156/164. It passed all 128 state comparisons. The [profiler control](graph-overhead.md) measures the cost of tracing individual CUDA graph nodes.

[Reproduce the tests](tree-reproduction.md) · [Live timings](tree-live.csv) · [HumanEval](tree-he.csv) · [Matched continuations](tree-replay.csv) · [Repetition](tree-repetition.csv)

**Keep the [two-stream linear worker](qsa-tail.md) for the accuracy and latency target.** The adaptive tree scored the same 155/164 on HumanEval but slowed live Django decoding by 4.0%. On two prescribed continuations it gained 3.0% and 3.6%. Those gains measure verifier efficiency on the same text. Neither tree matched qwen4_fast hybrid throughput. Release Seppia with BF16 dense remains the reference.

![Paired linear and tree throughput on free generation and two forced continuations](tree.svg)

## Free generation

One native Windows server at a time, Unsloth UD-IQ4_XS target with Q4_K expert down weights, host n-grams, BF16 dense policy, FP8 KV, INT8 DFlash2, seven draft slots and greedy decoding. All 12 Django requests reused 32,790 of 40,995 prompt tokens and generated 4,096 tokens with high thinking. The 536,576-token context held the entire request. The separate prime took 2.84–2.89 s. TTFT ends at the first nonempty streamed delta. Output speed divides 4,095 tokens by the remaining HTTP time. Each group ran top to bottom, then in reverse with new servers. Each build repeated its own output hash. Django was timed only.

| Pair | Worker | TTFT (ms) | Output tok/s | Tokens/round | Total (s) | HumanEval |
|---|---|---:|---:|---:|---:|---:|
| A/B | Linear `tailfork` | 760 | 364.7 | 3.51 | 11.99 | 155/164 |
| A/B | Fixed `tree` | 769 | 335.6 | 3.60 | 12.97 | 155/164 |
| A/B | Adaptive `treecost` | 768 | 350.1 | 3.56 | 12.47 | 155/164 |
| C/D | Linear `tailfork` | 752 | 366.7 | 3.51 | 11.92 | 155/164 |
| C/D | Linear, router order `orderline` | 753 | 350.3 | 3.35 | 12.44 | 153/164 |
| C/D | Adaptive, router order `ordered` | 762 | 330.5 | 3.34 | 13.15 | 152/164 |

The [earlier stock control](verification-cost.md) averaged 766 ms, 339.5 tok/s and 154/164. [qwen4_fast hybrid with matrix loads](attention.md) averaged 913 ms, 445.2 tok/s and 152/164. These comparison rows came from separate runs on the same card. Across the four new linear controls the mean was 756 ms and 365.7 tok/s. Matching 445.2 would require another 21.7% throughput. No tree result warrants replacing the linear worker. Its [six-depth measurements](qsa-tail.md#does-the-gain-survive-a-longer-cache) remain the long-context evidence. We did not extrapolate the tree results to 512K.

### HumanEval comes first

The four new builds collected 656 fresh answers. We compared each with the [existing linear run](qsa-tail-he.csv) on all 164 prompts. Each task had a single nearly deterministic greedy attempt, thinking disabled, capacity 8,192, output cap 512 and zero cached tokens. The isolated offline Docker grader checked five controls and evaluated previously unseen complete test programs. Reuse required an exact program hash.

| Worker | Passed | Changed answers vs linear | Pass/fail changes by task | Median TTFT (ms) | Median task tok/s |
|---|---:|---:|---|---:|---:|
| Fixed | 155 | 46 | +93, −132 | 67.5 | 694.8 |
| Adaptive | 155 | 44 | +93, −132 | 67.9 | 694.1 |
| Linear, router order | 153 | 33 | +83, −75, −108, −129 | 65.3 | 696.4 |
| Adaptive, router order | 152 | 38 | −108, −134, −147 | 68.5 | 693.7 |

Equal totals hide changed answers and verdicts. A few flips on a repeatedly used suite give limited evidence about generalization. The separate [repetition check](tree-repetition.csv) reproduced the paired Django hashes with 96.95–100% distinct 512-character windows. We found no large repetition loop like the [earlier guarded suffix result](crossed-replay.md#why-the-655-toks-result-is-misleading).

## What branching buys on identical answers

The two streams are the original qwen4_fast and Seppia continuations from [crossed replay](crossed-replay.md), in that order in each cell. Each worker ran both, then both in reverse. A separate binary substituted prescribed decisions **after** normal GPU proposals and target verification. All 20 responses matched the 4,096 original token IDs and UTF-8 bytes. Throughput includes host and streaming time. No suffix lookup ran in the new trials.

| Worker | Output tok/s | Tokens advanced/round | ms/round |
|---|---:|---:|---:|
| Linear | 371.9 / 345.4 | 3.59 / 3.29 | 9.65 / 9.53 |
| Fixed | 377.5 / 354.1 | 4.01 / 3.75 | 10.64 / 10.60 |
| Adaptive | **382.9 / 357.7** | 3.90 / 3.61 | 10.18 / 10.10 |
| Linear, router order | 369.9 / 346.5 | 3.55 / 3.28 | 9.60 / 9.47 |
| Adaptive, router order | 381.1 / 356.0 | 3.90 / 3.61 | 10.22 / 10.15 |
| Earlier qwen4_fast tree | 398.2 / 370.2 | 3.97 / 3.66 | 9.96 / 9.89 |
| Earlier qwen4_fast hybrid | 445.5 / 391.0 | 4.67 / 3.99 | 10.49 / 10.19 |

The adaptive verifier spent 5.4–6.0% longer per round and advanced 8.6–9.8% more tokens on fixed text. On live output the gain in advance was only 1.4%. The different continuations explain why the replay advantage does not establish a production speedup. qwen4_fast hybrid still commits substantially more tokens at similar cost per round.

### Implementation and state checks

* The [CUDA selector](../../../scripts/seppia_tree.cuh) spends seven proposal iterations expanding the most probable remaining child across parents. It uses the hidden state at logical depth, adjusts scores for that parent and multiplies normalized conditional probability by parent mass. The adaptive policy maximizes expected progress divided by the [measured width costs](seppia-widths.csv). A separate [coverage probe](tree-proposal.csv) chooses the winning path with future IDs before linear verification. Only coverage is reported for that diagnostic.
* The [verifier](../../../scripts/seppia-tree.patch) receives packed ancestor paths with the position upload. Depth drives rotary positions. The PLE history, GDN convolution and recurrence, attention rows, partial indexer groups and pooled keys follow each node's ancestors. Nonadjacent GDN parents use temporary FP32 storage. Tree index scoring handles different keys per endpoint. The [runtime](../../../scripts/seppia_tree_verify.py) follows the target argmax down the tree and one GPU kernel compacts the winning KV, pooled keys and draft taps. The existing partial rollback uses FP16 recurrent snapshots.
* The [differential test](../../../scripts/check_seppia_tree.cpp) compares all eight winners of one topology against their left-packed ancestors with the same initial state, token multiset and batch width. Two short and two cached Django requests cover all four alignments for dense and sparse attention. It compares retained logits, recurrent and PLE state, raw indexer tails, draft taps, valid KV and completed pool bytes. For 16 final-row cases the FP32 recurrent state is rounded to the common FP16 snapshot precision. Both layouts use the modified verifier. This does not prove equivalence to every upstream kernel or topology.
* [39/128 comparisons differed](tree-paths.csv). The [stock Q4_K down kernel](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/kernels/moe/down.cu#L313-L443) assigns distinct experts in first-seen order to eight warps, then sums warp partials. A sibling can change the assignment and floating-point addition order of a later token. The [router-order kernel](../../../scripts/tree_order.py) instead stores weighted terms by token and router slot and sums in that fixed order. The [repeat found 0/128 differences](tree-paths-ordered.csv). The requests and topology match, though live histories can diverge. This is evidence for a batch-dependent numerical effect with unchanged weights and KV. The ordered variants missed the accuracy gate even on the linear control.

## Where the time went

[Nsight Systems verifier intervals](tree-schedule.csv) · [CPU CUDA calls](tree-runtime.csv) · [Nsight Compute](tree-ncu.csv) · [Repeated microbenchmarks](tree-moe.csv)

The three 128-token live captures use different continuations and width distributions. After excluding each width's first occurrence, mean GPU time in milliseconds was as follows. Kernel categories overlap and cannot simply be added.

| Per warm verifier | Linear | Fixed | Adaptive |
|---|---:|---:|---:|
| Rounds | 29 | 40 | 45 |
| First to last kernel | 8.407 | 9.506 | 8.906 |
| GEMV | 4.673 | 4.869 | 4.828 |
| Routed experts | 3.191 | 3.725 | 3.301 |
| GDN | 0.331 | 0.497 | 0.444 |
| Index scoring | 0.113 | 0.218 | 0.194 |
| Attention | 0.226 | 0.288 | 0.242 |
| Concurrent time counted twice | 0.848 | 0.854 | 0.846 |
| No kernel active | 0.024 | 0.023 | 0.023 |

Three graph launches per round remained. The selector took 14–15 µs and the extra commit averaged about 1.5 µs outside the verifier. In-span idle time was under 0.3%. CPU synchronization includes waiting on GPU work. These numbers leave little room for closing the gap solely by fusing the commit or reducing dispatch inside the captured verifier. They do not bound gaps between rounds.

For the upstream synthetic width-eight MoE test with 38 distinct experts, Nsight Compute measured 119 → 110 registers per thread, 79.17 → 75.03% DRAM throughput, 26.32 → 25.07% SM throughput, about 28% achieved occupancy and zero spill requests. The one profiled launch took 41.25 → 43.49 µs. Three alternating graph trials per kernel gave median 37.95 → 38.18 µs at 38 experts and 52.29 → 52.38 µs at 54. Fewer registers did little for this bandwidth-heavy workload. These are synthetic weights, separate from the real Django profiles. The [25 tree](tree-resources.csv) and [four reduction](tree-ordered-resources.csv) compiled variants had no stack, local allocation or SASS local load/store instructions.
