# Qwen4 IQ4 on the RTX 4080 with branch-specific expert reduction

[Reproduce](branch-order-reproduction.md) · [HumanEval](tree-path-he.csv) · [Live Django pairs](tree-path-live.csv) · [Replay pairs](tree-path-replay.csv) · [Depth sweep](tree-path-matrix.csv) · [CPU and graph analysis](graph-overhead.md)

**The two-stream Seppia worker was fastest at 32K cached + 8K Django among builds with at least 155 HumanEval passes.** It reached **754 ms TTFT, 367.4 tok/s and 155/164**. The new branch-specific kernel reached **754 ms, 343.5 tok/s and 156/164**. Its extra pass was HumanEval/93. The throughput leader, qwen4_fast wide hybrid, reached 445.2 tok/s with a 913 ms first token and 152/164. The combined target remains open.

![Live first-token latency, output rate and HumanEval pass counts on the 32 GiB RTX 4080](tree-path.svg)

## Settings and trade-offs

| Native worker | TTFT (ms) | Output tok/s | Total (s) | HumanEval pass@1 |
|---|---:|---:|---:|---:|
| [Seppia stock BF16 dense](verification-cost.md) | 766 | 339.5 | 12.83 | 154/164 |
| [Seppia linear, two streams](qsa-tail.md) | 754 | **367.4** | 11.90 | 155/164 |
| [Seppia adaptive tree](tree.md) | 765 | 351.4 | 12.42 | 155/164 |
| Seppia adaptive tree, branch-specific reduction | 754 | 343.5 | 12.68 | **156/164** |
| [qwen4_fast mixed hybrid](attention.md) | 855 | 392.9 | 11.28 | 153/164 |
| [qwen4_fast wide hybrid](attention.md) | 913 | **445.2** | 10.11 | 152/164 |

The three modified Seppia workers ran in the order shown and then in reverse, with a fresh server and prime per trial. The stock control and qwen4_fast results are earlier same-card pairs. The [stock control](seppia-decode.csv) is built locally from the pinned Seppia revision. It matched the release's answer hashes. The three Seppia experiments use the [rollback repair and shared expert stream](qsa-tail.md). All Seppia rows use the same BF16 dense policy, FP8 KV and INT8 DFlash2 with seven slots. The dense policy still allows FP8 prefill GEMMs. The full comparison uses one active request on the custom 32 GiB RTX 4080, Unsloth UD-IQ4_XS with Q4_K expert down projections and host n-gram weights.

The performance task reuses the [SWE-bench Verified Django 10554 trajectory](README.md). The 40,995-token follow-up reused 32,790 tokens on Seppia and 32,768 positions on qwen4_fast. Each response generated 4,096 tokens with high thinking. TTFT ends at the first nonempty delta after the separate prime. Output speed counts the remaining 4,095 tokens divided by the remaining HTTP time. There is no SWE accuracy claim. The timing pairs repeat their own response hash. Different workers generated different text. The [branch-order repetition check](tree-path-repetition.csv) matched both live responses, with every 512-character window distinct.

* **Latency and throughput at the preferred score.** The two-stream worker decoded 8.2% faster than local stock on this live workload and completed the response about 0.93 s earlier. The earlier [same-text stream ablation](qsa-tail.md) isolates 2.9% from scheduling. The rest of the stock comparison includes a changed continuation and speculation policy.
* **Highest observed score.** Branch order lost 6.5% live throughput to the two-stream linear worker. Its measured TTFT difference was below 1 ms, much smaller than normal variation. The new kernel operates in decode. The change in TTFT between the two tree builds is weak evidence for a prefill effect.
* **Remaining gap.** Matching 445.2 tok/s from 367.4 requires 21.2% higher throughput. At 3.51 committed tokens per round, this means about 7.88 ms/round instead of 9.55 ms, or about 4.25 tokens/round at the current cost. These are estimates from the live counters. The [Nsight controls](graph-overhead.md) show why the visible graph-launch gaps cannot be counted as available savings.

To run the opt-in workers after [building them](branch-order-reproduction.md), choose one at a time. Use temperature zero, no grammar and no penalties for the tree worker. The default server remains release Seppia BF16 dense.

~~~powershell
./scripts/serve.ps1 seppia -SeppiaBuild tailfork -Context 536576
./scripts/serve.ps1 seppia -SeppiaBuild path -Context 536576
~~~

## Why order matters

The [first tree experiment](tree.md#implementation-and-state-checks) found 39 differing retained states in 128 comparisons with left-packed linear ancestors. The stock kernel gives the first unique expert to warp zero, the second to warp one and so on, cycling through eight warps. It accumulates the contributions handled by each warp, then adds the partial sums. An earlier sibling can change which terms get grouped together. A fixed router-slot sum removed those discrepancies but scored 152/164 on the adaptive tree and 153/164 on the linear control.

The new [warp planner](../../../scripts/tree_path_order.cuh) and [MoE kernel change](../../../scripts/tree_path_order.py) reconstruct how the stock reduction would group this token's experts if only its ancestors preceded it. In the four- through eight-row Q4_K BF16 MMA path, each warp processes one token's routing masks. It keeps the first visible occurrence of each expert, counts earlier first occurrences to obtain a rank and orders the token's terms by virtual warp and position within that warp. The epilogue reproduces the partial sums before BF16 rounding. The same code path retains the original reduction for a purely linear batch. It adds no kernel launch. Widths below four use separate existing kernels.

* **State.** The [new differential](tree-paths-linear.csv) matched the stock addition order in all 128 comparisons on a fixed eight-row topology. The check includes logits, GDN and PLE state, raw indexer tails, taps, KV and pooled keys, with the [same precision caveat](tree.md#implementation-and-state-checks) for 16 final rows. Both layouts use the experimental attention and recurrent code. The [CPU reference](../../../scripts/verify_path.py) checked the plan for 46,224 nodes across 5,910 topologies. This covers the ordering algorithm more broadly than the device test.
* **Resources.** The [four compiled variants](tree-path-resources.csv) used 127–128 registers per thread and 44,624 bytes of shared memory per block, without stack, local storage or SASS spill instructions. The [earlier Nsight Compute experiment](tree-ncu.csv) measured 119 registers in the stock kernel and 110 with router order. Those two measurements do not establish the new kernel's occupancy.
* **HumanEval.** One nearly deterministic greedy completion per task, no thinking, capacity 8,192, cap 512, no prompt reuse. The offline Docker grader ran the five controls and evaluated two previously unseen full test programs. The other programs matched prior verdict hashes. Against the linear control, 44 answers changed and only task 93 flipped, to pass. Against the adaptive tree, four answers changed and only 132 flipped, to pass. The remaining failures were assertions on 83, 91, 97, 101, 120, 127, 130 and 145. A single additional pass on a repeatedly used development set gives limited evidence about broader correctness.

## Same continuations

Both adaptive builds ran the original qwen4_fast and Seppia continuations in that order and then in reverse. Decisions were forced after GPU proposal and verification. All eight requests matched the original 4,096 IDs and streamed bytes. Separate replay binaries keep this mechanism out of live and HumanEval tests.

| Reduction | qwen4_fast text tok/s | Seppia text tok/s | Tokens/round | ms/round |
|---|---:|---:|---:|---:|
| Stock batch order | 380.5 | 356.4 | 3.896 / 3.614 | 10.241 / 10.140 |
| Branch order | 379.2 | 355.5 | 3.878 / 3.598 | 10.226 / 10.122 |

The branch-specific policy took five extra rounds on each original stream. The time per round differed by under 0.2%. Throughput lost 0.3% on each text. Free generation lost 2.3% against the adaptive worker. The two comparisons answer different questions. The replay holds the text fixed, and free generation includes its effect on acceptance.

## Context changes the ranking

These [single live responses](tree-path-matrix.csv) compare the new branch-order worker with the [earlier two-stream linear sweep](qsa-tail-matrix.csv). The 32K branch-order response matched the new paired trials. Across workers the output hashes differed at every depth. These observations include the effect of the generated text on speculation. The 64K–256K advantage needs replication on additional continuations before using it to route requests.

| Cache | Branch-order prime (s) | Branch-order TTFT (ms) | Linear TTFT (ms) | Branch-order tok/s | Linear tok/s |
|---|---:|---:|---:|---:|---:|
| None | — | 726 | 703 | 359.0 | 324.2 |
| 32K | 2.84 | 769 | 760 | 344.9 | 367.1 |
| 64K | 5.77 | 764 | 804 | 355.3 | 330.7 |
| 128K | 11.73 | 796 | 813 | 356.2 | 318.2 |
| 256K | 24.24 | 882 | 884 | 346.1 | 316.3 |
| 512K | 51.70 | 1,050 | 1,052 | 282.8 | 289.0 |

Each positive depth hit the full requested prefix plus 22 template tokens, leaving 8,205 new input tokens. At 512K the worker reused 524,310 of 532,515 tokens and generated 4,053 before reaching the 536,576-token context limit. The board peaked at 25,374 MiB during the measured follow-up. This is whole-board usage. Logs reported unavailable L2 hints, pageable transfers and disabled optional host KV parking. The on-device cache still hit. The nine short timing requests in the sweep are separate from the 164-problem accuracy protocol.

## What carried over from qwen4_fast

The [wider expert tiles](prefill.md) improved prefill by sharing activation loads and fusing gate/up, SiLU and requantization. [Matrix loads in sparse attention](attention.md) then saved another 31 ms on identical text. The wide worker reduced TTFT from about 1.64 s to 0.91 s on this task. Mixed precision reached 0.86 s and lost decode speed. The Seppia-side work applied the idea of allocating verification rows across likely branches. It does not reproduce qwen4_fast's full hybrid suffix algorithm. [Earlier wide lookups](crossed-replay.md) on Seppia paid for recurrent repair and sometimes looked fast because of repetition. Efficient long suffix acceptance and reduction of target GPU work remain open.
