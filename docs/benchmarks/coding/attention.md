# Faster IQ4 sparse attention on the RTX 4080

**Follow-up.** The [Seppia rollback repair and shared expert schedule](qsa-tail.md) reached 367 tok/s and 155/164 with the BF16 dense policy.

[Same-token decode comparison](crossed-replay.md) · [Reproduce these runs](replay-reproduction.md) · [CUDA test](../../../scripts/check_attention.cu) · [Kernel changes](../../../scripts/build_attention.py)

**The new matrix loads cut 32K cached Django TTFT by 31 ms with the same generated text.** The fastest live qwen4_fast configuration reached 445 tok/s. The mixed configuration gave up 52 tok/s for 58 ms lower TTFT and one more HumanEval pass. Both remain below the preferred Seppia scores. Keep the release Seppia BF16 dense configuration as the reference.

## Which profile to use

![Django time to first token and decode speed across six context depths](attention.svg)

The chart shows the single-run sweeps. The table below uses the separate paired 32K timings.

All rows use the local 32 GiB RTX 4080, Unsloth UD-IQ4_XS, a single cached Django request with 8K new input, and 4,096 generated tokens. The timing columns are means of two full responses. Each HumanEval score comes from a separate run on all 164 tasks.

| Configuration | TTFT (ms) | Decode (tok/s) | Total (s) | HumanEval pass@1 |
|---|---:|---:|---:|---:|
| [Seppia BF16 dense](seppia-decode.csv), INT8 draft | 766 | 339.5 | 12.83 | 154/164 |
| [Seppia curve](verification-cost.md), INT8 draft | 762 | 335.1 | 12.98 | **155/164** |
| [Wide tree, Q4 draft](qwen-hybrid.csv) | 949 | 398.0 | 11.24 | 152/164 |
| [Wide hybrid, Q4 draft](attention-pairs.csv) | 944 | 445.8 | 10.13 | 152/164 |
| **Wide hybrid with matrix loads**, Q4 draft | **913** | **445.2** | **10.11** | 152/164 |
| [Mixed hybrid with matrix loads](mixed-draft-pairs.csv), Q4 draft | **855** | 392.9 | 11.28 | 153/164 |
| Mixed hybrid with matrix loads, Q8 draft | 876 | 389.7 | 11.38 | 153/164 |

The [original qwen4_fast profile](profile32.md) with 512-row prefill averaged about 1.64 s and 375 tok/s. Compared with that starting point the wide hybrid worker with matrix loads took about 44% less time to first delta and decoded 19% faster on this request. That comparison includes changes to prefill, scheduling and output text. The paired tests below isolate the attention change. The [crossed replay](crossed-replay.md) measures how the different completions affect throughput.

Use `./scripts/serve.ps1 qwen4_fast -QwenBuild ldsm -Method hybrid -Context 536576` to try the throughput profile. Use `-QwenBuild mixed` for the mixed profile. Both are opt-in. The [build commands](replay-reproduction.md#local-builds) also cover the reference and the experimental Seppia curve selector.

## What changed inside attention

The existing sparse grouped-query kernel serves eight query heads per KV head. It loads up to 512 selected groups of four positions per query, handles the trailing positions, converts block-scaled INT8 keys and values to half, and stages them in shared memory. Four warps cover a 256-element head. The old implementation assembled the MMA operands with individual loads, including pairs from different rows of V.

The new path uses `ldmatrix.sync.aligned.m8n8.x4.shared.b16` for K and its transposed form for V. Each warp loads four 8 × 8 tiles directly into the register layout consumed by the FP16 tensor-core instructions. The Q scaling, FP32 score reduction order, running softmax, V accumulation and persistent INT8 KV format stay unchanged. Only packed INT8 prefill above 64 rows selects the new implementation. Graph verification retains its original kernel.

The second experimental variant computes key positions within each warp and removes a block barrier before the K/V loads. It slowed the microbenchmark relative to the matrix loads alone. We kept the first variant for serving.

### Nsight Compute and exact tests

| 2,048 queries, 32K offset | Kernel time (ms) | Registers per thread | Occupancy | Eligible warps per scheduler |
|---|---:|---:|---:|---:|
| Packed INT8 control | 4.33 | 70 | 32.53% | 0.42 |
| Matrix loads | 3.76 | 64 | 32.67% | 0.39 |
| Matrix loads and warp-local positions | 4.02 | 65 | 32.55% | 0.50 |

[NCU counters](attention-ncu.csv) show zero spill requests on all three launches. The fixed random input and shared grid isolate the conversion and attention work. This one capture per kernel is directional. The [differential test](../../../scripts/check_attention.cu) compares every byte of the output, maximum and normalization sum at offsets 0, 2,031, 8,193, 32,767 and 32,768. Both variants matched all **9,812,256** FP32 values per variant. Cases cover sparse groups, masked groups, dense causal input, all group tails and a split of 16.

In [Nsight Systems](attention-kernels.csv), 50 launches through the first target selection took 156.29 ms combined versus [190.74 ms](prefill-kernels.csv) in the earlier wide trace. The earlier trace used the standard DFlash2 mode. Hybrid proposal selection starts after prefill. These traces are separate samples subject to profiling overhead. The unprofiled A/B pairs carry more weight for the latency comparison.

### Paired live results

Two passes reversed worker order. Every fresh server warmed up, primed 32,790 tokens and received the 40,995-token chat. It then re-entered the prefix and answered a second request capped at 128 tokens. All eight [attention requests](attention-pairs.csv) reused 32,768 GPU tokens and 32,773 tokenizer IDs. Every worker produced the same text hash per output limit. With matrix loads the two full TTFTs were 905 and 921 ms versus 948 and 939 ms. The server's estimated prefill time fell from 905 to 886 ms on average. HTTP timing also includes tokenization and streaming startup.

The [mixed worker](projection-trials.md) combines the same IQ4 expert kernel with E4M3 dense prefill and BF16 GDN input. In the [draft comparison](mixed-draft-pairs.csv), both builds took about 828 ms for backend prefill. Q4 advanced 4.18 tokens per round and Q8 advanced 4.20. The extra progress did little to offset the larger draft. The resident draft projections and other GPU tensors took 159.0 MiB for Q4 and 281.5 MiB for Q8. Both use the same BF16 codebooks on the host and the worker's separate compact Q4 draft vocabulary head. Total observed peak use was 27,988 and 28,110 MiB respectively. Both drafts matched the previous mixed hybrid text at 4,096 tokens.

### Cache and output checks through 512K

Each cell contains TTFT in seconds and decode tokens per second. Every one of the 15 outputs per qwen4_fast build matched its own [pre-change hybrid run](crossed-replay.md#context-sweep) by hash, including all six Django completions. The two precision profiles produce different answers from each other. At 512K, qwen4_fast reused 524,288 GPU tokens and 524,293 tokenizer IDs, then generated 4,045 tokens. Seppia reused 524,310 GPU tokens and generated 4,053. The prime at that depth took 34.55 s for wide and 32.75 s for mixed.

| Cached | [Seppia stock INT8 draft](seppia-curve-matrix.csv) | [Wide with matrix loads](hybrid-ldsm-matrix.csv) | [Mixed with matrix loads](hybrid-mixed-ldsm-matrix.csv) |
|---|---:|---:|---:|
| None | 0.733 / 307.0 | 0.869 / 374.4 | 0.814 / 370.2 |
| 32K | 0.772 / 340.6 | 0.946 / 443.5 | 0.854 / 391.2 |
| 64K | 0.800 / 306.0 | 0.942 / 364.6 | 0.897 / 347.8 |
| 128K | 0.796 / 302.6 | 1.000 / 336.3 | 0.953 / 411.0 |
| 256K | 0.891 / 323.6 | 1.091 / 367.1 | 1.017 / 344.4 |
| 512K | 1.057 / 292.0 | 1.307 / 311.2 | 1.243 / 300.5 |

The full-capacity short timing subset repeated HumanEval 0, 32 and 161 three times each. Median TTFT was 66.7 ms for wide and 64.2 ms for mixed. Aggregate decode speed was 928.2 and 863.6 tok/s respectively. The full 164-task runs at 8K capacity provide the accuracy evidence. Each sweep depth has one observation. For example, the wide 32K sweep saved just 2 ms versus the previous sweep, compared with 31 ms in the separate paired trials.

### Accuracy and the remaining gap

The [wide matrix-load run](attention-humaneval.csv) reproduced every answer from [wide hybrid](hybrid-humaneval.csv). The [two mixed runs](mixed-draft-he.csv) each reproduced all 164 earlier mixed hybrid answers. The full suite used greedy decoding, thinking off, zero cached tokens, a 512-token cap and the isolated grader. These results are nearly deterministic. A different verifier batch or projection precision can still alter later tokens. Multiple profiles have been evaluated on this development set, so a difference of one pass deserves little weight on its own.

The mixed Q4 profile still needs about **89 ms less TTFT and one additional HumanEval pass** to match the BF16 dense INT8-draft reference. Wide with matrix loads needs about 147 ms and two passes. The earlier [CPU and fusion trials](prefill.md) found limited benefit from additional pinned buffers or removing the standalone expert reduction. The [matched decode measurements](crossed-replay.md) favor branching over a longer linear verifier. Porting branch-aware verification into Seppia would need per-branch recurrent state, ancestor-aware sparse attention, KV commit and rollback tests. The simple suffix experiment did not establish that benefit.
