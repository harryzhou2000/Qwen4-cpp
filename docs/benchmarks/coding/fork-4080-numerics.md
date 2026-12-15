# Why the same Qwen4 weights can give different answers

[RTX 4080 results](fork-4080.md) · [Reproduce the probes](fork-4080-reproduction.md#isolate-numerical-changes) · [Per-task changes](fork-4080-verdicts.csv)

The stock plain DFlash2 score moved from 154 to 153 and then 151 as Seppia main changed. The model files, prompt hashes and grading procedure stayed fixed on the same machine. Turning on the fork's three resident speed switches alone reproduced all 164 programs from the corresponding control. Here we separate prefill changes, the reduction order in hyper-connections and a sampling issue.

## Short-prompt accuracy

Each score is a single, nearly deterministic greedy HumanEval pass with speculation on and thinking off. The [diagnostic builds](fork-4080-prefill-controls.csv) use the original upstream source with one dispatch or arithmetic choice changed. All scores are out of 164.

| Source and prefill path | Plain | Hybrid |
|---|---:|---:|
| `37ee4f5` before split FP8 conversion | 154 | 154 |
| `affaaa7` stock | 154 | 150 |
| `affaaa7` unsplit FP8 conversion | 154 | 154 |
| `affaaa7` unsplit with scale rounded for every shape | 152 | 151 |
| `affaaa7` unsplit with scale rounded on the original split shapes | 154 | 150 |
| `a6af8e6` stock | 153 | 153 |
| `a6af8e6` unsplit FP8 conversion | 152 | 152 |
| `a6af8e6` single-stage Gated DeltaNet | 154 | 151 |
| `9123773` stock | 151 | 151 |
| `bfb216e` stock | 151 | 151 |
| `17d4bc3` ordered grouping, stock GDN | 151 | — |
| `17d4bc3` single-stage GDN and ordered grouping | 154 | — |
| `17d4bc3` both controls plus speed switches | 154 | 151 |
| `df833db` stock | 151 | 151 |
| `29de24e` single-stage GDN and ordered grouping | 153 | — |
| `29de24e` both controls plus speed switches | 153 | 151 |
| `a804d76` eight-warp specialization and both controls | 153 | — |
| `cc73018` four warps alone | 151 | — |
| `cc73018` four warps, single-stage GDN and ordered grouping | 154 | — |
| `cc73018` all three controls plus speed switches | 154 | 151 |

**FP8 conversion.** The BF16 dense policy leaves GGUF projections on their format-specific paths. When a packed S8TC weight matrix is expanded to FP8 for prefill, [the converter](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/kernels/dense/s8tc.cu) may divide a row among several CUDA thread blocks. For a positive maximum absolute weight `a`, the one-block kernel normalizes by `448 / a`. The split kernel first stores the row scale `s = a × (1 / 448)` in FP32, then multiplies weights by `1 / s`. Both formulas are equivalent in real arithmetic. A different last bit can move a value across an E4M3 rounding boundary. This step concerns weight conversion. The FP8 attention cache and the IQ4_XS/Q4_K expert data stay fixed.

On `affaaa7`, forcing the one-block converter restored the earlier response hashes on all 164 prompts and both live Django responses for **each** drafter. In plain mode, 69 extracted programs changed while the score stayed 154. In hybrid mode 68 programs changed and the score recovered four tasks. Rounding the scale for every shape was a separate perturbation, since upstream still uses the direct formula for unsplit shapes.

We then held the one-block layout fixed and selected the reciprocal of the rounded scale only on the shapes that upstream would have split. This [selective control](../../../scripts/prefill_control.py) reproduced the stock `affaaa7` responses and verdicts for all 164 tasks in each mode, as well as all four live Django streams and their verification work. The change of scaling formula alone was sufficient to reproduce the observed drift in this comparison.

**Gated DeltaNet.** Upstream [introduced a two-stage scan](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/kernels/gdn/prefill.cu#L1108-L1179) for eligible prefill calls of 128 rows or more. In the first plain run on `a6af8e6`, 55 programs changed versus `affaaa7`. The shortest affected prompt had 130 tokens. The new build gained task 129 and lost 75 and 108. Using the existing one-stage kernel recovered 75 and 108 and lost 129. The pass set then matched `affaaa7` even though 23 programs differed. Other upstream changes also affect arithmetic.

The [synthetic GDN probe](fork-4080-gdn.csv) compares the two paths with identical BF16 inputs and a shared FP32 initial state. Each timing is the median of six graph measurements. Both final states had relative L2 error below 0.00000035 against a sequential recurrence. The last column counts differing BF16 words between the two prefill implementations.

| Rows | One stage, µs | Two stages, µs | Two-stage scratch, MiB | Changed / total words |
|---:|---:|---:|---:|---:|
| 128 | 37.24 | 42.10 | 1.08 | 40 / 524,288 |
| 512 | 121.31 | 123.32 | 4.32 | 127 / 2,097,152 |
| 2,048 | 485.55 | 488.38 | 17.28 | 460 / 8,388,608 |
| 4,096 | 1,039.75 | 1,028.98 | 34.56 | 968 / 16,777,216 |

The scratch is reused between layers. The table gives the workspace of this operation, so multiplying it by 30 would overstate the memory cost. The end-to-end results include the rest of the model.

### Pipelined upstream prefill

[Upstream `9123773`](https://github.com/sfumato-ai/seppia/commit/9123773462f7c851f601300179e1ef72cfe14e52) changed the Gated DeltaNet and sparse attention prefill kernels. Compared with `a6af8e6`, 55 plain HumanEval responses and 50 extracted programs changed. The shortest changed program came from a 130-token prompt. Tasks 81 and 93 moved from pass to fail. Main and the default fork matched on all 164 responses. With single-stage GDN and ordered sparse prefill, the optimized fork matched the preceding optimized fork on all 164 prompts, scoring 154. Relative to this newer main it gained 75, 81, 93 and 108 and lost 129.

The [same synthetic GDN test](fork-4080-update-gdn.csv) shows a real reason to keep the faster upstream path available. At 2,048 rows the median two-stage scan used about 25% less time than the one-stage scan. Both had a relative recurrent-state error below 0.00000035 versus sequential execution for each tested shape. The one-stage output difference counts and reported relative errors matched the earlier probe at all six lengths. Similar aggregate error does not imply identical generated programs.

| Rows | Single stage, µs | Pipelined two stages, µs | Changed BF16 output words |
|---:|---:|---:|---:|
| 128 | 37.43 | 32.03 | 54 / 524,288 |
| 512 | 132.88 | 89.15 | 196 / 2,097,152 |
| 2,048 | 495.39 | 373.56 | 811 / 8,388,608 |
| 4,096 | 1,043.89 | 841.81 | 1,641 / 16,777,216 |

### Native projection fusion

[Main `bfb216e`](https://github.com/sfumato-ai/seppia/commit/bfb216e9b404b3c668897a6315e27d534f518f62) reproduced both earlier `9123773` suite digests, including every response, extracted program, completion length, stop reason and verdict for each drafter. With experiments off, the fork reproduced all 164 plain upstream responses and the 3,891 recorded target graph replays. Changing only the sparse schedule also preserved all responses.

With single-stage GDN and the three speed switches, all three sparse schedules produced the same 154 passing tasks, the same 164 responses and 3,884 target graph replays. The optimized plain run changed 64 responses and 63 extracted programs relative to stock, gained 75, 81, 93 and 108, and lost 129. It matched the control without the speed switches exactly. This isolates the score change to the GDN choice on these short prompts. Short prompts cannot establish the stability of sparse attention in long documents.

The fork with hybrid drafting scored 151, as did stock hybrid. The two hybrid suite digests differed. Both fall below the requested 154 threshold, so we kept the hybrid speed data as references. One pass per configuration cannot estimate the underlying probability of success.

### Upstream changes to hyper-connections

The [next main snapshot](https://github.com/sfumato-ai/seppia/commit/df833db2a4e416a7a6d2bf4391ae23c2732a1a23) scored 151 with both drafters. Compared with `bfb216e`, 30 plain responses and 29 extracted programs changed. Task 101 started passing and 147 stopped passing. For hybrid, 18 responses and 15 programs changed, gaining task 75 and losing 147.

On the [initial merge](https://github.com/harryzhou2000/seppia/commit/29de24e607a09b6a090d5b8b3d8fdaa826bb2da2), the default fork matched all upstream plain answers. The single-stage GDN control and its optimized counterpart scored **153/164** and matched each other. Switching to per-query sparse prefill also reproduced all 164 responses. Compared with the preceding optimized build, 31 programs changed. The fork gained 129 and lost 81 and 108. These results fell below the gate.

We checked which changes can affect this GGUF. The [loader](https://github.com/sfumato-ai/seppia/blob/df833db2a4e416a7a6d2bf4391ae23c2732a1a23/src/models/qwen4/load.cpp#L1305-L1326) stacks matrices only when they have the same storage type. Each of the 30 GDN layers uses Q5_K for the 12,288 output rows of `attn_qkv_gate` and Q8_0 for the 64 rows of `ssm_beta_alpha`. The new stacked projection therefore cannot explain the changed answers here. The [metadata check](../../../scripts/fork_hc.py) verifies all 30 pairs.

The multi-token Q8_0 hyper-connection projection did change. On this GPU, both revisions use eight splits along the input dimension of 8,192. The new [dispatcher](https://github.com/sfumato-ai/seppia/blob/df833db2a4e416a7a6d2bf4391ae23c2732a1a23/src/kernels/dense/s8tc.cu#L2550-L2582) assigns eight warps per tile where the previous one assigned four. Each warp accumulates a different subset of products before the partial sums are combined. The same weights can then produce different rounded BF16 activations. This affects the 80 layer projections with four injection rows and the output head without those rows.

### Isolating the reduction order on one executable

We first [specialized the new eight-warp dispatch](https://github.com/harryzhou2000/seppia/commit/a804d768d95ee37a360ca90c25240a8a64298257). The default, prefill control and optimized runs reproduced the corresponding 164 responses from `29de24e`. The optimized score stayed at 153. We then [made the reduction width independent](https://github.com/harryzhou2000/seppia/commit/cc7301875669f8c4f7e547fe7c2b65e4b10bf5ec) of fixed dimensions. Only `SEPPIA_QWEN4_HC_FOUR_WARPS` changes across each row of the following [paired test](fork-4080-hc-accuracy.csv). The token sampler, drafter, model file, FP8 KV cache, split count and GPU are identical within each pair.

| Plain DFlash2 on `cc73018` | 8 warps | 4 warps | Changed answers | Changed programs | Gained with 4 | Lost with 4 |
|---|---:|---:|---:|---:|---|---|
| Stock prefill | 151 | 151 | 30 | 29 | 147 | 101 |
| Single-stage GDN and ordered grouping | 153 | 154 | 31 | 31 | 81, 108 | 129 |
| Same prefill plus all resident speed switches | 153 | 154 | 31 | 31 | 81, 108 | 129 |

The four-warp setting restored every response from the corresponding earlier build, including the optimized hybrid's 151/164. This isolates the effect of the new reduction order on these prompts. The three speed switches changed zero answers or programs **within each width**. A four-warp reduction by itself left the score at 151. The one-task net gain with the other controls does not establish that one reduction order is generally more accurate.

The width setting applies only to multi-row Q8_0 hyper-connection SiLU projections. It leaves single-row dispatch and the device-dependent split policy intact. `HC_EIGHT` refers to the fixed **eight verification rows**, and the independent `HC_FOUR_WARPS` switch refers to **warps per tile**. Both can be active together. The fixed path specializes 260 outputs at an input width of 8,192. The 256-output head still uses the generic path at the selected reduction width. Changing that width changes the parked-cache fingerprint.

### How much does specializing eight verification rows save?

We compared generic and fixed dimensions **at the same reduction width**. The [probe](../../../scripts/fork_hc_probe.cu) uses all 80 Q8_0 matrices from this GGUF with synthetic activations. The quantized output bytes, scales and four FP32 injection values per row matched exactly for each matrix at each width. The cold graph cycles through the full set, which exceeds twice the GPU's L2 capacity. The warm graph reuses one matrix. Each cell shows median microseconds per projection over 12 alternating pairs.

| Warps per tile | Cold graph, generic → fixed | Warm graph | Cold, outside a graph |
|---|---:|---:|---:|
| [4, qualified configuration](fork-4080-hc4.csv) | 6.219 → 5.480 | 3.712 → 3.294 | 7.893 → 7.651 |
| [8, upstream width](fork-4080-hc.csv) | 6.016 → 5.224 | 3.502 → 3.015 | 8.056 → 7.883 |

At four warps the fixed path won all 12 pairs in both graph tests. The median paired throughput gains were 13.4% cold and 12.8% warm, versus 0.8% outside a graph. Saving 0.74 µs on each of 80 projections amounts to about 59 µs in a roughly 9.5 ms round before accounting for overlap. The [four-warp](fork-4080-hc4-ncu.csv) and [eight-warp](fork-4080-hc-ncu.csv) Nsight Compute samples show little change in DRAM bytes read. The [sanitizer checks](fork-4080-reproduction.md#isolate-numerical-changes) found no memory or synchronization errors at either width and no race hazards on the first selected launch.

## Why a matched continuation can take a different number of rounds

We started the same upstream `a6af8e6` executable twice, with the same prompts and greedy settings. At 32K the live replies differed, took 1,170 and 1,132 verification rounds, and reached 367.9 and 380.7 tok/s. At 64K the counts were 1,151 and 1,193. Even when a separate replay binary forced the **same 4,096 token IDs**, its 32K round count moved from 1,137 to 1,146. See runs `fork-r89-na1-*` and `fork-r89-na2-*` in the [manifest](fork-runs.json). Replaying tokens fixes the text. The drafter still sees the actual target hidden states, so the proposals and acceptance can vary.

One source of variation is [grouped sparse attention](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/kernels/attn/gqa_prefill.cu#L728-L801). The Qwen4 caller asks for [sorted selected blocks](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/models/qwen4/forward.cpp#L1485). The grouped kernel combines selections from up to four queries in a shared hash table. Atomic increments assign output positions within buckets. They ensure distinct slots but do not impose a fixed order among contending threads. Changing the order of the floating-point reduction can change its last bits. This is distinct from the short-prompt GDN result above.

In the [isolated probe](fork-4080-sparse.csv), the input queries, selected blocks, keys, values and gate were identical across launches. The grouped path differed from its own initial result on every one of 96 repeats. The existing single-query path matched its initial result on all 96. With sorted blocks, 9.52–15.76% of the grouped BF16 words differed, yet relative L2 error remained below 0.0012. A changed word need not be a large error. This comparison measures repeatability. The independent decode check below measures agreement with a separate implementation.

| Blocks shared among four queries | Grouped 32K / 64K, µs | Ordered 32K / 64K, µs |
|---:|---:|---:|
| 0 of 512 | 639.0 / 669.5 | 474.9 / 504.2 |
| 384 of 512 | 307.1 / 352.3 | 472.3 / 526.9 |
| 512 of 512 | 197.6 / 226.8 | 466.7 / 533.0 |

These are medians for 256 queries with sorted indices. Sharing reads pays off when many blocks overlap. The probe does not estimate the overlap distribution in Django. Use the measured TTFT to assess the service cost.

The [fork switch](https://github.com/harryzhou2000/seppia/commit/2a89d48ce2ab2daf35d0a2aedae8ecd4761fb7e2) selects the existing per-query kernel during sparse prefill. The default still groups queries. We compared the SM89 instructions and register and stack allocations of all 31 compiled functions in the prefill object against upstream. They matched, including 69,520 instructions and zero local loads or stores. The ordered tests also compare eager execution to two graph launches after poisoning the output. Against a separate decode implementation, the seven BF16, FP8 and Seal fixtures had relative L2 error at most 0.00311 and cosine similarity at least 0.999995 at the reported precision.

The [updated sparse probe](fork-4080-update-sparse.csv) repeated this comparison after the upstream pipeline change. Again the grouped path differed on 96/96 repetitions, and the ordered path on 0/96. For sorted blocks, 10.40–15.83% of grouped BF16 words changed with relative L2 error below 0.00121. At 384 shared blocks the new grouped kernel took 240.4 / 265.6 µs at 32K / 64K, against 463.5 / 539.6 µs ordered. With no shared blocks the corresponding times were 517.7 / 531.0 and 488.9 / 527.0 µs. All 73,616 SM89 instructions in the 31 compiled prefill functions matched between upstream `9123773` and fork `4172a7a`.

### Can four queries share KV without changing the reduction order between runs?

In [the grouped fork](https://github.com/harryzhou2000/seppia/blob/17d4bc39260bbb04cb35a129b06c0e489593073b/src/kernels/attn/gqa_prefill.cu#L683-L742), smaller block IDs take priority on a hash collision. Equal IDs merge query masks with compare-and-swap. Displaced entries continue probing with their accumulated masks. Each warp then writes to a fixed subrange of each bucket. This choice fixes two sources of variation, the position of a colliding block and the order in which warps emit the block list. The kernel still shares selected KV blocks between four neighboring queries. It adds no extra launch or host synchronization.

The [integrated probe](fork-4080-grouped.csv) rotates all three schedules in one executable. It measures 256 query rows with 512 selected four-token blocks per row. These are median microseconds per call for **sorted** selections, with nine measurements per cell and 20 graph launches per measurement.

| Prefix | Shared blocks per group | Upstream grouping | Ordered per query | Ordered grouping |
|---|---:|---:|---:|---:|
| 32K | 0 | 497.2 | 485.1 | 522.0 |
| 32K | 384 | 240.4 | 462.2 | 242.8 |
| 32K | 512 | 154.4 | 486.0 | 155.7 |
| 64K | 0 | 505.8 | 524.2 | 532.1 |
| 64K | 384 | 264.5 | 536.8 | 267.3 |
| 64K | 512 | 169.8 | 546.7 | 172.8 |

Each schedule was compared with **its own** initial BF16 output, including another nine trials with unsorted selections. Upstream grouping changed on 108 of 108 comparisons, with maximum relative L2 error 0.001205 after rounding up. Both ordered schedules changed on 0 of 108. Ordered grouping also reproduced the same bits after sorting the selected IDs. The two ordered schedules can still differ from each other. This is a test of repeated identical inputs on a single build.

Ordered grouping was about twice as fast as the per-query path at 384 shared blocks. Without overlap it lost 5% against upstream grouping. Real TTFT also depends on index overlap, attention density, recurrent prefill and expert transfers. The [coding comparison](fork-4080.md) uses complete requests.

The [object comparison](fork-4080-reproduction.md#repeat-identical-attention-inputs) matched 73,616 instructions across the original 31 SM89 prefill functions. The one new function used 164 registers per thread, 2,816 instructions and no local loads or stores. The collision fixture tests wraparound, mixed masks, incomplete groups and eager versus captured execution. On the pre-merge build, separately dropping mask merging or key priority caused the fixture to fail. The merged build passed the tests, targeted memcheck and synccheck, and racecheck on the first ordered collision launch.

### Disk checkpoint isolation

Changing the GDN or sparse policy changes the model fingerprint. The three decode speed switches leave the fingerprint alone. In the [four-launch GDN test](fork-4080-cache.csv), each policy started cold and then recovered its own 3,574-token prefix on restart.

The [eight-launch test](fork-4080-cache-ordered.csv) crossed the two GDN choices with both sparse paths on the same binary. Four cold launches created four disk namespaces. We then switched on the three decode optimizations and restarted once per policy in reverse order. All four restored exactly 3,574 of 3,578 prompt tokens and reproduced the original 64-token response hash for their own policy. The four remaining prompt tokens are the assistant header.

On `17d4bc3` the [twelve-launch test](fork-4080-cache-grouped.csv) added the ordered four-query schedule. All six arithmetic policies started cold in separate namespaces. After switching on the decode optimizations, all six restored the same 3,574-token boundary and reproduced their own output hashes. Distinct namespaces matter even when a short response happens to match across policies.

On `cc73018`, we kept ordered grouping enabled and crossed the two GDN schedules with the two hyper-connection reduction widths. The [eight launches](fork-4080-cache-hc.csv) created four separate disk namespaces. All four cold starts reported zero reuse. Each subsequent launch enabled the speed switches and recovered 3,574 tokens from the correct namespace with the same 64-token output hash.

These tests check reuse across server restarts with disk parking enabled on the 4080. The [A5000 service](../../prefix-storage.md) used RAM parking at the time of that check. Prefill chunks alone do not create intermediate restart points.

## Top-k of one

We also found a separate issue at **positive temperature and top-k 1**. In [the Q6_K head](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/models/qwen4/forward.cpp), one requested result selects the argmax destination and omits the score buffer. The [positive-temperature verification and decode paths](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/models/qwen4/spec.cpp) can instead consume the top-k buffers. This explains why prior contents of those buffers can matter.

In [the short Python test](fork-4080-top1.csv), two identical requests at temperature 0.8 and top-k 1 straddled a top-k 20 sample. Both diverged from greedy and from each other on upstream and on the default fork, with and without DFlash2. Greedy before and after was stable within each drafter mode. With `SEPPIA_QWEN4_GREEDY_TOP1=1` on `423d63f`, all four top-k 1 responses matched their respective greedy references. This control stayed off throughout the throughput and accuracy studies. HumanEval uses temperature zero and the sampled coding workload uses top-k 20, so this issue cannot explain either score change.
