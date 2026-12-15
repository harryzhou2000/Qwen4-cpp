# Why the same Qwen4 weights can give different answers

[RTX 4080 results](fork-4080.md) · [Reproduce the probes](fork-4080-reproduction.md#isolate-numerical-changes) · [Per-task changes](fork-4080-verdicts.csv)

The stock plain DFlash2 score moved from 154 to 153 and then 151 as Seppia main changed. The model files, prompt hashes and grading procedure stayed fixed on the same machine. Turning on the fork's three resident speed switches alone reproduced all 164 programs from the corresponding control. Two prefill changes and a separate sampling issue affect how we interpret the results.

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

### Disk checkpoint isolation

Changing the GDN or sparse policy changes the model fingerprint. The three decode speed switches leave the fingerprint alone. In the [four-launch GDN test](fork-4080-cache.csv), each policy started cold and then recovered its own 3,574-token prefix on restart.

The [eight-launch test](fork-4080-cache-ordered.csv) crossed the two GDN choices with both sparse paths on the same binary. Four cold launches created four disk namespaces. We then switched on the three decode optimizations and restarted once per policy in reverse order. All four restored exactly 3,574 of 3,578 prompt tokens and reproduced the original 64-token response hash for their own policy. The four remaining prompt tokens are the assistant header.

This checks reuse across server restarts with disk parking enabled on the 4080. The [running A5000 service](../../prefix-storage.md) uses RAM parking, and neither test creates intermediate restart points during a single long prefill.

## Top-k of one

We also found a separate issue at **positive temperature and top-k 1**. In [the Q6_K head](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/models/qwen4/forward.cpp), one requested result selects the argmax destination and omits the score buffer. The [positive-temperature verification and decode paths](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/models/qwen4/spec.cpp) can instead consume the top-k buffers. This explains why prior contents of those buffers can matter.

In [the short Python test](fork-4080-top1.csv), two identical requests at temperature 0.8 and top-k 1 straddled a top-k 20 sample. Both diverged from greedy and from each other on upstream and on the default fork, with and without DFlash2. Greedy before and after was stable within each drafter mode. With `SEPPIA_QWEN4_GREEDY_TOP1=1` on `423d63f`, all four top-k 1 responses matched their respective greedy references. This control stayed off throughout the throughput and accuracy studies. HumanEval uses temperature zero and the sampled coding workload uses top-k 20, so this issue cannot explain either score change.
