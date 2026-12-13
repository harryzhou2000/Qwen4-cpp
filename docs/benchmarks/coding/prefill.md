# Faster cached IQ4 inference on the RTX 4080

The follow-up covers [FP8 projection kernels](projection-trials.md) and [DFlash2 draft scheduling](verification-cost.md), with fresh matched runs and HumanEval gates.

[Full context sweep](tuned.md) · [All controls](prefill-tables.md) · [Request counters](prefill.csv) · [HumanEval outcomes](tuned-humaneval.csv) · [Earlier profiling](profile32.md)

**Use the wide qwen4_fast build for long responses if 152/164 on HumanEval meets your accuracy requirement.** It reproduced every stock qwen4_fast answer and shortened prefill again. Seppia with BF16 dense, FP8 KV and INT8 draft remains the accuracy and TTFT reference at 154/164. The BF16 draft scored 155/164. No tested configuration demonstrated all three best results together. Both qwen4_fast builds are opt-in.

## New 32K comparison with wider expert tiles

The [latest pairs](prefill.csv) ran tuned → wide → Seppia and then in reverse, tagged `wideA` and `wideB`. Each used a newly started server and the same Django prompt, high thinking and greedy DFlash2 protocol described below. TTFT includes the 8K follow-up after a separate 32K prime. All six generated 4,096 tokens. The two qwen4_fast builds reused 32,768 tokens and matched the stock 2,048-row control's output hash. The two Seppia runs reused 32,790 and matched each other.

| Profile | Prime (s) | Backend prefill (ms) | HTTP TTFT (ms) | Output (tok/s) | Total (s) |
|---|---:|---:|---:|---:|---:|
| Tuned qwen4_fast | 3.99 / 4.02 | 1,016 / 1,019 | 1,051 / 1,053 | 399.0 / 399.8 | 11.31 / 11.30 |
| **Wide qwen4_fast** | 3.58 / 3.56 | 907 / 907 | 946 / 940 | **399.2 / 400.3** | **11.20 / 11.17** |
| Seppia BF16 dense | **2.91 / 2.87** | **743 / 744** | **778 / 747** | 336.7 / 338.3 | 12.94 / 12.85 |

The wide build removed 105–113 ms from tuned TTFT with essentially unchanged decode. Seppia delivered its first delta 168–193 ms sooner, while wide finished the full response 1.68–1.74 s sooner. At these rates the time advantage changes hands around **400 generated tokens**. This estimate assumes constant decode rates and excludes the prime. The TTFT difference here is larger than in the earlier pairs because Seppia also ran faster. Use comparisons within a pair.

### What changed in the grouped GEMMs

The [CUDA kernel](../../../scripts/prefill_expert.cuh) subdivides each existing 64-token routing tile. Mode 5 assigns 16 tokens × 128 output features to each block instead of 64 × 32. This reduces work in sparsely filled tails and shares one set of activations across four times as many output columns. Two shared-memory buffers let asynchronous copies of the next 256 input features overlap the current INT8 tensor-core multiplies. Gate/up combines SiLU and multiplication in registers before the shared-memory transpose and requantization. The Q4_K down projection retains FP32 weighted partials. The 32 × 64 control, mode 6, reached 974 ms and 399.4 tok/s. Both modes matched all 33,280 Q8_1 blocks and 4,259,840 FP32 values for tile counts 1–64.

| Phase | Prior tuned | 16 × 128 | 32 × 64 |
|---|---:|---:|---:|
| NCU gate/up, synthetic (µs) | 266.5 | 153.4 | 167.8 |
| NCU down, synthetic (µs) | 139.2 | 82.1 | 112.7 |
| Systems gate/up, Django (ms) | 268.0 | 161.3 | — |
| Systems down, Django (ms) | 171.0 | 118.0 | — |

[Nsight Compute](wide-ncu.csv) measured 1.02 → 1.58 eligible warps per scheduler for gate/up and 0.73 → 1.31 for down. Occupancy stayed around 30–33% with no spills. [Nsight Systems](tuned-nsys.csv) measured 160 launches of each large expert kernel in both profiles. Their combined time fell 36% from 439 to 279 ms. The prefill span fell from 1,230 to 1,049 ms at 10,645 launches in both traces. The smaller 35-token tail still uses the original kernel. These trace times include profiler overhead. The [unprofiled pairs](prefill.csv) measure the actual end-to-end savings.

### What still separates the engines

The [cross-engine profile](tuned.md#32k-prefill-in-nsight-systems) includes the 35-token tail. The experts now take 289 ms on wide and 299 ms on Seppia. Index scoring and selection take 24 and 23 ms. The largest remaining difference is dense GEMM and split-K work at 240 versus 169 ms. Adding projection conversion and scaling narrows that gap to 297 versus 243 ms. Sparse attention adds another 23 ms and GDN another 13 ms. These are separate captures, so their differences do not add up to the unprofiled TTFT gap.

### Does caching the unpacked weights pay off?

The [resident control](tuned-reproduction.md#resident-projection-experiment) expands 300 eligible packed matrices to FP16 after loading the model and capturing the graphs. Prefill uses the same cuBLAS input values. Verification still reads the original packed matrices. The additional copies cover GDN, attention, hyper-connection and shared expert projections. They do not replace any routed experts. We ran resident first in `denseA` and wide first in `denseB`. Each fresh server produced one 4,096-token continuation and two 128-token checks.

| Profile | Peak board (MiB) | Median backend prefill A / B (ms) | Median TTFT A / B (ms) | Long output A / B (tok/s) |
|---|---:|---:|---:|---:|
| Wide | 27,188 | 905 / 908 | 945 / 943 | 399.3 / 399.7 |
| Wide with FP16 copies | 30,188 | 889 / 893 | 926 / 935 | 398.8 / 399.3 |

The 4,096-token requests alone saved 18 and 26 ms to first delta. Median savings across all three observations per server were 18 and 8 ms. The output hashes matched at each length and every request reused 32,768 tokens. [Nsight Systems](prefill-kernels.csv) counted 1,205 packed-to-half launches in `qwide` and five in `qresident`, consuming 22.8 and 0.012 ms. The experimental build moves the 300 eligible weight conversions to startup. The per-request input and output conversions still ran.

The resident worker reproduced all 164 stock HumanEval answers. We kept wide as the recommended performance profile because the extra 3,000 MiB bought a small latency gain and no decode gain. The resident control was only timed at 32K on Django.

## Earlier 32K comparisons

One RTX 4080 with 32 GiB, Windows, SM89, Unsloth IQ4_XS, 536,576-token capacity, greedy DFlash2, high thinking. Each entry has a fresh server, one short warmup, a 32K Django repository prime, then a 40,995-token prompt and 4,096 generated tokens. The first pass ran reference, tuned, Seppia and a fusion control. The second reversed the three main profiles. Times exclude startup and the separate prime. TTFT ends at the first nonempty reasoning or content delta. Output speed uses 4,095 tokens divided by the time from that delta to response completion.

| Profile | Prime (s) | Backend prefill (ms) | HTTP TTFT (ms) | Output (tok/s) | Tokens/round | Total (s) |
|---|---:|---:|---:|---:|---:|---:|
| qwen4_fast, 2,048 rows only | 4.49 / 4.34 | 1,132 / 1,111 | 1,263 / 1,176 | 391.6 / 398.6 | 3.97 / 3.97 | 11.72 / 11.45 |
| **Tuned qwen4_fast** | **4.00 / 4.02** | 1,017 / 1,017 | 1,049 / 1,049 | **399.6 / 400.3** | 3.98 / 3.98 | **11.30 / 11.28** |
| Seppia BF16 dense | 5.51 / 5.49 | **917 / 907** | **943 / 960** | 311.2 / 312.3 | 3.20 / 3.20 | 14.10 / 14.07 |

The tuned worker saved 127–215 ms to first delta against the 2,048-row control. It trailed Seppia by 89–106 ms and finished about 2.8 s sooner. Seppia reused 32,790 tokens. qwen4_fast reused 32,768, leaving 8,227 new tokens. Both qwen4_fast profiles produced the same streamed text hash. Seppia followed a different trajectory. The earlier [512-row stock runs](profile32.csv) measured 1.64 s and 374–375 tok/s. Earlier Seppia runs reached 0.760 s and 337 tok/s. Those are separate measurements.

The verification tree matters. The paired runs imply roughly 10 ms per round for both engines. qwen4_fast commits more tokens per round with Lattice-DDTree, using seven draft nodes plus the anchor. A previous linear-draft control lost much of its speed advantage. The small difference between the two qwen4_fast decode rates here is too close to attribute to a faster verifier.

## Accuracy gate

The [164-task protocol](../followup/README.md) uses the same prompts, 8,192 capacity, no thinking, temperature zero, no prompt reuse and one nearly deterministic completion of up to 512 tokens per task. The runner checks prompt hashes, prompt lengths, answer hashes, cache counts and the SHA-256 of each complete program including tests. It grades only unseen programs in disposable, unprivileged, network-disabled Docker containers. The five grading controls passed. No model-generated Python runs on the host.

| Build | Pass@1 | Same answer as stock qwen4_fast | Median TTFT (ms) | Median task tok/s |
|---|---:|---:|---:|---:|
| Stock qwen4_fast | 152/164 | 164 | 69.5 | 710.9 |
| Tuned qwen4_fast | 152/164 | 164 | 71.9 | 714.8 |
| Wide qwen4_fast | 152/164 | 164 | 63.8 | 713.4 |
| Wide with resident FP16 copies | 152/164 | 164 | 59.6 | 714.3 |
| Tuned with BF16 prefill fallback | 151/164 | 104 | 69.1 | 712.0 |
| FP16 operands, FP32 compute | 152/164 | 105 | 69.8 | 712.3 |
| BF16 GDN input projection only | 153/164 | 112 | 70.4 | 705.5 |
| Seppia BF16 dense, INT8 draft | 154/164 | — | 68.9 | 629.4 |
| Seppia BF16 dense, BF16 draft | 155/164 | — | 71.5 | 636.3 |

The [reference counters](tuned-he-reference.csv) come from earlier runs matched by prompt and answer hash. The selected profile passed task 130 where both Seppia references failed. It missed 12, 81 and 118 that both passed, plus 132 that the BF16 draft passed. The BF16 prefill control gained 12, 81 and 93 against stock qwen4_fast and lost 75, 108, 147 and 157. That switch routes eligible packed dense prefill projections through BF16 cuBLAS with FP32 compute in place of FP16 compute. PLE projections were already packed as BF16. This switch differs from [Seppia's dense policy](../followup/precision.md).

Retaining FP16 operands and requesting FP32 compute gained 12 and 83 but lost 75 and 130. Restricting the BF16 fallback to the 12,288 × 2,048 Q5_K GDN input projection gained 83 and 132 but lost 108. That is the highest observed qwen4_fast score here. One extra pass after testing several precision choices on the same 164 problems is weak evidence of improved general accuracy. The selected worker preserves every original answer.

### Cost of changing projection precision

These [32K Django controls](prefill-tables.md) change prefill only. Each alternative has three TTFT observations and one 4,096-token decode. The selected row pools the unprofiled repeats. Every run reused 32,768 tokens.

| Prefill precision | HumanEval | Median TTFT (ms) | Output (tok/s) | Tokens/round |
|---|---:|---:|---:|---:|
| Tuned FP16 path | 152/164 | 1,053 | 399.7 | 3.98 |
| Eligible projections in BF16 | 151/164 | 1,038 | 350.2 | 3.47 |
| FP16 operands, FP32 compute | 152/164 | 1,075 | 361.3 | 3.57 |
| GDN input alone in BF16 | 153/164 | 1,046 | 369.2 | 3.66 |

All three alternatives changed the Django output hash. Dividing tokens per round by tokens per second gives 9.9–10.0 ms per round throughout. The output speed difference tracks speculative acceptance on the new trajectories. The GDN control costs about 8% in output speed on this task for one more HumanEval pass. It remains experimental.

### Does the GDN recurrence close the accuracy gap?

We crossed the two GDN input precisions with two ways to compute the gated delta network state on the wide build. The usual prefill path processes 64-token chunks with the WY representation. The recurrent control uses the existing recurrence and serial convolution while retaining the normal prefill projection workspace. Both use the original tree verifier. The direct worker runs below compare one 4,096-token Django response per case.

| Wide build | HumanEval | Median HumanEval TTFT (ms) | Django TTFT (ms) | Output (tok/s) | Tokens/round |
|---|---:|---:|---:|---:|---:|
| FP16 input, WY | 152/164 | 63.8 | 922 | 399.7 | 3.97 |
| FP16 input, recurrent | 152/164 | 65.4 | 1,040 | 359.7 | 3.56 |
| BF16 input, WY | 153/164 | 64.5 | 921 | 369.8 | 3.67 |
| BF16 input, recurrent | 152/164 | 65.4 | 1,063 | 360.3 | 3.58 |

At fixed FP16 input precision, recurrence changed 56 answers, gained tasks 83 and 101 and lost 20 and 134. At fixed BF16 input precision, it changed 53 answers, gained 108 and lost 75 and 157. Neither result favors recurrence. Switching from the original expert tiling to wide preserved all 164 answer hashes at **each** input precision. In particular, the BF16 result repeats the same 153 passes with the same completions. It is not independent evidence for an accuracy gain.

The [PowerShell launch profiles](tuned-reproduction.md#wider-expert-tiles-and-gdn-controls) ran in reverse order at 953 ms / 370.0 tok/s with `-Bf16Gdn` and 947 ms / 399.6 tok/s without it. Both matched the corresponding 4,096-token output hashes above. The BF16 variant has only been timed at 32K here.

These short problems do not exercise long-context sparse retrieval. Matching Django text and CUDA differential checks add coverage. Neither establishes solution correctness on SWE or equivalence on other prompts.

## Where the tuned path regressed

The wide build shortened TTFT by another 85–153 ms across all six depths in the [coding sweep](tuned.md), with output rates within 2 tok/s of the earlier tuned build. At 32K the reduction against the original stock worker was 42% (1.616 → 0.940 s). At 512K it was 59% (3.161 → 1.305 s). The wide worker reused exactly 524,288 tokens, generated 4,045 and finished in 14.51 s. Its 306.3 tok/s still trails stock at this depth. The wide sweep measured 71.1 ms and 682.7 tok/s on the nine short HumanEval timing requests.

The [full sweep](tuned.md) reduced TTFT at every Django depth against the original 512-row profile. Decode increased at 32K–256K but fell from 376.7 to 361.1 tok/s with no prefix and from 326.4 to 306.3 tok/s at 512K. Advance fell from 3.71 to 3.56 and from 3.68 to 3.45 tokens/round respectively. At 512K the two profiles spent approximately 11.3 ms per round. The lower advance explains most of the rate loss. With 4,045 generated tokens, total wall time still fell from 15.55 to 14.66 s. The full sweep grows prefixes in order and can reuse earlier prime work. Its prime times are incremental. The isolated 512K check below starts empty.

The nine short HumanEval timing requests at full capacity were also slower to first delta than the archived stock run, 76.8 versus 66.5 ms. Output speed was essentially unchanged at 683 versus 684 tok/s. The small sample, distinct runs and host memory pressure limit interpretation.

## What moved TTFT

1. **Batch sparse queries by visible length.** Above 131K capacity the reference allocates 16 full-stride score rows. The tuned path limits the workspace to 64 full rows, about 24.6 MiB extra at this capacity. On host-positioned prefill it rounds the visible group count to a multiple of 32 and packs up to 256 queries into that space. Near the end of the window it falls back to 64. Graph verification keeps the full stride. This cut index scoring plus selection from 112 ms to 24 ms in the 32K trace and total prefill kernel launches from 20,285 to 10,645. The earlier Seppia index measurement was 23 ms.
2. **Reuse token IDs at complete turn boundaries.** The Python frontend still renders the entire chat. It reuses only byte-for-byte equal rendered segments ending in the isolated special token `<|im_end|>`, keyed by the actual text in the previous request. It always encodes the final suffix. A pinned tokenizer hash guards the split rule. Different tokenizer files fall back to full encoding. The process retains long rendered segments from one request in memory. This is a local single-user optimization. Prompt IDs matched full encoding on all five Django depths, edits, Unicode and embedded separators.
3. **Unpack INT8 KV in pairs.** The prefill attention kernel flips each sign bit, uses byte permutations to form exact half values with a bias of 1,152, subtracts that bias, then applies the original half scales. KV stays INT8. The 67-row differential check compared every attention output and softmax statistic across all four possible group tails. Sparse attention took 206.5 ms in the index-only trace and 188.4 ms in the selected trace. The unprofiled 32K median moved from 1,065 to 1,053 ms when adding packed conversion to the cached frontend.

At **512K cached + 8K input**, a separate 128-token check reused 524,288 tokens and produced the same hash across all four runs. The cold prime fell from 88.63 s for the 2,048-row control to 71.87 s for tuned and **64.60 s for wide**. Backend prefill went from 1,738 to 1,294 ms with query batching, 1,278 ms with tuned and 1,170 ms with wide. HTTP TTFT went from 2,783 to 2,573 to 1,427 to **1,324 ms**. The wide frontend reused 524,293 token IDs and encoded the rest in 14 ms. Five IDs beyond the last GPU checkpoint still had to pass through the GPU. The gap between backend and HTTP includes request handling, tokenization, worker IPC, first decode and stream buffering. The full output-length comparison is [reported separately](tuned.md).

## Decode, scheduling and negative results

[Nsight Systems kernel counts](tuned-nsys.csv) · [CUDA API times](tuned-runtime.csv) · [Prefill breakdown](prefill-kernels.csv) · [Nsight Compute counters](tuned-ncu.csv)

The 128-token Systems captures end prefill at the first target token selection. The first HTTP delta can arrive later. In `qselected`, 44 rounds used 88 graph launches and 48,545 GPU kernel launches. Packed split-K projections accumulated 176.5 ms, routed gate/up 95.7 ms, routed down 51.9 ms and dual shared projections 47.1 ms. Auxiliary and main streams overlap. Their kernel durations sum to 556 ms within a 449 ms span, with 427 ms covered by at least one kernel. Each phase's span and union are repeated on its CSV rows and should only be counted once.

The host spent 386 ms inside 265 async copy API calls, overlapping GPU execution. The worker reads verification IDs into a pageable host buffer before a stream synchronization and chooses the accepted path on the CPU. The 386 ms includes waiting for device results. Removing it from an end-to-end estimate would double-count GPU work. Tree metadata already travels to pinned memory on the auxiliary stream while verification runs. Moving acceptance and commit selection onto the GPU could address the round boundary. The measured uncovered kernel time is about 22 ms in this trace, including transfers and profiler overhead.

**Pinned verification readback moved the wait.** With decode bit 8 the API time inside async copies fell from 386 to 2.1 ms, while stream synchronization rose from 0.94 to 394 ms. The selected and pinned traces contained 44 and 45 verification rounds respectively. Elapsed GPU span per round was 10.20 versus 10.19 ms. Pinned readback produced the same 4,096-token hash at 399.0 tok/s without profiling. A faster transfer call alone does not eliminate the CPU decision dependency.

- **Fusion.** Decode mode 4 uses the existing combined routed reduction and hyper-connection norm kernel. In `qfusion` the separate reduction disappeared, eliminating 40 launches per verification round. It rereads routed partials across four hyper-connection branches. The control reached 400.8 and 401.3 tok/s. The small gain did not justify making it the default.
- **Decode specializations.** Mode 1 computes unused expert columns using valid input aliases, then masks stores. Mode 2 specializes eight-row, K=2,048 Q5_K and Q8_0 projections and unrolls the inner loop. Mode 3 combines them. They reached 398.8, 392.5 and 393.7 tok/s. Synthetic NCU measurements put the 12,288-output Q5_K projection at 87% DRAM throughput and 31.4 µs for the original versus 75% and 36.6 µs specialized. Both variants matched the reference outputs bitwise.
- **Expert staging.** Prefill modes 1 and 2 stage scales separately with a 68-word pitch. Modes 3 and 4 use vector copies and a 76-word pitch with inline scales. Even modes visit adjacent output tiles first. All four matched 33,280 Q8_1 blocks and 4,259,840 FP32 values for sizes 1–64. The vectorized variant improved synthetic gate/up time from 268 to 228 µs in its best layout. It failed to improve 32K HTTP latency consistently when paired with index batching. The selected build keeps stock expert staging.
- **Larger chunks.** With 4,096 rows the Django output changed and advance dropped to 3.46 tokens/round. Throughput fell to about 350 tok/s even with packed KV. The selected 2,048-row setting kept the faster trajectory. It also preserved full expert residency, with all 10,240 experts on GPU and the IQ4_NL n-gram table in host memory.

NCU profiled reproducible CUDA differential inputs, including repeated expert pointers. The counters characterize kernel resources and sensitivity to layout. Systems profiled the real Django request, and HTTP timings were gathered separately without a profiler. The largest remaining prefill costs are grouped experts and dense GEMMs. The indexer is now a small fraction of the total. The results apply to this 32 GiB board.

## Checking Seppia's verification schedule

The [eight new runs](seppia-schedule.csv) keep BF16 dense, FP8 KV, INT8 draft and the seven-token DFlash2 limit. We alternated the order of the four cases between passes. The same 32K prefix and 4,096-token output limit apply. In [DFlash2](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/common/dflash2.cpp#L791-L797), explicitly passing `--min-confidence 0` disables the adaptive cost cutoff. The default algorithm [estimates progress per unit of verification cost](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/common/dflash2_kernels.cu#L1729-L1741). The hybrid option lets a strong suffix match override DFlash2. It still uses the prefix verifier.

| Schedule | TTFT A / B (ms) | Output A / B (tok/s) | Tokens/round |
|---|---:|---:|---:|
| Adaptive DFlash2 | 940 / 770 | 310.7 / **338.5** | 3.20 |
| Fixed DFlash2 | 765 / 761 | 273.4 / 296.3 | 3.20 |
| Adaptive hybrid | 747 / 777 | 327.9 / 327.9 | 3.09 |
| Fixed hybrid | 770 / 772 | 292.6 / 292.6 | 3.14 |

**Keep adaptive DFlash2.** Disabling the cutoff cost throughput in both passes. Hybrid failed to beat the faster standard run. Within each schedule the two output hashes agreed, while all four schedules differed from one another. The alternate schedules are performance controls only. The first default prime took 5.54 s versus 2.85–2.87 s for the other runs. This change in backend prefill time precedes verification and cannot be credited to the scheduling options.

A Windows display reconfiguration interrupted an earlier worker during weight loading. It contributed no request timing, but remained visible to Windows during the first comparisons. After the worker was released, the tuned and reference controls repeated at 1,053 ms / 399.7 tok/s and 1,182 ms / 398.9 tok/s. Seppia still reported optional host KV parking unavailable. The CSV includes pageable memory warnings. Host pressure and clocks may affect cross-run comparisons.

## Reproduce

See [build, measurement and export commands](tuned-reproduction.md). All timing and correctness tables use tracked counters. Raw prompts, answers, model files and profiler databases stay local.
