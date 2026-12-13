# IQ4 suffix lookups and wide verification on the RTX 4080

[Reproduce or serve](hybrid-reproduction.md) · [Live pairs](hybrid-live.csv) · [Original continuations](hybrid-replay.csv) · [New continuations](hybrid-cross.csv) · [Repetition](hybrid-repetition.csv) · [Copy counts](hybrid-copies.csv) · [HumanEval](hybrid-he.csv) · [Depth sweep](hybrid-matrix.csv)

**Seppia passed the 400 tok/s milestone on one live reasoning stream.** Across six paired runs the Lattice worker averaged **404.5 tok/s and 760 ms TTFT**, ranging from 401.1 to 406.1 tok/s and 750 to 771 ms. It scored **157/164 on HumanEval**. The initial pair measured 406.14 and 406.04 tok/s. Four later runs served as controls for the FP8 operand cache. All six emitted the same 4,096 tokens, all reasoning. The stream repeated a 2,818-character passage. We have no time to a visible answer and no evidence of 400 tok/s on typical nonrepetitive work. **425 and 445+ remain open.**

Keep Lattice opt-in for workloads with long reusable spans. For a conservative comparison on new work, keep the branch-order worker for its 156 passes and the two-stream linear worker for its 362 tok/s here. The new code leaves the shipping server selection unchanged. The [earlier same-card qwen4_fast hybrid](crossed-replay.md) reached 445.2 live tok/s with a 913 ms first delta and 152 passes, below this experiment's 155-pass gate.

![Paired live and matched Django throughput with HumanEval scores and repetition](hybrid.svg)

## Paired results at 32K cached + 8K fresh

The middle two speed columns hold the continuation fixed across workers. Each speed in this table is the mean of two trials in tok/s. The chart includes the later cache experiment, bringing the live trial counts to six for Lattice and four for Packed. Distinct counts unique overlapping 512-character windows as a percentage of all windows in a separate run with an identical response hash.

| Seppia worker | Live TTFT ms | Live tok/s | qwen4_fast text | Seppia text | Distinct | HE /164 |
|---|---:|---:|---:|---:|---:|---:|
| Branch order (`path`) | 764 | 340.5 | 378.5 | 353.8 | 100.00% | 156 |
| Two-stream linear (`tailfork`) | 760 | 361.8 | 372.0 | 346.1 | 99.05% | 155 |
| Selective rollback (`repair`) | 764 | 384.1 | 397.8 | 361.2 | 77.40% | 155 |
| Cost-aware lookup (`budget`) | 760 | 333.0 | 406.1 | 362.3 | 98.65% | 157 |
| Tiled output head (`batch`) | 759 | 387.9 | 399.8 | 362.4 | 77.40% | 155 |
| Direct narrow copy (`bridge`) | 767 | 359.3 | 404.9 | 361.5 | 89.64% | 157 |
| **Lattice** | **764** | **406.1** | **406.9** | **361.8** | **77.11%** | **157** |
| Lattice + BF16 projection cache (`resident`) | 753 | 405.9 | 406.2 | 359.6 | 77.11% | 157 |
| Lattice + captured result transfer (`graph`) | 775 | 399.0 | 406.5 | 359.4 | 77.11% | 157 |

The live Lattice gains of **19.3% over branch order and 12.3% over linear** include changes in the response. On the two original fixed streams the gains were **7.5% and 2.3% over branch order**, or **9.4% and 4.5% over linear**. On the first stream Lattice reduced 1,056 rounds to 864 while raising round cost from 10.25 to 11.65 ms. On the second it reduced 1,138 rounds to 1,008 and raised cost from 10.17 to 11.23 ms. The [earlier qwen4_fast hybrid replay](crossed-replay.csv) averaged 445.5 and 391.0 on those streams, advancing 4.67 and 3.99 tokens in 10.49 and 10.19 ms. Seppia advanced slightly farther at 4.74 and 4.06 tokens. The remaining gap on those texts is round cost.

For the first timing group we ran branch, linear, repair and budget, then reversed the order. The second group ran resident, Lattice, bridge and batch, then reversed. Graph ran twice separately. Each trial started a fresh server and primed once. GPU jobs ran serially. A CPU build overlapped the first controls, some HumanEval runs and the initial sweep. These are small samples on a desktop GPU. Differences near 1% are inconclusive. The [older control timings](branch-order.md) came from another session. The two control scores here reuse their original [branch](tree-path-he.csv) and [linear](qsa-tail-he.csv) suites.

## Why the live result moved

On the Lattice response, 51 of 68 suffix hints predicted the first committed token. The scheduler also took 25 direct narrow copies and 21 wide passes. The target accepted 1,085 of 1,291 wide proposals and needed four repairs. Including the anchor, those 21 passes advanced 1,106 tokens, 27% of decode. The mean wide time was 910 ms of 10.08 seconds. Of 15,457 overlapping 512-character windows, 3,538 repeated earlier output. None matched the original message contents. This establishes self-repetition without deciding whether the underlying reasoning was useful.

**Three screening tests** received one live timing and one replay per original continuation. Grafting alone reached 333.5 live and 385.0 / 360.5 matched. Adding wide lookup with full rollback reached 333.0 and 381.9 / 343.9. It had to redo the retained prefix on 23 of 36 live attempts. Limiting Lattice's source to the initial prompt reached 344.9 and 376.4 / 346.5. Only two wide attempts remained on that live stream, both rejected partway. Its longest repeat was 746 characters and 98.25% of windows were distinct. These diagnostic workers were screened out before full HumanEval.

**Cost-aware admission improved fixed-text efficiency.** Relative to Repair, Budget cut 40 wide attempts to 28 and 32 to 22 on the original streams. It retained 1,203 and 641 wide drafts, down from 1,255 and 741. Throughput rose 2.1% and 0.3% respectively. On its own answer Budget took only four wide passes, and its 333.0 tok/s live rate lost to both controls. Bridge recovered some live speed. Its longest repeat was 1,363 characters. Repair and Batch produced identical text with a 4,054-character repeat.

## How much does generated history help?

The [second crossed replay](hybrid-cross.csv) captured the exact new Lattice and branch-order responses and replayed both in forward and reverse order. All 20 forced trials matched the original IDs and streamed bytes. The table gives mean tok/s and ms per round for each text. The qwen4_fast diagnostic uses its own INT8 KV and hybrid policy. It reused 32,768 tokens versus Seppia's 32,790. The two captures used real greedy selection and are excluded from these means.

| Worker | Lattice text, 77.11% distinct | Branch text, 100% distinct |
|---|---:|---:|
| Branch order | 367.4 / 10.31 | 343.8 / 10.19 |
| Linear | 360.0 / 9.57 | 334.0 / 9.50 |
| Lattice with prompt-only lookup | 361.4 / 10.82 | 350.1 / 10.87 |
| Lattice with all committed history | 403.3 / 11.46 | 352.7 / 11.19 |
| qwen4_fast hybrid | 436.8 / 10.55 | 382.2 / 10.29 |

Allowing reuse of generated history gained **11.6% on the repetitive text and 0.7% on the branch text** compared with the identical prompt-only policy. On the repetitive text the prompt-only worker attempted one wide pass and accepted zero of 63 proposals. Full history accepted 1,085 of 1,291. On the branch text Lattice gained 2.6% over the branch worker itself. A fully distinct set of 512-character windows still permits shorter matches.

Seppia needed 886 and 1,038 rounds. qwen4_fast averaged 889 and 1,041.5. The faster engine therefore finished each round about 0.9 ms sooner on both texts while advancing nearly the same number of tokens. It also used more lookup rounds, 43 and 31 versus 21 and 17. This narrows the performance question to how quickly the engines propose, verify and commit a similar amount of work. These timings do not establish which kernels account for the full gap. A CPU-only build overlapped part of this replay series.

## Accuracy gate

All eight paired candidates passed the 155/164 minimum. Lattice changed 42 completions relative to branch order. It gained HumanEval/83 and /130 and lost /132. Relative to linear it changed 49 completions and also gained /93. Budget and Bridge had the same pass set as Lattice with 22 and 20 different completion hashes. Resident, Graph and Packed reproduced all 164 Lattice completions. Repair and Batch matched each other on all 164, changing 35 from branch order, gaining /83 and losing /108 and /132. The [per-task file](hybrid-he.csv) includes 1,312 new generations.

## What the workers do

All experiments use native Windows on the local 32 GiB RTX 4080, the same Unsloth UD-IQ4_XS GGUF, host embedding and PLE table, BF16 dense policy, FP8 target KV and an INT8 seven-slot DFlash2 draft. Quantized GGUF tensors can retain their native format under that policy. In particular the output weight is Q6_K. The [linear control](qsa-tail.md) repairs sparse-index history and overlaps shared and routed experts during decode. The [branch-order control](branch-order.md) also evaluates a seven-node tree and reproduces the linear expert addition order along each surviving branch. All new workers inherit those fixes.

* **Graft** indexes four recent endpoints per hashed four-token suffix. It checks actual IDs backwards, requires at least six matching tokens and reads only committed history, including the known anchor. Matching DFlash2 candidates receive a logit boost of 0.35 per matched token beyond five, capped at 16 matches. A missing token can enter the frontier with a capped probability. Only nodes still following the history suggestion get its next token. The target still chooses the output.
* **Lookup** can skip the draft pass and verify 16, 32 or 64 rows including the anchor. It starts on a 12-token match, admits shorter continuations of successful runs, and adjusts the window after full accepts and early misses. It never pads a span with fabricated history. It updates the draft's observed IDs and commits the verified taps even when it skips proposal generation. A rejection restores the checkpoint and forwards the retained rows again.
* **Repair** keeps the lookup policy and avoids that second full target pass. During wide verification it captures raw and convolved GDN inputs, gates, PLE history inputs and sparse-index keys. Rollback restores the checkpoint, shifts the three convolution positions and nine PLE positions, restores valid raw index slots, then reruns only the recurrent update for each of 30 GDN layers on the retained projections. The accepted KV, complete pooled blocks and taps remain usable. New material fits in the inactive tree snapshot arena. The persistent KV format and context limit are unchanged.
* **Budget** uses the same repair with up to 32 exact history tokens. It estimates the per-token continuation probability separately for matches of 12–15, 16–23 and 24–32 tokens. Its successes and failures start at (47, 3), (96, 4) and (147, 3). Each accepted wide draft adds a success. A rejection adds one failure. A full window has no observed failure. For each feasible width it divides the expected advance, the sum of powers of that probability from zero to width minus one, by a fixed cost estimate of 26, 30 or 36 ms. It keeps the tree unless the best estimate exceeds 0.55 tokens/ms. These are tuning assumptions. Keeping measured wall time out of the choice avoids timing-dependent sampling differences.
* **Batch** adds the tiled Q6_K vocabulary projection to Repair. **Bridge** combines that projection with Budget and verifies a direct seven-token copy on the narrow path if a strong match falls short of wide admission. **Lattice** also changes tree construction. It uses a proposal temperature of 1.25, a 0.95 depth discount, at most four children per parent and a fixed seven-node budget. The target is still greedy. These are adaptations of qwen4_fast ideas to Seppia's verifier.
* **Resident** materializes a second copy of 390 projection weights in BF16 for eligible linear operations above eight rows. The cache includes GDN, sparse attention, shared and hyper-connection projections. Small decode graphs retain the original path. The extra 3,494,379,520 bytes raised the measured 32K board peak from 20,406 to 23,740 MiB. The approximately 11 ms lower mean TTFT came with no measurable decode gain.
* **Graph** supplies the known proposal count to the host and captures target argmax and the result download inside the narrow CUDA graph. It still synchronizes before the host accepts tokens. It lost 1.7% live at identical output and gained nothing on either matched continuation. **Prompt** keeps Lattice's proposal policy and indexes only the original prompt. It still tests the current suffix against that index.

## How to read the evidence

The live test primes the real SWE-bench Verified `django__django-10554` prefix before appending a turn. All 34 live measurements report 32,790 reused and 8,205 fresh tokens. TTFT starts with the second HTTP request and ends with the first nonempty reasoning or answer text. Output speed divides the remaining 4,095 tokens by the elapsed time after that first token. The prime is separate. High thinking is enabled. A repeated run counts distinct overlapping character windows of lengths 32, 128 and 512 and checks the streamed text hash. Copying code can be useful. Repetition limits how far the timing results generalize.

For matched timing each engine runs its actual proposal, target evaluation and argmax. A separate diagnostic binary substitutes the saved decision after verification and before acceptance and repair. The first comparison uses the original qwen4_fast and Seppia 4,096-ID continuations. The second uses the new Lattice and branch-order streams. The harness checks all IDs and the streamed bytes. Matching text controls for easier answers. It does not demonstrate achievable live speed. The `wide_ms` counter covers the host-observed wide call through the result download. The `repair_ms` counter measures host submission and can include waits. It is unsuitable as a standalone GPU timer.

HumanEval uses all 164 prompted problems once per measured worker with an 8,192-token context, at most 512 output tokens, no thinking, greedy verification and zero cache reuse. This is nearly deterministic. Different verification widths and reduction orders can change rounding, the selected token and the remainder of a completion. A one- or two-task gain needs more evidence before treating it as an accuracy advantage. The task-level records include output and test-program hashes and isolated verdicts. Django is a performance workload with no accuracy claim.

## State and kernel checks

[Selective repair](hybrid-state.csv) had zero mismatches in 496 checks on short and cached prompts. Every position modulo four was covered at widths 16, 32 and 64. The full-width reference is the original forward pass. Partial checks recompute GDN convolutions from raw projected inputs and the checkpoint, run the clipped recurrent calculation and compare the entire GDN arena. A host reference shifts PLE and valid sparse-index slots. This checks retained state under the original projections. Re-running every target layer at a different batch width can change those projections.

The original wide head reads Q6_K weights and synchronizes for each eight-row slice until a mismatch. The new kernel loads a tile once with asynchronous copies and runs signed INT8 `m16n8k32` matrix operations on two or four independent eight-row panels of Q8_1 activations. It preserves the original warp reduction order, applies BF16 rounding, computes all panels even on a miss and downloads the argmax IDs together. A first prototype used Seppia's 2,304-column soft-capped epilogue. The logit comparison caught the error on the first slice. Qwen4's 2,048 columns use the ordinary GEMV epilogue. That prototype also needed stack storage and was excluded from all throughput results.

The corrected kernel matched [317,849,600 logits](hybrid-head.csv) bit for bit. The [CUDA event samples](hybrid-head-time.csv) project all rows on the same real hidden states in sliced, tiled, tiled, sliced order after warmup. Each cell is the median of 20 projections, excluding argmax and downloads.

| Rows | Eight-row slices | Tiled | Speedup |
|---:|---:|---:|---:|
| 16 | 1.339 ms | 0.695 ms | 1.93× |
| 32 | 2.666 ms | 0.864 ms | 3.08× |
| 64 | 5.316 ms | 1.675 ms | 3.17× |

The [SM89 resource audit](hybrid-resources.csv) found 8 and 16 static `IMMA.16832.S8.S8` instructions and four `LDGSTS` instructions in the respective tiled specializations. The ten audited specializations had zero stack, local allocation and spill instructions. The end-to-end effect is smaller. The earlier head can skip trailing slices on rejection, and the vocabulary projection is only part of a wide pass. At identical live text, the mean time inside wide verification fell from 1,385 to 1,354 ms between Repair and Batch. Decode rose roughly 1%. On the original replays the gains were 0.5% and 0.3%.

## Where wide verification spends time

The [Nsight Systems spans](hybrid-profile.csv) start at the first GDN input save and stop at the end of the tiled output projection in each wide pass. They exclude the start of the first layer, final argmax, download and subsequent repair. Each trace used the same live hash, twenty 64-row passes and one 32-row pass. The [kernel totals](hybrid-kernels.csv) count every launch. Busy time counts overlapping kernel intervals once. An interval with no recorded kernel can include transfers, launch gaps and profiler overhead.

The Lattice trace contained 51,394 launches across 919.2 ms of these spans. Kernels occupied 718.4 ms. Routed expert `wgemm_q8_kernel` took 417.0 ms across 1,680 calls. The tiled head took 33.5 ms, sparse attention 29.0 ms and index scoring and selection 5.5 ms. The latter two are small fractions of this particular wide verification workload. The steady narrow decode graphs have a different mix.

**The BF16 cache missed the expensive conversions.** Seppia's `run_linear_bf16` first considers small-row GEMV and then a quantized prefill path starting at 64 rows on SM89. The BF16 cache hooks the final fallback. It reduced ordinary dequantization calls from 409 to 23 but left all 7,760 FP8 weight conversions in place. Those conversions took 96.5 ms with either build. BF16 dense is the loading policy. It still allows this existing FP8 arithmetic on eligible wide projections.

**Packed** caches the FP8 operands and row scales produced by Seppia's existing conversion kernel for eligible, unpadded matrices. It allocates 1,582,087,680 extra bytes for 310 matrices. It keeps the BF16 dense policy, activation quantization, FP8 KV, original GEMM, small-row paths and fallback. The cache is populated at initialization, outside request timing. This trades memory and startup work for fewer launches at 64 rows and during prefill.

| Traced quantity across 21 wide passes | Lattice | Resident | Packed |
|---|---:|---:|---:|
| Individual kernel launches | 51,394 | 51,008 | 45,254 |
| FP8 weight conversions | 7,760 | 7,760 | 1,620 |
| FP8 weight conversion ms | 96.5 | 96.5 | 17.1 |
| Any kernel active, ms | 718.4 | 716.1 | 643.2 |
| No kernel active, ms | 200.8 | 203.6 | 218.6 |
| Total measured spans, ms | 919.2 | 919.6 | 861.8 |

On the original fixed continuations Packed reduced mean unprofiled wide-call time from 1,227 to 1,100 ms and from 909 to 821 ms. Whole-stream throughput was inconsistent. The qwen4_fast text ran at 373.3 and 414.3 tok/s, and the Seppia text at 337.8 and 363.3. The slower trials spent roughly one additional second outside the wide calls, despite the same output, round counts and acceptance. We have no isolated cause for that variability.

### Paired live follow-up for the operand cache

The first group ran Packed, Lattice, Lattice, Packed. After seeing a slow first trial, we reversed that order for the second group. All eight trials had the same response hash and cache hit. The first Packed run primed in 5.84 s, reached the first delta at 918 ms and decoded at 355.9 tok/s. We kept it in the mean.

| Four fresh processes per worker | Individual live tok/s | Mean tok/s | Median tok/s | Mean TTFT | Median TTFT | Mean wide time |
|---|---|---:|---:|---:|---:|---:|
| Lattice | 402.7, 401.1, 405.2, 405.6 | 403.7 | 404.0 | 758 ms | 761 ms | 925 ms |
| Packed | 355.9, 408.4, 408.2, 409.6 | 395.5 | 408.3 | 786 ms | 742 ms | 827 ms |

Packed saved about 98 ms inside wide verification. Its second pair averaged 408.9 tok/s versus 405.4 for Lattice. The slower first trial and depth sweep make the end-to-end benefit uncertain. The base Lattice worker uses less VRAM and cleared both performance thresholds in every paired trial.

## Context depth and cache hits

The [depth sweep](hybrid-matrix.csv) contains one fresh response per cell, separate from the speed pairs above. Entries show **first delta in ms / decode tok/s**. The [branch](tree-path-matrix.csv) and [linear](qsa-tail-matrix.csv) columns are prior same-card controls. Lattice, Resident and Packed produced identical text on all 15 sweep requests.

| Cached | Branch | Linear | Budget | Lattice | Resident | Packed | Lattice wide hits / proposed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 726 / 359.0 | 703 / 324.2 | 747 / 387.7 | 735 / 352.4 | 720 / 354.6 | 707 / 329.0 | 356 / 1,008 |
| 32K | 769 / 344.9 | 760 / 367.1 | 768 / 334.8 | 766 / 402.9 | 756 / 405.3 | 742 / 405.3 | 1,085 / 1,291 |
| 64K | 764 / 355.3 | 804 / 330.7 | 762 / 328.3 | 788 / 302.6 | 775 / 302.9 | 749 / 285.6 | 7 / 189 |
| 128K | 796 / 356.2 | 813 / 318.2 | 810 / 306.3 | 820 / 312.0 | 806 / 312.3 | 798 / 296.8 | 262 / 787 |
| 256K | 882 / 346.1 | 884 / 316.3 | 887 / 325.5 | 890 / 300.0 | 875 / 298.2 | 869 / 288.5 | 548 / 1,669 |
| 512K | 1,050 / 282.8 | 1,052 / 289.0 | 1,068 / 276.1 | 1,064 / 276.5 | 1,032 / 275.4 | 1,039 / 264.5 | 311 / 630 |

All 20 positive-depth hybrid requests reused the full prefix plus 22 template tokens and processed 8,205 fresh tokens. The zero-depth input had 8,214 tokens. At 512K, Lattice took 51.91 s for the separate prime. The server retained 524,310 tokens, leaving 4,053 outputs after the new input and eight reserved positions at 536,576 capacity. Board peaks were 25,366 MiB for Lattice, 28,700 MiB for Resident and 26,876 MiB for Packed. Packed primed 512K in 50.67 s, saving 1.24 s, then lost 4.4% in decode speed versus Lattice. The FP8 KV cache fit without evicting the requested prefix. These totals include weights, workspaces and other board use. They are sampled at 500 ms intervals. Some short HumanEval timing requests fell between samples and have blank telemetry.

**The 32K win did not generalize to the longer live prompts.** Lattice lost 14.8% to the earlier branch control at 64K and 2.2% at 512K. At 128K and 256K all 13 and 27 wide calls needed repair respectively. Separate continuations and a single measurement per depth limit attribution. The sweep also ran HumanEval/0, /32 and /161 three times for timing only. Those nine requests are separate from each full accuracy pass.

## What the next speed target costs

At unchanged output, going from 406.1 to 425 tok/s would require saving 449 ms per 4,095 decode tokens. Reaching 445 would require 882 ms. Those are approximately half and 97% of the 910 ms spent in wide calls. Even making all wide calls free on the original Seppia text gives only about 393 tok/s, using its 909 ms of wide work. Tuning the head further cannot close this gap alone.

At the observed 4.62 tokens per round the live budget is 10.87 ms per round for 425 and 10.38 ms for 445. The next work should prioritize the common narrow tree rounds, particularly routed expert operations and the draft-to-target handoff. Compare cost per accepted token with the linear control and hold both continuations fixed. Reject changes that fail the HumanEval gate. The [CUDA graph controls](graph-overhead.md) show why a gap visible in a node-level profile needs independent timing before counting it as removable CPU overhead.
