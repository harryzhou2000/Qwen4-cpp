# Matching the branch-order Django continuation on the RTX 4080

The [subsequent kernel comparison](branch-phase.md) reduced the gap to 3.49% with Strided and repeated both controls.

[Replay trials](branch-match-matched.csv) · [Live trials](branch-match-live.csv) · [HumanEval](branch-match-he.csv) · [Nsight Systems](branch-match-profile.csv) · [Kernel times](branch-match-kernels.csv) · [Reproduction](branch-match-reproduction.md)

**Seppia Ready averaged 355.7 tok/s on the identical continuation, up 2.5% from Lattice and 4.85% behind qwen4_fast hybrid.** The final controls averaged 347.0 and 373.8 tok/s respectively. We explicitly enabled the CPU n-gram page reader for every Seppia process in [pairing 4](#same-page-reader-settings). Ready passed both gates with **157/164 HumanEval** and **762 / 772 ms live TTFT**. It trails the historical 382.2 tok/s target by 6.9%.

For this 64 GiB host, use **Handoff with the reader enabled** for faster startup. Its matched speed was within 0.2 tok/s of Ready and it reached the first live token in 742 and 760 ms after switching engines. Choose Ready when the service needs to [check the read before serving](#why-first-token-latency-sometimes-exceeded-800-ms). Both remain opt-in.

## Same 4,096 token IDs, same streamed bytes

![All four replay measurements per worker in each fresh pairing](branch-match.svg)

The [historical pair](hybrid-cross.csv) on this continuation averaged **382.2 tok/s for qwen4_fast hybrid and 352.7 for Lattice**. We remeasured both alongside Compact. Each cell under A and B lists two trials on one fresh server, with a separate prime before each. Order A was Lattice, Compact, qwen4_fast. Order B reversed it. One GPU job ran at a time. The paired runs had no concurrent builds or profilers.

| Worker | A, tok/s | B, tok/s | Mean | Median | Rounds | Mean ms/round |
|---|---|---|---:|---:|---:|---:|
| Seppia Lattice | 323.2 / 345.4 | 336.2 / 345.1 | 337.5 | 340.7 | 1,038 | 11.698 |
| Seppia Compact | 342.5 / 349.3 | 305.1 / 350.1 | 336.8 | 345.9 | 1,029 | 11.855 |
| qwen4_fast hybrid | 371.8 / 372.9 | 373.0 / 373.0 | **372.7** | **372.9** | 1,041–1,044 | **10.545** |

Compact's mean was 9.6% below the contemporary reference. Even the second replay in each process averaged only 349.7 against 372.9 tok/s. The slower first runs matter on a desktop. All timings above include them. Comparing with the older session alone would mix engine changes with a change in the reference itself.

**Pairing 2** tested Handoff, which adds on-chip storage for recurrent parents and coalesces small transfers. We ran Handoff, qwen4_fast and Lattice, then reversed the order. These measurements use new processes for both controls.

| Worker | A, tok/s | B, tok/s | Mean | Median | Rounds | Mean ms/round |
|---|---|---|---:|---:|---:|---:|
| Seppia Lattice | 301.9 / 345.3 | 341.3 / 346.1 | 333.7 | 343.3 | 1,038 | 11.862 |
| Seppia Handoff | 350.5 / 354.0 | 308.5 / 353.3 | **341.6** | **351.9** | 1,029 | 11.690 |
| qwen4_fast hybrid | 372.2 / 372.4 | 371.7 / 372.0 | **372.1** | **372.1** | 1,041–1,043 | **10.559** |

Handoff beat Lattice in three of four paired trials and lost all four to qwen4_fast. On the two second requests per worker, the means were 353.6, 345.7 and 372.2 tok/s for Handoff, Lattice and qwen4_fast. The roughly 5% deficit after warmup persists. Handoff already advanced **3.98 tokens per round** against about 3.93 for qwen4_fast. The remaining problem is the cost of each verification round.

**Pairing 3** added a startup wait for the CPU n-gram table to Handoff. We ran Lattice, qwen4_fast and Ready, then reversed the order. As in the other pairings, each process primed twice and generated two continuations.

| Worker | A, tok/s | B, tok/s | Mean | Median | Rounds | Mean ms/round |
|---|---|---|---:|---:|---:|---:|
| Seppia Lattice | 340.1 / 342.8 | 298.9 / 343.9 | 331.4 | 341.5 | 1,038 | 11.945 |
| **Seppia Ready** | 352.0 / 352.1 | 351.9 / 352.4 | **352.1** | **352.1** | 1,029 | 11.302 |
| qwen4_fast hybrid | 372.3 / 371.2 | 371.9 / 370.9 | **371.6** | **371.6** | 1,040–1,043 | **10.584** |

Ready beat Lattice in all four trial positions and lost to qwen4_fast in all four. The 298.9 tok/s Lattice trial directly followed qwen4_fast and raised the apparent benefit of the startup change. Comparing only second requests, Ready averaged 352.3 versus 343.4 for Lattice and 371.0 for qwen4_fast. That leaves a **2.6% gain over warm Lattice**. Two processes per worker are too few to estimate tail latency or separate small kernel effects from desktop load.

### Same page reader settings

**Pairing 4** is the primary comparison. The preceding live tests showed that enabling Seppia's CPU page reader could affect the first timed request. In pairing 3 the benchmark forced it on only for Ready. We repeated the measurement with `SEPPIA_PLE_PREFAULT=1` for Lattice, Ready and Handoff. Ready also waits for completion. Order A was Lattice, Ready, Handoff, qwen4_fast. Order B reversed it. Both orders include first and second requests.

| Worker | A, tok/s | B, tok/s | Mean | Median | Rounds | Mean ms/round |
|---|---|---|---:|---:|---:|---:|
| Seppia Lattice | 346.6 / 347.5 | 346.1 / 347.8 | 347.0 | 347.0 | 1,038 | 11.369 |
| Seppia Handoff | 355.5 / 354.6 | 355.2 / 356.5 | 355.5 | 355.4 | 1,029 | 11.196 |
| Seppia Ready | 355.2 / 355.3 | 355.7 / 356.4 | **355.7** | **355.5** | 1,029 | 11.189 |
| qwen4_fast hybrid | 373.0 / 372.3 | 375.3 / 374.6 | **373.8** | **373.8** | 1,041–1,043 | **10.514** |

Both new Seppia workers beat Lattice and lost to qwen4_fast at every trial position. Ready's advantage over Lattice ranged from 2.25% to 2.79%. **The 6.2% difference between the means in pairing 3 overstates the steady decode gain.** Handoff and Ready made the same number of proposals and accepted the same number of tokens. The measured difference between the two is smaller than their run-to-run variation.

### Workload and replay checks

The input is the same SWE-bench Verified Django 10554 trajectory on the modified 32 GiB SM89 RTX 4080. Each 40,995-token prompt reused 32,790 tokens on Seppia and 32,768 on qwen4_fast. This leaves 8,205 and 8,227 tokens to process respectively. The engines have different checkpoint boundaries. Throughput counts the 4,095 tokens after the first nonempty HTTP delta.

The [branch-order source](branch-order.md) was generated normally and captured by the diagnostic worker. An [independent copy check](branch-match-copies.csv) found a longest nonoverlapping repeat of 356 characters and 15,626 distinct 512-character windows out of 15,626. Of those, 138 occur in the input. Both replay binaries still propose, evaluate target logits and run argmax. They substitute a saved decision before acceptance, commit and repair. Only committed history and the anchor are available to the lookup and selector. This times verification on the same continuation. It cannot establish what the model would have written by itself.

The harness checks the captured ID file before launch, compares every emitted ID to the file, and validates the streamed UTF-8 digest. **All 113 unprofiled timings** in the matched table passed, including 52 paired trials. The public tables retain hashes and counters. The private prompt, completions and ID tape stay under the ignored runtime directory.

| Digest | SHA-256 |
|---|---|
| 4,096 little-endian signed 32-bit IDs | `5743919fdeda4ad166a8bd9e5feafce98a3ab0f0775d5c14d29fe022b6327597` |
| Streamed text | `856eb046c552c52f68286fb446e1a69ff2128df5a83750a42048e29b671e9f46` |

## Live generation and the accuracy gate

These requests had no supplied tokens. We ran Compact, Lattice and qwen4_fast, then reversed the order with fresh processes. The three workers produced three different answers. Each reproduced its own hash in both orders. All six exhausted the 4,096 tokens in reasoning, so the timings offer no estimate of time to a visible answer or Django correctness.

| Worker | TTFT ms | Output tok/s | Longest nonoverlapping repeat, characters | Duplicate 512-character windows | HE /164 |
|---|---|---|---:|---:|---:|
| Compact | 764 / 772 | 314.3 / 290.1 | 162 | 0 / 15,774 | 157 |
| Lattice | 793 / 960 | 316.8 / 342.9 | 2,818 | 3,538 / 15,457 | 157 |
| qwen4_fast hybrid | 970 / 968 | 433.0 / 432.8 | 1,382 | 1,741 / 17,609 | 152 |

An additional Compact qualification run produced that same hash at **753 ms and 228.6 tok/s**. The GPU samples showed reduced utilization. We have no isolated cause. All three Compact first deltas met 800 ms. Peak sampled board use in the live pairs was 22,140 MiB for Compact, 20,614 MiB for Lattice and 27,396 MiB for qwen4_fast.

The difference in repeated text has a direct performance consequence. In each live Lattice response, 21 wide passes retained 1,085 of 1,291 draft tokens. Compact used seven and retained just 109 of 441. Fewer long copies contributed to lower live throughput. Neither result should be substituted for a fixed-text measurement.

### Why first-token latency sometimes exceeded 800 ms

The second live pairing ran Handoff, qwen4_fast, Lattice, then reversed that order. Handoff reached **773 / 995 ms** and **283.8 / 260.4 tok/s**. Its separate qualification run reached **757 ms and 223.6 tok/s**. All three produced the same answer as Compact, including its 162-character longest repeat. Lattice reached 1,004 / 791 ms and 331.6 / 387.3 tok/s. qwen4_fast reached 977 / 982 ms and 427.9 / 428.5 tok/s. Handoff missed the latency gate in one of three trials.

The three Seppia latency misses in the two live pairs occurred on every transition from qwen4_fast to Seppia. All reused the requested prefix. The separate prime rose from about 2.9 s to 5.86–6.48 s. The slow Handoff request spent 970 ms inside prefill alone. This suggested the file-backed CPU n-gram table could still be loading.

**Ready** makes Handoff wait for Seppia's asynchronous page reader before declaring the server ready. The reader touches the whole host PLE table, independent of the request. It does not pin the pages or move the table onto the GPU. We explicitly enabled the reader for Ready, then repeated the experiment with Handoff and the same override to isolate the wait. Each trial below ran immediately after a fresh qwen4_fast hybrid response. These one-way transitions test startup behavior separately from the reversed-order speed comparisons.

| Seppia after qwen4_fast | Engine ready, s | Page read, s | Prime, s | TTFT, ms | Live tok/s |
|---|---:|---:|---:|---:|---:|
| Handoff, automatic | 5.3 | Unmeasured | 6.481 | 995 | 260.4 |
| Ready A | 7.2 | 1.837 | 2.893 | 762 | 317.7 |
| Ready B | 7.1 | 1.761 | 2.882 | 772 | 317.7 |
| Handoff, reader enabled A | 5.8 | Asynchronous | 2.932 | 742 | 320.9 |
| Handoff, reader enabled B | 5.7 | Asynchronous | 2.940 | 760 | 319.5 |

Ready logged all 11,520,258,048 bytes read before each request. **Explicitly enabling the reader sufficed in both Handoff controls.** Waiting added about 1.4 seconds to startup relative to those controls, with no observed latency advantage. We did not log the automatic reader's decision in the original slow run, and these small samples cannot establish a latency bound under memory pressure. Use the override only with enough host memory.

All four forced-reader responses matched Compact byte for byte, with zero repeated 512-character windows. The two qwen4_fast responses preceding Ready ran at 429.4 and 431.7 tok/s with 962 and 973 ms TTFT and the same 1,382-character repeat as before. All responses contained only reasoning. Ready peaked at 22,130 MiB of sampled board use in both tests.

### HumanEval

Compact, Handoff and Ready each generated all 164 HumanEval completions once with greedy speculative verification, thinking disabled, 8,192-token capacity, a 512-token output cap and zero cache hits. The runs are nearly deterministic. All three scored **157/164**. Every response and graded program hash matched [Lattice](hybrid-he.csv), so the isolated grader could reuse all program verdicts after running its controls. The Lattice and [qwen4_fast](crossed-replay.md) accuracy results in the table are prior same-card controls. A change to these seven-node trees can alter a live response through batch width, floating-point reductions or the subsequent state even under greedy verification.

## Changes and costs

All Seppia experiments start from the pinned [Lattice implementation](hybrid.md). They keep the Unsloth UD-IQ4_XS target, IQ4_XS expert up and Q4_K down weights, BF16 dense policy, FP8 KV, seven DFlash2 slots, [branch-specific expert addition order](branch-order.md), sparse indexer tail repair and the overlapping shared expert stream. The Seppia draft uses INT8 except in the explicit draft precision screen. Dense policy describes weight loading. Eligible wide projections still use the existing FP8 operations. The qwen4_fast reference retains its own INT8 KV and Q4 draft.

**Compact** combines an adaptive selector and the existing prepacked FP8 projection cache. After building the same best-first tree, the selector estimates tokens per millisecond for prefixes of three, five and seven nodes. Adding the anchor gives four, six or eight verification rows. The estimated reward is one plus cumulative proposal mass. The costs in ms are 8.95 plus a scale times 0, 0.72 or 1.43. Compact uses scale 0.5. Every retained node keeps its parent. The cache adds 1,582,087,680 bytes of device storage at startup.

On the fixed text this moved Seppia from 9,207 to 9,153 verified rows, 1,038 to 1,029 rounds and 532 to 623 accepted wide proposals. The changes saved nine rounds and about 35 ms in wide calls. They barely reduced narrow width, from 7.98 to 7.95 rows. The 305.1 and 350.1 tok/s trials had the same counts and spent 701 and 714 ms inside wide calls. Their two-second wall-time difference arose elsewhere.

### Kernel and scheduler screens

These are exploratory, sequential measurements. Some CPU builds overlapped the screens. The [raw trials](branch-match-matched.csv) retain slow starts and every repeat. Small differences have weak evidence. Only the explicit paired tags above support the main comparison.

| Experiment | Result on the same continuation |
|---|---|
| Width scales 0.5, 1 and 1.6 | Trim reached 359.3 tok/s in its fastest trial. Prune used only 5.39 narrow rows on average but needed 1,168 rounds and reached 336.7. |
| Q8 operand tiles | Warp packed 90 projections into 16 × 32 INT8 MMA tiles, adding 574 MiB. Its two trials ran at 343.2 and 354.7. More reduction warps, extra Q4_K prefetch and trimming topped out at 347.7. |
| Sparse scoring | BF16 tensor cores scored committed groups. The original path-aware scorer handled each node's tail. Score and Scoretrim peaked at 354.3 and 353.7. |
| Q4_K down | Overlapping two 256-column panels with BF16 MMA retained 1,038 rounds but peaked at 343.6. The INT8 activation variant kept the eight-warp branch reduction and changed the arithmetic before it. Its best result with trimming and the projection cache was 347.6. |
| Proposal distribution and earlier lookup | Deep and Broad reached 343.6 and 337.3. Early accepted 632 wide proposals, but spent 970 ms on wide passes in one trial. Early and Local peaked at 341.4 and 343.4. |
| On-chip GDN parents | One FP32 parent in registers or two in shared memory, with global fallback for additional nonadjacent parents. Register and Shared reached 352.4 and 353.5. |
| Transfers and scheduling | Handoff builds on Shared. It sends IDs, positions and tree paths in one upload, then reads draft count and tokens together. Both decision barriers remain. The screen ran at 349.8 / 353.9. Process-local CUDA spin scheduling ran at 350.7 / 353.4. |
| IQ4_XS gate and up projections | Pairedload issued asynchronous copies for both rows into separate shared buffers and reduced the block from 20 to 12 warps. Aheadup prefetched the up row and the next gate row into L2. Both kept Ready's DP4A arithmetic, 1,029 rounds and 9,153 verified rows. They averaged 352.3 and 350.8 tok/s against 353.8 for Ready. Neither improved throughput. |
| DFlash2 draft precision | On the same Ready executable, INT4 averaged 347.8 tok/s in 1,061 rounds, INT8 averaged 356.3 in 1,029 and BF16 averaged 339.4 in 1,041. INT4 saved about 0.07 ms per round but required 32 more rounds. Only the INT8 configuration advanced to the live and HumanEval comparisons. |

### Where the time goes

Nsight Systems sampled the beginning of full hash-checked replays. The exporter takes consecutive draft-selector completions, skips the first two intervals and keeps cycles with one target argmax and no identified wide pass. Kernel activity is the union across streams. Individual kernel totals can overlap. [Node instrumentation](graph-overhead.md) materially increases launch time on this machine, so these intervals are diagnostic.

| Sample per narrow round, ms | Lattice | Compact | Shared | qwen4_fast |
|---|---:|---:|---:|---:|
| Sampled cycles | 85 | 98 | 99 | 112 |
| Any GPU kernel active | 10.408 | 10.707 | 10.582 | 9.720 |
| Routed expert up | 2.198 | 2.247 | 2.267 | 2.186 |
| Routed expert down | 1.455 | 1.488 | 1.443 | 1.183 |
| Recurrent update | 0.496 | 0.501 | 0.484 | 0.364 |

The two engines group operations differently. In particular, qwen4_fast also has a separate recurrent commit kernel. These rows illuminate the schedule without establishing an additive savings estimate. The Q8 layout change took 1.421 ms against 1.430 ms for the original projections. Keeping two parents on chip reduced the observed recurrent function by 0.017 ms relative to Compact.

[Nsight Compute](branch-match-ncu.csv) profiled one narrow Compact Q4_K down-projection in a separate 64-token live request on the cached prompt. The kernel read 24,228,224 bytes from DRAM in 43.104 µs, about 562 GB/s. DRAM throughput was 81.48% of sustained peak, SM throughput was 23.52% and achieved occupancy was 27.66%. This launch was much closer to the memory ceiling than the compute ceiling. That is consistent with the extra prefetch and INT8 arithmetic failing to improve whole-stream performance. One launch on an unlocked desktop GPU cannot characterize all layers. The tool replayed it seven times and backed up device memory to host. Its request time is excluded from every performance result.

In pairing 4, Ready took 11.514 seconds to decode the final 4,095 tokens, against 11.801 for Lattice and 10.956 for qwen4_fast. Of the 287 ms saved over Lattice, about 40 ms came from time inside wide verification. The remainder includes fewer rounds and lower aggregate cost outside the wide calls.

At 1,029 rounds, 373.8 tok/s requires **10.65 ms/round** and 382.2 requires **10.41 ms/round**. Ready averaged 11.189 ms. It needs to save **0.558 seconds per continuation** to catch the paired reference and **0.800 seconds** to catch the historical one. Its 18 wide calls took 0.706 seconds in total. With the same proposal decisions and wide-call cost, the other 1,011 rounds need to save **0.552 ms each** to match the paired reference. The screens give little reason to further increase lookup frequency or rely on spin scheduling.

## Verification limits

The live builds passed all 38 CPU and selector tests, the standalone lookup checks, sparse attention and routed expert GPU suites. Handoff and Ready also ran the GDN suite. The selector resource audit reported no stack or local allocation and no local spill instructions. The original fixed-width test initially failed because the new cost rule selected five nodes on flat logits. The revised tests exercise pricing explicitly and still require the full topology and graft behavior at zero marginal cost. The offline verifier also enumerates 11,828 combinations of tree shapes and parent storage policies, including 20,841 fallback reads. This checks the indexing logic. The rejected arithmetic variants received replay screening only. Neither a forced ID match nor an unchanged round count establishes bitwise equivalence of intermediate tensors.
