# Seppia IQ4 on the fixed Django continuation

The follow-up [FullTree and TreeConv comparison](branch-carry.md) uses the same capture with new pairs and full HumanEval passes. The results below describe the earlier Strided and Index experiments.

[Matched trials](branch-phase-matched.csv) · [Live responses](branch-phase-live.csv) · [HumanEval](branch-phase-he.csv) · [Nsight Systems stages](branch-phase-profile.csv) · [Kernels](branch-phase-kernels.csv) · [Reproduction](branch-phase-reproduction.md)

**Strided reached 360.0 tok/s, 3.96% above Lattice and 3.49% below qwen4_fast hybrid.** Strided is an opt-in Seppia build with a new sparse scorer and a different in-memory layout for recurrent input projections. It passed the primary accuracy gate at **157/164 HumanEval** and reached the first token in **762–767 ms** in three live trials. The throughput target remains open.

![Four trials for each engine and a breakdown of the remaining GPU time difference](branch-phase.svg)

## Matched timing

We used one modified 32 GiB RTX 4080, SM89, on Windows. Each worker served the same SWE-bench Verified Django 10554 prompt. The 40,995 tokens include the conversation wrapper. Seppia reused 32,790 tokens and processed 8,205. qwen4_fast reused 32,768 and processed 8,227. Both cache hits matched their engine's checkpoint boundary on every timed request. Each process served two separately primed continuations. Order A ran Lattice, Strided and hybrid. Order B reversed that sequence in new processes. No profiler, other inference job or CUDA build ran concurrently with this comparison.

| Worker | A, tok/s | B, tok/s | Mean | Rounds | Mean ms/round |
|---|---|---|---:|---:|---:|
| Seppia Lattice | 347.0 / 348.5 | 343.8 / 345.7 | 346.3 | 1,038 | 11.393 |
| **Seppia Strided** | **361.6 / 362.4** | **357.9 / 358.1** | **360.0** | **1,038** | **10.959** |
| qwen4_fast hybrid | 374.1 / 374.7 | 371.4 / 371.8 | 373.0 | 1,042–1,045 | 10.523 |

Strided beat Lattice by 3.57–4.20% and trailed hybrid by 3.30–3.68% across the four corresponding trial positions. The historical [382.2 vs 352.7 tok/s](hybrid-cross.csv) comparison came from another session. Using the historical reference alone would put Strided 5.81% behind. The paired comparisons include all first and second requests. Four samples cannot establish tail performance.

The [replay protocol](branch-match.md#workload-and-replay-checks) retains normal proposal, target evaluation and argmax work. It replaces decisions with the captured branch-order continuation before acceptance and state repair. The draft and history lookup see only committed text and the current anchor. Every measured response matched all 4,096 IDs and the UTF-8 digest. Output throughput counts the final 4,095 tokens after the first streamed delta. The [source repetition check](branch-match-copies.csv) found a 356-character maximum nonoverlapping repeat and no duplicate 512-character windows.

| SHA-256 input | Digest |
|---|---|
| 4,096 little-endian int32 IDs | `5743919fdeda4ad166a8bd9e5feafce98a3ab0f0775d5c14d29fe022b6327597` |
| Streamed bytes | `856eb046c552c52f68286fb446e1a69ff2128df5a83750a42048e29b671e9f46` |

## Accuracy and live generation

**Index and Strided each passed 157 of 164 HumanEval tasks.** Both generated fresh greedy completions with DFlash2 enabled, thinking off and a 512-token cap. All 164 completion hashes for each matched Lattice, including failures 91, 97, 101, 120, 127, 132 and 145. The isolated grader reuses verdicts for identical programs. This is one nearly deterministic pass per build. Short HumanEval prompts provide little coverage of the long-context sparse indexer.

These live Django runs used ordinary executables with no replay tape. Each worker reproduced its own output hash in both orders. All six consumed 4,096 tokens in reasoning with no final answer. TTFT measures the first reasoning delta. These runs do not score Django correctness. The new kernels passed the 800 ms target on this sample. The qwen4_fast reference missed that target in both orders.

| Worker | Live TTFT, ms | Live tok/s | Longest repeat, characters | Duplicate 512-character windows | Peak board MiB |
|---|---|---|---:|---:|---:|
| Lattice | 761 / 784 | 393.2 / 394.9 | 2,818 | 3,538 / 15,457 | 20,604 |
| Strided | 767 / 762 | 332.8 / 332.7 | 324 | 0 / 15,485 | 22,624 |
| qwen4_fast hybrid | 959 / 974 | 432.5 / 431.3 | 1,382 | 1,741 / 17,609 | 27,386 |

The large **live throughput regression** versus Lattice coincided with much less copying. Lattice accepted 1,085 of 1,291 wide proposals. Strided accepted 343 of 850. Each produced a different continuation. The extra qualification requests for Index and Strided matched each other byte for byte at 759 and 764 ms TTFT and 334.3 and 336.7 tok/s respectively. No live Strided response showed the 2,818-character repetition. This observation is specific to one prompt.

## What changed

Both builds inherit [Ready](branch-match.md#changes-and-costs). They retain the Unsloth UD-IQ4_XS target, IQ4_XS expert up and Q4_K down, the [branch-specific expert reduction](branch-order.md), BF16 dense loading policy, FP8 KV, sparse indexer rollback repair and shared-expert overlap. The dense policy still permits the existing wide FP8 projection kernels. Seppia used seven INT8 DFlash2 draft slots. qwen4_fast kept its Q4 draft and INT8 KV. Each Seppia process explicitly enabled the CPU page reader. Index and Strided waited for the 11,520,258,048-byte host n-gram read before serving. Startup and prefix priming are separate from cached TTFT.

* **Index** reuses each committed FP8 key across eight queries with BF16 tensor core products. A separate block in the same launch scores the branch-dependent tail in the scalar implementation's order. On the GPU, 15,191,616 committed scores matched Seppia's BF16 scorer and 300 tail scores matched the scalar tree scorer. We checked 384 top-512 rows across three tree shapes, all four pool offsets and group counts through 131,072. The committed accumulation differs from the old scalar tree implementation and can change selected groups.
* **Strided** additionally packs 30 Q5_K matrices of shape 12,288 × 2,048 into 16-row panels on the GPU at load time. The cache uses 519,045,120 bytes (495 MiB) beyond Ready. The original GGUF bits and prefill path stay intact. The eight-row kernel uses INT8 MMA on unpacked Q5_K codes and Q8 activations, with FP32 scale, minimum corrections and reduction in the original warp order. A standalone synthetic CUDA test compared 393,216 BF16 outputs against scalar decoding with and without a row map and both reduction orders. This checks the implemented orders independently. It does not prove identical intermediate states on all real inputs.

### Profiling and regressions

Nsight Systems sampled complete eight-row rounds near the start of separate hash-checked replays. Times are mean microseconds per round over all 40 layers. The exporter partitions the union of GPU kernel spans at layer boundaries and assigns time shared by overlapping streams to the earlier start. It excludes wide passes, the first two intervals and incomplete cycles. [Node tracing inflates launch latency](graph-overhead.md), so the chart uses GPU activity for diagnosis and unprofiled HTTP rates for ranking.

| Worker | Cycles | Embedding + PLE | Hyperconnections | Linear attention | Sparse attention | MoE | Head | Commit + draft | Active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ready | 100 | 91 | 1,060 | 2,280 | 1,404 | 4,039 | 702 | 1,038 | 10,612 |
| Index | 103 | 91 | 1,034 | 2,255 | 1,208 | 4,011 | 702 | 1,012 | 10,313 |
| Strided | 104 | 91 | 1,050 | 2,192 | 1,226 | 4,070 | 709 | 1,024 | 10,362 |
| qwen4_fast | 106 | 89 | 901 | 1,969 | 1,168 | 3,943 | 798 | 1,094 | 9,962 |

Sparse scoring alone fell from 234 µs in Ready to 54 µs in Index. The Q5_K projection went from 1,052 µs in Index to 973 µs in Strided. Variation elsewhere offset this second gain in the sampled GPU totals. The full unprofiled two-request projection screen ran at 361.8 tok/s for Strided and 357.5 for Index. Contiguous took about the same kernel time as Strided but changed FP32 grouping, needed 1,045 rounds and averaged 358.6 tok/s.

The remaining screens used two replays per worker and sometimes overlapped CPU compilation. Treat small differences as inconclusive. Only Index and Strided advanced to live and HumanEval checks.

| Experiment | Mean tok/s and observation |
|---|---|
| Require 16 or 24 matched tokens for wide verification | 358.4 / 359.0 versus Strided 359.4. The 24-token threshold saved one wide call but added two rounds. |
| Shrink the first DFlash2 shortlist tier to 32K or 16K | 358.0 / 352.3 versus 359.4. The 16K experiment needed 1,067 rounds. The full target vocabulary remained available. |
| Process four hyperconnection groups together | 357.6 versus Strided 358.0. The new Q6_K mix kernel used 512 µs per round versus 492 µs in Strided. |
| Process two groups together (Duo), then split Q8 reductions | Duo reached 357.5 versus Strided 359.3. Splitting 40 projections four or eight ways added 340 MiB of panels plus scratch. The variants reached 355.0 / 353.2 and needed 1,043 / 1,044 rounds. |
| Increase DFlash2 candidate count or shorten draft attention | Against Duo at 358.2, taking 32 candidates per slot instead of 16 reached 355.4. Limiting the draft to a 1,024-token attention window reduced round time to 10.85 ms but needed 1,085 rounds and fell to 347.8. |
| Change tree score calibration by depth | Scaling the first slot's score differences by 1.0 and subsequent ones by 0.7 reached 358.3. Reversing those multipliers reached 358.5. Both were close to Duo's 358.2 at a uniform 0.8. |

**Remaining gap.** Strided took 11.376 seconds after the first token, saving 450 ms over Lattice. It still needs to save 398 ms per continuation for the paired hybrid mean or 662 ms for 382.2 tok/s. At 1,038 rounds the corresponding budgets are 10.577 and 10.322 ms/round. Strided already used fewer rounds than hybrid. Its largest measured deficits were linear attention (+223 µs), hyperconnections (+149 µs) and MoE (+127 µs). The output head and commit plus draft were faster by 90 and 70 µs. These are sampled phase differences, not predicted wall-time savings.
