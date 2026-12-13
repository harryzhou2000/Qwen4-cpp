# Seppia FullTree and TreeConv on the RTX 4080

[Fixed replay](branch-phase-matched.csv) · [Live generation](branch-phase-live.csv) · [HumanEval](branch-phase-he.csv) · [GPU phases](branch-phase-profile.csv) · [Kernel times](branch-phase-kernels.csv) · [Reproduction](branch-phase-reproduction.md)

## Matched timing

**Seppia FullTree won all eight positions on the same 4,096-token Django continuation.** It averaged **380.64 tok/s**, 1.06% ahead of qwen4_fast hybrid and 9.07% ahead of Seppia Lattice. FullTree passed **157/164 HumanEval** and reached the first live reasoning token in **742 and 776 ms**. Hybrid still decoded its own response faster, with longer repeated passages. [Build or serve FullTree](branch-phase-reproduction.md#measure-the-selected-workers).

![Matched decode trials grouped by experiment and the separate live Django comparison](branch-carry.svg)

| Candidate comparison | Trials per worker | Lattice tok/s | Candidate tok/s | Hybrid tok/s | Relative to hybrid |
|---|---:|---:|---:|---:|---:|
| [Strided](branch-phase.md) | 4 | 346.28 | 359.98 | 373.01 | −3.49% |
| Delta | 4 | 345.00 | 367.96 | 373.30 | −1.43% |
| Carry | 4 | 344.78 | 373.33 | 376.32 | −0.80% |
| TreeConv, first comparison | 4 | 351.00 | 372.47 | 369.25 | +0.87% |
| TreeConv, confirmation | 4 | 338.67 | 369.48 | 375.83 | −1.69% |
| TreeConv, combined | 8 | 344.84 | 370.98 | 372.54 | −0.42% |
| FullTree, first comparison | 4 | 348.74 | 380.49 | 376.83 | +0.97% |
| FullTree, confirmation | 4 | 349.23 | 380.80 | 376.47 | +1.15% |
| **FullTree, combined** | **8** | **348.99** | **380.64** | **376.65** | **+1.06%** |

FullTree took 10.758 seconds after the first token, saving 114 ms over hybrid and 976 ms over Lattice. It used 1,037 rounds at 10.374 ms per round. Hybrid used 1,042–1,044 rounds at 10.428 ms per round. The corresponding FullTree speed gains over hybrid ranged from 0.70% to 1.32%. With two requests per process, each engine had four launches. These are small samples from one continuation.

| Order | Lattice tok/s | FullTree tok/s | Hybrid tok/s |
|---|---:|---:|---:|
| Lattice → FullTree → hybrid | 348.0 / 349.5 | 380.1 / 380.8 | 376.8 / 376.4 |
| Hybrid → FullTree → Lattice | 348.4 / 349.1 | 379.7 / 381.3 | 377.1 / 377.0 |
| Hybrid → Lattice → FullTree | 348.0 / 349.9 | 380.7 / 381.0 | 377.1 / 376.2 |
| FullTree → Lattice → hybrid | 349.5 / 349.6 | 380.5 / 381.0 | 376.5 / 376.1 |

**The historical rate remains 0.41% higher.** The [382.2 vs 352.7 tok/s](hybrid-cross.csv) result came from a different session. FullTree would need to save another 44 ms per continuation to reach 382.2. Its fastest paired trial reached 381.26 tok/s. The contemporary hybrid control also ran below its historical rate.

TreeConv beat hybrid in only two of eight positions. Its first comparison led by 0.87%, but the confirmation trailed by 1.69%. We kept every trial, including the 325.5 tok/s Lattice and 355.6 tok/s TreeConv observations in that confirmation.

## How the comparison works

We ran Qwen4-35B-A3B Unsloth UD-IQ4_XS on a modified 32 GiB RTX 4080, SM89, under Windows. Each process served SWE-bench Verified Django 10554 with a 32K prefix and 8K follow-up. The wrapper brings the prompt to 40,995 tokens. Every timed cache hit reused 32,790 tokens in Seppia or 32,768 in qwen4_fast, leaving 8,205 or 8,227 tokens to process. All Seppia controls enabled the CPU page reader. The optimized builds waited for the full 11,520,258,048-byte host n-gram table before serving. Startup and prefix priming are outside cached TTFT.

Seppia kept the [branch-specific expert addition order](branch-order.md), IQ4_XS expert up and Q4_K down weights, BF16 dense loading policy, FP8 KV, repaired sparse indexer, shared-expert overlap and seven INT8 DFlash2 draft slots. Eligible wide projections still use FP8 arithmetic. The hybrid reference kept its own Q4 draft and INT8 KV.

Each paired replay used two separately primed requests in a fresh process per worker. The first comparison put the candidate in the middle, reversing the engine order in new processes. The confirmation put Lattice in the middle. We ran one worker at a time with no concurrent builds or profiling. Throughput counts the last 4,095 tokens after the first streamed delta. The [replay harness](branch-match.md#workload-and-replay-checks) evaluates the target and argmax, then substitutes the recorded decisions when walking the proposal tree. The proposer only sees committed history and the anchor. This isolates decode speed on one continuation, including acceptance, repairs and streaming. It cannot measure answer quality.

Every replay checked the [original capture](branch-phase.md#matched-timing) against the same two SHA-256 digests. The 4,096 little-endian int32 IDs hash to `5743919fdeda4ad166a8bd9e5feafce98a3ab0f0775d5c14d29fe022b6327597`. The streamed bytes hash to `856eb046c552c52f68286fb446e1a69ff2128df5a83750a42048e29b671e9f46`. The [captured text](branch-match-copies.csv) contains no duplicate 512-character windows. Its longest nonoverlapping repeat is 356 characters.

## HumanEval and live Django

**FullTree, TreeConv, Carry and Delta each passed 157/164 HumanEval**, above the 155-task primary gate. We generated all 164 completions afresh with each ordinary worker, greedy decoding, speculation on, thinking off and a 512-token limit. Every completion SHA-256 matched Lattice, including failed tasks 91, 97, 101, 120, 127, 132 and 145. The isolated Docker grader reused verdicts by program hash. This was one nearly deterministic pass per build. Short prompts give little coverage of long-context indexing.

The live runs below used ordinary serving binaries and no recorded decisions. Every response used 4,096 reasoning tokens without reaching a final answer. TTFT measures the first reasoning delta. No Django correctness score follows from these runs.

| Worker, paired by group | Live TTFT A / B, ms | Live tok/s A / B | Longest repeat, characters | Duplicate 512-character windows | Peak board MiB |
|---|---:|---:|---:|---:|---:|
| Lattice | 869 / 813 | 373.1 / 390.5 | 2,818 | 3,538 / 15,457 | 20,637 |
| **TreeConv** | **734 / 752** | **356.7 / 360.8** | **324** | **0 / 15,485** | **22,854** |
| qwen4_fast hybrid | 957 / 982 | 437.6 / 432.2 | 1,382 | 1,741 / 17,609 | 27,434 |
| Lattice | 792 / 786 | 399.2 / 398.6 | 2,818 | 3,538 / 15,457 | 20,619 |
| **FullTree** | **742 / 776** | **374.1 / 373.7** | **544** | **57 / 14,738** | **22,807** |
| qwen4_fast hybrid | 961 / 967 | 436.7 / 436.6 | 1,382 | 1,741 / 17,609 | 27,401 |

**Natural generation still ran slower than both controls.** FullTree averaged 373.9 tok/s against 398.9 for Lattice and 436.6 for hybrid. TreeConv averaged 358.7 tok/s against 381.8 and 434.9 in its comparison. Each worker reproduced its own bytes in both orders. FullTree accepted 334 of 567 wide proposals, TreeConv 343 of 850 and Lattice 1,085 of 1,291. Longer repeats can make copying easier. This observation on one prompt cannot isolate how much of the live difference came from repetition.

**FullTree regressed on repetition relative to TreeConv.** Its 57 duplicate windows overlapped and none occurred in the input. They do not represent 57 independent passages. TreeConv produced the same live bytes as Carry, Delta and Strided. Those three builds averaged 347.6, 342.6 and 332.8 tok/s respectively in separate comparisons.

Carry reached the first token in 763 and 761 ms, Delta in 756 and 764 ms. All eight live trials of the four new builds passed the 800 ms target. Two requests per build cannot establish tail latency. Board memory includes other GPU allocations sampled during the run. This experiment used the modified 32 GiB card and does not establish a 16 GiB configuration.

## What changed

* **Delta** starts from [Duo](branch-phase.md#profiling-and-regressions), which adds a two-group hyperconnection kernel to Strided. A narrow eight-row Gated DeltaNet verification previously wrote seven FP16 states and the final FP32 state per layer. Delta leaves the starting state in place and records each node's normalized key, decay and update vector in the existing scratch allocation. The batched commit recomputes only the selected edges with FP32 multiply and fused multiply-add. Row 7 stays FP32. Earlier winners round once to FP16, as before. Convolution, PLE and sparse history retain their own rollback rules.
* **Panel** repacks the 80 merged Q8 hyperconnection down and injection matrices at load time. Each warp reads the eight Q8 blocks of its stripe directly into INT8 MMA operands. The FP32 accumulation, four-warp sum, eight-way split reduction, BF16 rounding and SiLU remain in their original order. The extra panels and scratch use 189,480,960 bytes, about 181 MiB. The original matrices stay available for other widths.
* **Carry** combines Panel with a fully unrolled eight-row recurrent kernel. For winners 0–6, the next eight-row verification reads the already rounded FP16 state directly. It avoids expanding, writing and rereading those elements as FP32. The top bit of the uploaded root path marks this storage choice. The winning path and the branch parent map are unchanged. The implementation restores the ordinary state before a wide pass, a shorter round or leaving the decode loop, including normal stop and cancellation. Row 7 retains full precision. This change affects recurrent state storage and leaves the FP8 attention cache intact.
* **TreeConv** adds a [parallel width-four convolution](../../../scripts/branch_conv.cuh) for eight-row Gated DeltaNet verification. One block covers 32 channels. Eight warps share the incoming three rows and all eight inputs, then each warp follows one node's actual ancestors. A block barrier protects the incoming history before row 7 overwrites it. Each result retains the original FP32 operation order and BF16 rounding. Other widths keep the existing kernel.
* TreeConv also restores the original Q6_K hyperconnection mix and moves the narrow tree's PLE copy onto the target CUDA stream. Stream ordering replaces the two cross-stream waits. Completion events still protect pinned host buffers on reuse. Prefill and wide passes retain the copy stream. Shared experts still run separately from routed experts.
* **FullTree** uses TreeConv's kernels and gives the selector zero marginal cost for the extra rows. This keeps seven draft nodes plus an anchor when the budget allows. The nodes can be siblings, so seven slots do not imply a seven-token chain. Wide history lookup, branch order, target computation and end-of-request limits stay in place. Only the proposal budget differs from TreeConv.

The [state commit](../../../scripts/branch_delta.cuh), [recurrent dispatch](../../../scripts/branch_delta.py), [panel projection](../../../scripts/branch_panel.cuh) and [stream changes](../../../scripts/build_branch.py) are opt-in changes to the pinned Seppia source. The default server and on-disk GGUF files stay unchanged. The build checks for 30 recurrent layers, 32 heads of size 128 and the expected 80 projections.

## What the profiler shows

Nsight Systems sampled complete eight-row rounds at the start of separate hash-checked replays. Times below are mean microseconds per round across all 40 layers. Active time counts overlapping kernels once. The trace excludes wide passes and the first two selector intervals. The last column includes all gaps between selectors, including [graph tracing overhead](graph-overhead.md).

| Worker | Rounds sampled | Hyperconnections | Gated DeltaNet | Experts | Sparse attention | Head | Commit and draft | Active total including embedding and PLE | Traced period |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Duo | 104 | 1,073 | 2,191 | 4,048 | 1,238 | 703 | 1,026 | 10,370 | 11,550 |
| Delta | 106 | 1,038 | 2,070 | 3,878 | 1,174 | 708 | 1,074 | 10,033 | 11,331 |
| Carry | 107 | 1,011 | 2,021 | 3,867 | 1,188 | 717 | 992 | 9,885 | 11,260 |
| TreeConv | 107 | 966 | 1,954 | 3,854 | 1,175 | 709 | 1,004 | 9,752 | 11,233 |
| **FullTree** | **107** | **980** | **1,986** | **3,849** | **1,180** | **731** | **997** | **9,809** | **11,387** |
| qwen4_fast hybrid | 106 | 901 | 1,969 | 3,943 | 1,168 | 798 | 1,094 | 9,962 | 10,937 |

* **Writing less state initially moved work into commit.** Duo spent 503 µs in the recurrent kernel and 103 µs in rollback. Delta used 470 and 157 µs respectively. Carry reduced these to 401 and 97 µs. Its packed hyperconnection down projection took 498 µs, down from 538 µs in Delta.
* **The convolution time halved.** TreeConv used 51.5 µs versus 103.2 µs in Carry. The restored hyperconnection mix took 473 µs versus 513 µs. Hyperconnections still cost 65 µs more per round than hybrid.
* **Shared expert overlap survived.** Routed and shared expert work overlapped for 835 µs per sampled TreeConv round. All 107 PLE transfers ran on the target stream, up from zero in Carry. The traced gap from selector completion to the next kernel grew from 1,200 to 1,300 µs. The data do not isolate a scheduling win from moving this copy.

FullTree spent 56.7 µs on convolution and overlapped shared and routed expert work for 833 µs per sampled round. All 107 PLE transfers used the target stream. FullTree used 153 µs less active GPU time than hybrid but took 451 µs longer between selectors under tracing. These engines schedule different work at the selector boundary. Gaps include host work, copies, synchronization and profiler overhead. The unprofiled streamed comparisons above include the full 4,096 tokens and all wide passes.

## Screens and checks

Two-request screens used the same 4,096 IDs and streamed bytes. Some screens overlapped CPU compilation. Treat these as exploratory and avoid adding their gains together. Delta, Carry, TreeConv and FullTree advanced to the paired comparisons and full accuracy checks in this series.

| Screen | Mean tok/s | Observation |
|---|---|---|
| Recurrent updates | Duo 358.27, Strided 360.79, Delta 368.47 | Recording update operands was faster despite the additional commit work. |
| Q8 down projection | Delta 368.16, Panel 371.59 | Direct register loads replaced shared staging of weight fragments. |
| Q6_K up projection | Delta 367.89, Mix 369.05, Dual 369.59 | Expanding signed codes for a 32-column fused mix added 179,568,640 bytes. Combining it with Panel did not establish an additional gain. Carry omits it. |
| Unrolling eight recurrent steps | Panel 369.13, two 370.75, four 371.10, eight 373.24 | Fixed trip counts improved the screen without changing tree decisions. |
| Retaining the rounded state | Panel 369.92, Held 373.55, Roll 374.25 | Held retains FP16 after an early winner. Roll also unrolls four steps. |
| Expert scheduling | Carry 374.30, two router rows 374.44, one row 373.62, 16 warps 374.30, 24 warps 372.45 | No clear benefit. TreeConv keeps four router rows and 20 warps for IQ4_XS gate/up. |
| Tree verification and transfer | Carry 373.77, convolution 378.45, inline PLE 377.44, fixed budget 377.48 | Fixed changed the work to 1,037 rounds with 936 branched rounds. TreeConv keeps the adaptive policy. |
| Q6_K mix | Carry 375.37, original mix 378.44 | Restoring the original mix removed the earlier two-group experiment. |
| [Graph transfers](../../../scripts/branch_graph.py) | TreeConv 380.00, capture inputs 380.58, include argmax and readback 379.83, capture both with seven slots 380.96, FullTree 380.34 | Capturing transfers showed no clear gain. Both ordinary workers keep the copies outside graph capture. |

| Replay policy | Rounds | Branched | Verified rows | Wide passes | Wide tokens accepted / proposed | Repairs |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive, including TreeConv | 1,038 | 927 | 9,178 | 17 | 536 / 1,039 | 15 |
| Seven slots, including FullTree | 1,037 | 936 | 9,200 | 17 | 527 / 1,039 | 15 |

FullTree saved one round but evaluated 22 more rows. The two-request screen that compared the policies back to back differed by only 0.34 tok/s. The separate paired sessions cannot isolate a larger gain from changing the draft budget. Matching work counts alone cannot establish numerical equivalence.

Seven instrumented replays have tags ending in `audit`. We exclude their rates from all performance means. The Delta audit compares reconstructed state to snapshots from the same forward pass, bit for bit. Panel checks output Q8 codes, scales, sums and injection values against the original projection. Mix checks BF16 output. Roll checks FP16 reloads against the expanded FP32 reference. Carry combines the projection and state checks. TreeConv and FullTree add the original serial convolution as a reference and check every BF16 output and all three FP32 history values per channel and row. All seven completed without a mismatch.

The independent [CPU and GPU state test](../../../scripts/check_branch_delta.cu) compared 16,777,216 elements bit for bit for each of the two commit variants. It covered all eight winning rows, nonadjacent parents and chained precision transitions. The [public verifier](../../../scripts/verify_branch_match.py) checked convolution history selection against serial snapshots on all 5,040 ordered eight-row trees. The four selected live builds passed 38 CPU and selector tests, the lookup and selector checks, and the sparse attention, MoE and recurrent GPU suites.
