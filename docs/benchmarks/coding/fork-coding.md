# Qwen4 IQ4 coding decode on the RTX 4080

[Run the fork](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-hybrid/docs/QWEN4_CODING.md) · [Kernel timings and misses](fork-coding-kernels.md) · [Reproduction](fork-coding-reproduction.md) · [All configurations](fork-coding.csv) · [Run manifest](fork-runs.json)

**For a single coding request, keep the experts resident when they fit. At 16 GiB, let the context grow and spend the remaining VRAM on experts.** The opt-in [Seppia fork](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-hybrid) reached **358.5 / 391.0 live tok/s** with resident experts and **329.1 / 353.3** under the software ceiling at 32K / 64K. The latter keeps room for a 512K prime. Both modes passed **154/164 HumanEval** and reproduced the upstream plain text on both live Django prompts.

The largest speedup came when the whole 536,576-token context was reserved from startup, leaving just 90 of 256 expert slots per layer. Fewer cache misses and better overlap raised decode by **32–34%** there, but the absolute speed stayed below the growing-cache runs. For faster first responses with host-backed experts, use [larger prefill batches](#prefill-and-the-first-token) if the extra scratch fits. The original [157/164 FullTree option](fork-hybrid.md#humaneval) remains on a separate branch.

## Live and matched Django results

![Upstream plain, upstream hybrid and the fork on live and matched Django outputs, with resident and host-backed experts](fork-coding.svg)

| Placement | Live gain at 32K / 64K | Matched gain at 32K / 64K | Live TTFT on fork, seconds | Peak board use on fork |
|---|---:|---:|---:|---:|
| Resident experts | +1.6% / +1.7% | +2.4% / +2.7% | 0.79 / 0.82 | 21,401 MiB |
| Fixed 536,576 · 16 GiB | +31.8% / +34.0% | +32.0% / +33.3% | 2.45 / 2.40 | 15,263 MiB |
| Fixed 81,920 · 16 GiB | +12.9% / +14.7% | +15.4% / +14.3% | 1.74 / 1.66 | 15,319 MiB |
| Growing to 536,576 · 16 GiB | +8.7% / +8.4% | +10.6% / +9.7% | 1.70 / 1.66 | 15,303 MiB |

Gains compare each fork row to **upstream plain at the same placement input**. The optimized plain runs reproduced both live streams byte for byte. The counts are five matched runs per resident cell and three per capped cell. Resident live cells have three runs, except upstream plain with four. Each capped live cell has two. At 32K with resident experts the fork's live range of 348.3–362.4 tok/s overlaps upstream's 352.4–355.9. At the same depth the full fixed-cache ranges were 233.9–235.5 versus 177.5–178.7. The former result is small enough for desktop activity to matter.

**Memory policy matters as much as the kernels.** Growing KV gave upstream 302.7 and 325.9 live tok/s, already faster than the optimized fork with the full fixed reservation. Under the same bounded growth policy on both sides, the comparison with uniform LRU was 296.3 → 329.1 and 306.8 → 353.3. The combined decode changes kept the peak within 2 MiB of the bounded control. The later [prefill changes](#prefill-and-the-first-token) reduce the time to first token separately.

Each test used one active request on a modified 32 GiB RTX 4080. A fresh conversation primed the cache with issue and repository material from [SWE-bench Verified django__django-10554](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified). The [input builder](../../../scripts/coding_inputs.py) adds a separate code excerpt. The follow-up reused exactly 32,790 or 65,558 tokens and added 8,205. The live metric measures the 4,095 tokens after the first streamed token, divided by their elapsed time. TTFT starts when the follow-up is sent and ends at the first reasoning token. These replies hit the token limit during reasoning. The benchmark gives no score for solving the issue.

In the **matched** tests an isolated binary forces the same 4,096 token IDs while running the drafter and target. This controls for some answers being easier to predict. Plain DFlash2 needed 1,141 rounds and 9,128 target rows at 32K. Hybrid used suffix copies, reducing the count to 1,051 rounds but increasing verification to 9,632 rows. At 64K the corresponding counts were 1,103 and 8,824 versus 1,027 and 9,408. A smaller round count helps only when the extra work per round costs less than the saved rounds.

The main chart compares [upstream 80587d0](https://github.com/sfumato-ai/seppia/commit/80587d00cd27459cfc9cb71cd83437133e5ad1a9) with [the fork at 5667d3a](https://github.com/harryzhou2000/seppia/commit/5667d3a80ce695b3bda644287503c928add8a24b). All use the default 2,048-row prefill cap in this comparison. Every panel separates the plain seven-node neural draft from upstream's hybrid mode with its default copy length. The fork uses plain proposals and unchanged target arithmetic. We report medians of fresh processes. Each live process runs 32K then 64K. The raw ranges and sample counts are in the [grouped CSV](fork-coding.csv).

### Later upstream and same-binary checks

We built [upstream `21a81fd`](https://github.com/sfumato-ai/seppia/commit/21a81fd80afcd753911ef3d6288c83e8aa9ed01f), the next main commit after the fork base. It adds log probabilities to the serving API. We left that feature off. Both draft modes reproduced their own earlier HumanEval suites, live replies and matched verification counts. The first fresh check used a separate server for each cell and one run per workload.

| Newer upstream | Live 32K / 64K, tok/s | Matched 32K / 64K, tok/s | HumanEval |
|---|---:|---:|---:|
| Resident plain | 351.8 / 383.2 | 375.8 / 382.7 | 154 |
| Resident hybrid | 342.2 / 370.1 | 380.2 / 378.2 | 154 |
| Fixed 536,576 plain · 16 GiB | 178.6 / 173.8 | 175.8 / 173.5 | 154 |
| Fixed 536,576 hybrid · 16 GiB | 169.0 / 161.7 | 172.7 / 169.1 | 154 |

For a [second comparison](fork-coding-paired.csv) we rotated the launch order of upstream `21a81fd`, the fork at `207135d` with its switches off, and that same fork binary with the three resident switches on. Both branches used plain DFlash2. Each ran first, second and third once for each workload. All three passed 154/164. The fork with the switches on was faster in all 12 comparisons with upstream and all 12 comparisons with the switches off. The live depths share a process, so those pairs are correlated.

| Median of three blocks | Upstream tok/s | Fork off | Fork on | Paired change vs upstream | Paired change vs off |
|---|---:|---:|---:|---:|---:|
| 32K live | 353.7 | 355.0 | 364.0 | +2.98% | +2.58% |
| 64K live | 389.0 | 389.1 | 395.6 | +1.56% | +1.66% |
| 32K matched | 380.9 | 380.9 | 387.2 | +1.79% | +1.79% |
| 64K matched | 385.5 | 389.3 | 392.0 | +1.88% | +1.56% |

Each percentage is the median of the three within-block changes. We discarded an earlier interrupted block after another GPU workload started, then ran all three blocks afresh.

**Default behavior.** With all experimental switches unset, both `5667d3a` and `207135d` reproduced the plain and hybrid upstream answers on all 164 tasks and both live requests with resident experts and under the fixed 16 GiB ceiling. Plain also matched upstream's forced-continuation work. The [engine test instructions](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-hybrid/docs/QWEN4_CODING.md#verification) cover the 37 CPU tests and seven focused GPU tests that passed on `207135d`. Compute Sanitizer reported zero errors in the prefill test under memcheck and synccheck.

### Two more 64K continuations

The layer offsets came from 32K. To check whether the gain survives a change of text, we replayed the [earlier guarded and original FullTree replies](fork-decode.md#what-was-matched) at 64K. Plain DFlash2 required 1,131 and 1,238 rounds, respectively. Each side verified exactly the same IDs with the same number of target rows.

| Expert placement | Control → optimized on guarded text, tok/s | Control → optimized on original text, tok/s |
|---|---:|---:|
| Resident | 376.4 → 383.7 | 345.9 → 352.1 |
| Fixed 536,576 · 16 GiB | 174.8 → 232.6 | 169.1 → 225.1 |
| Bounded growth · 16 GiB | 296.9 → 345.4 | 277.7 → 316.4 |

The first two controls use upstream plain. The last uses the fork with only bounded KV growth and the original uniform least-recently-used (LRU) expert cache. Each optimized cell has one trial. The first two controls have two guarded trials and one original trial. The bounded control has one of each. The extra texts support the direction of the result within this issue. They do not measure transfer to a different repository.

## What changed

* **Resident experts.** Three opt-in changes specialize eight-row Q5_K and Q8_0 projections, specialize hyper-connection mixing, and send greedy tree decisions to mapped pinned memory. The CPU still supervises the next round. Graph traces show that only a small part of the round was available to save on host communication.
* **Host-backed experts.** The GPU now combines frequency and recency when evicting weights. We redistributed slots using only the first 256 rounds of the 32K matched output. The router still selects eight of 256 experts. CUDA streams start computing cached projections while the missing weights cross PCIe. Staging FP32 down-projection terms keeps their original addition order. At 90 slots per layer these changes avoided 44,160 and 47,715 expert loads on the two matched continuations. That amounts to 70.08 and 75.72 GiB of requested weights per 4,096 tokens. [GPU counters and Nsight analysis](fork-coding-kernels.md) separate fewer misses from overlap.
* **Context allocation.** Preallocating 536,576 KV positions leaves 90 slots per layer on average. Preallocating 81,920 leaves 161. The fork's bounded growth starts at 171 and trades expert pages for KV and sparse-index pages as the request grows. It ends the two extensions at 165 and 159 slots. Upstream growing KV retained 171 here because the physical GPU had free memory. That setting stayed under the measured limit at these two lengths. We did not assume it would remain inside the limit near 512K.

## Prefill and the first token

![How prefill chunk size and overlapping expert transfers affect cached TTFT and cold prime time](fork-coding-prefill.svg)

At the 14,848 MiB placement input, the largest gain came from processing more prompt rows at once. With bounded growth, moving from 2,048 to 8,192 rows and enabling the transfer pipeline reduced 32K / 64K TTFT from **1.70 / 1.66 to 1.05 / 1.08 seconds**. The 64K cold prime fell from 12.45 to 7.69 seconds. The tradeoff was a rise in peak use from 15,303 to 16,065 MiB. Both cases passed 154/164 and generated the same two replies.

The pipeline alone made a smaller difference. At 8,192 rows on `207135d`, the fixed reservation took 9.43 seconds to prime 64K without it and 8.86 seconds with it. With bounded growth, the corresponding times were 7.89 and 7.69 seconds. These comparisons use one run without overlap and the median of three with it. The [prefill trace](fork-coding-kernels.md#prefill-with-a-fixed-expert-cache) shows where the two streams overlapped.

With all experts resident, there is little transfer work to hide. On the same `5667d3a` build with decode switches off, increasing the cap from 4,096 to 8,192 gave 32K / 64K TTFT of 0.786 / 0.839 s versus 0.784 / 0.802 s. The 64K cold prime also stayed near six seconds. These single pairs (`az4l1` and `az8l1`) gave no reason to spend the extra scratch on the resident configuration.

We also tried increasing each power-of-two cap by 128. The chat server [saves a checkpoint](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/engine/session.cpp#L187-L240) before the four-token generation prompt. A limit of 8,192 processes 8,192 + 9 + 4 rows. A limit of 8,320 processes 8,201 + 4. Eliminating that nine-token tail changed prompt batching, and the greedy streams diverged. Both allocation policies reproduced the same alternative outputs at 4,224 and 8,320. The smaller time savings did not justify picking a cap on the basis of one faster reply.

| Bounded growth · one live pair | 32K tok/s | 64K tok/s | Longest repeated passage at 32K / 64K | Duplicate 512-character windows |
|---|---:|---:|---:|---:|
| 2,176 | 325.4 | 329.1 | 147 / 1,158 | 0 / 1,207 |
| 4,224 | 349.1 | 342.3 | 528 / 268 | 41 / 0 |
| 8,320 | 337.5 | 324.5 | 395 / 354 | 0 / 0 |

These are screening runs. They have no separate HumanEval qualification. The [copy detector](../../../scripts/hybrid_copies.py) finds the longest exact non-overlapping repeat anywhere in the output. Its second measure counts each extra occurrence of an exact 512-character window, including overlapping windows. An output can be repetitive without tripping either check.

### Trading prefill memory for more experts

For this separate 16 GiB test we increased the placement input by 650 MiB to **15,498 MiB**, giving each layer ten more slots at startup. We used 4,096-row prefill on the fork and the default 2,048 on upstream. All five rows below passed 154/164 and reproduced the same plain responses and verification work. Each timing cell is one observation.

| Placement and build | Mean slots at 32K / 64K | Live tok/s | Matched tok/s | Live TTFT, s | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Fixed 536,576 · upstream | 100 / 100 | 195.7 / 191.5 | 193.2 / 192.1 | 2.34 / 2.29 | 15,981 |
| Fixed 536,576 · fork | 100 / 100 | 257.0 / 256.4 | 255.5 / 256.1 | 1.64 / 1.63 | 16,189 |
| Fixed 81,920 · upstream | 171 / 171 | 301.0 / 324.5 | 314.6 / 324.7 | 1.64 / 1.55 | 15,957 |
| Fixed 81,920 · fork | 171 / 171 | 330.6 / 360.5 | 352.3 / 361.2 | 1.26 / 1.23 | 16,213 |
| Bounded growth · fork | 174 / 170 | 331.3 / 359.1 | 354.0 / 360.0 | 1.24 / 1.24 | 16,197 |

The extra capacity is most useful at the full fixed reservation. With bounded growth the 64K rate rose by just a few tokens/s over the standard setting, and the 8K batches at standard placement gave a quicker first response. We left unrestricted upstream growth out of this higher-placement test. On this larger physical board it can keep all 181 slots while allocating more KV memory.

### Hybrid with 8K prefill batches

With the 14,848 MiB budget and the full 536,576 positions reserved, hybrid also passed 154/164. One live pair reached **219.2 / 213.3 tok/s** with TTFT of **1.22 / 1.23 s** and longest exact repeats of 131 / 523 characters. Matched replay gave **222.2 / 211.2**. Plain DFlash2 at the same settings reached **234.1 / 231.3** live and **230.6 / 230.2** matched across three runs. We kept plain DFlash2 for this placement.

One earlier 32K hybrid replay reached **18,718 MiB** on the board. We excluded that entire pair from the capped comparison and reran both depths. The replacement pair peaked at 15,586 MiB and the live trial at 16,067 MiB. These are sampled whole-board readings, including other Windows allocations.

## Extending the context

![Cold prime time, cached response latency and decode speed up to 512K with fixed and bounded growing KV](fork-coding-depth.svg)

The stress test reserves room for 536,576 positions, matching the short tests. A 512K prime uses 524,310 positions including chat framing. The follow-up adds 8,205 input tokens and produces **4,053** tokens, leaving eight spare positions. We used one fresh prime at each additional depth, so treat the timings as single observations.

| Resident experts | Upstream → fork cold prime, s | Upstream → fork TTFT, s | Upstream → fork live tok/s | Longest repeated passage |
|---|---:|---:|---:|---:|
| 128K | 12.12 → 12.21 | 0.845 → 0.842 | 378.8 → 384.7 | 796 characters |
| 256K | 25.28 → 25.31 | 0.932 → 0.955 | 341.7 → 346.7 | 90 characters |
| 512K | 54.28 → 54.45 | 1.150 → 1.157 | 345.2 → 346.6 | 255 characters |

Both resident processes peaked at 25,981 MiB. The 128K stream had 526 extra 512-character windows, all absent from the input. The 256K and 512K streams had none. The 128K repetition was present in plain upstream. Bounded growth and the resident optimizations reproduced the same bytes at every depth with the default 2,048-row cap. Speed at 128K includes that repetition.

**8,192-row prefill with the transfer pipeline** reproduced the same output, round counts and repetition at all three depths. With bounded growth it shortened the 512K prime from 132.83 to 72.76 seconds and the cached extension's TTFT from 2.71 to 1.56 seconds. The last extension used 89 slots per layer on average. The two memory policies converged in decode speed there.

| 16 GiB ceiling · fixed / bounded growth | Cold prime, s | Live TTFT, s | Live tok/s |
|---|---:|---:|---:|
| 128K | 17.66 / 15.54 | 1.29 / 1.14 | 226.3 / 333.9 |
| 256K | 36.23 / 33.19 | 1.36 / 1.25 | 229.2 / 291.5 |
| 512K | 75.72 / 72.76 | 1.55 / 1.56 | 230.0 / 228.2 |

The fixed and growing servers peaked at 16,025 and 16,065 MiB. For comparison the plain upstream fixed server, with the default 2,048-row limit, took 151.24 seconds to prime 512K and decoded at 174.1 tok/s. It used 15,261 MiB.

### Where the context goes

The [FP8 format](https://github.com/harryzhou2000/seppia/blob/207135ddba83101967d364be9e6698c5b7a94ea4/include/seppia/kv.h#L65-L72) stores one byte per K or V element. Ten attention layers each have two KV heads with 256 elements. That gives **10,240 bytes per token** for K and V. Each layer also has a [sparse index](https://github.com/harryzhou2000/seppia/blob/207135ddba83101967d364be9e6698c5b7a94ea4/src/models/qwen4/qwen4.cpp#L42-L50) with 128 bytes per group of four tokens, another **320 bytes per token** across the model. The 30 linear-attention layers have recurrent state outside these pools.

For a mapped length $N$, let $R$ round bytes up to a 2 MiB page on this machine. The [verifier](../../../scripts/fork_coding.py) checks each recorded mapping against

$$
B(N)=10\left(2R(512N)+R(128\lceil N/4\rceil)\right).
$$

At the end of the 32K extension the server has mapped 49,152 positions. The two KV planes consume 480 MiB and the rounded index pools another 20 MiB. At 64K the server has mapped 81,920 positions, for 800 + 40 MiB. The fixed setting reserves its whole context from startup. These totals exclude the draft cache, weights, graph allocations, scratch, checkpoints and host PLE table.

The standard elastic run starts with **11,380 MiB** for these pages and the expert cache combined. The [two weight planes](https://github.com/harryzhou2000/seppia/blob/207135ddba83101967d364be9e6698c5b7a94ea4/src/models/qwen4/load.cpp#L2293-L2306) grow in 4 MiB chunks per layer, with a possible 2 MiB final chunk. At 64K the redistributed layout keeps 10,508 MiB for 159 slots per layer on average. The uniform LRU control keeps 10,400 MiB for 158 slots. Both fit the initial bound. The verifier reconstructs the page totals for every recorded step, including the return to 16,384 mapped positions between independent conversations.

## HumanEval and output checks

HumanEval is the accuracy gate. Each suite uses one nearly deterministic greedy sample per task, thinking off, an 8,192-token context and up to 512 new tokens. The [grader](../../../scripts/he_grade.py) reuses known program hashes and runs new programs in Docker. A configuration qualifies at **154 of 164**. Its short input lengths do not establish long-context accuracy. Expert capacity also differs from the long-context tests. The standard budget allows 172 slots per layer for the HumanEval window.

The [accuracy table](fork-coding-accuracy.csv) groups runs by all 164 response hashes, extracted programs, finish reasons, token counts, prompt hashes and verdicts. The comparison below uses plain upstream `80587d0` as the reference. A changed program can still pass. A single difference in pass count can also hide several changes.

| Proposals | Passed | Replies changed | Programs changed | Newly passed | Newly failed |
|---|---:|---:|---:|---|---|
| Plain upstream and the selected plain optimizations | 154 | 0 | 0 | — | — |
| Upstream hybrid | 154 | 32 | 32 | 130 | 108 |
| Plain with draft ranking temperature 1.05 | 154 | 10 | 9 | — | — |
| Hybrid with ranking temperature 1.05 | 154 | 34 | 34 | 130 | 108 |
| Hybrid with narrow suffix copies | 151 | 25 | 24 | — | 93, 108, 132 |
| Hybrid with narrow copies and a longer probe | 152 | 24 | 24 | — | 108, 132 |

The ranking temperature affects draft proposals. The target remains greedy. The two hybrid ranking experiments with and without copy backoff gave the same suite digest here. The original `changes` fields in [the manifest](fork-runs.json) use an older stock Seppia reference. [The generator](../../../scripts/fork_coding.py) reconstructs each suite first, then compares it directly with the plain upstream suite.

On **live Django**, the longest non-overlapping repeated passages in plain upstream were 156 and 163 characters at 32K and 64K. Neither stream had a duplicate 512-character window. Hybrid's longest repeats were 131 and 523 characters. The hybrid 64K stream contained 12 duplicate windows, all absent from the input. These 12 overlapping windows are consistent with one 523-character repeat. They do not establish 12 distinct loops.

[Guarded FullTree](fork-hybrid.md#humaneval) remains available at **157/164** in the [separate GeForce branch](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce). It reached 385.8 and 368.2 tok/s on its own live resident outputs in the earlier study. Those are historical results on different output text. A difference of three tasks in one suite does not demonstrate a general accuracy advantage.

## Scope of the comparison

* **Precision.** All runs here use Unsloth UD-IQ4_XS, with IQ4_XS routed gate/up, Q4_K routed down, BF16 dense policy, FP8 KV, GPU-accessible host PLE and host token embeddings. The [10.73 GiB n-gram table](../../ple.md) stays IQ4_NL. The key and value projections use BF16. The five-layer DFlash2 drafter uses `draft=int8`, including the upstream grouped INT4 heavy projections and Q4 shortlist prefix. The sparse indexer and attention KV are distinct from PLE.
* **Hardware.** Native Windows 11, Ryzen 9 7900X, 64 GiB of system RAM, RTX 4080 on PCIe 4.0 ×16, driver 610.88 and CUDA 13.5 SM89 builds. The server reported CUDA graphs for decode and speculation and disabled optional L2 hints on runtime 13.3. The CPU supplied pinned RAM for weights. The 3060 and CPU expert workers did no inference. A second card, a different PCIe link, a physical 16 GiB board or multiple active users could change the tradeoff.
* **Ceiling.** For the main 16 GiB tests we supplied `--vram-budget 14848mb` and checked board-wide samples against 16,384 MiB. The allocated KV, sparse index and expert pages have their own explicit bound in the elastic path. The engine budget alone cannot limit all allocations on a larger board. The nominal sampling periods were 100 ms for Django and 500 ms for HumanEval. Peaks between samples may be missed.
* **Generality.** All long-context data came from one SWE issue. Even the held-out continuations share the codebase. Use [the repeat driver](../../../scripts/repeat_fork.py) and report matched and live results separately when changing the task, driver, model or capacity.
