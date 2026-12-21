# Seppia on the RTX 4080 after #431

20 December 2026 · [#439 integration](after-439.md) · [Reproduce](reproduce-428.md) · [First study at #428](after-428.md) · [Structural review](audit-428.md) · [Per-request logs](rtx4080-431-perf.txt) · [Benchmark CSV](rtx4080-431-bench.csv) · [Validation](rtx4080-431-checks.json)

The maintainer closed [#223](https://github.com/sfumato-ai/seppia/pull/223#issuecomment-7871493673) after upstream added expert staging and [#275](https://github.com/sfumato-ai/seppia/pull/275#issuecomment-7872740364) after upstream generalized checkpoint retention. These experiments preserve the remaining changes in the fork. The closed PR branches are untouched.

| Role | Tested commit | Difference from main |
|---|---|---|
| Upstream | [`1ae7597`](https://github.com/sfumato-ai/seppia/commit/1ae7597219f459bd95e2ba18705456f90a54471e) | Includes [the parser rewrite](https://github.com/sfumato-ai/seppia/pull/431) |
| Expert prefill | [`35db6ab`](https://github.com/harryzhou2000/seppia/commit/35db6ab360c689391ac3470b0053ac413fcec582) | Two staging banks for eligible GPU miss batches in Qwen4 prefill |
| Checkpoints | [`f7b7cb2`](https://github.com/harryzhou2000/seppia/commit/f7b7cb2ef3a1f71523cd57b2309da167186d1cbc) | Rollback on failed saves and sealed tail copies, alignment and an explicit history limit |

We tested each change independently. Both diffs have the same stable patch IDs as their #428 counterparts. The measurements below use the three #431 binaries. We kept #428 results separate.

**Setup** · Windows 11, modified **32 GiB RTX 4080**, driver 610.88, SM89 Release and CUDA 13.5. We verified both shards of Unsloth Qwen4-35B-A3B UD-IQ4_XS. Timings use BF16 dense, FP8 KV, host embeddings, memory-mapped PLE, GPU compute for spilled experts and greedy sampling. Speculative decoding, vision, host KV parking and disk KV were off. The placement budget limits weight placement. Pools can draw on additional VRAM, so these are software-constrained measurements. A physical 8 or 16 GiB card may behave differently.

## #275 · History for a single active request

**Main is already sufficient for a straightforward follow-up.** In [llm-serving-bench v3.3](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3) we measured six pairs per build across two processes in opposite orders. At 8,192 MiB placement, a 6,168-token first prompt was followed by 6,236 tokens with 6,160 cached. Both builds placed 62 experts per layer and gave the same **231 ms** median follow-up TTFT. Four states cost 200 MiB more at the engine’s measured peak.

| Active requests | Checkpoints | First TTFT | Follow-up TTFT | Pair total | Follow-up decode | Engine peak |
|---|---|---:|---:|---:|---:|---:|
| 1 | Main, auto → 1 | 1,868 ms | 231 ms | 3.1915 s | 82.25 tok/s | 8,483.5 MiB |
| 1 | Fork, 4 | 1,869 ms | 231 ms | 3.1750 s | 84.54 tok/s | 8,683.5 MiB |

The full pair favored a different build in each process block. The first, follow-up and total times are medians across measured requests or pairs. Decode is the mean of the two process-level rates, each with three 48-token samples.

### Interrupted coding replay

In the [private-session timing trace](rtx4080-431-trace.csv), a user interrupts an answer, retries it, edits the conversation and eventually returns to two prior branches. A final request checks a different tenant. We used the same one-active-request configuration and four replays per build, reversing process order. We summed TTFT over the eight completed responses within each replay before taking the median. Each response was 12 tokens. The disconnected request changed history and had no timed result.

| Setting | Reused of 31,834 tokens | Sum of TTFTs | Six follow-ups only | Return to A | Return to B | Sum of wall times |
|---|---:|---:|---:|---:|---:|---:|
| Main, auto → 1 | 8,032 | 7,604.9 ms | 5,349.1 ms | 1,434.0 ms | 1,152.3 ms | 8,489.8 ms |
| Fork, 4 | 22,672 | 3,790.4 ms | 1,546.0 ms | 87.9 ms | 81.7 ms | 4,668.9 ms |

The total first-token wait fell **50.16%**. Four states recovered 3,200 tokens on the sibling branch, 4,192 on the return to A, 3,200 on the redirect and 4,048 on the return to B. The second tenant reused zero tokens. These measurements use a private input. We publish the counts and timings without session content.

### Reproducible public code replay

The [public input generator](../../../../scripts/seppia_branch_trace.py) draws code from Seppia’s KV pool and adds short review turns. It uses the same interruption and branch pattern. We ran each setting twice per server in two fresh processes, reversing the setting order. Every server placed 62 experts per layer. See [all 144 timing rows](rtx4080-431-public-time.csv), including the interrupted requests.

| One active request | Reused of 37,993 tokens | Sum of TTFTs | Six follow-ups | Return to B | Sum of wall times |
|---|---:|---:|---:|---:|---:|
| Main, auto → 1 | 9,600 | 9,818.9 ms | 6,950.9 ms | 1,668.2 ms | 10,746.0 ms |
| Fork, auto → 1 | 9,600 | 9,849.3 ms | 6,962.8 ms | 1,664.4 ms | 10,763.3 ms |
| Fork, 2 | 25,856 | 5,406.9 ms | 2,536.5 ms | 560.6 ms | 6,384.3 ms |
| Fork, 4 | 27,424 | 4,472.6 ms | 1,600.9 ms | 96.8 ms | 5,450.5 ms |

Compared with main, median total TTFT fell **44.93%** with two states and **54.45%** with four. Two states kept the common 4,064-token root through both returns. Four also retained A and B at 4,864 and 4,832 tokens. Both auto settings kept just the latest state. The first and cross-tenant requests always started cold. These savings depend on revisiting branches.

### Which outputs changed?

With two active requests allowed, main automatically fit five recurrent states under the 2,048-token chunk setting. Both versions reused **27,424 tokens** on public code. All 20 responses and controls matched between main and the fork, both with auto sizing and with four explicit states. **One active request is where the extra capacity mattered.** In that case the public four-state run matched 9/11 texts on main. The only differences were B and the repeated B, where main had no hit. An ordinary repeat can therefore change the answer when the extra state makes a return possible.

The private comparison at 2,048-token chunks and the four SealKV variants are summarized below. Each score compares the same prompt across builds. The optional controls are included in the denominator.

| Active slots | Main → fork states | KV, chunk | Texts equal to main |
|---:|---|---|---:|
| 1 | 1 → auto 1 or 4 | FP8, 2,048 | 20/20 each |
| 2 | 5 → 4 | FP8, 2,048 | 20/20 |
| 2 | 6 → auto 6 | FP8, 512 | 20/20 |
| 1 | 1 → 0 | FP8, 512 | **17/20** |
| 2 | 5 → 4 | Seal4, Seal42, Seal3, Seal2, 2,048 | 11/11 each |

All nine paired comparisons reproduced the #428 counters and agreement patterns. The 512-token runs use the engine’s default dense format. Disabling snapshots in the single-slot comparison changed the seed, B and the return to B. Both builds differed from a fresh session on the public two-slot returns A and B, and on private B with Seal42. The private seed-only control changed its fourth token at a 3,200-token hit on both builds. That change did not appear on the ordinary private FP8 trajectory.

In a diagnostic build we checked **104 restores** against saved GPU state, comprising 24 on public code, 78 on private controls and two in a packed-prefill test. All matched the serialized bytes, expected shared page IDs, position and n-gram history. In the packed test, the two edited inputs reused 848/849 and 880/885 tokens across three packed calls. All four SealKV formats passed ten state restores each. A correct copy does not guarantee an identical answer to a cold request.

### Why can an exact restore change the text?

We tested two possible causes independently. On a diagnostic build of main, **moving the cold prefill boundary from token 4,096 to 4,064 made all seven fresh public B responses agree with the warm answer**. None of those fresh requests restored state or substituted any shared pages. The same test at 3,200 on the private input changed the five responses requested with log probabilities. The two ordinary completions stayed unchanged. Position in the request sequence also varied, so we cannot attribute that distinction to log-probability reporting.

In a second diagnostic run we disabled recurrent checkpoints and used 512-token chunks. All 13 private B requests reported zero admission hits. With tenant sharing, Seppia still substituted existing KV pages 1,401 times across 45 of 104 chunks. With sharing off, there were zero substitutions and the ordinary return to B agreed with cold again. These are substitution events, including repeated use of some pages.

The split and sharing reports exactly reproduced the [#428 controls](after-428.md#change-the-split-hold-the-model-and-input-fixed). The first test shows that changing prefill boundaries alone can change an answer. The second shows that zero cached tokens at admission does not imply fresh physical pages throughout the request. Neither test identifies a specific numerical operation responsible.

### Rollback on failure

The upstream [#416](https://github.com/sfumato-ai/seppia/pull/416) implementation already handles checkpoint ancestry, eviction and shared state. The [standalone exception fix](https://github.com/harryzhou2000/seppia/commit/e3c12282fecaedf7c5a7643748bded870f76a121) can be evaluated separately from the history limit. In the [fault-injection test](../../../../scripts/seppia_seal_failure_428.patch), failed copying of private SealKV tail pages left **one used checkpoint instead of zero** on #431. The fix alone and the full branch each passed 30 consecutive engine-loop runs. No such exception occurred during normal serving.

The [CPU fixture](cpu-428.json) on #431 reproduced the #428 output exactly. Under its synthetic memory assumptions the solo auto policy reused 15,232 tokens on both builds, rising to 24,832 with two states and 25,872 with four. With two active slots main already reached 25,872. See the [#428 test details](after-428.md#failed-copies-and-synthetic-controls) for the different accounting of interrupted requests.

## #223 · Double-buffered host-expert prefill

We compared the fork against upstream’s existing layer-major staging and VMM support. The model’s IQ4_XS expert placement resolves automatic spill compute to GPU. Both timed builds pinned that choice. A 32K-window run starts with 29,380 input tokens, generates 48, then processes another 29,448 tokens, including 29,376 cached tokens, and generates 48 more. The benchmark measures a substantial initial prefill and a short follow-up. It does not model an 8K edit to a cached 32K prefix.

Each fresh process ran two measured pairs after warm-up. We completed four process blocks at 8,192 MiB and two at 14,848 MiB. A block includes both builds. Half of the complete blocks at each placement ran the fork first. The [engine log](rtx4080-431-perf.txt) and [process summaries](rtx4080-431-bench.csv) include all blocks. Pair time adds the two engine totals for a measured pair.

| Placement | Build | Experts | Prefill tok/s | First TTFT | Follow-up TTFT | Decode tok/s | Pair time | Engine peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 8,192 MiB | Main | 60 | 5,301.4 | 5,542 ms | 214.5 ms | 87.60 | 6.841 s | 8,809.5 MiB |
| 8,192 MiB | Prefill | 60 | 5,664.2 | 5,187 ms | 215.0 ms | 86.92 | 6.482 s | 8,809.5 MiB |
| 14,848 MiB | Main | 158 | 7,995.6 | 3,675 ms | 94.0 ms | 113.61 | 4.608 s | 15,091.5 MiB |
| 14,848 MiB | Prefill | 158 | 8,302.3 | 3,539 ms | 93.5 ms | 112.95 | 4.473 s | 15,091.5 MiB |

At 8,192 MiB, prefill throughput increased **6.84%**, first TTFT fell **6.41%** and pair time fell **5.25%**. All four matched blocks favored the fork. The median within-block reduction was 4.97%. Excluding the first block on each build left a 5.13% reduction in overall median pair time. Every process reported 100,948 hits and 146,243 misses.

At 14,848 MiB, the fork improved prefill throughput **3.84%**, cut first TTFT **3.70%** and shortened median pair time **2.93%**. The two complete blocks favored it by 2.95% and 2.85% in total time. All processes reported 178,949 hits and 68,242 misses. The smaller difference is consistent with fewer transfers. Short, 48-token answers provide little evidence about sustained decode throughput.

A sudden drop in free Windows commit during the third block stopped the prefill process before any measured request. We stopped the higher placement comparison there. The additional main process averaged 7,998.5 prefill tok/s. We kept its six log records and the `unpaired_process` entry in the checks file, and excluded it from the paired CSV and statistics. This leaves just four measured pairs per arm at that placement.

### Scratch and overlap

The two builds measured exactly **402,915,328 bytes** of full-model scratch at 4,096 rows, both with 29 resident experts per layer at 6,144 MiB and with 60 at 8,192 MiB. Neither halved the chunk. The isolated projection’s 34 MiB growth still matters for other models or configurations in which that stage sets the high-water mark. See the [#428 priority and graph sweeps](after-428.md#isolated-routed-projection) for the all-hit downside and the smaller gains in a captured graph.

In separate 8K Nsight Systems traces, both builds launched 3,760 fill and 4,480 expert GEMM kernels. Fill and GEMM ran concurrently for **254.80 ms** on the fork versus zero on main. That covered 12.55% of fill time and 68.03% of expert GEMM time. The GEMMs themselves took 374.52 ms versus 264.68 ms, consistent with contention. The combined time during which either family was active fell from 2,292.81 to 2,150.33 ms, a saving of **142.48 ms**. This includes warm-up and covers only those two kernel families.

The strict decode checker failed on each mixed trace. Its inferred window includes later prefills. Both traces triggered checks for pageable copies, inactive graphs, eager launches, prefill kernels and cuBLASLt. The fork also exceeded the relative thresholds for total GPU time and the MoE up projection category. We therefore ran a separate single-request control and kept both sets of results.

## Output checks

### Teacher-forced logits

We recorded sequential logits on main separately at each placement. The stock validator replayed the same tokens on main and each fork in a single row (M1), eight rows together (M8) and four slots of five rows (R20). Its thresholds are 99% top-1 agreement, mean KL at most 0.02 and maximum KL at most 0.15. A shared failure still counts as a failure.

| Placement | Prompts | M1 | M8 | R20 | All three builds |
|---|---|---:|---:|---:|---|
| 27,648 MiB | 16 upstream defaults | 144/144 | 127/128 | 508/512 | Pass |
| 27,648 MiB | 3 code-review prompts | 27/27 | 24/24 | 92/96 | **Fail** |
| 14,848 MiB | 16 upstream defaults | 144/144 | 127/128 | 508/512 | Pass |
| 14,848 MiB | 3 code-review prompts | 27/27 | 24/24 | 92/96 | **Fail** |
| 8,192 MiB | 16 upstream defaults | 144/144 | 127/128 | 508/512 | Pass |
| 8,192 MiB | 3 code-review prompts | 27/27 | 24/24 | 96/96 | Pass |

Every row had identical validator JSON across the three builds. The four offloaded comparisons also reproduced the corresponding #428 validator JSON exactly. The review results at the higher placements failed on top-1 agreement. Two diagnostic repeats per build at 27,648 MiB traced all four R20 mismatches to the same decision in the procfs prompt, at round 1 step 5 across slots 0–3. The reference leaders tied and the R20 margin was 0.25. At 8,192 MiB all 96 matched, even though the maximum R20 KL was 0.01125. No remap check was disabled.

In a separate 8,192 MiB sequential test, **6,704,640 of 6,704,640 logit values** matched the upstream recording on a second upstream process and on each fork. This agreement applies to these prompts with the same execution shape. It does not guarantee identical generation after changing batching or cache boundaries.

### Four simultaneous requests

A first run of the upstream serve-identity test produced a discrepancy despite a passing `compare_ref`. [That reference check](https://github.com/sfumato-ai/seppia/blob/1ae7597219f459bd95e2ba18705456f90a54471e/scripts/check_serve_identity.py#L421-L440) compares the solo and long-prompt answers. It does not compare the concurrent completions across builds.

We included that initial run in six blocks, one for each order of the three builds. Every server started fresh. The four prompts used seed 42, temperature zero and a 64-token limit. **Each build reproduced all 24 solo and all six long-prompt answers from the first main run. All 18 servers failed the exact batch-versus-solo check.** Finish reasons and token counts still matched. Each server passed its repeat, post-batch solo and actual concurrency checks.

| Build | Batched vs own solo | Batched vs main in the same block | Repeated batched texts within build | Whole batches identical within build |
|---|---:|---:|---:|---:|
| Main | 8/24 | Reference | 32/60 | 3/15 |
| Prefill | 7/24 | 13/24 | 37/60 | 6/15 |
| Checkpoints | 7/24 | 13/24 | 45/60 | 10/15 |

The last two columns compare every unordered pair of the six launches within one build. This gives 15 comparisons of four responses each. They reuse observations and are descriptive only. Main produced four different batch patterns on identical inputs. Each fork matched main on two of six complete batches. Differences at this concurrency can arise on a single unchanged build. These runs cannot isolate which change in execution order or arithmetic caused an individual difference.

See `identity_repeats` in the [checks file](rtx4080-431-checks.json) for per-prompt equality patterns. They encode exact text equality without publishing the responses. These short probes neither rank coding accuracy nor establish equivalence across all inputs.

### Isolated decode traces

We repeated the [strict Nsight check](https://github.com/sfumato-ai/seppia/blob/1ae7597219f459bd95e2ba18705456f90a54471e/scripts/check_nsys_budget.py) with one 37-token request and 128 generated tokens per process. Each trace contained 127 decode rounds. We retained the same `--ple-io mmap` setting as the timed runs.

| Placement | Main ms/round | Prefill ms/round | Checkpoints ms/round | Eager launches per round on all builds |
|---|---:|---:|---:|---:|
| 8,192 MiB | 12.679 | 11.095 | 11.112 | 730.86 |
| 27,648 MiB | 8.629 | 8.359 | 8.564 | 650.87 |

Both forks passed the 3% **relative** budget at both placements. All six traces **failed** the absolute requirements for active CUDA Graphs and at most 25 eager launches per round. The profiler saw no device synchronizations, live graph instantiations or pageable host-to-device copies inside those windows. The millisecond values are individual profiled samples. They provide no reliable estimate of a decode speedup.

The [Qwen4 capture guard](https://github.com/sfumato-ai/seppia/blob/1ae7597219f459bd95e2ba18705456f90a54471e/src/models/qwen4/batch.cpp#L32-L34) requires a GPU-accessible PLE table. Each run reported a 10.73 GiB memory-mapped table and no decode graph. The optional pinned-table experiment would increase host memory pressure, so we excluded it from this campaign.

## Test coverage and resource limits

**Windows memory.** We used the 14,848 MiB placement chosen in the [first study](after-428.md). Windows commit pressure stopped five attempts on this base. Four retries completed. During the unmatched third block, a memory allocation coincided with another workload starting and the minimum observed free commit fell to 129 MiB. Our monitor stopped only the benchmark process tree. The last two planned blocks were left out of the paired comparison. See `guarded_attempts` in the [checks file](rtx4080-431-checks.json). The driver waited for GPU and host memory headroom before each launch. All reported timings exclude those waits.

**Linux builds.** The three Release CPU suites passed 71 tests each. The CPU premerge gate included five repetitions of 32 multithreaded tests. Both forks passed 71 tests under Clang address, leak and undefined-behavior sanitizers, and again under GCC ThreadSanitizer, including five repetitions of its 32 multithreaded cases. Linux CUDA 13.4 compiled for SM86, SM89 and SM120 on all three revisions. CUDA 12.8 compiled for SM89. The strict hot-kernel spill checks passed for all twelve Linux builds. The other architectures were compile checks. The GPU results here are from SM89.

### Windows CPU and compiler checks

Main, prefill and checkpoints each passed 71 CPU tests twice without skips. All three Windows CUDA 12.8 builds passed with C++ warnings treated as errors and contained the same 114 device images. The strict CUDA 12.8 check found zero hot spills in 17,254 entries. A separate check of the CUDA 13.5 binaries found one in `pass1_plane012_b1_kernel<5120, 2>` on each build. The device images matched within each toolkit.

The native 4080 GPU suites passed 51/54 on main, 51/54 on the checkpoint fork and 52/55 on the prefill fork. Each had two illegal-address failures in `core_dma_batch` and `models_expert_tier`, plus the Windows skip for `vmm_ram_park`. The extra `nn_moe_prefill` test passed. See the [copy-path diagnostic](after-442.md#two-windows-gpu-unit-test-failures) on the newer base.

We stopped the first broad Compute Sanitizer run after 20 completed tests because its TCP transport triggered Windows Firewall prompts. We retained those partial results separately and verified [named pipes](reproduce-428.md#local-build-and-test-gates) on `nn_moe_prefill` before proceeding.

With named pipes enabled the rerun reached all 55 tests. Memcheck passed 52, skipped `vmm_ram_park` and failed the same two DMA tests as CTest. The three selected expert tests passed both racecheck and synccheck (6/6). We sampled the running tests and sanitizer 3,968 times across part of CTest and the subsequent sanitizer runs. We saw 55 distinct test programs, no IPv4 or IPv6 TCP listeners belonging to these processes, and no new test-related Windows Firewall events. This check required no firewall policy changes.
