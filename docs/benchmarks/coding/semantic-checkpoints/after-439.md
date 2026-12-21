# Seppia on the RTX 4080 after #439

[Reproduction](reproduce-428.md) · [Per-request performance logs](rtx4080-439-perf.txt) · [Benchmark CSV](rtx4080-439-bench.csv) · [Validation](rtx4080-439-checks.json) · [Structural review](audit-428.md)

[Upstream #439](https://github.com/sfumato-ai/seppia/pull/439) changed the speculative budget, verification code and parts of the engine while the [#431 study](after-431.md) was running. We integrated both experiments separately, retaining the earlier measured commits as parents. This page uses the #439 binaries. Speculation was off on both sides, so these results say nothing about the new draft policies.

| Build | Revision | What changed |
|---|---|---|
| Main | [`e30b16f`](https://github.com/sfumato-ai/seppia/commit/e30b16f0354c9141ac6065c5751d5572e1adaf44) | Includes upstream expert staging and automatic checkpoint retention |
| Prefill | [`0e0fa31`](https://github.com/harryzhou2000/seppia/commit/0e0fa315e1df474adcecd6b895a12e7514c71c3b) | Overlaps expert transfers with the current projection on eligible GPU prefill batches |
| Checkpoints | [`c452cdc`](https://github.com/harryzhou2000/seppia/commit/c452cdc362e3b3214c30d5bb0c8b5c17129a8a5d) | Rolls back incomplete snapshots, aligns splits and allows more history with one active request |

These are archival branches in the fork. [#223](https://github.com/sfumato-ai/seppia/pull/223#issuecomment-7871493673) and [#275](https://github.com/sfumato-ai/seppia/pull/275#issuecomment-7872740364) remain closed as superseded. The original PR branches are unchanged.

## What changed in upstream and in the fork

The maintainers already implemented host-expert staging, layer-major prefill and VMM chunking in [#393](https://github.com/sfumato-ai/seppia/pull/393), [#398](https://github.com/sfumato-ai/seppia/pull/398) and [#409](https://github.com/sfumato-ai/seppia/pull/409). The prefill experiment adds a narrower change. For eligible Qwen4 GPU miss batches with at least 512 rows, it fills up to 32 experts on the auxiliary stream while the main stream runs the preceding projection. It checks the stream and both events, reserves a second bank only when needed and leaves the unrelated CPU lock out.

Upstream [#416](https://github.com/sfumato-ai/seppia/pull/416) handles prefix ancestry, eviction and recurrent state together. [#417](https://github.com/sfumato-ai/seppia/pull/417) gives one active request a checkpoint when memory permits. The checkpoint experiment keeps this automatic policy and adds an optional `--checkpoint-slots auto|0..32` limit. Positive values can retain more history without allocating more active requests. Zero disables recurrent snapshots. Page sharing, idle-slot reuse and host or disk parking are separate mechanisms.

### Reproducing a failed sealed-tail copy

The [test-only patch](../../../../scripts/seppia_seal_failure_428.patch) forces a copy error while handling private SealKV tail pages. On stock `e30b16f`, `tests/cpu/engine_loop.cpp:3402` then reported one checkpoint still in use when the expected count was zero. The [rollback fix](https://github.com/harryzhou2000/seppia/commit/e3c12282fecaedf7c5a7643748bded870f76a121) on this base and the full checkpoint build each passed 30 consecutive `engine_loop` runs. The reproduction requires fault injection.

The fix discards a partial save or an unusable sealed tail, including the corresponding private pages. When an initial copy into the active slot fails before touching the saved tail, the original checkpoint is still valid and remains available for retry. The scheduling code uses one noncopyable admission guard and updates the waiting count before notifying callers.

The [synthetic CPU fixture](cpu-428.json) reproduced the output from #428 and #431 byte for byte. In the single-active-slot test, automatic sizing reused 15,232 tokens on both versions. Two explicit checkpoints reused 24,832 and four reused 25,872. At two active slots main already reused 25,872. The fixture counts the interrupted prompt and assumes more free memory than the GPU test.

## #275 · When additional states pay for themselves

We ran each build on the same modified 32 GiB RTX 4080 under Windows 11 with driver 610.88, CUDA 13.5 and SM89 Release binaries. Unsloth’s Qwen4-35B-A3B UD-IQ4_XS used BF16 dense weights, FP8 KV, a memory-mapped PLE table, host embeddings and GPU compute for spilled experts. Generation was greedy. Host KV parking, disk KV, speculative decoding and vision were off. The 8,192 MiB budget limits placement. The engine can allocate additional VRAM for pools and scratch. The reported peaks below exceed the placement target.

### A single follow-up

For the [llm-serving-bench v3.3](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3) 8K window, each process ran three measured request pairs. We ran two processes per build in opposite orders. The first request filled 6,168 tokens. The next reused 6,160 of 6,236 tokens on both builds. Each response had 48 tokens. Both placed 62 experts per layer and used a 2,048-token prefill chunk.

| One active request | First TTFT | Follow-up TTFT | Pair total | Follow-up decode | Engine peak |
|---|---:|---:|---:|---:|---:|
| Main, auto → 1 | 1,869 ms | 232 ms | 3.2440 s | 79.76 tok/s | 8,483.5 MiB |
| Fork, 4 | 1,870 ms | 231 ms | 3.2015 s | 83.99 tok/s | 8,683.5 MiB |

These are medians across individual requests or pairs, with decode averaged over the two process rates. One state already covered this exchange. The extra three cost 200 MiB. Excluding the first process pair, the median total was 3.206 s on main and 3.201 s on the fork. Treat the short decode result cautiously.

### Branches and interruption

The [private coding replay](rtx4080-439-trace.csv) contains a disconnected stream, retry, sibling edit, branch returns and a tenant change. We ran two fresh processes per build in opposite orders and two replays per process. Each replay sums eight completed responses of 12 tokens each. The interruption after seven events changes history and contributes no timing. The table reports medians of four replays.

| One active request | Reused of 31,834 | Sum of TTFTs | Six follow-ups only | Return to A | Return to B | Sum of wall times |
|---|---:|---:|---:|---:|---:|---:|
| Main, auto → 1 | 8,032 | 7,618.9 ms | 5,367.3 ms | 1,436.1 ms | 1,167.7 ms | 8,526.6 ms |
| Fork, 4 | 22,672 | 3,789.5 ms | 1,533.8 ms | 87.5 ms | 81.2 ms | 4,708.7 ms |

The total wait for first tokens fell **50.26%**. Main ranged from 7,587 to 7,649 ms and the fork from 3,778 to 3,815 ms. The last request changed tenants and reused zero tokens on both builds. Only aggregate timing and counters leave the private session.

### Reproducible public code replay

The [public prompts](../../../../scripts/seppia_branch_trace.py) use excerpts from Seppia’s KV pool and the same branch pattern. We ran two replays per process in two orders, with one active request, a 2,048-token prefill chunk and 62 resident experts per layer. The [144 rows](rtx4080-439-public-time.csv) include interruptions. The medians below use the eight completed responses in each replay.

| Setting | Reused of 37,993 | Sum of TTFTs | Six follow-ups | Return to B | Sum of wall times |
|---|---:|---:|---:|---:|---:|
| Main, auto → 1 | 9,600 | 9,787.4 ms | 6,918.9 ms | 1,659.8 ms | 10,734.4 ms |
| Fork, auto → 1 | 9,600 | 9,830.1 ms | 6,935.7 ms | 1,668.1 ms | 10,765.3 ms |
| Fork, 2 | 25,856 | 5,354.0 ms | 2,485.6 ms | 546.8 ms | 6,336.1 ms |
| Fork, 4 | 27,424 | 4,428.3 ms | 1,574.3 ms | 99.6 ms | 5,409.8 ms |

Relative to main, two states reduced the sum of first-token waits **45.30%** and four reduced it **54.76%**. Both automatic settings reused the same number of tokens and differed by 0.44% in time.

## #223 · Does overlap shorten the whole request?

**Three of four blocks improved. Across all eight request pairs the fork took 1.32% longer.** The first measured fork prefill took 8.609 s, followed by 5.192 s in the same process. We retained the slow request. The data do not establish its cause.

Each block runs a fresh main process and a fresh prefill process. We used PM, MP, MP, PM order with P for the fork and M for main. Each process made two measured pairs after the built-in warm-ups. The 32K window contained 29,380 uncached prompt tokens. Each follow-up reused 29,376 tokens and added 72. Each answer had 48 tokens. Both builds placed 60 experts per layer and reported the same expert hit and miss counts.

| 8,192 MiB placement | Prefill tok/s | First TTFT | Follow-up TTFT | Pair total | Follow-up decode | Engine peak |
|---|---:|---:|---:|---:|---:|---:|
| Main | 5,289.0 | 5,555.0 ms | 218 ms | 6.870 s | 86.83 tok/s | 8,809.5 MiB |
| Prefill | 5,653.8 | 5,196.5 ms | 219 ms | 6.536 s | 85.31 tok/s | 8,809.5 MiB |

The medians show a 6.90% prefill gain, a 6.45% reduction in first TTFT and **4.86% less time per pair**. Follow-up decode is the mean of the four two-sample process rates. It fell 1.74%. The [per-request log](rtx4080-439-perf.txt) preserves the warm-ups and all measurements.

| Paired block | Prefill rate change | First TTFT change | Total time change |
|---|---:|---:|---:|
| 1 · PM | −14.24% | +24.21% | +20.44% |
| 2 · MP | +6.92% | −6.48% | −5.67% |
| 3 · MP | +6.59% | −6.18% | −3.50% |
| 4 · PM | +7.17% | −6.69% | −5.92% |

Summed pair time was **54.993 s on main and 55.720 s on the fork**. The median paired block change was −4.58%. Excluding the first block on both sides as a sensitivity check gives median pair times of 6.880 s and 6.5115 s, a 5.36% reduction. Repetitions within one process share conditions. Four process pairs are too few to estimate tail latency reliably.

### Scratch and staging

The [diagnostic build](../../../../scripts/seppia_validate_scratch_428.patch) requested **402,915,328 bytes** of full-model scratch on both builds at 6,144 MiB and 8,192 MiB placement. Both kept all 4,096 prefill rows, with 29 and 60 experts per layer respectively. A larger second bank in an isolated layer does not necessarily change the peak temporary storage across the entire model.

The separate 8K Nsight Systems traces each recorded 3,760 `stage_fill_kernel` and 4,480 `wgemm_q8_kernel` launches. We compared time covered by each kernel family on the same GPU. Kernel time spent running concurrently counts once in the union.

| Kernel times | Main | Prefill |
|---|---:|---:|
| Staging | 2,028.1 ms | 2,029.0 ms |
| Expert GEMM | 267.0 ms | 374.8 ms |
| Concurrent staging and GEMM | 0 ms | 254.8 ms |
| Union | 2,295.1 ms | 2,149.1 ms |

Overlap covered 12.56% of staging and 67.98% of expert GEMM. The projections took longer under contention. The union shrank by 146.0 ms, or 6.36%. This measures two kernel families during a traced 8K run. The 32K request times above come from independent unprofiled runs.

Both mixed traces failed the strict decode budget. The traces contain real prefill and the checker flags those operations in its decode window. It also found pageable copies, inactive graphs and excess eager launches. The fork exceeded the relative threshold on summed GPU time (+3.71%) and `moe_up` (+37.86%). Summing busy times double-counts concurrent kernels. We retained both findings and measured a single decode request separately.

## Correctness checks on #439

### A restore can be exact even when the next token changes

The diagnostic build verified 78 GPU restores on the private trace and two more on packed prefill. The checks compare saved bytes, shared page IDs, position and n-gram history. The four SealKV runs account for 40 of the 78 private restores. Seal42 was the only one of those four formats to change the answer on the return to B compared with a fresh B. This comparison uses the same build for both answers. A separate paired check compares the fork with main at the same point in the conversation.

### Comparing public branch outputs

The diagnostic run on [public source code](../../../../scripts/seppia_branch_trace.py) verified 14 more restores with two active slots and ten with one. Across the public, private and packed tests **104 restores passed**. The output comparison uses the release binaries separately.

| Active slots | Main fitted | Fork fitted | Matching texts | Return to B reused on main / fork |
|---:|---:|---:|---:|---:|
| 2 | 5 | 5 automatic | 20/20 | 4,832 / 4,832 |
| 2 | 5 | 4 explicit | 20/20 | 4,832 / 4,832 |
| 1 | 1 | 4 explicit | 9/11 | 0 / 4,832 |

With two active slots, main already covered every tested branch. Both builds differed from their own cold answers on the returns to A and B. With one active slot, main had lost B and the four-state fork retained it. The two differing texts were the first visit to B and its return. These checks use short continuations and include control requests. They do not score correctness.

### Matched private branch controls

We compared main with the checkpoint fork on identical token sequences, including cold requests and independent sessions. The 2,048-token tests used BF16 dense weights. The 512-token controls used the default dense format. These are counts of identical short texts.

| Active slots | KV and chunk | Main → fork states | Matching texts | Return to B reused on main / fork |
|---:|---|---|---:|---:|
| 1 | FP8, 2,048 | 1 → auto 1 | 20/20 | 0 / 0 |
| 1 | FP8, 2,048 | 1 → 4 | 20/20 | 0 / 4,048 |
| 2 | FP8, 2,048 | 5 → 4 | 20/20 | 4,048 / 4,048 |
| 2 | FP8, 512 | 6 → auto 6 | 20/20 | 4,048 / 4,048 |
| 1 | FP8, 512 | 1 → 0 | 17/20 | 0 / 0 |
| 2 | Seal4, Seal42, Seal3 and Seal2, 2,048 | 5 → 4 | 11/11 each | 4,048 / 4,048 |

Disabling snapshots changed the seed, B and the return to B. In the ordinary two-slot FP8 replay, both builds matched their cold answer on the return to B. In a separate control with log probabilities, priming just the original seed gave a 3,200-token hit followed by 4,048 on the repeat. Both responses differed from cold on both builds. Using the first 3,073 tokens of B to prime 3,072 reusable tokens gave two matches. The four independent cold controls agreed. A test that checks the copied bytes alone cannot establish text identity.

### Changing only the prefill split on main

We [instrumented the scheduler](../../../../scripts/seppia_boundary_428.patch) on main and compared the same public prompt with two different cold-prefill schedules. Moving one split from 4,096 to 4,064 tokens changed all seven fresh responses. Each now agreed with the return to B. Neither schedule restored a checkpoint or substituted a shared page on those seven requests. In the original schedule the first generated token differed, with top-two margins of 0.125 and 0.375 in the log-probability control.

In the private replay, adding a split at 3,200 changed five fresh responses with log probabilities and left the two ordinary responses unchanged. Request order also differed between those groups. We cannot isolate a log-probability effect. The diagnostic reports on both inputs were byte-identical to the [#428 controls](after-428.md#change-the-split-hold-the-model-and-input-fixed). A change in prefill boundaries alone can explain a text difference after an exact restore.

### What zero saved states means

With `--checkpoint-slots 0` and 512-token chunks, the server reported zero reused tokens at admission for every request. With tenant sharing enabled the engine still substituted existing KV pages **1,401 times across 45 of 104 chunks** for the B prompt. That counts repeated uses of a page. The return to B differed from the cold answer. With `--cache-isolation off` there were no substitutions in the same 104 chunks, and the return matched. Both diagnostic reports reproduced the earlier results exactly. Page sharing and the decision to resume from a recurrent checkpoint are separate.

### Teacher-forced logits

The direct 8,192 MiB offload record matched all **6,704,640 logits** on each of the three binaries. We recorded a main reference separately at each placement. For each combination of prompts and placement, the validator JSON was byte-identical across the three builds and the [two preceding studies](after-431.md#teacher-forced-logits). The tests below count top-1 agreement with the teacher-forced main reference. They do not measure HumanEval or tool-use accuracy.

| Placement | Prompts | M1 | M8 | R20 | Upstream gate |
|---|---|---:|---:|---:|---|
| 27,648 MiB | 16 public | 144/144 | 127/128 | 508/512 | Pass |
| 27,648 MiB | Three review | 27/27 | 24/24 | 92/96 | Fail |
| 8,192 MiB | 16 public | 144/144 | 127/128 | 508/512 | Pass |
| 8,192 MiB | Three review | 27/27 | 24/24 | 96/96 | Pass |

Two further diagnostic runs per build at 27,648 MiB located all four review R20 mismatches at the same `procfs-review` step, replicated across four slots. The reference top two tied at the recorded precision. The verification gap was 0.25. The 99% top-1 threshold still applies, so the smaller set fails even on main at that placement. All 96 review positions matched with more offload at 8,192 MiB.

### Live serving at concurrency four

We ran the upstream serving check once per build with seed 42, temperature zero and a 64-token cap. Every build passed the solo repeat, post-batch solo, long-prompt and concurrency checks. **All three failed the batch identity check.** Both forks matched main on all four solo answers and the long prompt. The separate [six-wave comparison at #431](after-431.md#four-simultaneous-requests) shows how the output can change between launches of the same executable.

| Build | Batched answers matching own solo | Batched answers matching main’s batch | Wave duration | Aggregate tok/s |
|---|---:|---:|---:|---:|
| Main | 2/4 | Reference | 2.524 s | 100.24 |
| Prefill | 2/4 | 3/4 | 2.479 s | 102.07 |
| Checkpoints | 1/4 | 1/4 | 2.531 s | 99.95 |

Each wave completed 253 tokens. A single wave gives a diagnostic sample. These rates cannot establish a throughput ranking or a difference in coding accuracy.

### One request under Nsight Systems

We traced one request per build and placement with 37 prompt tokens and 128 generated tokens. Each trace contained 127 decode rounds. This removes the unrelated prefills that appeared inside the mixed-trace decode window.

| Placement | Main ms/round | Prefill ms/round | Checkpoints ms/round | Eager launches/round |
|---|---:|---:|---:|---:|
| 8,192 MiB | 13.273 | 11.721 | 11.493 | 730.86 |
| 27,648 MiB | 8.973 | 9.067 | 8.797 | 650.87 |

Both forks passed the 3% relative comparison against main at both placements. **All six failed the absolute gate.** No CUDA Graph launches occurred and all builds exceeded 25 eager launches per round. The [PLE requirement for capture](https://github.com/sfumato-ai/seppia/blob/e30b16f0354c9141ac6065c5751d5572e1adaf44/src/models/qwen4/batch.cpp#L32-L34) excludes the memory-mapped setting used here. A single instrumented sample per configuration cannot establish a decode speedup.

## Linux verification

The three Linux Release CPU builds passed 72 tests each, with warnings treated as errors. All three passed the combined CPU premerge gate, which includes five runs of 36 multithreaded tests. The prefill build needed a second attempt. Its first attempt detected 39 of the 40 injected profiler faults, missing [B14](after-442.md#linux-cpu-validation). The unchanged retry detected all 40. Both runs passed the three clean controls. Both forks passed 72 tests under address, leak and undefined-behavior sanitizers and again under ThreadSanitizer. The latter also passed all 36 multithreaded tests five times.

All 12 Linux CUDA builds passed the strict hot-kernel spill scan. For each of the three revisions we checked 17,302 kernel and architecture combinations each on CUDA 12.8 SM89, CUDA 13.4 SM86 and CUDA 13.4 SM89. CUDA 13.4 SM120 covered 18,296 combinations on each revision. These are compile checks. The timings above come from native Windows SM89 binaries.

## Windows verification

Each build passed all 72 CPU tests twice with no skips. CUDA 12.8 compiled with C++ warnings treated as errors, and the strict scan found no hot spills in 17,302 entries. The native CUDA 13.5 build had one hot spill in `pass1_plane012_b1_kernel<5120, 2>` on all three builds. Within each toolkit, the 114 embedded device images were identical across the three executables. This comparison does not cover CPU control flow, stream ordering or scratch allocation.

The full `nn_moe_prefill` numerical test, the [elastic cache test](../../../../scripts/seppia_elastic_428.patch) and the three focused sanitizer checks passed on the prefill build. The `kernels_gqa_qsa` test passed on main.

On the 4080, 51 of 54 L0 tests passed on main and the checkpoint build. The prefill build passed 52 of 55. Each failed `core_dma_batch` and `models_expert_tier` during CUDA synchronization and skipped `vmm_ram_park` on Windows. Memcheck on the prefill build returned the same two failures and one skip. The focused race and synchronization checks passed 6/6. See the separate [Windows copy diagnostics](after-442.md#two-windows-gpu-unit-test-failures) for the effects of switching from batched to individual copies.

### Interrupted measurements

The memory guard stopped seven attempts when Windows commit ran low. Another process ended before a result was recorded. We retained the interruption labels and completed fresh retries for every affected measurement. The lowest sampled commit headroom was 699 MiB. Later runs waited for other workloads to finish and used an earlier stop threshold. The reported GPU timings exclude these waits and incomplete attempts.
