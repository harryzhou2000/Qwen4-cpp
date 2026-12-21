# Seppia after Wave B on the RTX 4080

[Commands and pins](reproduce-428.md#wave-b-builds) · [Benchmark CSV](rtx4080-448-bench.csv) · [Timing lines](rtx4080-448-perf.txt) · [Checks and hashes](rtx4080-448-checks.json) · [Source review](audit-428.md) · [0.8.2 comparison](after-451.md)

## What changed

Upstream merged [#448](https://github.com/sfumato-ai/seppia/pull/448) after the 0.8.2 release. It changed checkpoint boundaries, eviction and GPU execution. In particular, Seppia can now keep a replayable checkpoint for a short generation prompt, protect the end of a long prompt while its slot is active, and vary intermediate checkpoint spacing across a long prefix.

The maintainer closed [#223](https://github.com/sfumato-ai/seppia/pull/223#issuecomment-7871493673) after upstream improved expert staging and VMM chunking. They closed [#275](https://github.com/sfumato-ai/seppia/pull/275#issuecomment-7872740364) after upstream generalized prefix retention. We kept those PRs and their original branch heads unchanged. The independent archives below measure the extra work left after those changes.

| Build | Commit | Question |
|---|---|---|
| Upstream | [`416176a`](https://github.com/sfumato-ai/seppia/commit/416176a706ee3ff415d8b93b4aca75ed336bb930) | How well does the new automatic policy work? |
| Double-buffered prefill | [`bacadf1`](https://github.com/harryzhou2000/seppia/commit/bacadf155c2c024b449ccd548a3cc9ac663770a7) | Does staging the next group of host experts during the current projection shorten real requests? |
| Checkpoint history | [`971c496`](https://github.com/harryzhou2000/seppia/commit/971c49695930e2cbe960030f33a6fff2de31a117) | Can one active request benefit from more than one saved state? Can failed copies leave a usable-looking checkpoint behind? |

The hardware was a modified RTX 4080 with **32 GiB** of VRAM. We used Unsloth Qwen4-35B-A3B UD-IQ4_XS, BF16 dense layers, FP8 KV, host embeddings and memory-mapped PLE. Native timings used Windows 11, driver 610.88 and SM89 Release builds compiled with NVCC 13.5. The runtime reported 13.3, so the engine disabled its L2 eviction hints. We disabled speculation, vision, RAM parking and disk KV. An **8,192 MiB placement target** controls weight placement. It does not cap total process VRAM or establish fit on a physical 8 GiB card.

### Coverage after the review guidance changed

[Upstream #453](https://github.com/sfumato-ai/seppia/pull/453) landed while the comparisons were running. Both fork trees merge cleanly with it. The only changes to the studied trees are seven Markdown files. The new guidance asks for broader GPU checks on shared runtime changes.

We use the RTX 4080 for the matched timings and a separate A100 for the [upstream quick gate and KV reclamation experiment](a100-448.md). All tests here concern Qwen4. Other model families, full release coverage and upstream CI approval remain outside this evidence.

### A separate cache issue on Linux

On an [A100 with DFlash2](a100-448.md), stock and both archives discarded a shared prefix on the upstream 20 and 12 GiB edited-prompt tests. When KV growth displaced experts, immediate memory reclamation could evict saved pages before lookup. Requesting four checkpoints alone did not prevent that.

A diagnostic on stock tried lookup first. It restored 3,888 of 3,912 tokens and lowered median follow-up TTFT from 335.5 to 43 ms at 20 GiB and from 638.5 to 112 ms at 12 GiB. All eight edited outputs changed. The 20 GiB difference persisted without speculation. This experiment is separate from both fork branches. The quick gate still failed.

## Checkpoint integration

The fork retains upstream’s hybrid spacing and prompt-end eviction priority. It uses the pool’s minimum reusable prefix alignment, skips checkpoint work when disabled and lets the caller set a history limit independently of the active batch size. Runtime fitting still reserves memory for KV growth. A requested slot count is a ceiling.

### Short prompts

The integration initially failed one scheduler assertion on both Windows and Linux. With 16-token pages, the test expected a 96-token generation prompt to save all 96 tokens. Wave B leaves a token to recompute logits and rounds down to **80** reusable tokens. We changed the [test](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/tests/cpu/engine_loop.cpp#L920-L946) to verify that repeating the prompt restores 80 tokens without saving another state.

The test also covers the 64-token minimum, a 511-token prompt that saves 496 tokens and a cold 513-token prompt that saves 512. Extending the 511-token request by two tokens instead reuses 496. The fork avoids another snapshot one page away. Explicitly warming the 96-token prompt still saves the full 96 for an append.

### SealKV rollback

The [test-only fault injection](../../../../scripts/seppia_seal_failure_428.patch) made stock Wave B fail at `tests/cpu/engine_loop.cpp:3479`. A KV tail copy threw and one checkpoint remained marked in use. This reproduces a failure path. It gives no estimate of how often that copy fails in production.

The [standalone rollback](https://github.com/harryzhou2000/seppia/commit/d3e14448fdb8e96ad198f7b104e79e4d5fe843bd) uses the pool’s format-specific release path, including private tail pages and the new prompt-end pin. It passed 30 consecutive `engine_loop` runs. The checkpoint archive passed another 30. A failure during the initial copy into the active slot leaves the saved source available for retry. A failed sealed-tail restore invalidates the saved checkpoint.

### CPU replay

The [replay fixture](cpu-428.json) produced byte-identical results on this base and the previous six. It checks cache bookkeeping with a fake model. GPU restore and live generation require separate tests.

## Local test results

All three builds passed 77 CPU tests twice on Windows and twice on Linux with warnings treated as errors. The [checks file](rtx4080-448-checks.json) records the initial test expectation failure and its correction. On Linux, the direct CTest steps passed all 77 tests and five repetitions of the 39 multithreaded cases for each build. Both forks passed all 77 cases under Clang address, leak and undefined-behavior sanitizers.

The combined Linux CPU gate stopped before CTest in the first attempt for all three builds. The profiler self-test caught 38/40 injected problems and passed all three clean controls. For B11 it counted 84, 80 and 92 synchronous writes on main, prefill and checkpoints. The threshold was more than 100. For B14 it counted zero on all three. These builds have the same profiler and self-test as [0.8.2](after-451.md#what-the-profiler-missed).

### Intermittent assertion in a CPU test

The first checkpoint ThreadSanitizer run passed 77 cases but failed during the five repetitions of the multithreaded subset. The failure was an assertion, `threw[3]`, with no ThreadSanitizer race report. It occurs in the [upstream overlap and cancellation test](https://github.com/sfumato-ai/seppia/blob/416176a706ee3ff415d8b93b4aca75ed336bb930/tests/cpu/engine_loop.cpp#L1626-L1699), which uses zero checkpoint slots.

We ran the same CPU test binary in 100 fresh processes per build. A separate [test-only probe](reproduce-428.md#isolating-the-overlap-test) delayed the other three workers by 20 ms after their barrier. This let the fourth request reach the scheduler first.

| ThreadSanitizer build | Original timing | Delayed other three workers |
|---|---:|---:|
| Stock #448 | 99/100 passed | 0/10 passed |
| Checkpoint archive | 99/100 passed | — |
| Stock with solo logits disabled in this test only | 100/100 passed | 10/10 passed |

In every failing delayed trial the fourth request entered the mock runtime's [solo decode](https://github.com/sfumato-ai/seppia/blob/416176a706ee3ff415d8b93b4aca75ed336bb930/tests/cpu/engine_loop.cpp#L297-L343). That path does not inject the error the test expects. Disabling solo logits for this fixture routed it through the path that injects the error. The 20 ms delay explains a way to reproduce the assertion. We did not instrument the original intermittent failures.

Neither archive contains this test intervention. The result concerns a test fixture and says nothing about failure rates on the real model.

### Retesting both forks

Both forks completed the full ThreadSanitizer run with 77 passing cases followed by five passes over the 39 multithreaded cases. The checkpoint result required a rerun. The checks file retains the first failure along with the controlled repetitions.

The six source checks passed for the published revisions. For each fork we ran the full style scan including tests, the scan restricted to changes since `416176a` and the strict performance lint. The [source review](audit-428.md) lists every changed file.

### Profiler sampling on a busy host

The combined CPU gate also failed on its second attempt. It detected 35 of 40 injected problems on stock and 34 on each archive. All three passed all three clean controls each time. In the second attempt all missed B14 and D24–D27. Both archives also missed B11. The failing step launches short processes to check the memory profiler before it gets to CTest.

We then ran the [same six fixtures](reproduce-428.md#repeating-six-short-profiler-cases) from stock ten times per environment. The two profiler scripts are byte-identical across the builds. A process-table scan took a median **206 ms** with 5,500 processes visible and **0.331 ms** in a private PID namespace. The short writes and descriptor allocations can finish between samples.

| Injected condition | Host detections | Private PID namespace detections |
|---|---:|---:|
| B11 · synchronous writes | 7/10 | 10/10 |
| B14 · 12,000 tiny writes | 0/10 | 10/10 |
| D24 · 200 open files | 0/10 | 10/10 |
| D25 · 100 pipes | 0/10 | 10/10 |
| D26 · 100 socket pairs | 4/10 | 10/10 |
| D27 · 320 memory mappings | 0/10 | 10/10 |

D24–D27 hold the resources for 120 ms. On the shared host D24 registered at most three open descriptors. All ten isolated D24 runs saw 203. This is evidence of sampling sensitivity. The isolated checks do not replace a passing premerge gate, in particular for orphan processes and cgroups. We retain both failed attempts and all 120 observations in the checks file.

### Linux CUDA builds

All three revisions built with CUDA 12.8 for SM89 and CUDA 13.4 for SM86, SM89 and SM120. The twelve strict scans reported **zero hot spills**. We verified the JSON counts directly. Each SM86 or SM89 scan covered 114 targets and 18,141 kernel entries. Each SM120 build included SM120 and SM120f, with 123 targets and 19,189 entries. These are compiler checks. The tests do not imply that we ran inference on every architecture.

The additional [SM80 runs](a100-448.md#compiler-check-on-sm80) failed the same check on all three builds, with the same 28 hot spills.

### Windows CUDA builds

CUDA 12.8 and 13.5 each produced 114 matching GPU binaries across the three builds. We compared SHA-256 hashes within each toolkit. A match rules out a change to the compiled device code, though the host can still select different launch shapes, schedule work differently or allocate more scratch.

The 12.8 strict spill scan passed across 18,141 SM89 entries. The 13.5 scan failed on one shared output-head kernel, `pass1_plane012_b1_kernel<5120, 2>`. It had an eight-byte stack frame, five local stores and twelve local loads. The [0.8.2 comparison](after-451.md) had the same finding with a smaller set of compiled kernels.

The focused prefill test passed, including its three Compute Sanitizer checks. The separate [elastic staging probe](../../../../scripts/seppia_elastic_428.patch) also passed with the packed expert capacity raised to the full expert count.

### Windows GPU suite

| Build | Passed | Failed | Skipped | Additional elastic VMM test |
|---|---:|---:|---:|---|
| Upstream | 53 | 2 | 1 | Passed with `--fast` |
| Prefill | 54 | 2 | 1 | Passed with `--fast` |
| Checkpoints | 53 | 2 | 1 | Passed with `--fast` |

The two failures were `core_dma_batch` and `models_expert_tier` on every build. Both hit `cudaErrorIllegalAddress` at stream synchronization. These synthetic tests run without model weights. We previously [isolated the Windows DMA failures on stock #442](after-442.md#two-windows-gpu-unit-test-failures). All three builds skipped `vmm_ram_park`.

The prefill archive adds `nn_moe_prefill`, which passed in CTest and under memcheck. We ran `vmm_elastic_roundtrip` separately with its upstream fast option to avoid intentionally exhausting memory on a shared desktop. The first three numeric columns exclude that separate test.

Memcheck passed 55 cases, skipped the RAM parking case and failed the two DMA cases. All six focused racecheck and synccheck runs passed on the MoE cache, spill ring and experts.

For the Windows tests we set `NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE=named-pipes`. In 8,950 samples, the monitor observed 233 test launches across 58 test executables and no TCP listeners. The Windows Firewall log had no new test-related events. We left the firewall policy unchanged.

## Full-model comparisons

### Logits at 27,648 MiB placement

We recorded teacher-forced reference logits on stock `416176a` and ran `validate --compare-logits` against them. All three builds returned byte-identical JSON within each prompt set, including the failed comparison.

| Prompt set | One row (M1) | Eight rows (M8) | Five rows per slot, four slots (R20) | Overall |
|---|---:|---:|---:|---|
| 16 public serving prompts | 144/144 | 127/128 | 508/512 | Pass |
| Three code-review prompts | 27/27 | 24/24 | 92/96 | Fail |

Each fraction counts matching top tokens. R20 agreement on the review prompts was **95.83%**, below the validator’s 99% threshold. Mean KL was 0.001545 and maximum KL was 0.009788. These results match the [0.8.2 run](after-451.md#full-model-logits-at-27648-mib-placement). They test sensitivity to batching and verification shapes. They do not measure HumanEval accuracy or grade a live continuation.

The [diagnostic build](../../../../scripts/seppia_validate_scratch_428.patch) located all four misses at the same code-review step on every build, twice, in reverse orders. At round 1, step 5 the reference had a tie between the two leading logits. The R20 top two were 0.25 apart. Repeating the prompt across four slots accounts for the four mismatches.

### Direct logits at 8,192 MiB placement

All three builds matched all **6,704,640** recorded values in the 27 one-row stages, including an independent rerun of upstream. Maximum absolute difference and mean KL were both zero. Each placed 62 of 256 experts per layer and recorded the same 13,460 cache hits and 25,007 misses. This direct comparison holds the shape fixed. The full validator also exercises larger shapes.

## One agent with several branches

### One follow-up needs only one state

We used the 8K window from [llm-serving-bench v3.3](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3) with one active slot. Each build ran two fresh processes, three pairs per process, in opposite orders. The engine prefills 6,168 tokens on the first request. Both builds reused **6,160 of 6,236** on the follow-up. All responses reached 48 tokens. Both had 62 expert slots per layer and used a 2,048-token prefill chunk.

| Build | First TTFT | Follow-up TTFT | Pair total | Follow-up decode | Engine peak |
|---|---:|---:|---:|---:|---:|
| Stock, one fitted checkpoint | 1,867.5 ms | 234 ms | 3.1825 s | 83.84 tok/s | 8,483.5 MiB |
| History archive, four fitted checkpoints | 1,870.5 ms | 235 ms | 3.1920 s | 84.14 tok/s | 8,683.5 MiB |

The timing columns use medians across the six requests or pairs. Decode is the mean of the two process rates. The three extra states added **200 MiB** and saved no prefill work. The median pair took 0.30% longer. The second block by itself gave 3.184 s on stock and 3.204 s on the fork. The small differences provide no reason to reserve additional history for a simple append.

### Returning to history after a disconnect

The [coding trace](rtx4080-448-trace.csv) replays an interrupted response, a retry, sibling edits, two returns and a switch to a different tenant. We forced the disconnect after seven stream events. It contributes state but no timing. Each replay includes eight completed responses of 12 tokens. We ran two processes per build in opposite orders, with two replays per process. Each cell below is a median over those four replays. The trace publishes counters and timings only.

| One active request | Reused of 31,834 | Sum of TTFTs | Six follow-ups | Return to A | Return to B | Sum of wall times |
|---|---:|---:|---:|---:|---:|---:|
| Stock, one checkpoint | 8,032 | 7,555.6 ms | 5,323.6 ms | 1,433.4 ms | 1,157.8 ms | 8,464.1 ms |
| History archive, four checkpoints | 22,672 | 3,783.5 ms | 1,534.4 ms | 74.9 ms | 83.8 ms | 4,693.5 ms |

Four checkpoints reduced the total wait for first tokens by **49.92%**. The range was 7,535–7,640 ms on stock and 3,750–3,805 ms on the archive. Returning to A and B accounted for most of the difference. Neither build reused any tokens after the tenant switch. The comparison measures short, immediate branch returns with little time for the idle worker to reclaim pages.
