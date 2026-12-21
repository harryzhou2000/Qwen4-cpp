# Seppia 0.8.2 on the RTX 4080

[Reproduce the comparisons](reproduce-428.md#seppia-082-builds) · [Results and build hashes](rtx4080-451-checks.json) · [Source review](audit-428.md)

## What changed in 0.8.2

The maintainers closed [#223](https://github.com/sfumato-ai/seppia/pull/223#issuecomment-7871493673) after [#393](https://github.com/sfumato-ai/seppia/pull/393), [#398](https://github.com/sfumato-ai/seppia/pull/398) and [#409](https://github.com/sfumato-ai/seppia/pull/409) changed expert staging and VMM chunking. They closed [#275](https://github.com/sfumato-ai/seppia/pull/275#issuecomment-7872740364) after [#416](https://github.com/sfumato-ai/seppia/pull/416) generalized prefix retention. The closed PRs and their original branches remain untouched. We tested both experiments independently on the fork.

| Build | Source | Difference from main |
|---|---|---|
| Main | [`ea36f3c`](https://github.com/sfumato-ai/seppia/commit/ea36f3c35904ffc8603fcc630f0da66388678e55) | Release v0.8.2, immediately after [#451](https://github.com/sfumato-ai/seppia/pull/451) |
| Prefill | [`0f3b199`](https://github.com/harryzhou2000/seppia/commit/0f3b199238f00188b736f02985dd20eed2a18d82) | Overlaps staging the next group of host experts with computing the current projection |
| Checkpoints | [`8d87769`](https://github.com/harryzhou2000/seppia/commit/8d877697f1be75c10565ba00a9277851fa701dbb) | Bounds recurrent history independently of request concurrency and rolls back failed checkpoint copies |

Upstream now measures scratch at several row counts, accounts for elastic KV growth and changes how new prompts share the GPU with decoding. We retained all three changes. The prefill patch applied cleanly. The checkpoint patch overlapped upstream in `src/engine/live.cpp` and `src/engine/plan.h`. Both the requested checkpoint limit and upstream’s memory accounting flow into the runtime planner.

The new budget test reserves 256 MiB of usable memory, of which 128 MiB is initially mapped for KV and another 128 MiB is needed for subsequent growth. With no reclaimable memory, the planner must fit zero optional states. Reclaiming 128 MiB allows two 64 MiB states. Even one byte of additional growth overhead reduces the count to one. The test requests four states throughout.

### What we measured

We ran the 35B logit checks on a **modified GeForce RTX 4080 with 32 GiB**, Windows 11, driver 610.88, CUDA 13.5 and SM89 Release builds. The model was Unsloth Qwen4-35B-A3B UD-IQ4_XS. We used BF16 dense layers, FP8 KV, memory-mapped PLE, host embeddings and GPU compute for spilled experts. We disabled speculation, vision, host KV parking and disk KV.

This release check covers the public and code-review prompts at 27,648 MiB placement, plus build, fault and profiler checks. Windows commit pressure interrupted the lower placement run. No paired performance result is reported for this revision. The [next comparison](after-448.md) includes timing and branching results.

### Isolated SealKV failure

The [regression test](../../../../scripts/seppia_seal_failure_428.patch) forces a KV tail copy to throw. Stock 0.8.2 with only the test applied still reported one checkpoint in use at `tests/cpu/engine_loop.cpp:3402` after a failed save. The [standalone rollback](https://github.com/harryzhou2000/seppia/commit/e3c12282fecaedf7c5a7643748bded870f76a121) applied to 0.8.2 passed 30 consecutive `engine_loop` runs. The full checkpoint branch passed another 30/30. This is an injected failure. We have no estimate of its frequency in ordinary serving.

Sealed checkpoints hold private tail pages. The rollback dispatches by KV format, releases these pages and drops a partial save. It also discards the checkpoint on a failed sealed-tail restore. An initial copy into the active slot can fail without damaging the saved source, which remains available for retry. The tests check free pages, ownership and reuse on retry. The rollback can be evaluated separately from the CLI and history policy.

## Verification

### CPU tests and failure handling

All three revisions passed 77 CPU tests twice on Windows and twice on Linux with C++ warnings treated as errors. The Linux direct test steps also passed all 77 CPU cases and five repetitions of the 39 multithreaded cases per build. The [CPU replay fixture](cpu-428.json) produced the same bytes on 0.8.2 as on the earlier bases.

Both forks passed all 77 Linux tests under Clang address, leak and undefined-behavior sanitizers and again under GCC ThreadSanitizer. The ThreadSanitizer runs also passed five repetitions of the 39 multithreaded cases on each fork.

The first combined Linux CPU gate on each revision failed in `scripts/test_profile_mem.py` before reaching CTest. On the shared build host the sampler detected 38/40 injected problems and passed all three clean controls. It missed B11 (synchronous writes) and B14 (12,000 small writes). The [#442 investigation](after-442.md#linux-cpu-validation) showed how process scanning can miss a short-lived B14 child. The cause of B11 remains open.

We checked the identical self-test separately on 0.8.2 under WSL2 Ubuntu 24.04.2. It detected both B11 and B14, counting 159 and 12,000 write calls. This was also a failed run. It detected 35/40 problems and passed all three controls. The misses were C20 and C21 (page faults) and E31–E33 (cgroup memory limits and accounting). These are profiler self-tests. The GPU memory measurements below run the actual 35B model in fresh processes.

### What the profiler missed

B11 writes 160 blocks of 64 KiB synchronously. The [upstream self-test](https://github.com/sfumato-ai/seppia/blob/ea36f3c35904ffc8603fcc630f0da66388678e55/scripts/test_profile_mem.py) requires **both** more than 4 MiB and more than 100 write calls. The first combined gate saw the 10 MiB, but counted only 88, 91 and 90 writes on main, prefill and checkpoints. B14 counted zero calls on all three.

We repeated the [two cases separately](reproduce-428.md#checking-both-io-fixtures-on-082) ten times per environment using the same upstream profiler and default disk location.

| Process view | Visible processes | Median scan | B11 write calls | B14 write calls | Cases detected |
|---|---:|---:|---:|---:|---:|
| Shared Linux host | 4,432 | 156.151 ms | 113–150 | 0 | 10/20 |
| Private PID namespace | 1 | 0.308 ms | 149–160 | 12,000 | 20/20 |

B14 keeps the process alive for 50 ms after writing. A single shared-host scan took about three times that long. B11 passed all standalone trials, so these measurements establish that the full gate undercounted synchronous writes but do not isolate why. The isolated trials cannot replace a combined gate, which also exercises cgroup accounting.

On the second combined run, main detected 35/40 issues, prefill detected 36/40 and checkpoints detected 34/40. All passed all three controls. All missed B14, D24, D25 and D27. Main and checkpoints also missed B11. Only checkpoints missed D26. The [Wave B experiment](after-448.md#profiler-sampling-on-a-busy-host) measured the effect of process-table size on these six cases with the same profiler and fixtures.

### Linux CUDA builds

All three revisions compiled with warnings treated as errors and passed the strict hot-spill scan in four configurations. CUDA 12.8 on SM89 and CUDA 13.4 on SM86 and SM89 each checked 17,317 entries per build. CUDA 13.4 on SM120 checked 18,311. The [checks file](rtx4080-451-checks.json) records the executable hashes. Compiling for SM86 and SM120 does not measure speed on those GPUs.

### CUDA builds and focused tests on Windows

On SM89, the CUDA 12.8 strict scan found zero hot spills in 17,317 entries. CUDA 13.5 failed on one output-head kernel in the same set, `pass1_plane012_b1_kernel<5120, 2>`. It used an eight-byte stack frame, five local stores and twelve local loads. For each toolkit the three builds had identical hashes for all 114 embedded CUDA images. This comparison covers the compiled device code. The host code that schedules the kernels differs.

All three builds passed the focused planner, Qwen4, engine options, scheduler and KV pool tests. They also passed `nn_ctx` and `nn_ctx_exactness_invariants`, which cover scratch measurement and allocation. Main passed `kernels_gqa_qsa`. The prefill branch passed the numerical `nn_moe_prefill` test, the [elastic-cache variant](../../../../scripts/seppia_elastic_428.patch) and all three fast Compute Sanitizer checks for that test. Memcheck and synccheck reported zero errors. Racecheck reported zero hazards.

### Windows GPU suite

| Release build | Passed under CTest | Failed | Skipped | Separate `vmm_elastic_roundtrip --fast` |
|---|---:|---:|---:|---|
| Main | 53 | 2 | 1 | Passed |
| Checkpoints | 53 | 2 | 1 | Passed |
| Prefill | 54 | 2 | 1 | Passed |

We ran all registered L0 cases, with one change in coverage. We ran `vmm_elastic_roundtrip` separately in fast mode to avoid deliberate out-of-memory injections on the shared workstation. The CTest counts exclude that case.

All three builds failed `core_dma_batch` and `models_expert_tier` with `cudaErrorIllegalAddress` at stream synchronization. Each skipped `vmm_ram_park`. The two failures also occurred on [stock #442 in an independent build](after-442.md#two-windows-gpu-unit-test-failures). These are synthetic tests. Neither loads Qwen4. The additional passing test on the prefill branch was `nn_moe_prefill`.

The broader prefill memcheck run passed 55 tests including the fast elastic round trip, skipped one and failed the same two tests. The six targeted racecheck and synccheck runs on the MoE experts, cache and spill ring passed.

We set `NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE=named-pipes` for Compute Sanitizer. Across 8,781 samples of the Windows test process tree, the monitor saw 230 test launches and zero TCP listeners. The Windows Firewall log showed no new test-related events. We left the machine's firewall settings unchanged.

### Full-model logits at 27,648 MiB placement

For each set we recorded a reference with stock 0.8.2 and used `validate --compare-logits` on all three builds. Both forks returned **byte-identical comparison reports to main** for each prompt set. This answers a narrower question than whether every batched shape gives the same answer as one row at a time.

| Set | M1 · one row | M8 · eight rows | R20 · five rows per slot, four slots | Verdict on all three builds |
|---|---:|---:|---:|---|
| 16 public serving prompts | 144/144 | 127/128 | 508/512 | Pass |
| Three code-review prompts | 27/27 | 24/24 | 92/96 | Fail |

The entries count top-1 matches against the teacher-forced reference. In the code-review set R20 missed the 99% top-1 requirement. Its mean KL divergence was 0.001545 and the maximum was 0.009788, both within the configured limits. The same failures occurred on [#442](after-442.md#logit-agreement-and-serving) and [#446](after-446.md#comparing-logits-against-main). No HumanEval score can be inferred from these probes.
