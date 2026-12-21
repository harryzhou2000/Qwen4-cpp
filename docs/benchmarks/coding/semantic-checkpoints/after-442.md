# Seppia on the RTX 4080 after #442

[Reproduction](reproduce-428.md) · [Per-request logs](rtx4080-442-perf.txt) · [Benchmark CSV](rtx4080-442-bench.csv) · [Validation](rtx4080-442-checks.json) · [Structural review](audit-428.md)

The maintainer closed [#223](https://github.com/sfumato-ai/seppia/pull/223#issuecomment-7871493673) after the expert staging work in [#393](https://github.com/sfumato-ai/seppia/pull/393), [#398](https://github.com/sfumato-ai/seppia/pull/398) and [#409](https://github.com/sfumato-ai/seppia/pull/409). They also closed [#275](https://github.com/sfumato-ai/seppia/pull/275#issuecomment-7872740364) after [#416](https://github.com/sfumato-ai/seppia/pull/416) unified KV and recurrent state handling. We left both original branches untouched. These measurements are from separate archival branches.

| Build | Commit | Scope |
|---|---|---|
| Main | [`a22411c`](https://github.com/sfumato-ai/seppia/commit/a22411c035c3abda21e8bdedc2f34fa5d4a08ffb) | Includes [#442](https://github.com/sfumato-ai/seppia/pull/442), which changed startup reporting, residency estimates and automatic speculation planning |
| Prefill | [`f10d77b`](https://github.com/harryzhou2000/seppia/commit/f10d77bb570aa126cb1da42ad6eada2829ad859f) | Stages the next batch of host experts while Qwen4 computes the current projection |
| Checkpoints | [`72b50cd`](https://github.com/harryzhou2000/seppia/commit/72b50cd5bd5883c55631bcca246d2ee5603f7971) | Adds an optional history limit, aligns prefix splits and handles failed checkpoint copies |

Each fork includes main plus one experiment. The [#439](after-439.md), [#431](after-431.md) and [#428](after-428.md) measurements use their own binaries and references. All four bases have the same two stable patch IDs.

## Reading the numbers

We used a modified **32 GiB GeForce RTX 4080**, Windows 11, driver 610.88 and native CUDA 13.5 SM89 Release builds. The model was Unsloth Qwen4-35B-A3B UD-IQ4_XS. Timed requests used BF16 dense weights, FP8 KV, memory-mapped PLE, host embeddings and greedy decoding. Spilled experts ran on the GPU. We turned off vision, speculative decoding, host KV parking and disk KV.

The 8,192 MiB target controls placement. Pools and scratch can take total VRAM above that target. The results describe software-limited placement on this card. They cannot establish that a physical 8 GiB card will fit. The [#428](after-428.md) and [#431](after-431.md) runs also cover 14,848 MiB placement. We limited later tests to the smaller placement because host commit was tight.

On #442 we finished one matched pair of 8K processes. Each ran three cold prompts of 6,168 tokens followed by a short append. Main and the four-state archive both reused 6,160 tokens. Mean follow-up TTFT was 231.4 ms in both processes. The archive added 200 MiB to the engine’s peak allocation. A single process per build gives little information about variability. The [#439 comparison](after-439.md) includes repeated 32K and interrupted coding runs.

## What remains after upstream checkpoint support

Main retains prefix history across branches. Since [#417](https://github.com/sfumato-ai/seppia/pull/417), even a single active request can have a checkpoint when it fits. Additional automatic checkpoints depend on active slots and available memory. The fork lets the user choose `--checkpoint-slots auto|0..32` independently of request concurrency. `auto` keeps upstream sizing for checkpoint-capable models. A positive count is subject to the memory planner. Zero disables recurrent snapshots while other reuse mechanisms can remain active.

### Failed sealed-tail copies

The [fault-injection patch](../../../../scripts/seppia_seal_failure_428.patch) adds a regression test to unmodified main. When a simulated copy failed, `tests/cpu/engine_loop.cpp:3402` found **one checkpoint still in use** after a failed save. The [standalone rollback change](https://github.com/harryzhou2000/seppia/commit/e3c12282fecaedf7c5a7643748bded870f76a121) applied on this base and the full checkpoint fork each passed 30 consecutive `engine_loop` runs. The test forces the error. It gives no estimate of its frequency on real hardware.

The fix discards a partial save and releases a sealed checkpoint’s private tail pages. It also discards the checkpoint after a failed sealed-tail restore. An initial copy into the active slot can fail while leaving the source intact. That source remains available for retry. The fix reuses the upstream admission guard, prevents accidental copies or moves and protects release during unwinding. The upstream failure path already updates the waiting count before waking the caller.

The [CPU replay fixture](cpu-428.json) reproduced the previous output byte for byte. One active slot reused 15,232 tokens automatically, 24,832 with two explicit states and 25,872 with four. At two active slots main already reached 25,872. This synthetic test counts the interrupted prompt and models a different amount of available memory than the GPU test.

### Compatibility with #443

[Upstream #443](https://github.com/sfumato-ai/seppia/commit/d7bd46de8cd375ee76b61941c51c320937b793d2) changed the default and fallback KV formats for Qwen4 and Qwen3.6 on FP8-capable GPUs. The timed runs request FP8 KV explicitly. We separately applied each experiment and the standalone rollback to `d7bd46d` with [`git merge-tree`](reproduce-428.md#cpu-compatibility-with-443). All three merged cleanly.

Main and both combined trees passed the Linux 73-test CPU workflow, the separate CPU gate step and five repetitions of 36 multithreaded tests. The CPU replay reproduced `cpu-428.json` byte for byte. These runs check integration with #443. The 4080 timings on this page belong to #442.

The same injected failure on #443 left one state in use on main. The standalone fix first passed 28 runs before [a separate four-worker cancellation assertion](https://github.com/sfumato-ai/seppia/blob/d7bd46de8cd375ee76b61941c51c320937b793d2/tests/cpu/engine_loop.cpp#L1567-L1624) failed. That test configures zero checkpoints and expected the fourth caller to throw. We retained the failure. The unchanged standalone binary and the full checkpoint build each passed 30 consecutive runs. In a further 50 interleaved rounds, main, the standalone fix and both full experiments each passed 50/50. The cancellation failure did not reproduce. Its cause is unresolved.

### Compatibility with #446

The next upstream changes [expanded Qwen4 PLE and multipart GGUF support](https://github.com/sfumato-ai/seppia/commit/2dc03f05f071c56774f6228309c0103ffa1ae910) and [revised the streaming parser and batch gate](https://github.com/sfumato-ai/seppia/commit/94b43c111577b9deec82a5f330e56fcc105b7a5b). At `94b43c1` the standalone rollback and both full branches still merged cleanly. On Linux, main and the two full integrations passed 74 CPU tests twice and all 36 multithreaded tests five times each. The original CPU fixture still matched byte for byte.

The forced SealKV save failure still left one checkpoint allocated on that upstream revision. With the rollback alone, 30 of 30 `engine_loop` runs passed. The full checkpoint integration also passed 30/30. The new serving and release gate self-tests passed 10/10 and 18/18 respectively. These are [CPU and test-script checks](reproduce-428.md#checking-the-newer-parser-and-gate-at-446). The GPU comparison keeps the three pinned #442 binaries.

## Logit agreement and serving

At 8,192 MiB placement, we recorded sequential logits from main, then repeated the same inputs on fresh processes. **Every one of 6,704,640 logit values matched exactly** on main, prefill and checkpoints. This checks one execution shape. Batching and the boundaries used for prefill can change the answer.

At 27,648 MiB we ran `validate --compare-logits` on two different prompt sets. Each row below compares a different execution shape to teacher-forced main output. M1 runs one row, M8 runs eight together and R20 runs five rows per slot across four slots. The validator JSON matched byte for byte across all three builds on each set.

| Prompt set | M1 | M8 | R20 | Gate |
|---|---:|---:|---:|---|
| 16 public prompts | 144/144 | 127/128 | 508/512 | Pass |
| Three code-review prompts | 27/27 | 24/24 | 92/96 | Fail |

The review set misses the 99% top-1 requirement. Both sets meet the mean KL limit of 0.02 and maximum of 0.15. Comparisons with the same reference tell us whether execution paths agree. They cannot tell us how often the resulting code is correct.

## Linux CPU validation

All three release builds passed 73 CPU tests with warnings treated as errors. We also ran `premerge_gate.py --step ctest-cpu` and `--step ctest-mt --repeat 5` independently. Each build passed 73 CPU cases and five runs of all 36 multithreaded cases with no skips. Both forks passed all 73 cases under Clang address, leak and undefined-behavior sanitizers and under GCC ThreadSanitizer. The latter also passed five repetitions of all 36 multithreaded cases.

**The combined Linux CPU gate failed on every build.** It stops in `test_profile_mem.py` before CTest. It detected 39 of 40 injected problems and passed the three clean controls. B14 launches a short-lived child that performs 12,000 one-byte writes. The profiler reported zero write syscalls in each failed run. We retained three failures on upstream and one on each fork. The profiler and self-test are byte-identical across all three source trees.

| Same B14 fixture on main | Visible processes | Median process scan | Detected all 12,000 writes |
|---|---:|---:|---:|
| Shared Linux host | 3,041 | 86.118 ms | 1/10 |
| Separate PID namespace | 1 | 0.366 ms | 10/10 |

The sampler scans the process table before reading I/O counters. B14 sleeps for 50 ms after writing. A scan lasting longer than that can miss the process. This [isolated diagnostic](reproduce-428.md#diagnosing-the-b14-profiler-self-test) changes only the namespace around B14 and does not establish a passing combined gate. The actual GPU leak checks use a separate workload and run for much longer.

We also tried the whole premerge gate in the private PID namespace on all three builds. Each run detected B14 with 12,000 writes. The namespace prevented the user systemd scopes from working and changed how the system reaped orphaned processes. All three runs missed D29, E31–E34 and F40 and failed clean control N03. The [checks file](rtx4080-442-checks.json) records the host and namespace outcomes separately. Use the private namespace only for diagnosing B14.

### Linux CUDA builds

All three revisions built with warnings treated as errors and passed the strict hot-spill scan on each toolkit and architecture below. The counts are per executable. The scan checks generated device code. Performance measurements still require a physical GPU.

| CUDA | Target | Kernel and architecture entries | Hot spills |
|---|---|---:|---:|
| 12.8 | SM89 | 17,302 | 0 |
| 13.4 | SM86 | 17,302 | 0 |
| 13.4 | SM89 | 17,302 | 0 |
| 13.4 | SM120 and SM120f | 18,296 | 0 |

## Windows validation

All three Windows builds passed the 73-test CPU workflow twice each with no skips. The CUDA 12.8 SM89 builds passed with C++ warnings treated as errors, and the strict scan found zero hot spills in 17,302 entries. The 114 embedded CUDA 12.8 device images matched across all three binaries.

The native CUDA 13.5 builds also had identical sets of 114 device images. On this toolkit the strict scan failed on one hot kernel in 17,302 entries. The pruned output-head kernel `pass1_plane012_b1_kernel<5120, 2>` used an eight-byte stack frame with five local stores and twelve local loads. Both forks share the device code with main. This does not check changes to host-side scheduling or memory lifetimes.

All three binaries passed the five focused tests covering engine options, scheduling, KV ownership, memory planning and Qwen4. Main passed `kernels_gqa_qsa`. The prefill branch passed `nn_moe_prefill` including graph resizing, plus a [separate elastic-cache test](../../../../scripts/seppia_elastic_428.patch). Its fast case passed memcheck, racecheck and synccheck. Windows used [named pipes](reproduce-428.md#local-build-and-test-gates) for Compute Sanitizer.

## Two Windows GPU unit-test failures

Both `core_dma_batch` and `models_expert_tier` returned `cudaErrorIllegalAddress` during stream synchronization on an independent Release build of stock #442. These are small synthetic tests. Neither loads the model. They exercise [the batched-copy implementation](https://github.com/sfumato-ai/seppia/blob/a22411c035c3abda21e8bdedc2f34fa5d4a08ffb/src/core/dma_batch.cpp#L24-L88), which both forks leave unchanged.

We built [two controls](reproduce-428.md#isolating-the-windows-dma-failures) on that upstream tree. Each row shows successful exits from three fresh launches of each test.

| CUDA 13.5 on Windows SM89 | `core_dma_batch` | `models_expert_tier` |
|---|---:|---:|
| Batched copies, stock overlap hint | 0/3 | 0/3 |
| Batched copies, default flags | 0/3 | 0/3 |
| Individual `cudaMemcpyAsync` calls | 3/3 | 0/3 |

The overlap hint alone cannot explain the failures. Individual copies removed the failure in the DMA test. The expert-tier test still failed on every run, leaving its cause open. These controls do not modify the fork commits or the measured executables.

### Full GPU test suite

We also ran the Windows L0 suite serially on each release. Main and checkpoints each passed 51 of 54 tests. Prefill passed 52 of 55, including `nn_moe_prefill`. All three failed the same two tests described above and skipped `vmm_ram_park`. The prefill memcheck sweep also reported 52 passes, one skip and those same two failures. All six focused racecheck and synccheck runs passed for the MoE cache, expert and spill-ring tests.
