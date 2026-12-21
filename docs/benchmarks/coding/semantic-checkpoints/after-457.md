# Qwen4 prefill and checkpoint history after Seppia #457

21 December 2026 · [Newer SM89 results](after-470.md) · [Reproduce the runs](reproduce-428.md) · [Source review](audit-428.md) · [A100 results](a100-457.md) · [Previous comparison](after-448.md)

## What this comparison tests

The maintainer closed [#223](https://github.com/sfumato-ai/seppia/pull/223#issuecomment-7871493673) after upstream improved expert staging and VMM chunking, and [#275](https://github.com/sfumato-ai/seppia/pull/275#issuecomment-7872740364) after [#416](https://github.com/sfumato-ai/seppia/pull/416) generalized state preservation. Both PRs remain closed at their original heads. Each archived branch below changes one aspect of the current upstream implementation. No run combines them.

| Build | Revision | Question |
|---|---|---|
| Main | [`a122cad`](https://github.com/sfumato-ai/seppia/commit/a122cad538c247b7bd4ed5f39ed6c37edcec627e) | How well do upstream staging and automatic checkpoint sizing work? |
| Prefill | [`27709ce`](https://github.com/harryzhou2000/seppia/commit/27709cec4dddc8ce07b99285913a4f01c7908e38) | Can overlapping host transfers with projection work reduce time on 32K prompts? |
| Checkpoints | [`4361e40`](https://github.com/harryzhou2000/seppia/commit/4361e40d7178e4b0ff04fd218e37d9b7523ee84c) | Does retaining four recurrent states help when a single active request alternates between branches? |

Since [Wave B](after-448.md), upstream fixed [one-row dense epilogues](https://github.com/sfumato-ai/seppia/pull/454), changed [kernel dispatch and dead-code checks](https://github.com/sfumato-ai/seppia/pull/455), corrected [pruned unembedding](https://github.com/sfumato-ai/seppia/pull/456), and changed [placement and Tree-DFlash2 decisions](https://github.com/sfumato-ai/seppia/pull/457). In particular, having host backing alone no longer makes the Qwen4 drafter treat the experts as offloaded. The native comparison specifies the slot count and disables drafting. We also use the upstream Qwen4 quick gate with DFlash2 on a separate Linux GPU.

### Review changes preserved in the archives

* The prefill diff has five files. It excludes the unrelated `engine_loop` test change. The [dispatch path](https://github.com/harryzhou2000/seppia/blob/27709cec4dddc8ce07b99285913a4f01c7908e38/src/nn/moe.cpp) needs a distinct transfer stream and two valid events. During scratch measurement it sizes the staging area from the number of experts. At execution it uses the maximum miss count. One batch needs only one staging bank.
* The checkpoint diff has 16 files. It handles private SealKV tail pages, reuses the [non-copyable admission guard](https://github.com/harryzhou2000/seppia/blob/4361e40d7178e4b0ff04fd218e37d9b7523ee84c/src/engine/loop.h) and makes cleanup non-throwing. The failure path removes the waiting entry before notifying its caller. The [CLI example](https://github.com/harryzhou2000/seppia/blob/4361e40d7178e4b0ff04fd218e37d9b7523ee84c/docs/CLI.md) has its own heading.
* Strict style checks, changed-file style checks and the performance lint passed on both trees. The [structural review](audit-428.md) records the scope and the remaining overlap with main.

### Failure recovery

The public CPU replay [matches the original fixture](cpu-428.json) byte for byte. On clean main the [injected tail-copy failure](../../../../scripts/seppia_seal_failure_428.patch) still leaves one checkpoint counted as used where the test expects zero, at `engine_loop.cpp:3479`. The [standalone fix](https://github.com/harryzhou2000/seppia/commit/78b96464219cd534f31d9841fe741aad0049b32c) and the checkpoint archive each passed 30 consecutive `engine_loop` runs. The standalone commit isolates the failed-copy behavior from the sizing option and performance changes. The fault is injected. These tests do not estimate its production frequency.

All three builds passed 77 Linux CPU tests and five runs of the 39 multithreaded tests. These are contributor-run checks on Qwen4. They cover neither every affected model family nor the full upstream release process.

## Build and profiler checks

Both archive builds passed the address, leak, undefined-behavior and thread sanitizer checks on Linux. ThreadSanitizer also passed the repeated multithreaded suite. On Windows each build completed the 77 CPU tests twice and passed the five focused tests and both GPU context tests. The attention test passed on main. The prefill build passed the numerical MoE test, including the elastic configuration, and Compute Sanitizer reported no errors for memcheck, synccheck or racecheck. We used named pipes for Compute Sanitizer.

The Windows CUDA 13.5 strict scan **failed** on two SM89 instantiations of `pass1_plane012_b1_kernel` for widths 2,304 and 5,120. All three executables contained the same 114 CUDA images, compared by SHA-256 including multiplicities. The scan covered 18,038 kernel and architecture entries. Reusing a compiled kernel does not establish that different builds call it in the same order.

All three Linux builds passed strict spill checks on SM86, SM89 and SM120 with CUDA 13.4 and on SM89 with CUDA 12.8. The [SM80 builds for the A100](a100-457.md) had 28 hot spills each. The [build results](rtx4080-457-checks.json) keep the compiler and target architecture separate. The [new reachability check](https://github.com/sfumato-ai/seppia/blob/a122cad538c247b7bd4ed5f39ed6c37edcec627e/scripts/check_dead_kernels.py) examined 18,038 instantiations per build. The allowlist covered all 21 unreachable groups. There were no new groups or stale entries.

### Why the combined Linux CPU gate stopped

All three builds stopped in `test_profile_mem.py` before CTest. Each detected 34/40 injected problems and passed 3/3 clean controls. The missed cases were the same on every build. This result is separate from the direct CTest results and from profiling the live model.

We [repeated seven short fixtures](reproduce-428.md#adding-the-thread-fixture-on-457) ten times each on main. Both profiler scripts were identical across the three builds.

| Injected behavior | Shared host, 5,745 visible PIDs | Isolated PID namespace, 1 visible PID |
|---|---:|---:|
| B11 · synchronous writes | 10/10 | 10/10 |
| B14 · 12,000 tiny writes | 0/10 | 10/10 |
| D24–D26 · files, pipes or socket pairs | 0/30 | 30/30 |
| D27 · fragmented mappings | 0/10 | 10/10 |
| D28 · 64 new threads | 0/10 | 10/10 |
| Median process-tree scan | 216.654 ms | 0.323 ms |

The shared-host sampler saw one thread in every D28 run. The isolated sampler saw 65. This is consistent with a slow process scan missing transient activity. The namespace experiment changes process visibility. It cannot replace the complete gate, which also tests cgroups and orphans.

## Compatibility with upstream #460

After the timing builds were pinned, upstream changed [dense weight upload](https://github.com/sfumato-ai/seppia/pull/458), [vision tests](https://github.com/sfumato-ai/seppia/pull/459), [XML tool parsing](https://github.com/sfumato-ai/seppia/pull/461) and [low-precision GEMM dispatch](https://github.com/sfumato-ai/seppia/pull/460). We integrated [main `b2058dd`](https://github.com/sfumato-ai/seppia/commit/b2058dd24c2c3bd8d37b8bd2d22c2f3c53e31dae) into each archive separately. The [prefill](https://github.com/harryzhou2000/seppia/commit/345d5661beba561bb7ccc689b9e1934181b19525) and [checkpoint](https://github.com/harryzhou2000/seppia/commit/6a27a1a118cc120f53f936e9a996a90974ae8fe3) diffs each have the same stable patch ID as on #457. The [reproduction notes](reproduce-428.md#compatibility-after-460) include both commit and tree IDs.

On Linux all three sources passed 77 CPU tests twice, and 39 multithreaded tests five times. The CPU replay still matched the public fixture byte for byte. The injected SealKV failure left one checkpoint counted on main. The new [standalone rollback commit](https://github.com/harryzhou2000/seppia/commit/ecd452969783e04fe4c14c4f606ae3795377f3fe) and the full checkpoint archive each passed 30 consecutive runs of `engine_loop`. The fork trees also passed style and performance lint. Timing results on this page apply to the three #457 binaries.

The Linux CUDA 13.4 SM89 builds each passed the strict spill scan with **0 hot spills in 18,039 entries**. The reachability check found 21 allowlisted groups in each build, with no new groups and no stale entries.

### What changed for image checkpoints in #465

[Upstream #465](https://github.com/sfumato-ai/seppia/pull/465) saves the image-dependent position offset when copying a Qwen4 slot. A restored request needs this offset to place subsequent tokens correctly after images. The change also applies to short prefills, packed prompts and concurrent decode. The earlier text-only replay cannot exercise that behavior.

We integrated [main after #467](https://github.com/sfumato-ai/seppia/commit/743ed3d83f34f0b94be972e41ea3ef09f09411d9) into the [prefill](https://github.com/harryzhou2000/seppia/commit/925bf32bb2323ea37d6ad53afb5ed9480ea18394) and [checkpoint](https://github.com/harryzhou2000/seppia/commit/139ed7bc258656bf6a17335acc46d730535c2e3e) archives. The diffs still have the same two stable patch IDs. All three builds passed two rounds of 77 Linux CPU tests and five rounds of 39 multithreaded tests. The replay matched the public fixture exactly. The failed-copy accounting problem remained reproducible on main. The [standalone rollback](https://github.com/harryzhou2000/seppia/commit/45a66766d724474e09de613e15b284da17b2a402) and the checkpoint archive each passed 30 repetitions of `engine_loop`. [Reproduction commands](reproduce-428.md#qwen4-vision-changes-through-467) include the separate GPU tests.

The [build and GPU receipts](integration-467.json) include the binary digests, CUDA scans and test output for #460 and #467. On #467 the strict SM89 scan found **zero hot spills across 18,072 entries** for each of the three Linux builds. The reachability check found no new dead kernels or stale allowlist entries.

**The 4080 passed all four targeted GPU tests on the newer revision.** We compiled with CUDA 13.4 for SM89 on Linux and ran the Linux binaries on the same modified 4080 in Ubuntu 24.04.2 under WSL2, driver 610.88.

| Test at #467 | Main | Prefill | Checkpoints |
|---|---|---|---|
| `qwen4_mtp_batch`, full mode with VRAM check | Pass | Pass | Pass |
| `nn_moe_prefill` | Not present | Pass | Not present |

The [Qwen4 test](https://github.com/sfumato-ai/seppia/blob/743ed3d83f34f0b94be972e41ea3ef09f09411d9/tests/l0/qwen4_mtp_batch.cpp) generates small GGUFs. It compares logits after overwriting and restoring a saved vision state, tests concurrent decode with different offsets and checks packed prefill against separate calls. All three printed `fast=0, VramScope clean`. The prefill tree also passed the [expert staging test](https://github.com/harryzhou2000/seppia/blob/925bf32bb2323ea37d6ad53afb5ed9480ea18394/tests/l0/nn_moe_prefill.cpp). These tests do not exercise the full 35B weights. The [older byte-audit patch](../../../../scripts/semantic_verify_428.patch) predates the offset copy and does not apply unchanged to this version.

## Independent Linux GPU comparison

On the [A100 PCIe](a100-457.md#expert-staging-on-a-32k-window), staged prefill shortened seven of eight matched 32K blocks. Across all measured requests it saved 2.4% of elapsed time. The first prompt was unusually slow on whichever build ran first in each series. Omitting the opening block of each series leaves a 1.7% saving. At 8K, increasing the state count from one to four added 200 MiB and left median follow-up TTFT unchanged for an ordinary append.

All 12 [process memory trials](a100-457.md#independent-process-memory-measurements) finished without a reported VRAM leak, orphan or OOM kill. The separate upstream quick gate with DFlash2 **failed on every build**. Among other failures, the 20 GiB trial lost its prefix. In [instrumented runs at 20 and 12 GiB](a100-457.md#tight-budgets-with-dflash2), both main and the checkpoint archive shrank the KV pool between turns and reused zero tokens. Reserving more checkpoints alone did not solve this case.

## Full-model validation on the RTX 4080

[Results and build hashes](rtx4080-457-checks.json) · [Measurements](rtx4080-457-bench.csv) · [Per-request logs](rtx4080-457-perf.txt) · [GPU activity](rtx4080-8192-activity.csv)

These measurements use Unsloth Qwen4-35B-A3B UD-IQ4_XS on a modified **32 GiB** RTX 4080. The Windows builds target SM89. We used BF16 dense layers, FP8 KV, host embeddings, memory-mapped PLE and no speculation, vision or host/disk KV parking. The placement targets control how weights are divided between the GPU and host. Total allocation can exceed them.

### Teacher-forced checks at a 27,648 MiB placement target

| Set | M1 · one row | M8 · eight rows | R20 · five rows × four slots | Validator |
|---|---:|---:|---:|---|
| 16 public prompts | 144/144 | 127/128 | 508/512 | Pass |
| Three review prompts | 27/27 | 24/24 | 92/96 | Fail |

For each set, the three builds produced byte-identical JSON reports. The reports also match [Wave B](after-448.md#logits-at-27648-mib-placement). The numbers count matching top tokens against the single-row reference. R20 agreement on the review set was **95.83%**, below the 99% requirement, despite a maximum KL divergence of only 0.00979. R20 here is a validation shape. We did not enable a drafter during these measurements.

A [diagnostic build](../../../../scripts/seppia_validate_scratch_428.patch) repeated this check twice per build, reversing the build order. In all six runs the four mismatches were **one step copied across four slots**. The leading reference logits were tied on the `procfs-review` prompt at round 1, step 5. The two leading R20 logits differed by 0.25. All six validation reports matched the original main report byte for byte. We count the strict failure. This comparison tests numerical behavior across shapes, without measuring task accuracy or establishing that long greedy continuations agree.

### Direct comparison at 8,192 MiB placement

We recorded a new single-row reference using main with this placement. We then recorded independent runs of all three uninstrumented executables. All **6,704,640 elements** matched the reference exactly in every run. All 27 top tokens matched and the maximum absolute error was zero.

This is a teacher-forced comparison of the same shape at the same placement. It does not waive the R20 failure, test the accuracy of a generated program, or show that an edited request produces an identical continuation.

## Timing on the RTX 4080

### An ordinary follow-up at 8K

Each process handled three measured pairs with an 8,192 MiB placement target. The 6,168-token prompt and its follow-up shared 6,160 cached tokens. Both builds kept 62 experts per layer.

| Requested history | Mean cold TTFT | Mean follow-up TTFT | Decode at depth | Engine peak |
|---|---:|---:|---:|---:|
| Main, automatic (one) | 1,862.1 ms | 230.7 ms | 84.7 tok/s | 8,483.5 MiB |
| Checkpoint archive, four | 1,864.2 ms | 232.2 ms | 84.2 tok/s | 8,683.5 MiB |

The extra states cost 200 MiB and did little for a normal append. This pair does not test a return to an older branch. For that comparison see the [preceding run](after-448.md) and the [public replay on three earlier builds](README.md#results-by-workload).

### 32K prefill and slow first requests

A process handled two measured pairs after two short warm-ups. Each pair started with 29,380 cold tokens, then reused 29,376 tokens in a 29,448-token follow-up. Both arms used 60 resident experts per layer, a 4,096-token prefill chunk and 48 greedy tokens per request.

| First matched block, prefill archive first | Cold TTFT 1 | Cold TTFT 2 | Pair 1 elapsed | Pair 2 elapsed | All four requests |
|---|---:|---:|---:|---:|---:|
| Main | 5.553 s | 5.505 s | 6.828 s | 6.819 s | 13.647 s |
| Prefill archive | 18.123 s | 5.190 s | 19.490 s | 6.582 s | 26.072 s |

The first block was **91.1% slower** on the archive. The second measured pair alone was 3.5% faster. We retain the slow sample in the primary result. It is large enough that this block alone cannot establish a repeatable gain.

We sampled device activity every 200 ms. While memory use was at least 97% of each process peak, reported GPU utilization was at most 10% on **65/134 samples** for the archive and **0/73** for main. The counts were 69 and 2 at the 95% threshold, and 64 and 0 at 100%. The largest gaps between samples were 215 and 218 ms. These are whole-device observations. They cannot distinguish host stalls, paging, transfers or other causes.

A separate main process also took 19.736 s on a first cold request. The run stopped under Windows commit pressure before completing the block. We exclude it from both totals. The [checks](rtx4080-457-checks.json) list guarded attempts, including trials stopped when a competing build started. The watchdog used both available commit and physical memory. It stopped only the benchmark it launched.
