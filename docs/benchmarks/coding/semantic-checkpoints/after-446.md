# Seppia on the RTX 4080 after #446

[Reproduce the tests](reproduce-428.md#checking-the-newer-parser-and-gate-at-446) · [Run times](rtx4080-446-bench.csv) · [Request logs](rtx4080-446-perf.txt) · [Checks and hashes](rtx4080-446-checks.json) · [Structural review](audit-428.md)

## Scope

The maintainers closed [#223](https://github.com/sfumato-ai/seppia/pull/223#issuecomment-7871493673) after [#393](https://github.com/sfumato-ai/seppia/pull/393), [#398](https://github.com/sfumato-ai/seppia/pull/398) and [#409](https://github.com/sfumato-ai/seppia/pull/409) changed expert staging and VMM chunking. They closed [#275](https://github.com/sfumato-ai/seppia/pull/275#issuecomment-7872740364) after [#416](https://github.com/sfumato-ai/seppia/pull/416) unified KV and recurrent prefix handling. We left both PRs closed and preserved the reviewed branch heads. Each archive below adds a single experiment to upstream.

| Release build | Revision | Question |
|---|---|---|
| Main | [`94b43c1`](https://github.com/sfumato-ai/seppia/commit/94b43c111577b9deec82a5f330e56fcc105b7a5b) | How does the current implementation handle the same requests? |
| Prefill | [`ba53725`](https://github.com/harryzhou2000/seppia/commit/ba5372564cc8547ba827af99b771ed4aa5971f06) | Does overlapping the next expert transfer with the current projection save time after paying for scratch? |
| Checkpoints | [`8d8cba9`](https://github.com/harryzhou2000/seppia/commit/8d8cba9b5c0b45075faf4116312e1687996678ec) | When does a single coding agent benefit from more recurrent states than the automatic allocation? |

For a later comparison that includes the new KV growth reserve, see [0.8.2](after-451.md). Each experiment has the same stable patch ID across [#428](after-428.md), [#431](after-431.md), [#439](after-439.md), [#442](after-442.md) and #446. We compare each to its own base. Since #442, upstream [changed FP8 defaults](https://github.com/sfumato-ai/seppia/pull/443), [expanded multipart GGUF checks and PLE support](https://github.com/sfumato-ai/seppia/pull/447) and [changed serving and the batch identity test](https://github.com/sfumato-ai/seppia/pull/446).

We used a **modified 32 GiB RTX 4080**, driver 610.88 and native Windows SM89 Release builds with CUDA 13.5. The model was Unsloth Qwen4-35B-A3B UD-IQ4_XS. Timings use BF16 dense layers, FP8 KV, memory-mapped PLE, host embeddings, GPU execution of spilled experts, greedy decoding and no drafter, vision, host KV parking or disk KV. We requested the precision explicitly across revisions.

**The 8,192 MiB setting controls placement.** Runtime allocations can take total VRAM above that value. These tests cannot establish fit on a physical 8 GiB card. The first two bases also have 14,848 MiB measurements. The later runs focus on the smaller placement. The short output limits test prefill and reuse. They say little about sustained speculative decode, and we did not grade model accuracy in this series.

The 8K CSV contains one completed main process. Its three follow-ups reused 6,160 tokens each, with a mean TTFT of 230.9 ms. The corresponding checkpoint run stopped when host commit fell. We exclude this unpaired process from performance comparisons. Both builds completed the teacher-forced checks below, as did the prefill archive.

## A reproducible SealKV failure

The [test-only patch](../../../../scripts/seppia_seal_failure_428.patch) forces a sealed-tail copy to throw. Stock #446 with this test left **one checkpoint allocated** after a failed save (`tests/cpu/engine_loop.cpp:3402`, expected zero). With the [standalone rollback](https://github.com/harryzhou2000/seppia/commit/e3c12282fecaedf7c5a7643748bded870f76a121) applied to #446, `engine_loop` passed 30 consecutive runs. The full checkpoint build passed another 30/30. The [reproduction steps](reproduce-428.md#cpu-controls-and-injected-failures) keep the injected upstream executable separate from the release baseline.

A sealed checkpoint owns private KV pages for its unsealed tail. Failure during a new save must release those pages as well as the checkpoint slot. The fix dispatches by format, uses the existing release helper for sealed state and checks for a positive owner before accessing an ordinary radix node. It also discards a checkpoint on a failed sealed-tail restore. An initial copy into an active slot can fail while leaving the saved source valid. That source remains available for retry.

The tests check slot counts, free pages, pool invariants and successful reuse on retry. They establish error handling under injection. They do not estimate how often a real copy fails. The standalone fix is independent of the new CLI setting.

## Numerical checks and serving

### Comparing logits against main

For each suite, clean main recorded its logits at 27,648 MiB placement. Each executable then evaluated the same reference with `validate --compare-logits`. M1 runs one row, M8 runs eight together, and R20 runs five rows for each of four slots. **All three binaries produced identical reports for a given suite.** Two different questions matter here. Do the two forks agree with main on these inputs? Does a wider execution shape agree with its single-row reference?

| Prompt set | M1 matches | M8 matches | R20 matches | Validator |
|---|---:|---:|---:|---|
| 16 public prompts from the serving suite | 144/144 | 127/128 | 508/512 | Pass |
| Three code-review prompts | 27/27 | 24/24 | 92/96 | Fail |

The 20-row review case misses the 99% top-1 threshold on main and both forks. It passes the KL limits with a mean of 0.001545 and maximum of 0.009788. This is agreement with a teacher-forced reference. It does not establish correctness on HumanEval or equivalence of live answers.

At **8,192 MiB** we recorded single-row logits for the three review prompts on main, then repeated the recording on three new processes. The main repeat and both forks matched the original in **6,704,640 of 6,704,640 values**, including all 27 argmax decisions. This uses the offloaded path and a fixed execution shape.

## Build and test results

These are local release and sanitizer checks. The archived branches have no upstream PR CI verdict. The [machine-readable checks](rtx4080-446-checks.json) include revision and executable hashes, suite sizes and failures.

### CPU and static checks

All three builds passed 74 CPU tests twice on Windows and twice on Linux with warnings treated as errors. On Linux we separately ran the CPU step and five repetitions of the 36 multithreaded tests. All passed without skips. Both forks passed 74 tests under Clang ASan, LSan and UBSan and another 74 under GCC TSan. Each TSan build also passed the 36 multithreaded tests five times. Both branches passed strict style and performance lint on every measured base.

The first combined Linux CPU gate on the shared build host failed before CTest on all three revisions. The profiler self-test detected **38 of 40** injected problems and passed all three controls. It missed B11 (synchronous writes) and B14 (12,000 one-byte writes). The [B14 experiment on #442](after-442.md#linux-cpu-validation) explains why a slow process-table scan can miss a short-lived writer. For B11 the gate saw 10 MiB but counted 81, 79 and 82 writes on main, prefill and checkpoints. The required count is over 100. See the [same self-test on 0.8.2](after-451.md#what-the-profiler-missed). The separate model memory runs use a much longer workload.

On the second combined run, main detected 36/40 issues and each archive detected 35/40. All passed all three controls. All missed B11, B14, D24 and D25. The prefill archive also missed D26 and the checkpoint archive missed D27. These extra failures involve short-lived file descriptors or mappings. The [Wave B sampling experiment](after-448.md#profiler-sampling-on-a-busy-host) measured the same six cases using identical profiler code.

### Linux CUDA builds

All 12 Linux build and strict spill checks passed. On each of the three revisions CUDA 12.8 for SM89 and CUDA 13.4 for SM86 and SM89 each scanned 17,317 kernel entries. CUDA 13.4 for SM120 scanned 18,311. These results cover compilation and device code inspection. The model measurements below used the SM89 card.

### Windows CUDA builds

The SM89 build with CUDA 12.8 passed the strict spill check with no hot spills in 17,317 kernel entries. On CUDA 13.5 the strict check failed on one output-head kernel, `pass1_plane012_b1_kernel<5120, 2>`. It had an eight-byte stack frame, five local stores and twelve local loads. Each toolkit produced 114 embedded device images with identical digests across the three arms. This controls for device code. The host launch schedule can still differ.

All three passed the focused engine options, scheduling, pool, memory planner and Qwen4 tests. Main passed `kernels_gqa_qsa`. The prefill fork passed `nn_moe_prefill`, including CUDA Graph replay after resizing, its fast memcheck, synccheck and racecheck cases, and the [separate elastic-cache test](../../../../scripts/seppia_elastic_428.patch).

### Windows GPU suite

The full L0 run passed 52/55 tests on main and checkpoints and 53/56 on prefill. Each skipped `vmm_ram_park` and failed `core_dma_batch` and `models_expert_tier`. Both failures also occur on [unmodified #442](after-442.md#two-windows-gpu-unit-test-failures). These tests use small synthetic inputs. The prefill branch's full memcheck sweep had the same 53 passes, one skip and two failures. The six targeted MoE racecheck and synccheck cases passed.
