# Seppia checks after #336

18 December 2026 · [Routed prefill samples](rtx4080-336-staging.csv) · [Public replay](cpu-278.json) · [Earlier full-model measurements](after-307.md)

We compared [main `9f4a26f`](https://github.com/sfumato-ai/seppia/commit/9f4a26fc755d79e4c37a69623c03e38e7902e88a) with two independent branches. [#223 `9cee00f`](https://github.com/harryzhou2000/seppia/commit/9cee00ff29efdda842534ae8d36fc4f24aef3cfa) wires double-buffered expert staging into both prefill entry points. [#275 `d660fbb`](https://github.com/harryzhou2000/seppia/commit/d660fbbfc40de20ad71a199106ae3d02a6a29744) keeps the checkpoint boundary available for disk parking even when the request can skip a copy.

## Restoring checkpoints after clearing the disk cache

Upstream now needs the exact recurrent state at the parked token boundary. The [engine-loop regression test](https://github.com/harryzhou2000/seppia/blob/d660fbbfc40de20ad71a199106ae3d02a6a29744/tests/cpu/engine_loop.cpp#L1316) uses a fake model, a real disk store and 16-token pages. It keeps the device-side cache intact while clearing the disk tier. The test checks the state position on every recurrent snapshot. We also ran the same cases with counters in place of the new assertions against main and the intermediate [rebase `820fdf9`](https://github.com/harryzhou2000/seppia/commit/820fdf96a361a0f5579b5a06b7de1a3a183ed428).

| Observation | Main | #275 before fix | #275 after fix |
|---|---:|---:|---:|
| Tokens restored when warming a 530-token prompt again | 528 | 528 | 528 |
| Restored prefix saved to disk | No | No | Yes |
| Disk snapshots on repeating a 64-token prompt | 1 | 0 | 1 |
| Additional state copies on that repeat | 1 | 0 | 0 |
| Newly cached tokens reported on that repeat | 64 | 0 | 0 |
| Snapshots with mismatched state positions | 0 | 0 | 0 |

The 64-token prompt generates two tokens. Its active state has advanced past the aligned boundary. The engine must use the saved checkpoint at token 64. The fix tracks which checkpoint is available separately from which checkpoint was created. This keeps disk parking and token accounting consistent.

The final engine-loop test passed 20 consecutive Release runs. The [nine-step synthetic replay](cpu-278.json) matched the archived output byte for byte. With one active slot and four checkpoints, retry A reused 4,016 tokens, return B reused 4,000 and the other tenant reused zero. Automatic sizing matched main for one and two active slots. These checks cover the scheduler and store. They cannot prove GPU state or generated-text parity.

## Routed MoE prefill

Qwen4 can now send routed expert outputs and weights straight to a fused hyper-connection operation. We timed the shared `prefill_routed` call on a modified 32 GiB RTX 4080, Windows 11, driver 610.88 and CUDA 13.5. After each timed sample we combined the output separately and compared it bit for bit with a fully resident reference. The timed interval excludes both the standalone combine and Qwen4's downstream fusion, so the absolute times differ in scope from the [previous probe](after-320.md#expert-staging).

The synthetic layer uses packed IQ4_XS gate/up and Q4_K down weights, BF16 input, 2,048 hidden units, 512 intermediate units, top-8 routing and 64 cached experts out of 256. Misses are distinct active experts outside that initial cache. Each sample averages four calls in a warmed CUDA graph. We ran separate processes in main, #223, #223, main order with five samples per cell in each process. Each column shows the median of ten samples per cell.

| Rows | Misses | Main µs | #223 µs | Latency change |
|---:|---:|---:|---:|---:|
| 512 | 0 | 422.88 | 424.56 | +0.40% |
| 512 | 65 | 4,678.36 | 4,642.05 | −0.78% |
| 512 | 192 | 12,907.12 | 12,872.42 | −0.27% |
| 2,048 | 0 | 912.46 | 914.78 | +0.25% |
| 2,048 | 65 | 5,201.66 | 5,119.87 | −1.57% |
| 2,048 | 192 | 13,237.38 | 13,199.45 | −0.29% |
| 4,096 | 0 | 1,700.99 | 1,710.08 | +0.53% |
| 4,096 | 65 | 5,989.38 | 5,937.98 | −0.86% |
| 4,096 | 192 | 14,148.74 | 13,980.76 | −1.19% |

All 180 samples matched the combined resident output bit for bit. The 4,096-row scratch allocation grew by 35,660,032 bytes (34.0 MiB). In the six cases with misses, median latency fell by 0.27–1.57%. With all active experts cached it rose by 0.25–0.53%. There are just two processes per arm. These small changes need an end-to-end run before drawing conclusions about request latency.

## Validation

| Check | Main | #223 | #275 |
|---|---:|---:|---:|
| Linux Release CPU gate, including strict lint and style | 62/62 | 62/62 | 62/62 |
| Multithreaded Release tests | 23 × 5 | 23 × 5 | 23 × 5 |
| Clang 18 ASan, LSan and UBSan | — | 59/59 | 59/59 |
| GCC 13 TSan, then multithreaded stress | — | 59/59 + 23 × 5 | 59/59 + 23 × 5 |
| Windows CPU subset | 5/5 | 5/5 | 5/5 |

The Windows subset covered `gpu_memory_plan`, `models_qwen4`, `engine_options`, `engine_loop` and `models_kv_pool`. Both PRs retain a standalone test fix that takes the fake drafter's mutex before reading observations in the overlap cancellation test. On #223, the [SM89 numerical test](https://github.com/harryzhou2000/seppia/blob/9cee00ff29efdda842534ae8d36fc4f24aef3cfa/tests/l0/nn_moe_prefill.cpp#L94) passed for ordinary and routed output, including scratch sizing, cache resizing and graph replay. Compute Sanitizer on its fast case reported zero memcheck and synccheck errors and zero racecheck hazards.

**The local strict spill check failed on main and both branches.** The [SM86 audit](sm86-336-spills.md) with CUDA 13.2 reported ten hot spills. The three reports were byte-identical. The [SM89 audit](sm89-336-spills.md) with CUDA 13.5 reported two hot spills on #275's 101 production CUDA objects. The sets of 101 CUDA binary hashes extracted from all three Windows executables matched. Neither PR changes CUDA kernels. The previous [#223](https://github.com/sfumato-ai/seppia/actions/runs/50108495776) and [#275](https://github.com/sfumato-ai/seppia/actions/runs/50108499384) CUDA jobs passed on the earlier revisions with the upstream toolchains, including Linux CUDA 13.4. Those results apply only to the previous heads.

**Full-model evidence remains open.** The header-only `seppia plan --json` checks accepted the Unsloth Qwen4-35B-A3B UD-IQ4_XS configurations at an 8,192 MiB placement budget for 32K on main and #223, and 8K on main and #275. The static [checkpoint estimate](https://github.com/sfumato-ai/seppia/blob/9f4a26fc755d79e4c37a69623c03e38e7902e88a/src/gpu/memory_plan.cpp#L809) is one on both arms. Only live pool initialization reports the actual fitted count. The available Windows commit was too low for matched model loads. This leaves current TTFT, throughput, `[seppia:perf]`, logit parity, GPU restoration, concurrent serving and peak memory unverified. The [earlier R=20 top-1 miss and concurrent differences](after-307.md#correctness-and-release-checks) remain open.

## Reproduce

Use separate disposable source trees at the three linked commits. Follow [the build and test commands](after-320.md#reproduce) with the current revisions. In the benchmark checkout, use the following commands in place of the two probe generation commands. The new option selects the routed call. Omitting it still reproduces the earlier probe.

~~~powershell
python scripts/seppia_stage_probe.py emit $prefill main "$main/tests/l0/nn_primitives.cpp" --routed
python scripts/seppia_stage_probe.py emit $prefill prefill "$prefill/tests/l0/nn_primitives.cpp" --routed
~~~

Build the probes and run the four processes in the same order as in the linked instructions. To recompute this table directly from the published samples, run the following in the benchmark checkout.

~~~sh
python scripts/seppia_stage_probe.py summary docs/benchmarks/coding/semantic-checkpoints/rtx4080-336-staging.csv
~~~

On Linux, build the CPU tests in each Ninja Release tree. To repeat the disk regression, run the following from the #275 checkout. The `semantic_replay.py --fixture` commands in the linked instructions reproduce the independent branch controls.

~~~sh
ctest --test-dir build/sm86 -R '^engine_loop$' --repeat until-fail:20 --output-on-failure --no-tests=error
~~~

To check the two older revisions, copy only `test_loop_disk_park_slot_state_stands_at_parked_length` from the linked #275 test into the corresponding CPU test in each disposable tree. Keep the 528-token reuse and zero-misplacement assertions. For the other four new assertions, record `retry.parked`, `repeat.cache_created_tokens`, `runtime.copy_slot_calls - copies` and `state_parks.load() - parks`. We ran this function alone with those four counters printed, then repeated the unmodified suite on the final revision.
