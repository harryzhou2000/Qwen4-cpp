# Seppia PR #223 on the submission base

[Draft PR](https://github.com/sfumato-ai/seppia/pull/223) · [Submitted diff](https://github.com/harryzhou2000/seppia/compare/40ce0740cc988f578a4ccd7182c0555a5b7420e0...c502159b74bb0840304ec46303c1419e15480878) · [Model results](README.md) · [Run a new pair](reproduce.md#select-a-revision-pair)

**The model results belong to the first pair.** The second pair has new builds, GPU tests, CPU tests and profiling. The end-to-end public, Django, logit and HumanEval runs still need a repeat on this base. There was insufficient free Windows commit to repeat them under the same memory safeguards.

| Series | Upstream main | Opt-in branch | Scope |
|---|---|---|---|
| Original measurements | [6156af6](https://github.com/sfumato-ai/seppia/commit/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8) | [2e3fec5](https://github.com/harryzhou2000/seppia/commit/2e3fec58979086c6c13e09b1922a237bc07e0716) | [59 model trials](runs.json) and [original checks](checks.md) |
| Submitted | [40ce074](https://github.com/sfumato-ai/seppia/commit/40ce0740cc988f578a4ccd7182c0555a5b7420e0) | [c502159](https://github.com/harryzhou2000/seppia/commit/c502159b74bb0840304ec46303c1419e15480878) | Four commits, 15 files, +849/−94 |

The four patches match under `git range-diff`. Between bases, [#220](https://github.com/sfumato-ai/seppia/pull/220) added NVFP4 support, [#218](https://github.com/sfumato-ai/seppia/pull/218) changed output scheduling, DFlash2 codebook placement, warm TTFT and telemetry, and [#221](https://github.com/sfumato-ai/seppia/pull/221) changed dense INT8 prefill. In particular, drafter placement and streaming can affect timing even when expert machine code matches. The 152/164 HumanEval scores on the original pair are below the study's 153-pass gate. Those short prompts never triggered adaptive allocation.

## Checks on the submitted code

| Check | Outcome |
|---|---|
| SM89 Release, Windows 11, CUDA 13.5.79 | Both servers built. Both diagnostic exports built separately. The replay harness passed simulated recording, replay, duplicate, text mismatch and altered token checks at both depths. |
| Windows lint and CPU | Strict performance and style checks and the Windows lint step passed. All 41 CPU tests in the CUDA build and 38 CPU-only tests passed. |
| Register and local memory audit | The CUDA 13.5.79 build passed `python scripts/check_spills.py build/sm89/CMakeFiles --strict-hot` for 9,714 SM89 entries. The separate four-architecture cache object passed all 40 entries on this toolkit too. |
| SM89 L0 on the modified 32 GiB RTX 4080 | 25/26 passed, including `nn_moe_prefill` and `kernels_moe_cache`. Unmodified main reproduced the sole failure below. |
| Compute Sanitizer | Full memcheck, synccheck and initcheck passed for both focused tests. Full cache racecheck and prefill racecheck restricted to the cache kernels reported zero hazards. Full prefill racecheck remains open after the [earlier timeouts](checks.md#local-checks). |
| Native Ubuntu 24.04, CPU only | Clang 18 ASan/UBSan/LSan 38/38. GCC 13 TSan 38/38 with the [process-local address layout adjustment](checks.md#linux-sanitizer-and-memory-checks). The six multithreaded tests passed five more times each. |
| Linux memory checks | Two Qwen4 CPU runs peaked at 28 and 24 MiB RSS. The profiler detected 35/40 synthetic faults separately and 34/40 during the Linux lint step. Both runs passed all three clean controls. B14 and D24–27 were missed both times, plus D30 in the lint step. The Linux lint step therefore failed. |

### Reproducing the NVFP4 failure

The `qwen4_nvfp4 wgemm_fp8` case in [kernels_moe_experts](https://github.com/sfumato-ai/seppia/blob/40ce0740cc988f578a4ccd7182c0555a5b7420e0/tests/l0/kernels_moe_experts.cpp#L1902-L1910) produced the same relative L2 errors on both submitted revisions. The intermediate pair on `74fe14b` also showed this mismatch. Upstream's 0.040 threshold and arithmetic are unchanged. The measured GGUF uses IQ4_XS and Q4_K experts.

| Rows | Up, both builds | Down, both builds |
|---:|---:|---:|
| 64 | 0.04227 | 0.02729 |
| 200 | 0.04431 | 0.02834 |
| 600 | 0.04285 | 0.02693 |

After [building both servers](reproduce.md#build-both-servers) with the submission IDs, use the [verification commands](checks.md#commands) on the candidate and run the following on both.

~~~powershell
foreach ($tree in $main, $pr) {
    cmake --build "$tree/build/sm89" --target test_kernels_moe_experts -j 2
    ctest --test-dir "$tree/build/sm89" -R '^kernels_moe_experts$' --output-on-failure
}
~~~

### Device code and toolchains

The [release binary comparison](device.txt) matches each arm to its own earlier build using the symbol and SHA-256 of every nonempty SM89 ELF `.text.*` section, counting duplicates. In both arms, 46 of 53 original cubins match in full. The old and new servers contain 53 and 54 cubins respectively. The cache, packed gate/up, packed down and grouped Q8 GEMM families match exactly within each arm. This check cannot establish equivalent dispatch, host code, graph execution, logits or speed.

| Earlier → submitted | All matching / earlier sections | Cache | S8TC up | S8TC down | Grouped Q8 |
|---|---:|---:|---:|---:|---:|
| Main | 9,614 / 9,666 | 7/7 | 48/48 | 24/24 | 50/50 |
| Candidate | 9,614 / 9,669 | 10/10 | 48/48 | 24/24 | 50/50 |

Run from the benchmark repository with `cuobjdump` on PATH. Use the four Release executables from the two pairs. The fork clone needs both branches for the patch comparison.

~~~powershell
git -C $pr range-diff 6156af6..2e3fec5 40ce074..c502159
python -S scripts/offload_device.py "$oldMain/build/sm89/seppia.exe" "$main/build/sm89/seppia.exe"
python -S scripts/offload_device.py "$oldPr/build/sm89/seppia.exe" "$pr/build/sm89/seppia.exe"
~~~

For the [extra cache compilation](checks.md#commands), run the same `nvcc` and strict spill commands once per toolkit, using each toolkit's headers, compiler, `cuobjdump` and `nvdisasm`. CUDA [12.8.1](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json) (nvcc 12.8.93) and [13.4.3](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.3.json) (nvcc 13.4.92) each passed all 40 kernel and architecture combinations in `cache.cu` for SM86, SM89, SM120 and SM120a. The temporary Windows toolchains used SHA-256 verified NVIDIA redistributables. No hot or cold spills, reserved stack frames or local load/store instructions were reported. These are compile-only checks of the changed CUDA unit. Other GPUs and full builds under those toolkits remain open.

## What the direct GPU test shows

The new Nsight Systems trace contains **197** intersections of prefill staging and grouped GEMM intervals across streams (7.710 ms total), and **39** intersections of decode fills and packed gate/up work (1.483 ms). The [intersection query](checks.md#do-the-expert-copies-run-concurrently-with-compute) counts overlapping kernel pairs. Summing their durations cannot tell us how much time the complete model saves.

The [packed fixture](https://github.com/harryzhou2000/seppia/blob/c502159b74bb0840304ec46303c1419e15480878/tests/l0/nn_moe_prefill.cpp) gives the pipeline 64 slots, 256 experts, 512 rows and eight routes per row. On the submitted build, with all 256 experts active, median elapsed time fell from **12.964 to 12.699 ms** (−2.05%). With only the 64 cached experts active it rose from **0.571 to 0.737 ms** (+29.12%). For 129 active experts the change was +0.96%. The short, mostly cached cases expose pipeline overhead. This supports keeping it opt-in.

Each timing spans the first top-k kernel through the end of combine, including gaps. The same test runs three serial calls followed by three pipelined calls in a fixed order with synthetic weights and routes. It checks both against the resident output. Graph replays are excluded here. Profiler overhead, fixed ordering and the small sample limit interpretation. These within-binary comparisons use the 512-row threshold and do not estimate server TTFT for a 4,096-row chunk.

[Original trace samples](prefill-2e3fec5.csv) · [Submission trace samples](prefill-c502159.csv) · [Extractor](../../../../scripts/offload_trace.py)

Use the [Nsight Systems commands](checks.md#do-the-expert-copies-run-concurrently-with-compute) on the corresponding candidate and run the following from the benchmark root. The last row activates only experts 64–255. Negative deltas mean less elapsed time.

~~~powershell
python -S scripts/offload_trace.py "$pr/pipeline.sqlite"
~~~

## Open gates

At submission the [host CI](https://github.com/sfumato-ai/seppia/actions/runs/49547878757) and [CUDA workflow](https://github.com/sfumato-ai/seppia/actions/runs/49547877676) required approval. The [CLA workflow](https://github.com/sfumato-ai/seppia/actions/runs/49547877463) reported a startup failure with zero jobs. The contributor handles the personal signature. Check the PR for later changes.

The next model checks are the matched 12 GiB and 16 GiB Django runs, public serving benchmark, target logits and HumanEval on this exact pair. Other outstanding checks include full racecheck coverage, the Linux profiler failures, the [WSL2 NVML reports](checks.md#linux-sanitizer-and-memory-checks), empirical cold-L2 comparisons, native Linux GPU memory profiling and physical low-memory devices. No shared overflow implementation is part of the PR.
