# Seppia #223 verification follow-up

[Draft PR](https://github.com/sfumato-ai/seppia/pull/223) · [Submitted measurements](submission/README.md) · [Original integration report](integration.md) · [Offline checker](../../../../scripts/offload_evidence.py)

**The draft stays unqualified.** The submitted RTX 4080 pair scored **152/164** against a minimum of **153**. The Linux checks below cover additional compilers, GPUs and cache behavior. The [64-trial submission](submission/runs.json) remains pinned to `40ce074` and `c502159`. No new throughput claim uses a shared GPU or a diagnostic executable.

## Which source ran

Each merge is the output of `git merge-tree --write-tree <main> c502159` with upstream first. All merged cleanly. The fork still contains the four opt-in commits. The benchmark harness and diagnostic executables live outside Seppia.

| Main commit | Git tree after merging the draft | Checks |
|---|---|---|
| [f5a7159](https://github.com/sfumato-ai/seppia/commit/f5a715947588905716fecbc12ce240824f9fb2db) | `dead535c2b63f9a50293dad09ecc5340d28abad4` | Linked Windows SM89, CPU 41/41. Linux lint, ASan/UBSan/LSan 38/38, TSan 38/38 and 30 repeated multithreaded tests passed. |
| [3fb6439](https://github.com/sfumato-ai/seppia/commit/3fb6439c872963ba0428705b598226811525828f) | `2b42e3bd747a20946404964c134097ab7e38f282` | Linked Windows SM89, CPU 42/42. Linux CPU-only 39/39 and lint passed. Matched full-model A100 checks with mmap and pinned PLE. |
| [6a7aa02](https://github.com/sfumato-ai/seppia/commit/6a7aa02ccf59144275e45ec959165091eb99df56) | `fc4492436f57097874c7b6526649dea65faedaec` | Linked Windows SM89 and Linux SM80. Linux main and merge and Windows merge passed 41/42 CPU. Windows CPU-only main reproduced the failing registry test. |
| [6e87c56](https://github.com/sfumato-ai/seppia/commit/6e87c56c6aeeeb10b7d37c087c29d58d21a93256) | `628ef0b0a0a2b2889930a20dda4f2dbfda257771` | Final comparison with [#229](https://github.com/sfumato-ai/seppia/pull/229) asynchronous Qwen4 PLE prefetch and [#230](https://github.com/sfumato-ai/seppia/pull/230). Linked Windows SM89 merge and both Linux SM80 builds. Same 41/42 on all three. Linux lint passed. |

**The CPU failure is a synthetic GGUF fixture.** [The generic helper](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/tests/cpu/models_registry.cpp#L22-L34) writes 28 layers. [The new nested path test](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/tests/cpu/models_registry.cpp#L182-L193) uses it for Inkling2, which requires 24. Both unmodified main and the merge throw `inkling2 gguf: unsupported block_count=28 (expected 24)`. In isolated copies of this test, replacing only the two calls for `nested1` and `nested2` with `write_synthetic_inkling2_gguf(nested1)` and `write_synthetic_inkling2_gguf(nested2)` made both Linux tests pass. The production loader and original tests stayed unchanged. The earlier TSan checks and repetitions used process-local [address layout control](checks.md#linux-sanitizer-and-memory-checks).

## The SM89 failure is a kernel unit test

The submitted PR passed 25/26 L0 tests on the RTX 4080. Both submitted builds and the `f5a7159` merge reproduced the same failing NVFP4 case. The latter L0 run stopped after 15 completed tests, with both focused tests passing. Local GPU use precluded a new uncontended suite and physical 12 GiB model run. Only the completed tests count.

[The fixture](https://github.com/sfumato-ai/seppia/blob/40ce0740cc988f578a4ccd7182c0555a5b7420e0/tests/l0/kernels_moe_experts.cpp#L1658-L1671) uses the Qwen4 shape, allocates ten synthetic experts and masks the other 246 logits. It generates random inputs, routes eight ways, computes the gated activation and down projection, then samples output elements. There is no GGUF load, KV cache or model memory-fit test. The submitted model uses IQ4_XS gate/up and Q4_K down. This separate NVFP4 + FP8 failure cannot explain its HumanEval misses.

[The stock reference](https://github.com/sfumato-ai/seppia/blob/40ce0740cc988f578a4ccd7182c0555a5b7420e0/tests/l0/kernels_moe_experts.cpp#L1860-L1910) uses the original BF16 input and directly decoded weights. The device multiplies FP8 operands. A separate [observer](../../../../scripts/offload_fp8.py) on `c502159` retains the same GPU output and recomputes the gate/up reference twice. The first uses the actual quantized activation bytes and per-row scales. The second also uses the suite's software E4M3 weight rounding. All entries are relative L2 errors.

| Rows | Sampled values | Original up | Rounded input | Both rounded | Original down |
|---:|---:|---:|---:|---:|---:|
| 64 | 3,968 | 0.042265 | 0.015235 | 0.001729 | 0.02729 |
| 200 | 4,216 | 0.044311 | 0.017671 | 0.001662 | 0.02834 |
| 600 | 4,216 | 0.042850 | 0.016633 | 0.001669 | 0.02693 |

Most of the observed error disappears when the reference follows operand rounding. The original **0.040** end-to-end tolerance is still exceeded in all three up cases. [Observer output](verification/fp8.csv). Neither the tolerance nor the pass criterion changed.

## Full-model accuracy

[Weights and DFlash2 hashes](verification/model.sha256) · [Run settings and binary hashes](verification/runs.json) · [Task hashes and grades](verification/answers.csv)

All pairs use Unsloth UD-IQ4_XS, greedy temperature 0, seed 42, thinking off, DFlash2 with seven requested draft tokens, suffix lookup disabled and at most 512 output tokens per task. One nearly deterministic pass per condition. Each task has zero reused tokens. Every row below uses an independent 2,952-token calibration request before task zero. The separate [submission without calibration](submission/humaneval.csv) also scored 152 on both arms. Only the isolated [Docker grader](../../../../scripts/he_grade.py) executes generated programs. Identical program hashes reuse the cached verdict.

| Hardware, main revision | PLE and KV | Main | Adaptive | Changed answers / programs / grades |
|---|---|---:|---:|---:|
| RTX 4080, `40ce074` | mmap, FP8 | 152 | 152 | 0 / 0 / 0 |
| A100, `3fb6439` | mmap, BF16 | 149 | 149 | 0 / 0 / 0 |
| A100, `3fb6439` | pinned RAM, BF16 | 149 | 149 | 0 / 0 / 0 |
| A100, `6e87c56` | mmap, BF16 | 149 | 149 | 0 / 0 / 0 |

Scores are passes out of 164. The A100 PCIe 80 GB used Ubuntu 24.04, driver 620.70.06, CUDA 13.2.51 and an explicit `80-real` test build outside the project's normal GPU presets. The 10,752 MiB planner setting produced 108 slots per layer before calibration and 92–124 afterward. DFlash2 codebooks stayed in VRAM. The BF16 dense policy preserves quantized GGUF projections. [The banner](reproduce.md#select-a-revision-pair) shows the first layer's stored format.

Three comparisons help interpret the numbers.

- On the RTX 4080, [older resident main `a6af8e6`](../fork-4080-history.md#the-first-comparison-on-upstream-a6af8e6) passed [153 tasks](verification/resident-a6af8e6.csv). The submission changed 58 answers and 55 extracted programs, gaining tasks 101 and 108 and losing **12, 81 and 147**. Task 12 mixed an unindented first line with indented function-body code and failed to parse. Task 81 hit the 512-token cap and failed an assertion. Task 147 omitted triples with three equal nonzero residues modulo three. No corrections or regrading were applied. The earlier run also changed revision, placement and PLE access, so this comparison cannot isolate one cause.
- Moving the **same submitted PR** from RTX 4080 to A100 with mmap changed 69 answers, 66 programs and seven verdicts. Tasks 75 and 147 started passing. Tasks 83, 89, 101, 108 and 129 stopped passing. GPU, software stack and KV precision changed together. This cannot measure an isolated BF16 effect.
- On the A100, changing mmap to the 10.73 GiB pinned PLE table changed 19 answers and 19 programs on `3fb6439`. Task 9 stopped passing, 129 started passing and 118 changed failure type. Both builds logged zero-copy GPU gather. This can also affect which verification path is eligible. The logs do not count tree rounds.

The full-model evidence shows no short-task regression attributable to the four offload changes in these pairs. It does **not** qualify a configuration at 153. The A100 was shared, so its results are for correctness only.

## KV reclamation and recovery

[Resize events](verification/resize.csv) · [Private-run exporter and offline checks](../../../../scripts/offload_evidence.py) · [Pressure probe](../../../../scripts/offload_pressure.py)

Each cycle starts a fresh 131,072-token server, warms up and calibrates. It asks task 0 after a 32K Django excerpt, then task 161 alone, then task 32 after a 64K excerpt, then task 161 alone. It repeats that sequence in the same process. Prompt lengths were 32,962, 172, 65,872 and 172 tokens. These **eight diagnostic checks per run** cover three distinct tasks. They are separate from the HumanEval score, the timed 8K extensions and SWE-bench solve rates.

The stock executable saw ample free VRAM. The separate pressure build caps the three free-memory queries in KV growth and shrinkage using the mapped expert and KV bytes at first growth plus 320 MiB. It always takes the smaller of actual and simulated free memory. The budget was 7,906,263,040 bytes for these mappings only. Production CUDA VMM operations, graph invalidation, routing and decoding still execute. This is synthetic pressure. No ballast allocation or hard device limit was used.

| Main revision | Probe | Main passes | PR passes | Different answers | Slot changes per arm |
|---|---|---:|---:|---:|---:|
| `3fb6439` | Stock queries | 8/8 | 8/8 | 3 | 0 |
| `3fb6439` | Pressure | 7/8 | 8/8 | 3 | 24 |
| `6e87c56` | Stock queries | 8/8 | 8/8 | 3 | 0 |
| `6e87c56` | Pressure | 7/8 | 8/8 | 4 | 24 |

Under pressure both arms started with 105 nominal slots and mapped 16,384 KV positions. At 40,960 positions both reported 97 slots. At 73,728 positions main reported 85 and adaptive 87. All four resets in each run restored 105 slots and 16,384 positions. [The slot count](https://github.com/harryzhou2000/seppia/blob/c502159b74bb0840304ec46303c1419e15480878/src/models/qwen4/qwen4.cpp#L141-L145) is a common sizing input. Actual adaptive capacities varied across layers, initially 90–121 after calibration. Both arms kept draft codebooks on the host.

The standalone submitted `c502159` pressure probe also restored all four times and scored **6/8**, failing both 64K task 32 assertions. On each later main, one of the two 64K calls failed, on different repetitions. All 36 short resets across the nine runs passed with the same response hash. Long answers sometimes changed even within one process on identical prompts and even with stock memory queries. These samples show that recovery ran and that long responses vary. They cannot establish a quality win, lossless long-context behavior, physical fit or successful recovery from a failed page mapping.

## GPU checks and builds

| Check | Findings |
|---|---|
| [Unfiltered racecheck](verification/gpu-run.log) | Submitted `c502159`, A100, Compute Sanitizer 2026.1. Both full fixtures passed with zero errors and zero warnings. Cache took 2.15 s, prefill 17 min 3.71 s with 28,670,288 KiB peak host RSS. The Windows prefill retry stopped under host memory pressure and remains incomplete. |
| Linux profiler | On the A100 host, unmodified Linux lint and profiler self-tests detected all 40 faults with all three controls clean on the submitted head and the four merges. The [earlier Linux misses](integration.md#checks-on-the-submitted-code) are host-sensitive. The [WSL2 NVML reports](checks.md#linux-sanitizer-and-memory-checks) remain unresolved. |
| Native SM86 memory | RTX A5000, Ubuntu 24.04, driver 610.57.04, CUDA 13.5.79. Two runs each of [cache](verification/gap-test_kernels_moe_cache.json) and [prefill](verification/gap-test_nn_moe_prefill.json) passed, with zero measured VRAM leak, orphans or OOMs. This covers the focused test processes, with another service resident on the device. |
| [Final merged L0](verification/linux-tests.txt) | Linux A100 on the `6e87c56` merge passed 26/26. This includes the two focused fixtures. An SM80 pass cannot check the SM89 FP8 branch, which is gated on kernel support. |

The [full Linux builds](verification/builds.csv) used the project's `dev` preset with each toolkit's own headers and tools. All three passed 41/41 CPU tests. Multi-architecture compilation gives no hardware coverage for Blackwell.

| Submitted source | Toolkit | Architectures | Entries inspected | Hot spills |
|---|---|---|---:|---:|
| Main `40ce074` | CUDA 12.8.93 | 86, 89, 120, 120a | 29,371 | 78 |
| PR `c502159` | CUDA 12.8.93 | 86, 89, 120, 120a | 29,380 | 78 |
| PR `c502159` | CUDA 13.4.92 | 86, 89, 120, 120f | 29,618 | 0 |

**Both 12.8 builds fail the strict check.** Their [78 signatures](verification/spills.csv) match as multisets by object, architecture, normalized symbol, registers, frame size, local memory, local stores, local loads and shared memory. None comes from `cache.cu`, the PR's only changed CUDA translation unit. No allowlist or baseline suppression was used. See also the [Windows CUDA 13.5.79 check](integration.md#device-code-and-toolchains).

## Cold-cache transfers on the RTX A5000

[Benchmark source](../../../../scripts/offload_cold.cu) · [Five samples per row](verification/cold.csv) · [Telemetry](verification/cold-telemetry.csv) · [Byte validation](verification/cold.log)

The benchmark links the submitted production `cache.cu`. The 64-SM card had 6 MiB L2. Clocks varied and another service was resident but idle at the initial check. Treat these as indicative measurements. In-process median ceilings in decimal GB/s were **627.51** for a streaming read, **573.22** for a float4 copy, **592.58** for D2D and **26.78** for pinned H2D.

| Transfer | Eager GB/s | Same addresses, graph | Rotating addresses, graph | Cold / reference |
|---|---:|---:|---:|---:|
| Device fill down | 480.31 | 508.47 | 503.36 | 87.81% |
| Device fill gate/up | 503.04 | 520.68 | 518.61 | 90.47% |
| Device stage down | 517.90 | 533.64 | 529.43 | 92.36% |
| Device stage gate/up | 534.75 | 541.74 | 541.54 | 94.47% |
| Mapped fill down | 26.25 | 26.50 | 26.46 | 98.80% |
| Mapped fill gate/up | 26.41 | 26.68 | 26.59 | 99.29% |
| Mapped stage down | 26.55 | 26.66 | 26.68 | 99.62% |
| Mapped stage gate/up | 26.65 | 26.72 | 26.73 | 99.81% |

Fill transfers eight misses, stage transfers 32. Each miss uses the 2,048 × 512 packed IQ4_XS gate/up or Q4_K down stride. Every rotating source and destination pool exceeds the larger of 64 MiB and twice L2. The graph includes the rotation. Eager submission uses the same rotation. Reusing addresses does not guarantee L2 residency. Each reported rate divides bytes per call by the median of five CUDA-event timings. Device rates count both reads and writes and compare against float4 copy. Mapped rates count one-way host bytes and compare against H2D. All copied bytes were checked outside timing.

Mapped transfers approach the measured host link limit. All four device-resident controls fall below the project's [95% copy target](https://github.com/sfumato-ai/seppia/blob/c502159b74bb0840304ec46303c1419e15480878/docs/HOUSE/ROOFLINE_WARLORD.md). These are isolated operations on one A5000. They do not measure a server speedup or the 4080 ceiling.

A separate [SM80 run](verification/a100.csv) on a second A100 PCIe used 108 SMs and 40 MiB L2. It started with no competing compute process on that GPU and passed [byte validation](verification/a100.log). [Telemetry](verification/a100-telemetry.csv) covers this short window on a shared host. The measured read, copy, D2D and H2D rates were 1,650.95, 1,572.71, 1,615.35 and 20.06 GB/s. Cold device copies reached only 451.94–510.50 GB/s (28.74–32.46% of copy). Mapped copies reached 24.49–25.02 GB/s, faster than this particular H2D sample. Mapped SM reads and DMA from a different host allocation need not deliver identical bandwidth. The H2D measurement is a point of comparison. The experiment did not isolate NUMA placement, competing host transfers or the cause of the low device fraction.

## Reproduce the checks

From the benchmark root, Python 3.11+ with assertions enabled can audit the public data without CUDA, Docker, models or third-party packages. The first command checks the previous two timing series. The second recomputes the comparisons above, checks task order, prompt hashes, cache events, compiler signatures and byte validation, and prints bandwidth from the five samples. The public hashes support comparison without disclosing completions. Regrading requires generating fresh outputs.

~~~sh
python -X utf8 -S scripts/offload_report.py --check
python -X utf8 -S scripts/offload_evidence.py
~~~

### Linux model runs

Use the [model, Django, HumanEval and public dataset setup](reproduce.md#build-both-servers). Prepare the input file once in the benchmark Python environment. Use that exact file for all runs. The recorded file used Windows line endings. The user-message hashes in the CSVs are independent of the container JSON's line endings. The Linux host needs the four hashed files under `models/`, the inference scripts and the prepared input. Generated answers stay in the private directories. The service only binds loopback and uses a temporary key.

From a clean benchmark checkout in Bash, with CMake 3.28+, Ninja, CUDA 13.2 and Python on PATH, choose the tested architecture for the GPU in use. These examples reproduce the final A100 pair. For the earlier A100 pair substitute `3fb6439c872963ba0428705b598226811525828f`, verify its tree from the table above and drop `v4-` from the run names. The earlier pinned PLE pair adds `--ple ram` to `he`. Use the direct PR head to reproduce the two standalone checks.

~~~bash
set -euo pipefail
work=$PWD/.runtime/pr223
mkdir -p "$work"/{main,pr}
git clone --no-checkout https://github.com/sfumato-ai/seppia.git "$work/source"
git -C "$work/source" fetch https://github.com/harryzhou2000/seppia.git codex/qwen4-expert-offload-main
main=6e87c56c6aeeeb10b7d37c087c29d58d21a93256
head=c502159b74bb0840304ec46303c1419e15480878
tree=$(git -C "$work/source" merge-tree --write-tree "$main" "$head")
test "$tree" = 628ef0b0a0a2b2889930a20dda4f2dbfda257771
git -C "$work/source" archive "$main" | tar -x -C "$work/main"
git -C "$work/source" archive "$tree" | tar -x -C "$work/pr"
(cd models && sha256sum -c ../docs/benchmarks/coding/offload/verification/model.sha256)
python scripts/offload_verify.py prepare "$work/inputs.json"
for arm in main pr; do
  src=$work/$arm
  build=$src/build/sm80
  cmake -S "$src" -B "$build" -G Ninja -DSEPPIA_BUILD_TESTS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=80-real -DCMAKE_BUILD_TYPE=Release
  cmake --build "$build" -j 8
  python scripts/offload_pressure.py "$build"
done
~~~

Use a free GPU with sufficient host memory. The A100 host was shared, so each run waited for free memory and no performance comparison uses its timing. The following runner requests BF16 KV. The [Windows submission procedure](reproduce.md#reproduce-the-submission-series) uses FP8 KV.

~~~bash
run_case() {
  local arm=$1 case_name=$2 test_name=$3 binary=$4
  local mode=main out="$work/v4-$1-$2-1"
  if [[ $arm == pr ]]; then mode=adaptive; fi
  python scripts/offload_verify.py generate "$work/$arm/build/sm80/$binary" \
    "$work/inputs.json" "$out" "$mode" "$test_name" --gpu 0 --kv bf16
  python scripts/offload_verify.py grade "$work/inputs.json" "$out"
}
run_case pr amp he seppia
run_case main amp he seppia
run_case main pressure cycle seppia-pressure
run_case pr pressure cycle seppia-pressure
run_case pr cycle cycle seppia
run_case main cycle cycle seppia
~~~

The [runner](../../../../scripts/offload_verify.py) separates inference and grading so a remote run can be returned to the benchmark host before the `grade` step. Docker must be available for uncached program hashes. The diagnostic [pressure builder](../../../../scripts/offload_pressure.py) requires the original Ninja build and emits a separate executable with one instrumented translation unit. The production sources and binaries remain unchanged. The run prefixes in [the manifest](verification/runs.json) identify `sub` as submitted PR, `main` and `pr` as the `3fb6439` pair, and `v4-main` and `v4-pr` as the `6e87c56` pair. A calibration array gives initial slots, minimum, maximum, mapped bytes and budget bytes. An empty array means no adaptive calibration.

### Unit, compiler and memory checks

From a clean Seppia source export, use the [sanitizer environment and commands](checks.md#linux-sanitizer-and-memory-checks) and [SM89 verification steps](checks.md#commands). Keep failures visible. The following are independent checks. Run the build and spill steps for each toolkit in a separate tree. The Linux toolkit packages came from NVIDIA's [12.8.1](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json) and [13.4.3](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.3.json) manifests, with package SHA-256 verification.

~~~bash
python3 scripts/premerge_gate.py --step lint
cmake --preset dev
cmake --build build/dev -j 8
ctest --test-dir build/dev -L cpu --output-on-failure
python3 scripts/check_spills.py build/dev/CMakeFiles --strict-hot --json spills.json
~~~

For the A100 use the SM80 build command above at the submitted head for racecheck and at the final merged tree for L0. For the A5000 use the submitted head with `cmake --preset sm86` and `cmake --build build/sm86 --target test_kernels_moe_cache test_nn_moe_prefill`. The device index in NVML must match the physical card under test.

~~~bash
ctest --test-dir build/sm80 -L l0 --output-on-failure
for test in kernels_moe_cache nn_moe_prefill; do
  compute-sanitizer --error-exitcode 86 --tool racecheck --racecheck-num-workers 12 \
    "./build/sm80/test_$test"
  python3 scripts/profile_mem.py --repeat 2 --max-vram-leak-mb 0 --forbid-orphans \
    --forbid-nonzero --forbid-oom --gpu-index 0 --json "gap-test_$test.json" \
    -- "./build/sm86/test_$test"
done
~~~

For cold transfers set `bench` to the benchmark root and build in the submitted Seppia source tree. The A5000 used CUDA 13.5.79 and the A100 used CUDA 13.2.51 with `-arch=sm_80`. The program uses the first CUDA-visible device.

~~~bash
nvcc -O3 -std=c++20 -arch=sm_86 -DNDEBUG -Iinclude -Isrc \
  "$bench/scripts/offload_cold.cu" src/kernels/moe/cache.cu -o cold
./cold > cold.csv 2> cold.log
~~~

For the numerical diagnostic use an x64 MSVC developer shell with Ninja, a completed SM89 build of the submitted PR and `$pr` pointing to that checkout. Run from the benchmark root. The observer still reports the stock failing tests and returns a failing test exit code.

~~~powershell
python scripts/offload_fp8.py "$pr"
& "$pr/build/sm89/fp8_probe.exe" 2>&1 | Tee-Object fp8-probe.log
~~~

## Remaining limits

The 4080 and 3060 were in use during follow-up. Windows commit headroom was below the cost of another capped model launch. The A5000 kept its live service. No result establishes physical 8, 12 or 16 GiB fit, sustained low-memory performance, long-task accuracy, Windows full prefill racecheck or SM120 hardware behavior. The [draft](https://github.com/sfumato-ai/seppia/pull/223) records GitHub workflow status and the separate contributor signature.
