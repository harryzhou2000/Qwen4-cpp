# Verification of the four expert offload changes

[Measured results](README.md) · [Reproduction](reproduce.md) · [Engine code](https://github.com/harryzhou2000/seppia/tree/2e3fec58979086c6c13e09b1922a237bc07e0716)

These checks cover the measured builds. The [submission checks](integration.md) cover the four patches rebased onto `40ce074`, including the additional CUDA 12.8 and 13.4 compilation tests.

The release and diagnostic builds used [main 6156af6](https://github.com/sfumato-ai/seppia/tree/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8) and [candidate 2e3fec5](https://github.com/harryzhou2000/seppia/tree/2e3fec58979086c6c13e09b1922a237bc07e0716). The next upstream commit, [eb112b5](https://github.com/sfumato-ai/seppia/commit/eb112b50f0f05bacbec404e03eb64592dcf3c47a), only updated the CLA registry. The four commits add 849 lines and remove 94 in 15 files. Tests account for 370 additions and eight removals. No replay adapter, output file or shared overflow implementation is in the proposed engine changes.

## Local checks

| Gate | Result |
|---|---|
| Strict style scan including tests and strict performance lint | Zero violations |
| Windows x64 Release with CUDA 13.5.79 | Built. All 41 CPU tests passed in this configuration. |
| Windows CPU-only workflow | 38/38 passed, including six multithreaded tests. |
| Windows SM89 L0 | 26/26 passed, including `nn_moe_prefill` and `kernels_moe_cache`. |
| Focused Compute Sanitizer | Memcheck with leak checking, synccheck and initcheck passed on both full tests. Racecheck passed on the full cache test and the prefill test filtered to cache kernels. Unfiltered prefill racecheck exceeded 240 seconds. A separate retry was stopped after 15 minutes. Neither incomplete run counts as a pass. |
| Register and local memory audit | Zero hot or cold spills, stack frames or local loads/stores across 9,669 SM89 kernel entries in the full build. The changed cache translation unit also passed for 40 entries across SM86, SM89, SM120 and SM120a on toolkit 13.5.79. Only SM89 ran on hardware. |
| Ubuntu CPU sanitizers | Native Ubuntu 24.04 passed 38/38 under ASan, UBSan and LSan and 38/38 under TSan with the process-local adjustment below. All six multithreaded tests passed five more times each. WSL2 had three NVML leak reports. |
| Memory checks | The Linux CPU profiler passed two runs each of the Qwen4 and concurrency tests. Its independent self-test missed five of 40 synthetic faults on two attempts. All three clean controls passed. No GPU leak or physical-fit claim. |
| Performance and numerical records | [59 trial records](runs.json) including 895 server timing lines, 51/51 top choices per logit comparison and 164/164 matching HumanEval answers. Both builds missed the 153-pass gate by one. |

A structural review covered all 15 files. Schedule selection and calibration stay in Qwen4. The generic layer owns event ordering and measured scratch. The cache kernel owns route partition and frequency tracking. No arithmetic kernel, sampler, reduction order, public API header or third-party dependency changed. The overlap path retains a dependency on the final gate/up and down-weight writes before reduction. The prefill path waits for the previous consumer before recycling either buffer. The loader reserves address space separately from mapped pages. Calibration clears graphs before changing table sizes.

[CPU tests](https://github.com/harryzhou2000/seppia/blob/2e3fec58979086c6c13e09b1922a237bc07e0716/tests/cpu/models_qwen4.cpp#L661) cover schedule parsing, invalid and skewed allocations, page budgets and layer floors. [Cache tests](https://github.com/harryzhou2000/seppia/blob/2e3fec58979086c6c13e09b1922a237bc07e0716/tests/l0/kernels_moe_cache.cpp) cover reserved capacity, duplicates, hit and miss partitioning, resizing and stale demand. The [GPU comparison](https://github.com/harryzhou2000/seppia/blob/2e3fec58979086c6c13e09b1922a237bc07e0716/tests/l0/nn_moe_prefill.cpp) compares the packed 2,048 × 512 / 256-expert shape to resident weights at one, four and eight decode rows. Prefill compares 512 rows against resident and serial execution with both packed and row-major storage. The test checks exact output bytes or BF16 values, expected route counts and repeated graph execution. It sizes the arena from the production measuring context.

## Commands

Run from the candidate checkout in a Visual Studio x64 developer shell. Build under the source tree. Keep the test device idle. These commands use the same Release configuration as the [inference build](reproduce.md#build-both-servers).

~~~powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:CMAKE_GENERATOR = 'Ninja'
$env:CMAKE_BUILD_PARALLEL_LEVEL = '4'
$env:NVCC_APPEND_FLAGS = '-Xptxas=-v'
python scripts/perf_lint.py --strict
python scripts/style_scan.py . --include-tests --strict
cmake --build build/sm89 -j 4
ctest --test-dir build/sm89 -L cpu --output-on-failure
ctest --test-dir build/sm89 -L l0 --output-on-failure
cmake --workflow --preset cpu-tests
python scripts/check_spills.py build/sm89 --strict-hot --jobs 3
python scripts/check_cuda_sanitizers.py build/sm89 --filter '^(nn_moe_prefill|kernels_moe_cache)$' --timeout 240 --json build/sm89/sanitizer.json
python scripts/check_cuda_sanitizers.py build/sm89 --filter '^(nn_moe_prefill|kernels_moe_cache)$' --full --tools memcheck,synccheck,initcheck --timeout 240
python scripts/check_cuda_sanitizers.py build/sm89 --filter '^kernels_moe_cache$' --full --tools racecheck --timeout 300
compute-sanitizer --tool racecheck --error-exitcode 1 --kernel-name kns=moe5cache build/sm89/test_nn_moe_prefill.exe
compute-sanitizer --tool racecheck --error-exitcode 1 build/sm89/test_nn_moe_prefill.exe
~~~

The filtered name matches the mangled `moe::cache` namespace. Nsight Systems showed 2,283 kernel launches matching this substring in the prefill test, including remaps, slot fills, tile splits and stage selection. This check covers shared-memory hazards in those kernels. It cannot establish correct ordering of all global memory accesses across streams.

For the extra compile-only architecture check, use a separate object for the changed translation unit. Compare with the baseline's own SM89 cache object using `cuobjdump --dump-sass`. Both SM89 objects contain the same 16 evict-first source loads from the existing `__ldcs` in the host-to-device plane copy helper. Four belong to `fill_kernel` and twelve to `stage_fill_kernel`. There are no such instructions in the remap kernels.

~~~powershell
nvcc -DNOMINMAX -DWIN32_LEAN_AND_MEAN -D_CRT_SECURE_NO_WARNINGS -D_WINDOWS -Xcompiler=/EHsc -Xcompiler="-O2 -Ob2" -DNDEBUG -std=c++20 '--generate-code=arch=compute_86,code=sm_86' '--generate-code=arch=compute_89,code=sm_89' '--generate-code=arch=compute_120,code=sm_120' '--generate-code=arch=compute_120a,code=sm_120a' -Xcompiler=-MD --Werror=cross-execution-space-call --ptxas-options=--warn-on-local-memory-usage '-Xcompiler=/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj' -Iinclude -Isrc -isystem "$env:CUDA_PATH/include/cccl" -c src/kernels/moe/cache.cu -o build/sm89/cache-multi.cu.obj
python scripts/check_spills.py build/sm89/cache-multi.cu.obj --strict-hot
~~~

## Linux sanitizer and memory checks

The same source archive ran on native Ubuntu 24.04 and WSL2 Ubuntu 24.04. Both used Ninja. On native Linux, the unmodified Clang 18 sanitizer workflow passed. GCC 13 ThreadSanitizer stopped at startup with `unexpected memory mapping` in 37 of 38 tests. With address randomization disabled only for the process tree running the tests, all 38 passed. The subsequent 30 multithreaded invocations passed too. No system security setting or sanitizer suppression file was changed.

The WSL2 Clang run passed 35 of 38 tests. LeakSanitizer reported 300 bytes each in `serve_stats_http`, `serve_http_torture` and `concurrency`. The two allocation sites were `loadNVMLLibrary` (260 bytes) and `getNVMLLibraryPath` (40 bytes) in WSL's `libnvidia-ml.so.1`, reached from the unchanged [telemetry loader](https://github.com/sfumato-ai/seppia/blob/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8/src/serve/telemetry.cpp#L53). This is an unresolved WSL result. The WSL TSan build was interrupted. The native run used a fresh export of the same commit.

The native profiler reported peak RSS of 28.00 MiB twice for the short Qwen4 CPU test and 200.19 / 192.60 MiB for the longer concurrency test. Its self-test missed B14 (write syscall count), D24–26 (file, pipe and socket descriptors) and D27 (memory mappings). The misses were reproducible after compilation finished. Three scans of about 4,730 entries in `/proc` took 135–139 ms each on this host. The synthetic cases held their state for only 50–120 ms. This can explain missed samples, but the self-test remains a failed gate. These are CPU-only checks.

~~~sh
export CMAKE_BUILD_PARALLEL_LEVEL=10
export CUDA_VISIBLE_DEVICES=-1
export ASAN_OPTIONS=detect_leaks=1:detect_stack_use_after_return=1:strict_string_checks=1:halt_on_error=1
export LSAN_OPTIONS=suppressions=$PWD/scripts/lsan.supp
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
CC=clang-18 CXX=clang++-18 cmake --workflow --preset cpu-asan
python3 scripts/profile_mem.py --repeat 2 -- ./build/cpu-asan/test_models_qwen4
python3 scripts/profile_mem.py --repeat 2 --forbid-oom --forbid-orphans --forbid-nonzero -- ./build/cpu-asan/test_concurrency
unset ASAN_OPTIONS LSAN_OPTIONS UBSAN_OPTIONS
export TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1
CC=gcc-13 CXX=g++-13 cmake --workflow --preset cpu-tsan
# Only for the TSan address layout failure on the native x86-64 host
CC=gcc-13 CXX=g++-13 setarch x86_64 -R cmake --workflow --preset cpu-tsan
setarch x86_64 -R python3 scripts/premerge_gate.py --step ctest-mt --build build/cpu-tsan --repeat 5
unset TSAN_OPTIONS
python3 scripts/test_profile_mem.py
~~~

## Do the expert copies run concurrently with compute?

Yes, in the direct GPU test. Nsight Systems 2026.5.2 recorded **199 overlaps** between staging and grouped matrix multiplication, totaling 7.422 ms. During decode, expert fills and packed gate/up computation overlapped **39 times** for 1.480 ms. Each count is a pair of intersecting GPU kernel intervals on different streams. The test includes serial controls, graph launches, synthetic route mixes and deliberate host checks. These totals show that the dependencies permit concurrent execution. They do not measure time saved on Django.

There were 18 graph launches, 988 event records and 988 stream waits. The test issued 167 stream synchronizations and no device-wide synchronize calls. CPU context-switch tracing was unavailable. Nsight Compute 2026.4.1 captured a single frequency-aware split remap in the cache test. It used one 128-thread block, 36 registers per thread and 17,544 bytes of static shared memory. The profiled duration was 4.032 µs. Occupancy on this one-block test is a poor proxy for application throughput.

~~~powershell
nsys profile --sample=none --trace=cuda,nvtx --cuda-graph-trace=node -o pipeline build/sm89/test_nn_moe_prefill.exe
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum --format csv pipeline.nsys-rep
ncu --target-processes all --devices 0 --kernel-name-base demangled --kernel-name 'regex:remap_kernel.*1, .*1' --launch-count 4 --section LaunchStats --section SpeedOfLight --section Occupancy --section WarpStateStats --csv --log-file remap.csv build/sm89/test_kernels_moe_cache.exe
~~~

Use the SQLite export from `nsys stats` to reproduce the overlap calculation. Repeated captures will differ.

~~~sql
WITH k AS (
  SELECT start AS a, end AS b, streamId AS stream, s.value AS name
  FROM CUPTI_ACTIVITY_KIND_KERNEL AS t JOIN StringIds AS s ON t.shortName = s.id
)
SELECT x.name, count(*) AS pairs,
       sum(min(x.b, y.b) - max(x.a, y.a)) / 1e6 AS overlap_ms
FROM k AS x JOIN k AS y ON x.stream <> y.stream AND x.a < y.b AND y.a < x.b
WHERE (x.name = 'stage_fill_kernel' AND y.name = 'wgemm_q8_kernel')
   OR (x.name = 'fill_kernel' AND y.name GLOB 'moe_up_s8tc*')
GROUP BY x.name
~~~

## Scope of the hardware evidence

Remaining gates include the project's CUDA 12.8 and 13.4 builds, validation on other GPUs, a cold-L2 graph benchmark against empirical bandwidth ceilings, and native Linux GPU memory profiling. The operating system reports different CUDA and board totals. A low-memory card with real KV-driven eviction is an important independent check. The tests do not establish long-run behavior after a change in workload, the impact of a failed VMM remap under physical memory pressure or end-to-end correctness after calibration. The contribution is a draft.
