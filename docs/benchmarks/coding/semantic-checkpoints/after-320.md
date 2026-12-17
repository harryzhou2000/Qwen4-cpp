# Seppia prefill and recurrent checkpoint checks after #320

18 December 2026 · [RTX 4080 timing samples](rtx4080-320-staging.csv) · [Public scheduler fixture](cpu-278.json) · [Earlier full-model comparison](after-307.md)

Both PRs apply independently to [main `0345a97`](https://github.com/sfumato-ai/seppia/commit/0345a976fa6928f1f70a704e81a476568555f74a). [#223 `b3bf6d9`](https://github.com/harryzhou2000/seppia/commit/b3bf6d94cc211f02e76b26db31f7b56e2d96f0bd) changes prefill. [#275 `53cd4e6`](https://github.com/harryzhou2000/seppia/commit/53cd4e6c9b5f552a0880b591e8826cb7cff695c0) changes checkpoint sizing, retention and failure handling. Each includes the same small test fix to read the fake drafter under its mutex. There is no dependency between the branches.

**Scope.** The new timings measure one MoE layer on the GPU. The new checkpoint replay measures reuse with a CPU test runtime. Neither measures end-to-end model throughput. On Windows, an attempt to record baseline logits for Unsloth Qwen4-35B-A3B UD-IQ4_XS stopped while loading host experts. Available system commit fell from 17,779 to 4,591 MiB, crossing the 4,800 MiB stop threshold. There was no completed baseline recording. No service was interrupted to obtain substitute measurements.

## Expert staging

Modified 32 GiB RTX 4080, SM89 Release, Windows 11, CUDA 13.5, driver 610.88. The [probe generator](../../../../scripts/seppia_stage_probe.py) uses #223's numerical fixture. Both arms use the same seeded packed IQ4_XS gate/up and Q4_K down weights, BF16 input, 2,048 hidden units, 512 intermediate units and top-8 routing. The first 64 of 256 experts are cached. Routing covers 64, 129 or 256 distinct experts. Misses count distinct active experts outside that initial set.

Each sample times four calls in one warmed CUDA graph replay and reports microseconds per call. Each process records five samples per cell. We ran main, #223, #223, main in separate processes. The table uses the median of ten samples per arm per cell. **All 180 output checks matched the fully resident reference bit for bit.**

| Rows | Misses | Main µs | #223 µs | Latency change |
|---:|---:|---:|---:|---:|
| 512 | 0 | 416.10 | 401.52 | −3.50% |
| 512 | 65 | 4,656.38 | 4,636.12 | −0.44% |
| 512 | 192 | 12,891.22 | 12,867.46 | −0.18% |
| 2,048 | 0 | 972.03 | 970.58 | −0.15% |
| 2,048 | 65 | 5,262.90 | 5,184.26 | −1.49% |
| 2,048 | 192 | 13,315.20 | 13,271.28 | −0.33% |
| 4,096 | 0 | 1,894.61 | 1,893.45 | −0.06% |
| 4,096 | 65 | 6,176.25 | 6,110.80 | −1.06% |
| 4,096 | 192 | 14,312.19 | 14,149.21 | −1.14% |

With misses, median latency fell by 0.18–1.49%. The largest relative difference occurred at 512 rows with no transfers to overlap. With only two processes per arm, treat the small differences cautiously. At 4,096 rows the measured scratch arena grew from 204.53 to 238.54 MiB (about 34 MiB). This is the isolated layer's workspace requirement. Model-wide peak memory also depends on workspace reuse and placement.

## Recurrent checkpoints

The [public fixture](cpu-278.json) ran against the current main and #275 engine libraries. The resulting JSON matched the published fixture byte for byte (SHA-256 `70ddbc283cd46338316f507de170fb3f2839fe08009f28e8ebdfeab8df4dc933`). It uses invented token IDs and a fake model runtime. The stock and automatic policies matched at one and two active slots. The fixture fitted 0 and 23 checkpoints respectively. Explicit zero disabled checkpoint reuse in both configurations.

| One active request | Seed | Interrupt A | Retry A | Extend A | Branch B | Return A | Redirect C | Return B | Other tenant |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Main and #275 auto | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| #275, four checkpoints | 0 | 3,200 | 4,016 | 4,016 | 3,200 | 4,192 | 3,200 | 4,000 | 0 |

Cells show reused tokens. The fixture exercises admission, interruption, branch selection and tenant isolation. It cannot establish GPU state or generated-text parity. The [earlier return-to-B controls and byte checks](after-307.md#keeping-branch-history-with-one-active-request) used different commits.

## Validation

| Check | Main | #223 | #275 |
|---|---:|---:|---:|
| Linux CPU premerge, including strict lint and style | 62/62 | 62/62 | 62/62 |
| Linux multithreaded tests, five passes | 23 × 5 | 23 × 5 | 23 × 5 |
| Clang 18 ASan, LSan and UBSan | — | 59/59 | 59/59 |
| GCC 13 TSan, plus multithreaded stress | — | 59/59 + 23 × 5 | 59/59 + 23 × 5 |
| Windows Release CPU subset | 5/5 | 5/5 | 5/5 |
| SM86 CUDA 13.2 strict hot spills | 13 | 13 | 13 |
| SM89 CUDA 13.5 strict hot spills | 3 | 3 | 3 |

The Windows subset covered `gpu_memory_plan`, `models_qwen4`, `engine_options`, `engine_loop` and `models_kv_pool`. On #223 the full `test_nn_moe_prefill` numerical test passed, including cache resizing and graph replay. Its fast case passed CUDA memcheck and synccheck with zero errors and racecheck with zero hazards.

**Strict spills failed.** The [SM86 report](sm86-320-spills.md) was byte-identical across the three builds. All three Windows executables contained the same set of 101 cubin hashes. The [SM89 audit](sm89-320-spills.md) scanned the 101 production CUDA objects from the #275 build. Both architectures yielded 16,094 kernel entries. Neither PR modifies CUDA kernels. The full multi-architecture and CUDA 12.8/13.4 matrix remains open.

**Still needed on current heads.** Full-model `bench`, `[seppia:perf]`, `validate --compare-logits`, GPU restore checks, concurrent serving identity and two-run memory profiles. The [#307 comparison](after-307.md#correctness-and-release-checks) recorded a shared R=20 top-1 failure and concurrent text differences. It remains historical evidence. The newer upstream validator and serving checks need fresh runs.

## Reproduce

Use separate checkouts at the linked commits. On Linux configure Ninja Release builds with tests and `CMAKE_EXPORT_COMPILE_COMMANDS=ON`. Build the CPU test targets, including `test_engine_loop`. Use a separate temporary directory per sanitizer build. The commands below use absolute paths for the checkouts and the benchmark repository.

~~~bash
cd "$SEPPIA"
python3 scripts/premerge_gate.py --mode cpu --build build/sm86
python3 scripts/check_spills.py --strict-hot build/sm86/CMakeFiles
# Run these independently of the expected nonzero spill check.
cmake --workflow --preset cpu-asan
cmake --workflow --preset cpu-tsan
python3 scripts/premerge_gate.py --step ctest-mt --build build/cpu-tsan --repeat 5

cd "$BENCH"
python3 scripts/semantic_replay.py --fixture --stock "$MAIN/build/sm86" \
    --feature "$CHECKPOINTS/build/sm86" > fixture.json
cmp fixture.json docs/benchmarks/coding/semantic-checkpoints/cpu-278.json
python3 scripts/seppia_stage_probe.py summary docs/benchmarks/coding/semantic-checkpoints/rtx4080-320-staging.csv
~~~

For the staging probe, use **disposable** main and #223 checkouts. The commands replace a test source only in those copies to reuse the upstream build target. The measured probes used that target's compile and link commands with the corresponding headers and `seppia_nn` library for each arm and shared support libraries. The commands below build each arm separately. Run the numerical test and focused sanitizers on #223 before replacing the unrelated test source.

~~~powershell
Set-Location $prefill
cmake --build build/sm89 --target test_nn_moe_prefill
& ./build/sm89/test_nn_moe_prefill.exe
python scripts/check_cuda_sanitizers.py --build build/sm89 --filter '^nn_moe_prefill$' --timeout 360
Set-Location $bench
python scripts/seppia_stage_probe.py emit $prefill main "$main/tests/l0/nn_primitives.cpp"
python scripts/seppia_stage_probe.py emit $prefill prefill "$prefill/tests/l0/nn_primitives.cpp"
foreach ($dir in $main,$prefill) {
    cmake --build "$dir/build/sm89" --target test_nn_primitives
}
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
'block,arm,rows,misses,sample,arena_bytes,us' | Set-Content -Encoding ascii stage.csv
$block = 0
foreach ($arm in 'main','prefill','prefill','main') {
    $block++
    $dir = if ($arm -eq 'main') { $main } else { $prefill }
    $lines = & "$dir/build/sm89/test_nn_primitives.exe"
    if ($LASTEXITCODE) { throw "Probe failed in block $block" }
    $lines | Where-Object { $_ -like 'stage,*' } | ForEach-Object {
        "$block,$arm," + $_.Substring(6)
    } | Add-Content -Encoding ascii stage.csv
}
python scripts/seppia_stage_probe.py summary stage.csv
~~~

For the outstanding full-model runs, use the [paired benchmark and validation commands](after-307.md#reproduce) with the revisions above, a new main recording and separate output paths. Confirm fitted expert and checkpoint counts from the logs before comparing timings.
