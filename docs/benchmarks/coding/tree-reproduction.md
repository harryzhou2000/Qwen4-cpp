# Reproduce the Seppia DFlash2 tree experiment

[Results and limitations](tree.md) · [Base setup](qsa-reproduction.md) · [Capture both replay streams](replay-reproduction.md)

## Offline audit

Use Python 3.10 or newer from the repository root. The checks use the public CSVs, with no GPU, private prompts or packages. They check recorded evidence, including the expected 39 mismatches for stock expert addition order. They cannot rerun generated programs or reconstruct raw traces.

~~~powershell
python -I -S scripts/verify_tree.py
python -I -S scripts/plot_tree.py
~~~

## Build and collect

The [Seppia Business Source License 1.1](../../../scripts/Seppia-LICENSE.txt) applies to Seppia and modifications of its code, including the [tree patch](../../../scripts/seppia-tree.patch). Keep the license with modified copies.

Use the native x64 MSVC developer shell with Ninja, CMake, CUDA 13.5 and SM89. Follow the [rollback setup](qsa-reproduction.md) to prepare the private pinned archive, build `tailfork` and its replay worker, and obtain the same Django trajectory, models and isolated grader. Capture both original continuations before the probe and replay stages. Use a single worker and a clean benchmark directory for fresh timing. Completed records are reused. Keep the generated text, executable files, ID tapes and raw traces private.

The [builder](../../../scripts/build_seppia_tree.py) checks the source against the SHA-256 pinned archive at revision `a0e33c296326dffbea5f23d7e76ab29b635fe69f`, applies the modifications, copies each named binary, restores the source and rebuilds the default CLI. Use serial builds because they share a working tree. Save the stock microbenchmark executable before the ordered build replaces it.

~~~powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$py = '.venv/Scripts/python.exe'
$s = '.runtime/seppia-ab'
cmake --build "$s/build" --target test_kernels_moe_experts -j 6
Copy-Item "$s/build/test_kernels_moe_experts.exe" "$s/stock-moe.exe"
& $py -X utf8 scripts/build_seppia_tree.py --test canopy seven
& $py -X utf8 scripts/tree_probe.py
& $py -X utf8 scripts/build_seppia_tree.py --test tree treecost
& $py -X utf8 scripts/build_seppia_tree.py tree-replay treecost-replay treecheck
& $py -X utf8 scripts/tree_check.py
& $py -X utf8 scripts/build_seppia_tree.py --test orderedcheck
& $py -X utf8 scripts/tree_check.py --ordered
& $py -X utf8 scripts/build_seppia_tree.py orderline ordered orderline-replay ordered-replay
& $py -X utf8 scripts/tree_bench.py ta tb he tc td repeat replay
~~~

The tests include strict upstream performance lint, 37 CPU tests, CUDA DFlash2, GQA/QSA and the ordered MoE L0 tests. The builder inspects compiled kernel resources and SASS. Differential tests require a fresh log. Use `--tag` to repeat either test, and `--export-only` to regenerate from existing logs. The probe uses an oracle to pack branches, so it publishes coverage only. The replay builds run the real verifier before making forced decisions. Live builds have neither mechanism. In the recorded campaign the first two HumanEval runs preceded the ordered builds. The final export combines these disjoint runs.

The benchmark uses the [same timing and grading protocol](qsa-reproduction.md#normal-generation-and-grading). All four new HE builds use one full 164-task pass. The Docker controls must pass and unseen programs run in the isolated container. The two linear baselines use the same executable and existing accuracy run. To export again, append `--export-only` to the benchmark command. For an interactive experiment use `./scripts/serve.ps1 seppia -SeppiaBuild treecost -Context 536576` with temperature zero, no penalties and no grammar. The tree paths require FP8 KV and seven-slot DFlash2. The ordered workers are diagnostic only.

## Profiles

Put Nsight Systems 2026.5.2 and Nsight Compute 2026.4.1 on PATH. The original `stailfork` capture from the [two-stream experiment](qsa-reproduction.md#cuda-kernel-graph-and-stream-timing) is reused. Generate missing captures only. Each SQLite export includes the NVTX-delimited 32K cached request with 128 output tokens.

~~~powershell
foreach ($build in 'tailfork','tree','treecost') {
    $tag = "s$build"
    if (Test-Path ".runtime/profile32/$tag.sqlite") { continue }
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop --export=sqlite --output=.runtime/profile32/$tag $py -X utf8 scripts/profile_32k.py seppia --trace --tokens 128 --tag $tag --seppia-build $build
}
~~~

Run the upstream synthetic MoE benchmark with counters enabled. Its first matching BF16 MMA down launch has eight rows and 38 distinct experts. Keep a separate set of unprofiled graph timings in the order shown. The exporter expects UTF-8 logs. Use PowerShell 7 for the redirection below.

~~~powershell
$env:SEPPIA_MOE_BENCH = '1'
foreach ($kind in 'stock','ordered') {
    $tag = if ($kind -eq 'stock') { 'default' } else { 'ordered' }
    $base = ".runtime/prefill/moe-$tag"
    ncu --kernel-name 'regex:.*moe_down_q4k_bf16_mma_kernel.*' --launch-count 1 --section SpeedOfLight --section LaunchStats --section MemoryWorkloadAnalysis --section Occupancy -o $base "$s/$kind-moe.exe"
    ncu --import "$base.ncu-repz" --csv --page details | Set-Content -Encoding utf8 "$base.csv"
}
$i = 0
foreach ($kind in 'stock','ordered','ordered','stock','stock','ordered') {
    $i++
    & "$s/$kind-moe.exe" *> ".runtime/prefill/moe-$i-$kind.log"
    if ($LASTEXITCODE) { throw "MoE benchmark failed for $kind" }
}
Remove-Item Env:SEPPIA_MOE_BENCH
& $py -X utf8 scripts/tree_profile.py
& $py -I -S scripts/verify_tree.py
& $py -I -S scripts/plot_tree.py
~~~

The [exporter](../../../scripts/tree_profile.py) checks the GPU architecture, block and grid sizes and pulls metrics from the details page. It sums named kernels separately from elapsed intervals. CPU CUDA API durations can overlap GPU work. Use the unprofiled HTTP trials for user-visible speed.
