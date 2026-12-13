# Reproduce the branch-specific reduction and scheduling measurements

[IQ4 results](branch-order.md) · [CUDA graph overhead](graph-overhead.md) · [Previous tree campaign](tree-reproduction.md)

## Offline

Run from the repository root with Python 3.10 or newer. These scripts need no packages, GPU, generated code or private records.

~~~powershell
python -I -S scripts/verify_tree.py
python -I -S scripts/verify_path.py
python -I -S scripts/plot_path.py
~~~

The CPU reduction test enumerates all 5,910 topologically numbered trees with four through eight rows and checks 46,224 node plans. Each topology gets one deterministic router assignment. The test rotates between identical expert sets, high reuse, sparse reuse and disjoint sets. An independent reference walks only the ancestors, assigns experts by first occurrence, distributes them round-robin to eight warps and records the order and grouping of the current token's terms. This tests index arithmetic. The separate end-to-end CUDA differential uses real routing and one eight-row topology.

## GPU builds and measurements

Apply the [Seppia setup and base build instructions](tree-reproduction.md) first, including the linear and adaptive workers, original replay ID streams, Django prompt and offline Docker grader. The [Seppia Business Source License 1.1](../../../scripts/Seppia-LICENSE.txt) applies to Seppia and its modifications. Use the same native x64 MSVC environment, Ninja, CUDA 13.5 and RTX 4080. All changes are local to a private SHA-256 checked archive during compilation. The builder restores the pinned source and CLI. The MoE header change triggers a substantial rebuild.

~~~powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$py = '.venv/Scripts/python.exe'
& $py -X utf8 scripts/build_seppia_tree.py --test pathcheck path path-replay
& $py -X utf8 scripts/tree_check.py --path-order
& $py -X utf8 scripts/tree_bench.py --path-order he
& $py -X utf8 scripts/tree_bench.py --path-order repeat replay
& $py -X utf8 scripts/tree_bench.py --path-order ta tb matrix
~~~

The three builds select full-width diagnostic, adaptive live and adaptive replay. The tests run performance lint, upstream CPU and CUDA suites, and compiled resource checks. The path test requires a fresh log. For a second run set `--tag` to an unused name. The benchmark stages resume finished local records. Append `--export-only` to export again. Use a fresh benchmark directory to retime. The `ta` and `tb` commands write independent `pa` and `pb` records in the path campaign. They run linear, adaptive and branch order, then reverse the order. The full-depth sweep uses one separate server.

Run only one GPU workload at a time. During the recorded campaign the CPU was compiling a subsequent binary during the new HumanEval pass, tracing, the repetition check and diagnostic replays. The unprofiled Django timing pairs and the depth sweep ran after the rebuild. Use the paired, freely generated results for latency and throughput recommendations. The [HumanEval protocol](qsa-reproduction.md#normal-generation-and-grading) uses each of the 164 prompts once. It reuses a verdict only for an identical complete test program. Never run generated code directly on the host.

To serve the branch-order experiment locally, use the command below. Send greedy requests with temperature zero, no penalties and no grammar. The default Seppia worker remains unchanged.

~~~powershell
./scripts/serve.ps1 seppia -SeppiaBuild path -Context 536576
~~~

## Profiler impact and target-selection cycles

Use Nsight Systems 2026.5.2 on PATH. The cycle exporter reuses the [qldsm trace](replay-reproduction.md) and [stailfork, stree and streecost traces](tree-reproduction.md#profiles). Generate the branch-order trace once. The separate overhead test makes six fresh 128-token requests with plain, graph and node profiling in both orders. It keeps NVTX instrumentation and delays the same even when no profiler is attached. If the executable is outside PATH, pass `--nsys` with its full path to the overhead test.

~~~powershell
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop --export=sqlite --output=.runtime/profile32/spath $py -X utf8 scripts/profile_32k.py seppia --trace --tokens 128 --tag spath --seppia-build path
& $py -X utf8 scripts/decode_cycles.py --path-order
& $py -X utf8 scripts/graph_overhead.py
~~~

The cycle exporter reads SQLite traces in read-only mode. It measures unions of kernel, transfer and synchronization intervals and checks that busy time, transfer-only time and gaps partition each cycle. The profiler control verifies equal token counts, hashes, round counts and cache reuse before export. Use `--export-only` on the overhead test to read completed local runs. The [previous Nsight Compute comparison](tree-reproduction.md#profiles) covers the stock and router-slot reductions. Resource counts for the branch-order kernel come from cuobjdump.
