# Reproduce the Seppia sparse and recurrent projection experiments

[FullTree and TreeConv](branch-carry.md) · [Strided and Index](branch-phase.md) · [Baseline setup and capture](branch-match-reproduction.md#prepare-the-runs) · [Seppia license](../../../scripts/Seppia-LICENSE.txt)

## Check the published measurements

From the repository root, use Python 3.10 or newer. These commands need only the standard library and the tracked CSVs. The verifier checks the reference digests, all trial positions, cache hits, timing arithmetic, proposal counts, repetition, profile totals and per-task HumanEval records. The second command regenerates the three comparison SVGs. Neither command runs model code.

~~~powershell
python -I -S scripts/verify_branch_match.py
python -I -S scripts/plot_branch_match.py
~~~

## Build locally

Follow the [existing prerequisites](branch-match-reproduction.md#prepare-the-runs) through capture, including the Lattice, Ready and qwen4_fast binaries. Use the pinned Seppia revision `a0e33c296326dffbea5f23d7e76ab29b635fe69f`, Visual Studio 2022 x64 developer shell, Ninja, CUDA 13.5 and the local Python environment. The original test machine has a modified 32 GiB RTX 4080 and 64 GiB host RAM. The page reader needs room for the 11.52 GB host table. Keep the 16 GiB limits disabled.

The original branch-order IDs live under the ignored `.runtime/prefill/replay/response/path.ids`. The public hashes cannot recover that private tape. A fresh ordinary generation can diverge even with greedy decoding. The harness refuses a capture whose IDs or bytes differ. Use new tags and a new reference for a different response.

~~~powershell
$py = '.venv/Scripts/python.exe'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
& $py -X utf8 scripts/build_branch.py index-replay strided-replay contiguous-replay
& $py -X utf8 scripts/build_branch.py --test index strided
& $py -X utf8 scripts/build_branch.py delta-replay carry-replay deltaaudit-replay carryaudit-replay
& $py -X utf8 scripts/build_branch.py --test delta carry
& $py -X utf8 scripts/build_branch.py treeconvaudit-replay treeconv-replay
& $py -X utf8 scripts/build_branch.py --test treeconv
& $py -X utf8 scripts/build_branch.py fulltreeaudit-replay fulltree-replay
& $py -X utf8 scripts/build_branch.py --test fulltree
nvcc -std=c++20 -arch=sm_89 -O3 -Xcompiler "/O2,/fp:strict" scripts/check_branch_gdn.cu -o .runtime/check_branch_gdn.exe
& .runtime/check_branch_gdn.exe
nvcc -std=c++20 -arch=sm_89 -O3 -Xcompiler "/O2,/fp:strict" scripts/check_branch_delta.cu -o .runtime/check_branch_delta.exe
& .runtime/check_branch_delta.exe
~~~

The builder stages the Seppia archive into one private build tree. Run a single builder at a time. The test flag includes the 38 CPU and selector tests, lookup checks, selector audit, sparse attention, MoE and recurrent GPU tests. The sparse suite incorporates [the new indexer check](../../../scripts/check_branch_index.cpp). The separate [Q5_K check](../../../scripts/check_branch_gdn.cu) generates random GGUF blocks and Q8 inputs with a fixed seed. It compares both CUDA orders against scalar formulas for all 12,288 rows and eight queries with identity and permuted rows.

The [state check](../../../scripts/check_branch_delta.cu) runs both production commit variants against an independent CPU scalar reference. It tests all eight winners with consecutive or nonadjacent parents and alternates between FP16 and FP32 starting states for Carry, TreeConv and FullTree. It needs CUDA but no model or private data. The standard-library verifier separately checks row selection against serial convolution histories on all 5,040 ordered eight-row trees. The instrumented TreeConv and FullTree replays also check actual BF16 outputs and FP32 state against the original CUDA kernel on the GPU.

## Measure the selected workers

Use one GPU job at a time. The harness reuses complete local results under the same tag. Run the matched comparison without profilers or concurrent builds. Each fresh process uses the 536,576-token configuration. The CPU page reader is enabled for all Seppia workers in the main pairs. The application starts timing the follow-up after a separate prefix request. To rerun just the FullTree timings on a prepared machine, run the three commands with tags `phasefulltreelive`, `phasefulltreepair` and `phaseconfirmfull` below with fresh alphanumeric tags. The public verifier expects the exact published tags and complete dataset, so leave out `exportphase` for an additional local trial.

~~~powershell
$env:SEPPIA_PLE_PREFAULT = '1'
& $py -X utf8 scripts/branch_match.py phasepair lattice strided hybrid --pair --repeats 2
& $py -X utf8 scripts/branch_match.py phasenatural lattice strided hybrid --live --prefault --pair
& $py -X utf8 scripts/branch_match.py phaselive index strided --live
& $py -X utf8 scripts/branch_match.py phaseaudit deltaaudit
& $py -X utf8 scripts/branch_match.py phasecarryaudit carryaudit
& $py -X utf8 scripts/branch_match.py phasetreeconvaudit treeconvaudit
& $py -X utf8 scripts/branch_match.py phasefulltreeaudit fulltreeaudit
& $py -X utf8 scripts/branch_match.py phasegate index strided delta carry treeconv fulltree --he
& $py -X utf8 scripts/branch_match.py phasedeltalive lattice delta hybrid --live --prefault --pair
& $py -X utf8 scripts/branch_match.py phasedeltapair lattice delta hybrid --repeats 2 --pair
& $py -X utf8 scripts/branch_match.py phasecarrylive lattice carry hybrid --live --prefault --pair
& $py -X utf8 scripts/branch_match.py phasecarrypair lattice carry hybrid --repeats 2 --pair
& $py -X utf8 scripts/branch_match.py phasetreeconvlive lattice treeconv hybrid --live --prefault --pair
& $py -X utf8 scripts/branch_match.py phasetreeconvpair lattice treeconv hybrid --repeats 2 --pair
& $py -X utf8 scripts/branch_match.py phaseconfirmtree hybrid lattice treeconv --repeats 2 --pair
& $py -X utf8 scripts/branch_match.py phasefulltreelive lattice fulltree hybrid --live --prefault --pair
& $py -X utf8 scripts/branch_match.py phasefulltreepair lattice fulltree hybrid --repeats 2 --pair
& $py -X utf8 scripts/branch_match.py phaseconfirmfull hybrid lattice fulltree --repeats 2 --pair
& $py -X utf8 scripts/branch_match.py exportphase
~~~

HumanEval uses the [isolated Docker grader](qsa-reproduction.md#normal-generation-and-grading). The harness generates live responses for each new build and reuses verdicts by program hash. Append `--export-only` to the HE command to read only existing generations and verdicts. Do not feed a replay executable to the grader.

For ordinary greedy requests without grammar or penalties, start a live server on loopback after the benchmarks. Keep the same environment and restore your prior page-reader setting when finished. Substitute `treeconv` for adaptive draft width or `carry`, `delta` or `strided` to serve an earlier build. The standard server remains unchanged. Audit binaries run both implementations and trap on a difference. Exclude them from comparisons.

~~~powershell
./scripts/serve.ps1 seppia -Gpu 0 -UnslothQuant iq4 -Method dflash2 -SeppiaBuild fulltree -Context 536576
~~~

## Reproduce the exploratory screens

These test binaries are separate from the default server. The two-way hyperconnection build named Duo provides the control for the split and draft experiments. The shortlists affect the proposal head only. All experiments retain the full target vocabulary and seven DFlash2 proposal slots.

~~~powershell
& $py -X utf8 scripts/branch_match.py phaseindex ready index --repeats 2
& $py -X utf8 scripts/branch_match.py phasegdn index strided contiguous --repeats 2
& $py -X utf8 scripts/build_branch.py confirm-replay patient-replay short32-replay short16-replay
& $py -X utf8 scripts/branch_match.py phasepolicy strided confirm patient short32 short16 --repeats 2
& $py -X utf8 scripts/build_branch.py groups-replay duo-replay
& $py -X utf8 scripts/branch_match.py phasehc groups strided --repeats 2
& $py -X utf8 scripts/build_branch.py split4-replay split8-replay
& $py -X utf8 scripts/branch_match.py phasesplit strided duo split4 split8 --repeats 2
& $py -X utf8 scripts/build_branch.py rank32-replay window-replay root-replay depth-replay
& $py -X utf8 scripts/branch_match.py phasedraft duo rank32 window root depth --repeats 2
& $py -X utf8 scripts/branch_match.py phaseupdates duo delta strided --repeats 2
& $py -X utf8 scripts/build_branch.py panelaudit-replay panel-replay mixaudit-replay mix-replay dual-replay
& $py -X utf8 scripts/branch_match.py phasepanelaudit panelaudit
& $py -X utf8 scripts/branch_match.py phasepanel delta panel --repeats 2
& $py -X utf8 scripts/branch_match.py phasemixaudit mixaudit
& $py -X utf8 scripts/branch_match.py phasemix delta mix dual --repeats 2
& $py -X utf8 scripts/build_branch.py unroll-replay four-replay eight-replay
& $py -X utf8 scripts/branch_match.py phasestatic panel unroll four eight --repeats 2
& $py -X utf8 scripts/build_branch.py rollaudit-replay roll-replay held-replay
& $py -X utf8 scripts/branch_match.py phaserollaudit rollaudit
& $py -X utf8 scripts/branch_match.py phaseheld panel held roll --repeats 2
& $py -X utf8 scripts/build_branch.py route2-replay route1-replay warps16-replay warps24-replay
& $py -X utf8 scripts/branch_match.py phaseschedule carry route2 route1 warps16 warps24 --repeats 2
& $py -X utf8 scripts/build_branch.py conv-replay inlineple-replay fixed-replay serialhc-replay
& $py -X utf8 scripts/branch_match.py phaseboundary carry conv inlineple fixed --repeats 2
& $py -X utf8 scripts/branch_match.py phaseserial carry serialhc --repeats 2
& $py -X utf8 scripts/build_branch.py graphin-replay graphio-replay graphseven-replay
& $py -X utf8 scripts/branch_match.py phasegraph treeconv graphin graphio graphseven fulltree --repeats 2
& $py -X utf8 scripts/branch_match.py exportphase
~~~

## Capture and export profiles

Use Nsight Systems 2026.5.2 with graph node tracing. The wrapper captures from the cached follow-up through roughly 1.25 seconds of generation. It still finishes each full replay and checks its IDs and bytes. The stage exporter reads the private SQLite files, validates the round layout and writes two tracked CSVs. It requires 80 hyperconnection pairs, one eight-row target selection and no identified wide verification per included interval. It checks that the stage totals equal the kernel time union. Individual kernel totals can overlap.

~~~powershell
$nsys = 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.2/target-windows-x64/nsys.exe'
& $py -X utf8 scripts/branch_profile.py --prefix bmtracephase --nsys $nsys ready hybrid index strided contiguous groups duo delta carry treeconv fulltree
& $py -X utf8 scripts/branch_phase.py ready hybrid index strided contiguous groups duo delta carry treeconv fulltree --publish
& $py -I -S scripts/verify_branch_match.py
& $py -I -S scripts/plot_branch_match.py
~~~

For saved traces, skip the capture command. The earlier [Nsight Compute measurement](branch-match.md#where-the-time-goes) covers a different worker and a single MoE down-projection launch. No profiling time enters the paired throughput table.

The stage CSV also reports three scheduling diagnostics. `after_selector` measures microseconds between the end of the selector and the start of the first following GPU kernel. The engines schedule different work across this boundary. `ple_on_target` counts Seppia intervals where the 9,216-byte host-to-device PLE transfer used the stream that runs the next kernel. `expert_overlap` measures microseconds per interval when shared expert projections overlap the router, routed gate/up or down kernels. It uses the intersection of the two sets of GPU spans. These diagnostics are excluded from the stage sum.
