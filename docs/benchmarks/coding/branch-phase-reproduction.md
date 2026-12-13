# Reproduce the Seppia sparse and recurrent projection experiments

[Results](branch-phase.md) · [Baseline setup and capture](branch-match-reproduction.md#prepare-the-runs) · [Seppia license](../../../scripts/Seppia-LICENSE.txt)

## Check the published measurements

From the repository root, use Python 3.10 or newer. These commands need only the standard library and the tracked CSVs. The verifier checks the reference digests, all trial positions, cache hits, timing arithmetic, proposal counts, repetition, profile totals and per-task HumanEval records. The second command regenerates both comparison SVGs. Neither command runs model code.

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
nvcc -std=c++20 -arch=sm_89 -O3 -Xcompiler "/O2,/fp:strict" scripts/check_branch_gdn.cu -o .runtime/check_branch_gdn.exe
& .runtime/check_branch_gdn.exe
~~~

The builder stages the Seppia archive into one private build tree. Run a single builder at a time. The test flag includes the 38 CPU and selector tests, lookup checks, selector audit, sparse attention, MoE and recurrent GPU tests. The sparse suite incorporates [the new indexer check](../../../scripts/check_branch_index.cpp). The separate [Q5_K check](../../../scripts/check_branch_gdn.cu) generates random GGUF blocks and Q8 inputs with a fixed seed. It compares both CUDA orders against scalar formulas for all 12,288 rows and eight queries with identity and permuted rows.

## Measure the selected workers

Use one GPU job at a time. The harness reuses complete local results under the same tag. Run the matched comparison without profilers or concurrent builds. Each fresh process uses the 536,576-token configuration. The CPU page reader is enabled for all Seppia workers in the main pairs. The application starts timing the follow-up after a separate prefix request.

~~~powershell
$env:SEPPIA_PLE_PREFAULT = '1'
& $py -X utf8 scripts/branch_match.py phasepair lattice strided hybrid --pair --repeats 2
& $py -X utf8 scripts/branch_match.py phasenatural lattice strided hybrid --live --prefault --pair
& $py -X utf8 scripts/branch_match.py phaselive index strided --live
& $py -X utf8 scripts/branch_match.py phasegate index strided --he
~~~

HumanEval uses the [isolated Docker grader](qsa-reproduction.md#normal-generation-and-grading). The harness generates live responses for each new build and reuses verdicts by program hash. Append `--export-only` to the HE command to read only existing generations and verdicts. Do not feed a replay executable to the grader.

For interactive use with ordinary greedy requests, no grammar or penalties, keep the same environment setting and run the following. Restore your prior page-reader setting when finished.

~~~powershell
./scripts/serve.ps1 seppia -SeppiaBuild strided -Context 536576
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
& $py -X utf8 scripts/branch_match.py exportphase
~~~

## Capture and export profiles

Use Nsight Systems 2026.5.2 with graph node tracing. The wrapper captures from the cached follow-up through roughly 1.25 seconds of generation. It still finishes each full replay and checks its IDs and bytes. The stage exporter reads the private SQLite files, validates the round layout and writes two tracked CSVs. It requires 80 hyperconnection pairs, one eight-row target selection and no identified wide verification per included interval. It checks that the stage totals equal the kernel time union. Individual kernel totals can overlap.

~~~powershell
$nsys = 'C:/Program Files/NVIDIA Corporation/Nsight Systems 2026.5.2/target-windows-x64/nsys.exe'
& $py -X utf8 scripts/branch_profile.py --prefix bmtracephase --nsys $nsys ready hybrid index strided contiguous groups
& $py -X utf8 scripts/branch_phase.py ready hybrid index strided contiguous groups --publish
& $py -I -S scripts/verify_branch_match.py
& $py -I -S scripts/plot_branch_match.py
~~~

For saved traces, skip the capture command. The earlier [Nsight Compute measurement](branch-match.md#where-the-time-goes) covers a different worker and a single MoE down-projection launch. No profiling time enters the paired throughput table.
