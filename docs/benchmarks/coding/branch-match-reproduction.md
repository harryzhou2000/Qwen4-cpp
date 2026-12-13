# Reproduce the fixed branch-order comparison

[Results](branch-match.md) · [Hybrid prerequisites](hybrid-reproduction.md) · [Source capture and verification](replay-reproduction.md)

## Check the published data

Run the following in the repository root with Python 3.10 or later. These checks use the standard library and committed CSVs. They check the paired trial identities, hashes, cache counts, throughput arithmetic, live repetition, HumanEval task correspondence and profiler totals. They cannot independently reconstruct private completions from the hashes.

~~~powershell
python -I -S scripts/verify_branch_match.py
python -I -S scripts/plot_branch_match.py
python -I -S scripts/verify_path.py --plans-only
python -I -S scripts/verify_hybrid.py
~~~

## Prepare the runs

Use the Windows x64 environment, models and Django trajectory in the [hybrid build instructions](hybrid-reproduction.md#compile-locally). This requires the pinned Seppia archive, original branch-order worker, both qwen4_fast wide executables, Unsloth UD-IQ4_XS with the corresponding host n-gram weights, and DFlash2 drafts. The local RTX 4080 has 32 GiB and runs SM89 code. These workers exceed 16 GiB. Use a Visual Studio 2022 x64 developer shell, Ninja, CUDA 13.5 and the repository Python environment. Run one builder at a time. Seppia modifications follow its [license](../../../scripts/Seppia-LICENSE.txt).

The [builder](../../../scripts/build_branch.py) starts at the same verified Seppia revision as the hybrid experiments. It stages each isolated variation from source and copies the resulting executables into the ignored runtime directories. Live programs omit the replay hook. The test option runs the lookup checks, selector resource audit, CPU and CUDA selector tests, sparse attention and expert tests. The selector checks cover uniform and sharp distributions, zero marginal cost, a four-child bound, suffix grafts and the three possible retained prefix lengths.

~~~powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$py = '.venv/Scripts/python.exe'
& $py -X utf8 scripts/build_hybrid.py lattice lattice-replay
& $py -X utf8 scripts/build_branch.py compact-replay handoff-replay ready-replay
& $py -X utf8 scripts/build_branch.py --test compact handoff ready
& $py -X utf8 scripts/branch_match.py capture
~~~

The capture command uses the historical branch-order worker named `path-replay.exe` in record mode. On this machine the original `.runtime/prefill/replay/response/path.ids` was already present. The harness rejects a different 4,096-token capture. A greedy rerun on a different machine or software stack can diverge. Do not relabel a new response as the original.

## Measure and grade

Each invocation uses serial GPU requests. Run in a quiet session with no profiler attached. A pair runs the named processes in order and again in reverse. Repeats share a server and re-prime the prefix for each timed request. A completed tag reuses the local results. Use a new alphanumeric tag for an independent experiment. The offline verifier expects the named published groups.

~~~powershell
& $py -X utf8 scripts/branch_match.py qualify compact --live
& $py -X utf8 scripts/branch_match.py natural compact lattice hybrid --live --pair
& $py -X utf8 scripts/branch_match.py paired lattice compact hybrid --repeats 2 --pair
& $py -X utf8 scripts/branch_match.py check handoff --live
& $py -X utf8 scripts/branch_match.py follow handoff hybrid lattice --repeats 2 --pair
& $py -X utf8 scripts/branch_match.py validate handoff hybrid lattice --live --pair
& $py -X utf8 scripts/branch_match.py steady lattice hybrid ready --repeats 2 --pair
& $py -X utf8 scripts/branch_match.py repeat
& $py -X utf8 scripts/branch_match.py switcha hybrid ready --live
& $py -X utf8 scripts/branch_match.py switchb hybrid ready --live
& $py -X utf8 scripts/branch_match.py asynca hybrid handoff --live --prefault
& $py -X utf8 scripts/branch_match.py asyncb hybrid handoff --live --prefault
$previous = $env:SEPPIA_PLE_PREFAULT
try {
    $env:SEPPIA_PLE_PREFAULT = '1'
    & $py -X utf8 scripts/branch_match.py gate compact handoff ready --he
    & $py -X utf8 scripts/branch_match.py equal lattice ready handoff hybrid --repeats 2 --pair
} finally {
    $env:SEPPIA_PLE_PREFAULT = $previous
}
& $py -X utf8 scripts/branch_match.py export
~~~

The repetition check is an independent replay that buffers text in memory, validates its hashes, then counts copies after timing. The normal live runs collect the same statistics after each request. Only counters and digests are exported. The [isolated Docker grader](qsa-reproduction.md#normal-generation-and-grading) executes test programs in disposable containers with no network, reusing verdicts for identical programs. The HE command generates fresh answers for unmeasured builds. Use `--export-only` to regenerate a table from existing results and verdicts.

The switch and async tests run in a single direction to reproduce starting Seppia just after qwen4_fast. We used a host with 64 GiB RAM. The explicit page read needs room for an additional 11.52 GB file mapping in the working set. Start the controls with `SEPPIA_PLE_PREFAULT` unset. The harness forces the reader for Ready and its derivatives and verifies the byte count in their startup logs. For Handoff, `--prefault` enables the asynchronous reader for that live run. A blank override in the live CSV indicates the default policy or a qwen4_fast control. The final `equal` pair enables the reader for every Seppia process, including Lattice. Only Ready waits for it to finish. Skip forced-reader runs on hosts without enough available memory.

For local interactive testing, use one of the following commands. The workers require greedy decoding with no penalties or grammar. The default selection stays unchanged.

~~~powershell
./scripts/serve.ps1 seppia -SeppiaBuild compact -Context 536576
./scripts/serve.ps1 seppia -SeppiaBuild handoff -Context 536576
$previous = $env:SEPPIA_PLE_PREFAULT
try {
    $env:SEPPIA_PLE_PREFAULT = '1'
    ./scripts/serve.ps1 seppia -SeppiaBuild ready -Context 536576
} finally {
    $env:SEPPIA_PLE_PREFAULT = $previous
}
~~~

## Reproduce the exploratory screens

The following commands cover the other workers in the matched CSV. Tags beginning with `bm` in the exported tables include a prefix added by the harness. Timing depends on desktop load and clocks.

~~~powershell
& $py -X utf8 scripts/build_branch.py taper-replay trim-replay prune-replay
& $py -X utf8 scripts/build_branch.py warp-replay stripe-replay ahead-replay lean-replay
& $py -X utf8 scripts/build_branch.py score-replay scoretrim-replay pipe-replay
& $py -X utf8 scripts/build_branch.py deep-replay broad-replay early-replay local-replay
& $py -X utf8 scripts/build_branch.py s8-replay s8trim-replay tile-replay
& $py -X utf8 scripts/build_branch.py register-replay shared-replay spin-replay
& $py -X utf8 scripts/build_branch.py pairedload-replay aheadup-replay
& $py -X utf8 scripts/branch_match.py initial lattice hybrid --repeats 2
& $py -X utf8 scripts/branch_match.py adaptive taper trim prune
& $py -X utf8 scripts/branch_match.py warm trim taper --repeats 2
& $py -X utf8 scripts/branch_match.py q8 warp --repeats 2
& $py -X utf8 scripts/branch_match.py striped stripe ahead lean --repeats 2
& $py -X utf8 scripts/branch_match.py scored score scoretrim --repeats 2
& $py -X utf8 scripts/branch_match.py pipes pipe deep broad early local --repeats 2
& $py -X utf8 scripts/branch_match.py integer s8 s8trim tile --repeats 2
& $py -X utf8 scripts/branch_match.py cache compact --repeats 2
& $py -X utf8 scripts/branch_match.py onchip register shared --repeats 2
& $py -X utf8 scripts/branch_match.py submit handoff spin --repeats 2
& $py -X utf8 scripts/branch_match.py upstage ready pairedload aheadup --repeats 2
& $py -X utf8 scripts/branch_match.py precision ready4 ready ready16 --repeats 2
& $py -X utf8 scripts/branch_match.py export
~~~

The precision screen uses the same `ready-replay.exe` for all three names. Only the DFlash2 draft format changes. The harness checks the logged INT4, INT8 or BF16 format and the common IQ4 target, dense policy, FP8 KV and 4,096 output IDs.

## Profile separately

Use Nsight Systems 2026.5.2 and Nsight Compute 2026.4.1 with GPU counter access. The Systems command takes `--nsys` for an absolute path. It starts an NVTX capture before the timed follow-up and ends it about 1.25 seconds after the first token. The worker finishes all 4,096 IDs. The exported averages use complete selector intervals after that first token. A different trace prefix must start with `bmtrace` to keep it out of the timing export.

~~~powershell
& $py -X utf8 scripts/branch_profile.py lattice hybrid warp compact shared --publish-counters
& $py -X utf8 scripts/branch_counters.py
~~~

The Compute probe uses a separate **64-token natural request** on the cached prompt. It skips 200 matching launches, including any from warmup, and profiles one Q4_K down-projection. The run took several minutes here. It leaves clocks and caches uncontrolled and can back up memory to the host. Do not compare its HTTP time against any speed trial. Both tools support `--export-only` for existing private traces. Trace files, profiler report binaries and server logs remain local.
