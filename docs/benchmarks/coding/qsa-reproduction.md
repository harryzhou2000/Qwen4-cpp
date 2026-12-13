# Reproduce the Seppia rollback experiments

[Results](qsa-tail.md) · [Earlier crossed replay](crossed-replay.md) · [Base setup](replay-reproduction.md)

Use the same native Windows x64 MSVC developer environment, Ninja, CMake, CUDA 13.5, SM89, Python environment and digest-pinned Docker grader as the original runs. Use one GPU worker at a time. Keep the raw responses, forced IDs, model shards, binaries and traces under the ignored local directories. The public checks need only the exported CSVs and Python 3.10 or newer.

~~~powershell
python -I -S scripts/verify_qsa.py
python -I -S scripts/plot_qsa.py
~~~

## Build from the pinned source

The [control builder](../../../scripts/build_seppia_controls.py) prepares the pinned archive, verifies SHA-256 and configures the Ninja tree. Skip the first build command if this tree already exists. The [rollback builder](../../../scripts/build_qsa_tail.py) checks each file it will transform against revision `a0e33c296326dffbea5f23d7e76ab29b635fe69f` and restores it after building. Run builds sequentially. They share a private working tree. The new binaries have separate names in `.runtime/seppia-ab`.

~~~powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$py = '.venv/Scripts/python.exe'
& $py -X utf8 scripts/build_seppia_controls.py
& $py -X utf8 scripts/build_qsa_tail.py --test tail
& $py -X utf8 scripts/build_qsa_tail.py tailcurve observe
& $py -X utf8 scripts/build_qsa_tail.py --test tailfork
~~~

The test command runs strict performance lint, builds the SM89 worker, checks the fused kernel with cuobjdump, runs the upstream CPU suite and CUDA selector test, and adds the [differential test](../../../scripts/check_qsa_tail.cpp) to the CUDA attention suite. The optional `--test` flag also works on the scheduling variants. Both formats must match the accepted-only path. A missing CUDA device produces no cases and fails the export.

Use this command for an interactive local server. The release remains the default Seppia build.

~~~powershell
./scripts/serve.ps1 seppia -SeppiaBuild tailcurve -Context 536576
~~~

## Normal generation and grading

Stop the interactive server first. Each timing invocation below runs the named cases in order, with fresh servers. The harness resumes complete local records. To repeat a run from scratch use a clean benchmark directory. The grading harness collects one fresh answer per task and reuses an existing verdict only for the same complete program and tests. New code runs inside the offline, unprivileged container. Raw solutions stay private.

~~~powershell
& $py -X utf8 scripts/seppia_decode.py --tag a observe-int8 tail-int8 tailcurve-int8
& $py -X utf8 scripts/seppia_decode.py --tag b tailcurve-int8 tail-int8 observe-int8
& $py -X utf8 scripts/seppia_decode.py --inspect-cached observe-int8 tail-int8 tailcurve-int8
& $py -X utf8 scripts/seppia_decode.py --matrix tail-int8 tailcurve-int8 tailfork-int8
& $py -X utf8 scripts/seppia_decode.py --tag c tailcurve-int8 tailfork-int8
& $py -X utf8 scripts/seppia_decode.py --tag d tailfork-int8 tailcurve-int8
& $py -X utf8 scripts/seppia_decode.py --accuracy observe-int8 tail-int8 tailcurve-int8 tailfork-int8
~~~

All runs use Unsloth UD-IQ4_XS, Q4_K down projections, host n-gram embeddings, BF16 dense policy, FP8 KV, INT8 DFlash2 and seven draft slots. The BF16 policy still allows [E4M3 prefill GEMMs](../followup/precision.md). HumanEval uses 8,192 capacity, 512 output tokens, thinking off and no prompt reuse. The Django requests use 536,576 capacity, high thinking and a 4,096-token limit. Keep the [SWE trajectory and templates](reproduce.md) unchanged. Each prefix is primed separately. HTTP time to first token ends at the first nonempty reasoning or answer delta. Speed counts the remaining output tokens divided by the remaining HTTP time.

## Matched continuations and alternate drafts

First capture the two original native streams using the [crossed replay setup](replay-reproduction.md). Both private ID files and the original Seppia replay worker must exist. The new runs use a separate rollback subdirectory. The probe adds diagnostic copies and logging. Its timings are excluded from all speed tables. Use ordinary binaries for grading.

~~~powershell
& $py -X utf8 scripts/build_replay.py tail tailcurve tailfork leaves
& $py -X utf8 scripts/replay_django.py --probe
& $py -X utf8 scripts/replay_django.py --rollback
~~~

The probe reads candidate scores only after DFlash2 has proposed a chain. The output stream is available to the evaluator for measuring the first mismatch. The prescribed IDs never enter proposal selection. Only counts per width are exported. The replay command verifies every ID and the streamed text hash on both inputs, in qwen4_fast, Seppia, Seppia, qwen4_fast order. Use the same host and no concurrent inference.

## CUDA kernel, graph and stream timing

The Nsight Compute test selects FP8 KV, start offset 2, width 8 and three retained rows. Each of the three paths appends seed, proposal and continuation. Skipping the first four launches puts the two full proposal calls at capture IDs 0 and 3. Run immediately after building the CUDA tests.

~~~powershell
ncu --kernel-name 'regex:.*gqa_pack_and_index_append_kernel.*' --launch-skip 4 --launch-count 4 --section SpeedOfLight --section LaunchStats --section MemoryWorkloadAnalysis -o .runtime/prefill/qsa-tail .runtime/seppia-ab/build/test_kernels_gqa_qsa.exe --tail-profile
ncu --import .runtime/prefill/qsa-tail.ncu-repz --csv --page details | Set-Content -Encoding utf8 .runtime/prefill/qsa-ncu.csv
~~~

Run the x64 Nsight Systems CLI on PATH. The traces capture the cached request and 128 output tokens. Keep them separate from wall-clock measurements. The [exporter](../../../scripts/qsa_schedule.py) pairs each draft selector with the following verifier argmax and sums the union of kernel intervals across streams. Overlap equals summed kernel time minus that union. Idle time is the part of the first-to-last kernel span with no GPU kernel active. The runtime table reports CPU call duration, which can include waiting for concurrent GPU work.

~~~powershell
foreach ($build in 'tailcurve','tailfork') {
    $tag = "s$build"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop --export=sqlite --output=.runtime/profile32/$tag $py -X utf8 scripts/profile_32k.py seppia --trace --tokens 128 --tag $tag --seppia-build $build
}
& $py -X utf8 scripts/qsa_schedule.py
& $py -I -S scripts/verify_qsa.py
~~~

For qwen4_fast's Nsight Compute microbenchmarks see the [attention commands](replay-reproduction.md) and [decode experiments](tuned-reproduction.md). The profiler databases are local.
