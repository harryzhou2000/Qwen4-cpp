# Reproduce the Seppia IQ4 hybrid experiments

[Results](hybrid.md) · [Branch-order control](branch-order-reproduction.md) · [Matched text setup](replay-reproduction.md) · [HumanEval grading](qsa-reproduction.md#normal-generation-and-grading)

## Verify the published numbers

Run these from the repository root with Python 3.10 or newer. The committed CSVs supply all inputs. The verifier checks the full task set and prompt hashes, replay hashes and round identities, observed cache hits, wall times, distinct-window records, depth sweep, rollback coverage and GPU checks. It cannot regenerate private answers or grade them offline.

~~~powershell
python -I -S scripts/verify_tree.py
python -I -S scripts/verify_path.py
python -I -S scripts/verify_hybrid.py
python -I -S scripts/plot_hybrid.py
~~~

## Compile locally

First follow the [control build](branch-order-reproduction.md#gpu-builds-and-measurements) on Windows x64. This supplies the original `path`, `tailfork` and corresponding replay binaries, the Django prefix and suffix, both private replay tapes, the Unsloth UD-IQ4_XS shards, DFlash2, and the isolated HumanEval grader. Use an x64 Visual Studio 2022 developer shell with CMake, Ninja, CUDA 13.5 and the Python environment from those instructions. This experiment uses GPU 0 on the local **32 GiB** RTX 4080. A standard 16 GiB card has a different memory budget.

The [builder](../../../scripts/build_hybrid.py) validates the SHA-256 of Seppia `a0e33c296326dffbea5f23d7e76ab29b635fe69f` and checks the pinned files before staging the patches. It restores those files and builds a separate SM89 tree in `.runtime/hybrid-build`. Its CUDA compilation cache is shared across variants. Run one builder at a time. Seppia and modifications are subject to its [Business Source License](../../../scripts/Seppia-LICENSE.txt).

~~~powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$py = '.venv/Scripts/python.exe'
& $py -X utf8 scripts/build_hybrid.py graft graft-replay lookup lookup-replay
& $py -X utf8 scripts/build_hybrid.py repair repair-replay budget budget-replay
& $py -X utf8 scripts/build_hybrid.py batch batch-replay bridge bridge-replay lattice-replay
& $py -X utf8 scripts/build_hybrid.py lattice graph graph-replay prompt prompt-replay resident-replay
& $py -X utf8 scripts/build_hybrid.py --test resident
& $py -X utf8 scripts/tree_resources.py --hybrid
& $py -X utf8 scripts/build_hybrid.py packed-replay
& $py -X utf8 scripts/build_hybrid.py --test packed
& $py -X utf8 scripts/build_hybrid.py widecheck headcheck
& $py -X utf8 scripts/wide_check.py
& $py -X utf8 scripts/head_check.py
~~~

The test build runs the host lookup checks, upstream CPU tests, modified DFlash2 selector tests, sparse attention and expert kernels. The host tests include repeated misses and fully accepted spans, prompt-only sources, clipping and the transition after a rejection. Resource checks reject stack frames, local storage and SASS local spill instructions. The two diagnostic servers add deliberate work and synchronization. Their request times have no place in the throughput tables. Never use a replay or diagnostic binary for inference.

## Collect fresh responses and fixed continuations

Use one GPU job at a time. For a clean rerun keep the original replay IDs and use a fresh benchmark workspace. The harness reuses completed private results. For additional timing groups use a new alphanumeric tag. The public report uses the tags below. Live pairs run forward and reverse in independent processes. Paired replays use the two saved continuations in ABBA order within one engine, re-priming on each trial. The original streams and generated programs stay private. Capture fresh tapes only through the [crossed replay procedure](replay-reproduction.md), which checks the reference hashes.

~~~powershell
$bench = 'scripts/hybrid_bench.py'
& $py -X utf8 -u $bench live graft lookup repair budget --tag pilot
& $py -X utf8 -u $bench screen graft lookup repair budget --tag pilot
& $py -X utf8 -u $bench pair path tailfork repair budget --tag ref
& $py -X utf8 -u $bench replay path tailfork repair budget --tag final
& $py -X utf8 -u $bench live batch bridge lattice --tag tiled
& $py -X utf8 -u $bench screen batch bridge lattice --tag tiled
& $py -X utf8 -u $bench pair resident lattice bridge batch --tag final
& $py -X utf8 -u $bench pair graph --tag final
& $py -X utf8 -u $bench replay lattice graph resident batch bridge --tag final
& $py -X utf8 -u $bench live prompt --tag finalprobe
& $py -X utf8 -u $bench screen prompt --tag probe
& $py -X utf8 -u $bench pair packed lattice --tag finalcache
& $py -X utf8 -u $bench replay packed --tag final
& $py -X utf8 -u $bench pair lattice packed --tag finalconfirm
& $py -X utf8 -u $bench he repair budget lattice batch bridge resident graph packed
& $py -X utf8 -u $bench repeat path tailfork graft lookup repair budget lattice batch bridge resident graph prompt packed
& $py -X utf8 -u $bench matrix budget lattice resident packed
& $py -X utf8 -u scripts/hybrid_cross.py
~~~

The live and replay exporters collect all completed hybrid timing groups. For repetition checks, HumanEval and the matrix pass the complete desired set of variants to each command. Add `--export-only` to re-export finished local data. The offline verifier expects the published tags and trial counts. HumanEval requires Docker Desktop with the offline grader image. The five control programs must return their expected verdicts. Only a byte-identical complete test program can reuse a cached verdict. Never execute generated code on the host.

The second crossed replay needs the [qwen4_fast diagnostic worker](replay-reproduction.md) and the repeat export. It captures new Lattice and branch-order ID streams under the ignored `.runtime/prefill/replay/response/` directory, checks their bytes against the live response hashes and then measures each order twice per engine. A different natural hash indicates a changed continuation. Investigate it before comparing against this report. The two original tapes stay separate. The replay workers share a command file and must run serially.

## Profile the wide passes

Use Nsight Systems 2026.5.2 with the Python `nvtx` package. The following command captures three 4,096-token responses. Pass the path to `nsys.exe` in place of `nsys` if it is outside PATH. The script refuses to overwrite a trace. Use `--resume` to read completed files and capture missing cases.

~~~powershell
& $py -X utf8 -u scripts/hybrid_profile.py --nsys nsys
& $py -X utf8 scripts/hybrid_profile.py --export-only
~~~

The profiler treats each CUDA graph as a unit. It records individual eager launches in the wide passes between the request markers. The exporter reads the SQLite files in `.runtime/profile32/` in read-only mode. Compare the hashes, widths and launch counts against the unprofiled counters. Profiling affects the measured times. The [overhead experiment](graph-overhead.md) explains why the trace duration cannot replace HTTP timing.

## Run a live worker

~~~powershell
./scripts/serve.ps1 seppia -SeppiaBuild lattice -Context 536576
~~~

Use temperature zero, no penalties and no grammar. Keep the supplied IQ4 model, FP8 KV, BF16 dense policy and seven-slot INT8 DFlash2 draft. The stock server remains the default. These builds assume this model's layer schedule, dimensions and sparse index geometry. The optional `-SeppiaBuild packed` adds a 1.47 GiB FP8 operand cache for the existing wide GEMM path.
