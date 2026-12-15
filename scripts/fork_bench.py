"""Gate a Seppia fork binary using the historical coding prompts and program hashes."""

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import statistics
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

from coding_bench import ROOT, run, stream
from fork_results import (
    BELOW_GATE,
    CODING_REFERENCES,
    PACKED_EXPERTS,
    PREFILL_CONTROLS,
    logs_chunk,
    native_chunk,
    thinking_sampling,
    valid_chunk,
    verified_inputs,
)
from he_collect import WORK, collect, sha, tasks, user
from he_grade import CACHE, extract, save
from hybrid_copies import CopyStats
from hybrid_cross import ROOT as TAPES
from replay_django import TRANSFER_TAPES, benchmark
from seppia_decode import PROFILE, setup

DOC = ROOT / "docs/benchmarks/coding"
TREE = "SEPPIA_QWEN4_TREE"
BRANCH_ORDER = "SEPPIA_QWEN4_BRANCH_ORDER"
FREQUENCY = "SEPPIA_QWEN4_MOE_FREQUENCY"
FIXED_EIGHT = "SEPPIA_QWEN4_FIXED_EIGHT"
HC_EIGHT = "SEPPIA_QWEN4_HC_EIGHT"
HC_FOUR_WARPS = "SEPPIA_QWEN4_HC_FOUR_WARPS"
OVERLAP = "SEPPIA_QWEN4_MOE_OVERLAP"
BIAS = "SEPPIA_QWEN4_MOE_BIAS"
ELASTIC = "SEPPIA_QWEN4_MOE_ELASTIC"
WIDE_PREFILL = "SEPPIA_QWEN4_WIDE_PREFILL"
PREFILL_CHUNK = "SEPPIA_PREFILL_CHUNK"
PREFILL_PIPELINE = "SEPPIA_QWEN4_PREFILL_PIPELINE"
GDN_SINGLE_STAGE = "SEPPIA_QWEN4_GDN_SINGLE_STAGE"
ORDERED_SPARSE = "SEPPIA_QWEN4_ORDERED_SPARSE"
HYBRID_OPTIONS = (
    "SEPPIA_DFLASH2_COPY",
    "SEPPIA_DFLASH2_Q4_HEAVY",
    "SEPPIA_DFLASH2_Q4_HEAD",
)


def configure(args):
    def apply(cmd, out):
        setup("stock-int8", hybrid=args.hybrid, limit_suffix=args.limit_suffix)(
            cmd, out
        )
        cmd[0] = str(args.exe)
        if args.fixed:
            cmd.append("--no-kv-grow")
        if args.budget:
            cmd[cmd.index("--vram-budget") + 1] = f"{args.budget}mb"
        (out / "settings.json").write_text(json.dumps(cmd), encoding="utf8")

    return apply


def gate(args, *, prime=None):
    problems = tasks()
    dst = WORK / (args.tag + "_" + PROFILE)
    reference = "stock" if args.policy == "off" else args.policy
    file = "seppia-decode-he.csv" if reference == "stock" else "branch-phase-he.csv"
    with (DOC / file).open(encoding="utf8") as f:
        refs = {
            int(r["task"]): r
            for r in csv.DictReader(f)
            if r["case"] == reference + "-int8"
        }
    assert len(refs) == len(problems) == 164
    collect(PROFILE, problems, args.tag, configure(args), prime=prime)
    rows = []
    for i, problem in enumerate(problems):
        r = json.loads((dst / f"{i}.json").read_bytes())
        ref = refs[i]
        assert (
            r["task"] == i
            and r["prompt_sha256"] == sha(user(problem)) == ref["prompt_sha256"]
        )
        assert r["prompt"] == int(ref["prompt"]) and r["cached"] == 0
        assert r["sha256"] == sha(r["answer"]) and 0 < r["tokens"] <= 512
        program = extract(problem, r["answer"])
        key = sha(program)
        if key == ref["program_sha256"]:
            verdict = ref["result"]
        else:
            if not (CACHE / (key + ".txt")).is_file():
                save(program)
            verdict = (CACHE / (key + ".txt")).read_text().strip()
        assert verdict in ("pass", "syntax", "exception", "assertion", "timeout")
        rows.append(
            {
                "task": i,
                "prompt_sha256": r["prompt_sha256"],
                "sha256": r["sha256"],
                "program_sha256": key,
                "result": verdict,
                "changed": r["sha256"] != ref["sha256"],
                "prior": ref["result"],
                "tokens": r["tokens"],
                "finish": r["finish"],
                "elapsed": r["elapsed"],
                "ttft": r["ttft"],
            }
        )
    (dst / "graded.json").write_text(json.dumps(rows), encoding="utf8")
    changed = [r["task"] for r in rows if r["changed"]]
    score = sum(r["result"] == "pass" for r in rows)
    tokens = sum(r["tokens"] for r in rows)
    elapsed = sum(r["elapsed"] for r in rows)
    result = {
        "passed": score,
        "changed": changed,
        "gained": [
            r["task"] for r in rows if r["prior"] != "pass" and r["result"] == "pass"
        ],
        "lost": [
            r["task"] for r in rows if r["prior"] == "pass" and r["result"] != "pass"
        ],
        "tokens": tokens,
        "elapsed": elapsed,
        "median_ttft_ms": 1000 * statistics.median(r["ttft"] for r in rows),
        "tps": (tokens - 164) / (elapsed - sum(r["ttft"] for r in rows)),
    }
    return dst, [result]


def trace_chunks(arrivals, begin, mark_at, end):
    import nvtx

    handle = None

    def mark(timestamp):
        nonlocal handle
        arrivals.append(timestamp)
        if len(arrivals) == begin:
            handle = nvtx.start_range("forkbench")
        if len(arrivals) == mark_at:
            nvtx.mark("decode")
        if len(arrivals) == end:
            nvtx.end_range(handle)
            handle = None

    return mark


def live(args):
    config = SimpleNamespace(
        root=WORK, tag=args.tag, ctx=args.ctx, stage="main", sample_ms=100
    )
    dst = WORK / (args.tag + "_" + PROFILE)
    data = verified_inputs()
    rows = []

    def request(base, model, out):
        for k in args.depth:
            for trial in range(args.repeat):
                messages = []
                prime = None
                if k:
                    messages.append({"role": "user", "content": data[str(k)]})
                    prime = stream(base, model, messages, 1, True)
                    assert prime["prompt"] == 1024 * k + 22, prime
                    messages.append({"role": "assistant", "content": "OK"})
                messages.append({"role": "user", "content": data["swe"]})
                h = CopyStats()
                answer = [] if args.thinking_budget else None
                arrivals = []
                on_first = None
                on_chunk = arrivals.append
                if args.trace_chunks:
                    on_chunk = trace_chunks(arrivals, *args.trace_chunks)
                elif args.trace:
                    import nvtx

                    handle = nvtx.start_range("forkbench")

                    def on_first(handle=handle):
                        nvtx.mark("decode")
                        threading.Timer(1.25, lambda: nvtx.end_range(handle)).start()

                r = stream(
                    base,
                    model,
                    messages,
                    args.tokens,
                    True,
                    capture=answer,
                    output_hash=h,
                    on_first=on_first,
                    on_chunk=on_chunk,
                    sampling=args.sampling,
                )
                if answer is not None:
                    content = CopyStats()
                    content.update("".join(answer).encode("utf8"))
                    r["answer_stats"] = dict(
                        sha256=content.hexdigest(), **content.summarize(messages)
                    )
                if args.trace_chunks:
                    assert len(arrivals) >= args.trace_chunks[2]
                gaps = [1000 * (b - a) for a, b in itertools.pairwise(arrivals)]
                if len(gaps) > 1:
                    r["chunk_p95_ms"] = statistics.quantiles(
                        gaps, n=20, method="inclusive"
                    )[-1]
                    r["chunk_max_ms"] = max(gaps)
                assert r["prompt"] == k * 1024 + (8227 if k else 8214), r
                assert r["cached"] == (k * 1024 + 22 if k else 0), r
                r.update(
                    depth=k,
                    trial=trial,
                    sha256=h.hexdigest(),
                    **h.summarize(messages),
                    prime_s=prime and prime["elapsed"],
                    prime_cached=prime and prime["cached"],
                )
                rows.append(r)
                (out / "natural.json").write_text(json.dumps(rows), encoding="utf8")
                print(args.tag, k, trial, r["ttft"], r["tps"], flush=True)

    run(config, PROFILE, data, callback=request, configure=configure(args))
    return dst, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test", choices=["he", "live", "replay"])
    p.add_argument("policy", choices=["off", "treeconv", "fulltree"])
    p.add_argument("tag")
    p.add_argument("exe", type=Path)
    p.add_argument(
        "--depth", type=int, nargs="+", default=[32], choices=[0, 32, 64, 128, 256, 512]
    )
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument(
        "--sample-seed",
        type=int,
        help="Use Qwen4 thinking sampling on the live extension",
    )
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument(
        "--thinking-budget",
        type=int,
        help="Ask Seppia to end reasoning before the sampled reply reaches --tokens",
    )
    p.add_argument("--budget", type=int)
    p.add_argument("--ctx", type=int, default=536576)
    p.add_argument(
        "--trace-chunks", nargs=3, type=int, metavar=("START", "MARK", "END")
    )
    p.add_argument(
        "--trace", action="store_true", help="NVTX capture for Nsight Systems"
    )
    p.add_argument("--revision", help="Source commit of the supplied binary")
    control = p.add_mutually_exclusive_group()
    for kind in PREFILL_CONTROLS:
        control.add_argument(
            "--" + kind,
            action="store_const",
            const=kind,
            dest="prefill_control",
            help=f"Identify the isolated {kind} build from prefill_control.py",
        )
    p.add_argument("--fixed", action="store_true")
    p.add_argument(
        "--hybrid", action="store_true", help="Use upstream DFlash2 + suffix"
    )
    p.add_argument(
        "--limit-suffix",
        action="store_true",
        help="Cap hybrid suffixes at seven tokens",
    )
    p.add_argument("--tape", choices=["path", *TRANSFER_TAPES], default="path")
    p.add_argument(
        "--record",
        action="store_true",
        help="Capture a 64K reference with a diagnostic executable",
    )
    p.add_argument(
        "--experiment",
        action="store_true",
        help="Require a minimum HumanEval score and allow changed responses",
    )
    p.add_argument(
        "--min-pass",
        type=int,
        choices=(153, 154, 157),
        default=157,
        help="Use 153 for packed main parity, 154 for coding, or 157 for the original gate",
    )
    p.add_argument(
        "--upstream-reference",
        action="store_true",
        help="Record the pinned main HumanEval control separately from fork qualification",
    )
    args = p.parse_args()
    args.sampling = None
    if args.thinking_budget is not None and (
        args.sample_seed is None or not 0 < args.thinking_budget < args.tokens
    ):
        p.error("Use --sample-seed and a positive thinking budget below --tokens")
    if args.sample_seed is not None:
        if args.test != "live" or args.repeat != 1:
            p.error(
                "Use one live process per sample seed. Accuracy and replay remain greedy."
            )
        args.sampling = thinking_sampling(args.sample_seed, args.thinking_budget)
    if args.min_pass != 157 and (not args.experiment or args.test != "he"):
        p.error("A lower threshold is for experimental HumanEval trials")
    if args.min_pass == 153 and (
        args.revision != PACKED_EXPERTS or not args.tag.startswith("fork-m89-")
    ):
        p.error("The 153 threshold only applies to the packed expert comparison")
    if args.limit_suffix and not args.hybrid:
        p.error("--limit-suffix requires --hybrid")
    if args.hybrid and (args.policy != "off" or args.record):
        p.error("Use upstream hybrid with off and existing continuation files")
    if args.upstream_reference and (
        args.test != "he"
        or args.policy != "off"
        or args.experiment
        or args.revision not in CODING_REFERENCES
    ):
        p.error("Use the reference flag only with the pinned main HumanEval control")
    if args.prefill_control and (
        args.revision not in PREFILL_CONTROLS[args.prefill_control]
        or not args.tag.startswith(f"fork-{args.prefill_control}-")
        or args.upstream_reference
        or args.test == "replay"
    ):
        p.error("Use a separate tag matching the pinned diagnostic build")
    if args.tape != "path" and (args.test != "replay" or args.repeat != 1):
        p.error("Run each 64K replay in a fresh process")
    if args.record and (args.tape, args.policy) not in {
        ("main64", "off"),
        ("tree64", "fulltree"),
        ("guard64", "fulltree"),
    }:
        p.error("Capture a 64K tape with its originating policy")
    if args.record and (args.tape == "guard64") != (
        os.environ.get("SEPPIA_TREE_GUARD_HISTORY") == "1"
    ):
        p.error("Use history backoff only when recording the guard64 source")
    args.exe = args.exe.resolve(strict=True)
    if not re.fullmatch(r"[a-z0-9-]+", args.tag) or args.repeat < 1:
        p.error("Use a unique lowercase run tag and positive repeat count")
    if args.test != "live" and (
        args.depth != [32] or args.tokens != 4096 or args.trace
    ):
        p.error("Depth, tracing and custom lengths apply only to live Django")
    if args.test == "he" and args.ctx != 536576:
        p.error("HumanEval has a fixed 8K context")
    if args.test == "replay":
        cached = 65558 if args.tape in TRANSFER_TAPES else 32790
        if args.ctx < cached + 8205 + args.tokens:
            p.error("The replay context must hold the prime, fresh prompt and response")
    if args.budget is not None and args.budget <= 0:
        p.error("Use a positive budget in MiB")
    if args.revision and not re.fullmatch("[0-9a-f]{40}", args.revision):
        p.error("Use a full source commit")
    if args.trace and (len(args.depth) != 1 or args.repeat != 1):
        p.error("Trace one client request at a time")
    if args.trace_chunks and not (
        args.trace
        and 0 < args.trace_chunks[0] < args.trace_chunks[1] < args.trace_chunks[2]
    ):
        p.error(
            "Use --trace with increasing positive start, mark and end chunk indices"
        )
    if (args.test == "replay") != ("replay" in args.exe.stem.lower()):
        p.error("Reserve replay binaries for replay and identify them by name")
    os.environ.update(SEPPIA_PLE_PREFAULT="1", SEPPIA_QWEN4_TREE=args.policy)
    config = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("SEPPIA_TREE_", TREE))
        or k
        in (
            *HYBRID_OPTIONS,
            BRANCH_ORDER,
            FREQUENCY,
            FIXED_EIGHT,
            HC_EIGHT,
            HC_FOUR_WARPS,
            OVERLAP,
            BIAS,
            ELASTIC,
            WIDE_PREFILL,
            PREFILL_CHUNK,
            PREFILL_PIPELINE,
            GDN_SINGLE_STAGE,
            ORDERED_SPARSE,
            "SEPPIA_PRUNED_UNEMBED",
            "SEPPIA_KV_HOST_BUDGET",
        )
    }
    if any(k in config for k in HYBRID_OPTIONS) and not args.hybrid:
        p.error("Use the DFlash2 experiment options with --hybrid")
    native = native_chunk(args.revision, config)
    if (
        not native
        and (WIDE_PREFILL in config or PREFILL_CHUNK in config)
        and (
            config.get(WIDE_PREFILL) != "1"
            or not config.get(PREFILL_CHUNK, "").isdigit()
            or not valid_chunk(args.revision, int(config[PREFILL_CHUNK]))
        )
    ):
        p.error(
            "Wide prefill requires its opt-in and a supported chunk for this revision"
        )
    meta = {
        "tag": args.tag,
        "policy": args.policy,
        "test": args.test,
        "options": config,
        "exe_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(),
    }
    if args.revision:
        meta["revision"] = args.revision
    if args.prefill_control:
        meta["prefill_control"] = args.prefill_control
    if args.test == "he" and args.experiment:
        meta["min_pass"] = args.min_pass
    if args.hybrid:
        meta.update(drafter="hybrid", limit_suffix=args.limit_suffix)
    if args.tape != "path":
        meta.update(tape=args.tape, record=args.record)
    if args.test == "replay" and args.ctx != 536576:
        meta.update(ctx=args.ctx)
    if args.budget or args.fixed:
        meta.update(budget=args.budget, fixed=args.fixed)
    if args.test == "live":
        meta.update(
            ctx=args.ctx,
            fixed=args.fixed,
            budget=args.budget,
            trace=args.trace,
            request_tokens=args.tokens,
            depths=args.depth,
            repeat=args.repeat,
        )
        if args.trace_chunks:
            meta["trace_chunks"] = args.trace_chunks
        if args.sampling is not None:
            meta["sampling"] = args.sampling
    folder = (
        TAPES / f"{args.tag}-{args.policy}_{PROFILE}"
        if args.test == "replay"
        else WORK / (args.tag + "_" + PROFILE)
    )
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "fork.json"
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != meta or args.test != "he":
            p.error("Use a fresh tag for a new executable or request set")
    elif (folder / "settings.json").exists():
        p.error("Use a fresh tag")
    manifest.write_text(json.dumps(meta), encoding="utf8")
    if args.test == "he":
        dst, rows = gate(args)
    elif args.test == "replay":
        benchmark(
            args.policy,
            args.tag,
            [args.tape] * args.repeat,
            verified_inputs(),
            TAPES,
            seppia_variant=True,
            seppia_executable=args.exe,
            seppia_budget=args.budget,
            seppia_fixed=args.fixed,
            seppia_hybrid=args.hybrid,
            limit_suffix=args.limit_suffix,
            capture_tape=args.record,
            ctx=args.ctx,
        )
        dst, rows = folder, json.loads((folder / "rows.json").read_bytes())
        assert all(r["source"] == args.tape for r in rows)
        assert args.tape in TRANSFER_TAPES or all(
            r["ids_sha256"]
            == "5743919fdeda4ad166a8bd9e5feafce98a3ab0f0775d5c14d29fe022b6327597"
            for r in rows
        )
    else:
        dst, rows = live(args)
    log = (dst / "server.log").read_text(errors="replace")
    assert "spec_graph=ON" in log and "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
    assert "ring=2048, format=int8," in log and "tree_bypass" not in log
    assert ("DFlash2 + Suffix drafter" in log) == args.hybrid
    assert ("qwen4: branch-local Q4_K reduction enabled" in log) == (
        config.get(BRANCH_ORDER) == "1"
    )
    if rank := config.get("SEPPIA_QWEN4_TREE_RANK"):
        assert f"qwen4: greedy tree rank={rank}" in log
    if tree_io := config.get("SEPPIA_QWEN4_TREE_IO"):
        assert re.search(rf"qwen4: (?:greedy )?tree I/O={re.escape(tree_io)}\b", log)
    assert ("frequency-aware expert eviction enabled" in log) == (
        config.get(FREQUENCY) == "1"
    )
    assert ("qwen4: moe-cache mean=" in log) == bool(config.get(BIAS))
    assert ("qwen4: elastic ctx=" in log) == (config.get(ELASTIC) == "1")
    assert ("qwen4: wide prefill chunk=" in log) == logs_chunk(args.revision, config)
    assert ("qwen4: pipelining prefill expert transfers" in log) == (
        config.get(PREFILL_PIPELINE) == "1"
    )
    assert ("qwen4: single-stage GDN prefill enabled" in log) == (
        config.get(GDN_SINGLE_STAGE) == "1"
    )
    assert ("qwen4: ordered sparse prefill enabled" in log) == (
        config.get(ORDERED_SPARSE) == "1"
    )
    assert ("qwen4: ordered grouped FP8 prefill enabled" in log) == (
        config.get(ORDERED_SPARSE) == "grouped"
    )
    if native:
        profile = json.loads((dst / "prefill-profile.json").read_bytes())
        assert "clamped prefill_chunk" not in log
        assert str(profile["prefill_chunk_tokens"]) == config[PREFILL_CHUNK]
        meta["native_prefill_chunk"] = profile["prefill_chunk_tokens"]
    elif chunk := config.get(PREFILL_CHUNK):
        assert f"qwen4: wide prefill chunk={chunk} scratch=" in log
    assert ("fixed eight-row S8TC enabled" in log) == (config.get(FIXED_EIGHT) == "1")
    assert ("fixed eight-row HC enabled" in log) == (config.get(HC_EIGHT) == "1")
    assert ("four-warp HC reduction enabled" in log) == (
        config.get(HC_FOUR_WARPS) == "1"
    )
    assert ("overlapping down-weight transfers with expert up" in log) == (
        config.get(OVERLAP) in ("1", "split", "stage")
    )
    assert ("partitioning cached and incoming expert routes" in log) == (
        config.get(OVERLAP) in ("split", "stage")
    )
    assert ("staging cached expert contributions" in log) == (
        config.get(OVERLAP) == "stage"
    )
    if args.hybrid:
        assert "block=8, ring=2048" in log
        if mode := config.get("SEPPIA_DFLASH2_COPY"):
            assert f"dflash2: copy={mode}" in log
        if any(k in config for k in HYBRID_OPTIONS[1:]):
            assert "dflash2: projections=" in log
    if config.get("SEPPIA_TREE_DECISION", "host") != "host":
        assert "[tree-decision] mode=" + config["SEPPIA_TREE_DECISION"] in log
        assert "tree_decision_host" not in log
    if config.get("SEPPIA_TREE_PACK_PATHS", "0") == "1":
        assert re.search(r"\[tree-packet\] rounds=[1-9]", log)
    if config.get("SEPPIA_TREE_GUARD_HISTORY", "0") == "1":
        assert re.search(r"\[tree-history\] deferred=\d+ resumed=\d+", log)
    if config.get("SEPPIA_TREE_DRAFT_Q4") == "1":
        assert re.search(r"\[tree-draft\] q4_rows=\d+ hot=512 bytes=\d+", log)
    if config.get("SEPPIA_TREE_DRAFT_SMALL") == "1":
        assert "[tree-draft] first=32768 second=65536" in log
    if config.get("SEPPIA_TREE_DRAFT_SPLIT") == "1":
        assert re.search(r"\[tree-draft\] first=\d+ second=\d+ splits=32", log)
    if config.get("SEPPIA_TREE_PROBE_HISTORY") == "1":
        assert "[tree-history] probes=" in log
    if config.get("SEPPIA_TREE_HEAD_ARGMAX", "0") == "1":
        assert re.search(r"\[tree-head\] rounds=[1-9]", log)
    if config.get("SEPPIA_TREE_MEMORY_STATS", "0") == "1":
        assert "[tree-memory] phase=decode" in log
    if config.get("SEPPIA_TREE_OVERLAP_STAGE", "0") == "1":
        assert re.search(r"\[tree-stage\] submissions=[1-9]", log)
        assert "tree_stage_idle" not in log
    if config.get("SEPPIA_TREE_COMMIT", "host") != "host":
        assert re.search(r"\[tree-commit\] rounds=[1-9]", log)
        assert "tree_commit_host" not in log
    if config.get("SEPPIA_TREE_PLE", "host") != "host":
        assert "[tree-ple] registered=" in log and "tree_ple_host" not in log
        matches = re.findall(r"\[tree-ple\] rows=(\d+) checked=(\d+) hits=(\d+)", log)
        assert matches and sum(int(r[0]) for r in matches) > 0
        if config["SEPPIA_TREE_PLE"] == "shadow":
            assert all(r[0] == r[1] for r in matches)
    if args.policy != "off":
        assert f"qwen4 tree={args.policy}" in log
    else:
        assert "qwen4 tree=" not in log and "[hybrid]" not in log
    samples = (dst / "gpu.csv").read_text().splitlines(keepends=True)
    # Stopping nvidia-smi can interrupt the last write mid-row.
    if samples and not samples[-1].endswith("\n") and samples[-1].count(",") < 3:
        samples.pop()
    peak = max(int(r.split(",")[1]) for r in samples if r.strip())
    meta.update(peak_mib=peak, rows=rows)
    (dst / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(json.dumps(meta), flush=True)
    if args.budget and peak > 16384:
        raise ValueError("Board peak exceeds software ceiling")
    if args.test == "he":
        score = rows[0]["passed"]
        if args.upstream_reference:
            return
        if not args.experiment and (
            rows[0]["changed"] or score != (154 if args.policy == "off" else 157)
        ):
            raise ValueError("Migration parity failed")
        if args.experiment and score < args.min_pass:
            print(f"HumanEval score below gate ({score}/164)", file=sys.stderr)
            raise SystemExit(BELOW_GATE)


if __name__ == "__main__":
    main()
