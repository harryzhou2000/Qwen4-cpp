"""Full HumanEval pass@1 gate for experimental qwen4_fast settings."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from statistics import median

from he_collect import ROOT, WORK, collect, sha, tasks, user
from he_grade import CACHE, extract, save
from he_grade import controls as grade_controls
from prefill_bench import controls, setup
from profile_32k_export import write

PROFILE = "qwen4_fast-dflash2-7"
BASE = ROOT / "docs/benchmarks/followup"


def references():
    with (BASE / "humaneval.csv").open() as f:
        baseline = {
            int(r["task"]): r for r in csv.DictReader(f) if r["profile"] == PROFILE
        }
    with (BASE / "precision.csv").open() as f:
        seppia = {
            (int(r["task"]), r["dflash_draft"]): r
            for r in csv.DictReader(f)
            if r["mode"] == "dflash2-7"
            and r["dense"] == "bf16"
            and r["kv"] == "fp8"
            and r["build"] in ("release", "fixed")
        }
    assert len(baseline) == 164 and len(seppia) == 328
    return baseline, seppia


def export_reference_timings(problems):
    """Join archived counters by task and answer hash, never by output length."""
    qwen, seppia = references()
    sources = {
        "qwen": ("he_qwen4_fast-dflash2-7", qwen),
        "seppia_int8": (
            "fixed-bf16-fp8_seppia-dflash2-7",
            {i: seppia[i, "int8"] for i in qwen},
        ),
        "seppia_bf16": (
            "precision-bf16-fp8_seppia-dflash2-7",
            {i: seppia[i, "bf16"] for i in qwen},
        ),
    }
    rows = []
    for profile, (folder, ref) in sources.items():
        for i, task in enumerate(problems):
            r = json.loads((WORK / folder / f"{i}.json").read_bytes())
            assert r["task"] == i and r["prompt_sha256"] == sha(user(task))
            assert r["sha256"] == sha(r["answer"]) == ref[i]["sha256"]
            assert r["cached"] == r["rchunks"] == 0
            rows.append(
                {
                    "profile": profile,
                    "task": i,
                    "prompt": r["prompt"],
                    "cached": r["cached"],
                    "tokens": r["tokens"],
                    "finish": r["finish"],
                    "result": ref[i]["result"],
                    "ttft_ms": round(r["ttft"] * 1000, 3),
                    "tps": round(r["tps"], 2) if r["tps"] else "",
                    "elapsed": round(r["elapsed"], 5),
                }
            )
    write("tuned-he-reference.csv", rows)


def evaluate(case, problems, run):
    q, m, d, rows, kv, bf16 = controls(case)
    tag = f"tuned-{case}"
    if run:
        collect(PROFILE, problems, tag, setup(case))
    folder = WORK / (tag + "_" + PROFILE)
    log = (folder / "server.log").read_text(errors="replace")
    assert ("qwen4_fast_iq_recurrent.exe" in log) == case.endswith("-recurrent")
    assert ("Resident FP16 projections:" in log) == case.endswith("-resident")
    assert ("Resident E4M3 projections:" in log) == case.endswith("-fp8")
    for sig in (
        "10240/10240",
        "Lattice-DDTree ON",
        "INT8 KV",
        "--max-seq 8192",
        "ud_iq4_xs/qwen4_ud_iq4xs.q4iq",
        "[token-cache] enabled=True",
        f"Prefill settings: rows={rows} queries={q} moe={m}",
        f"Decode controls: {d}",
        f"Packed KV conversion: {kv}",
        f"BF16 prefill: {bf16}",
    ):
        assert sig in log, sig
    baseline, seppia = references()
    cases, pending = [], {}
    for i, task in enumerate(problems):
        rec = json.loads((folder / f"{i}.json").read_bytes())
        assert rec["task"] == i and rec["profile"] == PROFILE
        assert rec["sha256"] == sha(rec["answer"]) and rec["prompt_sha256"] == sha(
            user(task)
        )
        assert (
            rec["prompt"] == int(baseline[i]["prompt"])
            and rec["cached"] == rec["rchunks"] == 0
        )
        assert rec["finish"] in ("stop", "length") and 0 < rec["tokens"] <= 512
        program = extract(task, rec["answer"])
        key = sha(program)
        dest = CACHE / (key + ".txt")
        if not dest.exists():
            pending[key] = program
        cases.append(
            {
                "case": case,
                "task": i,
                "prompt": rec["prompt"],
                "cached": rec["cached"],
                "tokens": rec["tokens"],
                "finish": rec["finish"],
                "ttft_ms": round(1000 * rec["ttft"], 3),
                "tps": round(rec["tps"], 2) if rec["tps"] else "",
                "elapsed": round(rec["elapsed"], 5),
                "result": "",
                "qwen": baseline[i]["result"],
                "seppia_int8": seppia[i, "int8"]["result"],
                "seppia_bf16": seppia[i, "bf16"]["result"],
                "same_answer": int(rec["sha256"] == baseline[i]["sha256"]),
                "prompt_sha256": rec["prompt_sha256"],
                "sha256": rec["sha256"],
                "program_sha256": key,
            }
        )
    if pending:
        if not run:
            raise RuntimeError(f"Missing {len(pending)} grades")
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(save, pending.values()))
    for rec in cases:
        rec["result"] = (CACHE / (rec["program_sha256"] + ".txt")).read_text()
        assert rec["result"] in ("pass", "assertion", "syntax", "exception", "timeout")
    print(
        case,
        sum(r["result"] == "pass" for r in cases),
        "/164",
        sum(r["same_answer"] for r in cases),
        "matching answers",
        len(pending),
        "new programs",
        median(r["ttft_ms"] for r in cases),
        "ms median",
        flush=True,
    )
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--reference-timings", action="store_true")
    args = parser.parse_args()
    problems = tasks()
    if args.reference_timings:
        export_reference_timings(problems)
    if not args.export_only:
        CACHE.mkdir(parents=True, exist_ok=True)
        grade_controls(problems)
    evidence = []
    for case in args.cases:
        evidence.extend(evaluate(case, problems, not args.export_only))
    fp8 = [case.endswith("-fp8") for case in args.cases]
    if any(fp8) and not all(fp8):
        raise ValueError("Export E4M3 separately to preserve the original comparison")
    write("fp8-humaneval.csv" if all(fp8) else "tuned-humaneval.csv", evidence)
