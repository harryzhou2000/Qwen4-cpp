"""Profile wide verification outside captured decode graphs on cached Django."""

import argparse
import json
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing

from decode_cycles import union
from profile_32k_export import WORK, bucket, write


def run(case, nsys, export):
    tag = "shybrid" + case
    db = WORK / (tag + ".sqlite")
    if not export:
        if db.exists():
            raise ValueError(
                f"Trace already exists at {db}. Use --export-only to read it."
            )
        subprocess.run(
            [
                nsys,
                "profile",
                "--trace=cuda,nvtx",
                "--sample=none",
                "--cpuctxsw=none",
                "--cuda-graph-trace=graph",
                "--capture-range=nvtx",
                "--nvtx-capture=capture32@*",
                "--capture-range-end=stop",
                "--export=sqlite",
                "--output=" + str(WORK / tag),
                sys.executable,
                "-X",
                "utf8",
                "scripts/profile_32k.py",
                "seppia",
                "--trace",
                "--tokens",
                "4096",
                "--tag",
                tag,
                "--seppia-build",
                case,
            ],
            check=True,
        )
    folder = WORK / (tag + "_seppia-dflash2-7")
    record = json.loads((folder / "request.json").read_bytes())
    row = record["request"]
    assert record["trace"] and record["seppia_build"] == case
    assert (row["prompt"], row["cached"], row["tokens"]) == (40995, 32790, 4096)
    log = (folder / "server.log").read_text(errors="replace")
    assert (
        "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
        and "ring=2048, format=int8," in log
    )
    wide = int(re.findall(r"\[hybrid\] 4096 \d+ \d+ (\d+)", log)[-1])
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        marks = dict(
            conn.execute(
                "SELECT value,start FROM NVTX_EVENTS JOIN StringIds ON id=textId"
            )
        )
        launches = conn.execute(
            "SELECT start,end,value,gridY FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON id=shortName "
            "WHERE start>=? AND start<? ORDER BY start",
            (marks["request32"], marks["end32"]),
        )
        phases = []
        current = []
        for start, stop, name, y in launches:
            if name == "save_delta_kernel" or current:
                current.append((start, stop, name, y))
            if name == "hybrid_q6_head_kernel":
                assert sum(k == "save_delta_kernel" for a, b, k, g in current) == 30
                phases.append(current)
                current = []
        assert len(phases) == wide and not current, (case, len(phases), wide)
    times = Counter()
    counts = Counter()
    rows = []
    for i, phase in enumerate(phases):
        busy = union((a, b) for a, b, _, _ in phase)
        elapsed = max(b for _, b, _, _ in phase) - phase[0][0]
        for a, b, name, _ in phase:
            times[name] += b - a
            counts[name] += 1
        dequant = [b - a for a, b, name, _ in phase if name.startswith("dequant_")]
        rows.append(
            {
                "case": case,
                "text_sha256": record["sha256"],
                "round": i,
                "width": phase[0][3],
                "launches": len(phase),
                "elapsed_ms": round(elapsed / 1e6, 6),
                "busy_ms": round(busy / 1e6, 6),
                "no_kernel_ms": round((elapsed - busy) / 1e6, 6),
                "dequant": len(dequant),
                "dequant_ms": round(sum(dequant) / 1e6, 6),
            }
        )
    print(
        case,
        wide,
        "wide passes",
        sum(r["elapsed_ms"] for r in rows),
        "ms",
        times.most_common(6),
    )
    groups = [
        {
            "case": case,
            "kernel": name,
            "class": bucket(name),
            "launches": counts[name],
            "total_ms": round(ns / 1e6, 6),
        }
        for name, ns in times.most_common()
    ]
    return rows, groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nsys", default="nsys")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--export-only", action="store_true")
    mode.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing traces and capture missing cases",
    )
    args = p.parse_args()
    rows, kernels = [], []
    for case in ("lattice", "resident", "packed"):
        reuse = args.resume and (WORK / f"shybrid{case}.sqlite").is_file()
        a, b = run(case, args.nsys, args.export_only or reuse)
        rows.extend(a)
        kernels.extend(b)
    write("hybrid-profile.csv", rows)
    write("hybrid-kernels.csv", kernels)
