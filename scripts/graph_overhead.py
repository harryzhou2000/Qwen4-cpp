"""Measure the cost of observing CUDA graph nodes on the same short live request."""

import argparse
import json
import re
import sqlite3
import subprocess
import sys
from contextlib import closing

from profile_32k_export import WORK, write

TRIALS = ("plain", "graph", "node", "node", "graph", "plain")


def launch(tag, mode, nsys):
    # Enable the same NVTX marks and sleeps even when no profiler is attached.
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "scripts/profile_32k.py",
        "seppia",
        "--trace",
        "--tokens",
        "128",
        "--tag",
        tag,
        "--seppia-build",
        "tailfork",
    ]
    if mode != "plain":
        cmd = [
            nsys,
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--cuda-graph-trace=" + mode,
            "--capture-range=nvtx",
            "--nvtx-capture=capture32@*",
            "--capture-range-end=stop",
            "--export=sqlite",
            "--output=" + str(WORK / tag),
            *cmd,
        ]
    subprocess.run(cmd, check=True)


def measure(tag, mode):
    folder = WORK / (tag + "_seppia-dflash2-7")
    record = json.loads((folder / "request.json").read_bytes())
    assert (
        record["trace"]
        and record["seppia_build"] == "tailfork"
        and record["ctx"] == 536576
    )
    log = (folder / "server.log").read_text(errors="replace")
    assert (
        "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
        and "ring=2048, format=int8," in log
    )
    r = record["request"]
    assert (r["prompt"], r["cached"], r["tokens"], r["finish"]) == (
        40995,
        32790,
        128,
        "length",
    )
    assert record["prime"]["prompt"] == 32790
    adv = (
        float(
            re.findall(
                r"reused=32790 prefilled=8205 generated=128 accept=([\d.]+)/rnd", log
            )[-1]
        )
        + 1
    )
    rounds = round(127 / adv)
    assert abs(127 / rounds - adv) < 0.006
    delta = r["elapsed"] - r["ttft"]
    launches = []
    if mode != "plain":
        with closing(
            sqlite3.connect((WORK / (tag + ".sqlite")).as_uri() + "?mode=ro", uri=True)
        ) as db:
            marks = dict(
                db.execute(
                    "SELECT value,start FROM NVTX_EVENTS JOIN StringIds ON id=textId"
                )
            )
            launches = [
                end - start
                for start, end in db.execute(
                    "SELECT start,end FROM CUPTI_ACTIVITY_KIND_RUNTIME JOIN StringIds ON id=nameId "
                    "WHERE value LIKE 'cudaGraphLaunch%' AND start>=? AND start<? ORDER BY start",
                    (marks["request32"], marks["end32"]),
                )
            ]
        assert len(launches) == 3 * rounds, (tag, len(launches), rounds)
    return {
        "tag": tag,
        "mode": mode,
        "prompt": r["prompt"],
        "cached": r["cached"],
        "tokens": r["tokens"],
        "rounds": rounds,
        "ttft_ms": round(r["ttft"] * 1000, 3),
        "tps": round(r["tps"], 3),
        "decode_ms": round(delta * 1000, 3),
        "per_round_ms": round(delta * 1000 / rounds, 5),
        "graph_launches": len(launches) if launches else "",
        "launch_cpu_us_per_round": round(sum(launches) / rounds / 1000, 3)
        if launches
        else "",
        "text_sha256": record["sha256"],
    }


def run(args):
    rows = []
    for i, mode in enumerate(TRIALS):
        tag = f"sgraph{i}-{mode}"
        if (
            not args.export_only
            and not (WORK / (tag + "_seppia-dflash2-7") / "request.json").exists()
        ):
            launch(tag, mode, args.nsys)
        row = measure(tag, mode)
        print(row, flush=True)
        rows.append(row)
    assert len({(r["rounds"], r["text_sha256"]) for r in rows}) == 1
    write("graph-overhead.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--nsys", default="nsys")
    run(p.parse_args())
