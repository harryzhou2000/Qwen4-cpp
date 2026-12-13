"""Collect IQ4 suffix experiments. Live, repeated, replay and HE workers stay separate."""

import argparse
import json
import re

from build_replay import WORK as TAPES
from coding_bench import inputs
from he_collect import tasks
from he_grade import controls
from prefill_bench import WORK
from profile_32k_export import write
from replay_django import SOURCES, benchmark
from seppia_decode import (
    HYBRID,
    PROFILE,
    accuracy,
    django,
    inspect_output,
    matrix,
    speed_rows,
)

REPLAY = TAPES / "hybrid"
KEYS = (
    "grafts",
    "first_hits",
    "wide",
    "proposed",
    "accepted",
    "repairs",
    "retained",
    "wide_ms",
    "repair_ms",
)


def metrics(folder, *, sweep=False):
    log = (folder / "server.log").read_text(errors="replace")
    # The runner appends each server start, including aborted attempts.
    # A completed timing group belongs to the most recent process.
    _, banner, log = log.rpartition("dense=bf16 expert=iq4_xs/q4_k | kv fp8")
    assert banner
    rows = []
    length = r"(?:4096|4053)" if sweep else "4096"
    for line in re.findall(r"\[hybrid\] " + length + r" ([0-9 .]+)", log):
        r = dict(zip(KEYS, line.split(), strict=True))
        assert int(r["first_hits"]) <= int(r["grafts"])
        assert int(r["repairs"]) <= int(r["wide"]) and int(r["accepted"]) <= int(
            r["proposed"]
        )
        rows.append(r)
    direct = re.findall(r"\[direct\] " + length + r" (\d+)", log)
    for r, n in zip(rows, direct or ["0"] * len(rows), strict=True):
        r["direct"] = n
    return rows


def sweep(case, export):
    name = case + "-int8"
    rows = matrix(name, export)
    counters = (
        iter(metrics(WORK / f"matrix-{name}_{PROFILE}", sweep=True))
        if case in HYBRID
        else None
    )
    for row in rows:
        row.update({"history_" + k: "" for k in (*KEYS, "direct")})
        row["tree_nodes"] = 7 if case != "tailfork" else 0
        if counters is not None:
            row.update(method="hybrid", cap=63)
            if row["task"] == "swe":
                row.update({"history_" + k: v for k, v in next(counters).items()})
    assert counters is None or next(counters, None) is None
    return rows


def live():
    rows = list(speed_rows(hybrid_campaign=True))
    copies = []
    for row in rows:
        name = row["case"]
        folder = WORK / f"decoder-{row['tag']}-{name}_{PROFILE}"
        record = json.loads((folder / "results.json").read_bytes())
        cached = re.findall(
            r"\[resident\] (\d+) (\d+)",
            (folder / "server.log").read_text(errors="replace"),
        )
        assert bool(cached) == (name in ("resident-int8", "packed-int8"))
        row.update(
            reasoning_chunks=record["rchunks"],
            answer_chunks=record["chunks"],
            peak_mib=max(
                int(s.split(",")[1])
                for s in (folder / "gpu.csv").read_text().splitlines()
                if s.strip()
            ),
            resident_weights=cached[-1][0] if cached else 0,
            resident_bytes=cached[-1][1] if cached else 0,
        )
        if "copies" in record:
            copies.append(
                {
                    "tag": row["tag"],
                    "case": name,
                    "text_sha256": row["text_sha256"],
                    **record["copies"],
                }
            )
        if name.removesuffix("-int8") in HYBRID:
            (counts,) = metrics(folder)
        else:
            counts = dict.fromkeys((*KEYS, "direct"), "")
        row.update(counts)
    write("hybrid-live.csv", rows)
    if copies:
        write("hybrid-copies.csv", copies)


def replay():
    rows = []
    for file in sorted(REPLAY.glob(f"*-*_{PROFILE}/rows.json")):
        data = json.loads(file.read_bytes())
        if data[0]["engine"] in HYBRID:
            for r, m in zip(data, metrics(file.parent), strict=True):
                r.update(m)
                assert int(r["wide"]) == int(r["lookup_rounds"])
        else:
            for r in data:
                r.update(dict.fromkeys((*KEYS, "direct"), ""))
        rows.extend(data)
    write("hybrid-replay.csv", rows)


def run(args):
    cases = args.cases
    export = args.export_only
    if args.stage in ("live", "pair"):
        if not export:
            data = inputs()
            for suffix, order in (("a", cases), ("b", cases[::-1]))[
                : 2 if args.stage == "pair" else 1
            ]:
                for case in order:
                    django(case + "-int8", data, "hx" + args.tag + suffix)
        live()
    elif args.stage in ("replay", "screen"):
        REPLAY.mkdir(exist_ok=True, parents=True)
        if not export:
            data = inputs()
            seq = (*SOURCES, *reversed(SOURCES)) if args.stage == "replay" else SOURCES
            for case in cases:
                benchmark(case, args.tag, seq, data, REPLAY, seppia_variant=True)
        replay()
    elif args.stage == "he":
        problems = tasks()
        if not export:
            controls(problems)
        write(
            "hybrid-he.csv",
            [r for c in cases for r in accuracy(c + "-int8", problems, export)],
        )
    elif args.stage == "repeat":
        write(
            "hybrid-repetition.csv",
            [inspect_output(c + "-int8", export, True) for c in cases],
        )
    elif args.stage == "matrix":
        write("hybrid-matrix.csv", [r for c in cases for r in sweep(c, export)])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["live", "pair", "replay", "screen", "he", "repeat", "matrix"]
    )
    p.add_argument("cases", nargs="+", choices=["path", "tailfork", *HYBRID])
    p.add_argument("--tag", default="main")
    p.add_argument("--export-only", action="store_true")
    opts = p.parse_args()
    if not opts.tag.isalnum() or opts.tag.lower() == "capture":
        p.error("Use an alphanumeric tag other than the reserved replay tag 'capture'")
    run(opts)
