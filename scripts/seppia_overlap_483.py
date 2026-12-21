"""Recalculate matched live decode and numerical checks on Seppia #483."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding/offload"
ARMS = ("stock", "split")


def check(value, name):
    if not value:
        raise ValueError(f"Comparison failed in {name}")


def load():
    d = json.loads((ROOT / "decode-fill-483.json").read_bytes())
    perfs = (ROOT / "decode-fill-483-perf.txt").read_bytes()
    check(hashlib.sha256(perfs).hexdigest() == d["perf_sha256"], "event checksum")
    he = (ROOT / "decode-fill-humaneval.csv").read_bytes()
    check(
        hashlib.sha256(he).hexdigest() == d["humaneval"]["shared_csv_sha256"],
        "case checksum",
    )
    tasks = list(csv.DictReader(he.decode().splitlines()))
    check([int(t["task"]) for t in tasks] == list(range(164)), "task IDs")
    for arm in ARMS:
        check(
            sum(t["grade"] == "pass" for t in tasks) == d["humaneval"][arm] == 150, arm
        )
        check(d["humaneval"][arm + "_pinned"] == 150, arm)
        times = d["humaneval"][arm + "_pinned_seconds"]
        check(len(times) == 164 and min(times) > 0, arm)
        times = d["humaneval"][arm + "_seconds"]
        check(len(times) == 164 and min(times) > 0, arm)
        for name, r in d["checks"][arm].items():
            check(
                r == d["checks"]["stock"][name] and r["passed"] == (name != "fp8"), name
            )
            check(r["shapes"]["m1"]["max_abs_diff"] == 0, name)
            check(
                all(t["top1_matches"] == t["stages"] for t in r["shapes"].values()),
                name,
            )
    for dev in ("rtx4080", "a100"):
        result = d["integrated_l0"][dev]
        check(
            result["fast"] == "passed"
            and not any(
                result[k]
                for k in ("memcheck_errors", "synccheck_errors", "racecheck_hazards")
            ),
            dev,
        )
    check(d["integrated_l0"]["a100"]["full"] == "passed", "cache L0")
    check(
        set(d["checks"]["stock"])
        == set(d["checks"]["split"])
        == {"fp8", "seal4", "windows-fp8", "windows-seal4"},
        "validation coverage",
    )
    logs = defaultdict(list)
    for line in perfs.decode().splitlines():
        name, rest = line.split(" ", 1)
        label, num = name.rsplit("/", 1)
        check(
            int(num) == len(logs[label]) + 1 and rest.startswith("[seppia:perf] "), name
        )
        logs[label].append(dict(re.findall(r"(\w+)=(\S+)", rest)))
    src = (
        (Path(__file__).parent / "seppia_overlap_live.py")
        .read_text(encoding="utf8")
        .encode()
    )
    check(hashlib.sha256(src).hexdigest() == d["live_script_sha256"], "probe hash")
    for key, flags in d["flags_by_placement"].items():
        cap, mode = key.split("-")
        for flag, value in [
            ("--ple-io", mode),
            ("--vram-budget", cap),
            ("--draft-tokens", "7"),
            ("--ctx", "81920"),
            ("--max-batch", "1"),
            ("--quant", "dense=bf16,kv=fp8,draft=int8"),
        ]:
            check(flags[flags.index(flag) + 1] == value, key)
    pairs = {}
    for r in d["live"]:
        key = r["id"]
        rec = logs.pop(key)
        check(
            len(rec) == 2 and r["prime"]["cached"] == 0 and r["prime"]["tokens"] == 1,
            key,
        )
        check(r["cached"] == r["prime"]["prompt"] == 1024 * r["depth"] + 22, key)
        check(r["prompt"] - r["cached"] == 8205 == int(rec[1]["prefilled"]), key)
        check(
            int(rec[1]["reused"]) == r["cached"]
            and int(rec[1]["generated"]) == r["tokens"],
            key,
        )
        check(
            math.isclose(r["tps"], (r["tokens"] - 1) / (r["elapsed"] - r["ttft"])), key
        )
        check(
            r["sampling"]["temperature"] == int(r["run"].startswith("t"))
            and r["sampling"]["seed"] == 42,
            key,
        )
        check(
            r["plan"]["slots"] == 1
            and r["plan"]["block"] == 8
            and r["plan"]["draft_ctx"] == "int8",
            key,
        )
        if r["placement_mib"] < 27648:
            check(
                r["plan"]["loaded"] == {10752: 96, 14848: 156}[r["placement_mib"]], key
            )
        check(r["ple_io"] == ("ram" if r["run"].startswith("u") else "mmap"), key)
        coord = (r["placement_mib"], r["depth"], r["run"], r["arm"])
        check(
            coord not in pairs and re.fullmatch("[0-9a-f]{64}", r["output_sha256"]), key
        )
        pairs[coord] = r
    check(not logs and len(pairs) == 48, "matrix")
    return pairs


def tables(pairs):
    lines = [
        "| Budget MiB | Cached | Main tok/s | Split tok/s | Decode change | Main TTFT s | Split TTFT s |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for budget in (10752, 14848, 27648):
        for depth in (32, 64):
            blocks = ("g4", "g5") if budget == 27648 else ("g3", "g4", "g5")
            groups = [[pairs[(budget, depth, b, a)] for b in blocks] for a in ARMS]
            for x, y in zip(*groups, strict=True):
                check(
                    x["tokens"] == y["tokens"] == 4096
                    and x["finish"] == y["finish"] == "length",
                    x["id"],
                )
                check(
                    all(
                        x[k] == y[k]
                        for k in (
                            "output_sha256",
                            "repetition",
                            "spec_rounds",
                            "accepted",
                        )
                    ),
                    x["id"],
                )
                check(
                    x["repetition"]["longest_nonoverlap"] == {32: 705, 64: 599}[depth],
                    depth,
                )
            a, b = [median(r["tps"] for r in g) for g in groups]
            ta, tb = [median(r["ttft"] for r in g) for g in groups]
            pct = (b / a - 1) * 100
            lines.append(
                f"| {budget:,} | {depth}K | {a:.2f} | {b:.2f} | {pct:+.2f}% | {ta:.3f} | {tb:.3f} |"
            )
    for depth in (32, 64):
        groups = [[pairs[(10752, depth, b, a)] for b in ("u1", "u2")] for a in ARMS]
        for x, y in zip(*groups, strict=True):
            check(
                x["tokens"] == y["tokens"] == 4096
                and x["output_sha256"] == y["output_sha256"],
                x["id"],
            )
            check(
                x["spec_rounds"] == y["spec_rounds"] and x["accepted"] == y["accepted"],
                x["id"],
            )
        a, b = [median(r["tps"] for r in g) for g in groups]
        ta, tb = [median(r["ttft"] for r in g) for g in groups]
        lines.append(
            f"| 10,752 pinned | {depth}K | {a:.2f} | {b:.2f} | {(b / a - 1) * 100:+.2f}% | {ta:.3f} | {tb:.3f} |"
        )
    lines.extend(
        [
            "",
            "| Temperature 1, 10,752 MiB | Run | Main tokens | Split tokens | Same output hash |",
            "|---|---|---:|---:|---|",
        ]
    )
    for depth in (32, 64):
        for b in ("t6", "t7"):
            x, y = [pairs[(10752, depth, b, a)] for a in ARMS]
            same = "Yes" if x["output_sha256"] == y["output_sha256"] else "No"
            lines.append(
                f"| {depth}K | {b} | {x['tokens']:,} | {y['tokens']:,} | {same} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    body = tables(load())
    if parser.parse_args().check:
        check(
            (ROOT / "decode-fill-483.md").read_text(encoding="utf8").count(body) == 1,
            "published tables",
        )
    else:
        print(body)
