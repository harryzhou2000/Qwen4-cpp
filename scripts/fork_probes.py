"""Collect or check the Qwen4 GDN microbenchmark and positive-temperature top-1 probe."""

import argparse
import csv
import re
import statistics
from pathlib import Path

from fork_bursts import SINGLE
from fork_coding import study
from fork_draft_profile import write
from fork_results import DOC, MERGED_GDN, UPSTREAM_GDN, UPSTREAM_WY

GDN = DOC / "fork-4080-gdn.csv"
UPDATED = DOC / "fork-4080-update-gdn.csv"
TOP1 = DOC / "fork-4080-top1.csv"
BUILDS = (("na", 0, UPSTREAM_GDN), ("mg", 0, MERGED_GDN), ("mg", 1, MERGED_GDN))
TIMES = [f"trial_{i + 1}_us" for i in range(6)]


def read(path):
    with path.open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def gdn_report(path, revision):
    fields = [
        "tokens",
        "stages",
        "workspace_bytes",
        "words",
        "diff_sequential",
        "diff_single",
        "relative_state_error",
        *TIMES,
    ]
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("GDN,"):
            data = dict(zip(fields, line.split(",")[1:], strict=True))
            values = [float(data[f]) for f in TIMES]
            yield {
                "revision": revision,
                **data,
                "median_us": str(round(statistics.median(values), 4)),
            }


def check_gdn(rows, revision):
    assert len(rows) == 12
    index = {(int(r["tokens"]), int(r["stages"])): r for r in rows}
    for n in (128, 256, 512, 1024, 2048, 4096):
        for stages in (1, 2):
            r = index[n, stages]
            assert r["revision"] == revision
            assert int(r["words"]) == n * 32 * 128
            assert (int(r["workspace_bytes"]) > 0) == (stages == 2)
            assert 0 <= int(r["diff_sequential"]) <= int(r["words"])
            assert 0 <= int(r["diff_single"]) <= int(r["words"])
            if stages == 1:
                assert int(r["diff_single"]) == 0
            assert 0 <= float(r["relative_state_error"]) < 0.01
            values = [float(r[f]) for f in TIMES]
            assert min(values) > 0
            assert float(r["median_us"]) == round(statistics.median(values), 4)


def top1_report(root):
    for name, enabled, revision in BUILDS:
        for r in read(root / f"top1-{name}-{enabled}.csv"):
            assert int(r["greedy_top1"]) == enabled
            yield {"revision": revision, **r}


def check_top1(rows):
    configs = ((0, 20), (0.8, 1), (1, 20), (0.8, 1), (0, 20))
    assert len(rows) == 30
    binaries = {
        (r["revision"], r["exe_sha256"]) for r in study(SINGLE) if r["test"] == "he"
    }
    for _, enabled, revision in BUILDS:
        for mode in ("dflash2", "none"):
            probes = [
                r
                for r in rows
                if r["revision"] == revision
                and int(r["greedy_top1"]) == enabled
                and r["drafter"] == mode
            ]
            for i, (r, (temp, k)) in enumerate(zip(probes, configs, strict=True)):
                assert (revision, r["exe_sha256"]) in binaries
                assert int(r["step"]) == i and int(r["seed"]) == 42
                assert (float(r["temperature"]), int(r["top_k"])) == (temp, k)
                assert re.fullmatch(r"[0-9a-f]{64}", r["sha256"])
                assert 0 < int(r["tokens"]) <= 64 and r["finish"] in ("stop", "length")
                same = all(r[k] == probes[0][k] for k in ("sha256", "tokens", "finish"))
                assert r["matches_greedy"] == str(same)
                if temp == 0 or (enabled and k == 1):
                    assert same


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--collect", type=Path, help="Directory with the four probe reports"
    )
    mode.add_argument("--check", action="store_true")
    mode.add_argument(
        "--collect-updated",
        type=Path,
        metavar="FILE",
        help="Import the newer pipelined GDN probe",
    )
    args = p.parse_args()
    if args.collect_updated:
        newer = list(gdn_report(args.collect_updated, UPSTREAM_WY))
        check_gdn(newer, UPSTREAM_WY)
        write(UPDATED, newer)
        print(f"Verified {len(newer)} updated GDN timings.")
        return
    if args.collect:
        gdn = list(gdn_report(args.collect / "gdnprobe.out", UPSTREAM_GDN))
        top1 = list(top1_report(args.collect))
    else:
        gdn, top1 = read(GDN), read(TOP1)
    check_gdn(gdn, UPSTREAM_GDN)
    count = len(gdn)
    if args.check:
        updated = read(UPDATED)
        check_gdn(updated, UPSTREAM_WY)
        count += len(updated)
        for old, new in zip(gdn, updated, strict=True):
            fields = ["tokens", "stages", "words", "workspace_bytes"]
            if old["stages"] == "1":
                fields.extend(("diff_sequential", "relative_state_error"))
            assert all(old[k] == new[k] for k in fields)
    check_top1(top1)
    if args.collect:
        write(GDN, gdn)
        write(TOP1, top1)
    print(f"Verified {count} GDN timings and {len(top1)} sampling probes.")


if __name__ == "__main__":
    main()
