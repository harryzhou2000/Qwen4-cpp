"""Measure concurrent staging and expert GEMMs from a single-GPU Nsight Systems export."""

import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path


def union(intervals):
    """Coalesce intervals, so concurrent kernels on several streams only count once."""
    merged = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("Negative kernel duration")
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def intersection_ns(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        left, right = a[i], b[j]
        total += max(0, min(left[1], right[1]) - max(left[0], right[0]))
        if left[1] <= right[1]:
            i += 1
        else:
            j += 1
    return total


def summarize(records):
    fills, gemms = [], []
    streams = {"fill": set(), "gemm": set()}
    devices, counts = set(), Counter()
    for start, end, name, stream, device in records:
        if name == "stage_fill_kernel":
            fills.append((start, end))
            streams["fill"].add(stream)
        elif name.startswith("wgemm_"):
            gemms.append((start, end))
            streams["gemm"].add(stream)
        else:
            continue
        devices.add(device)
        counts[name] += 1
    if len(devices) != 1 or not fills or not gemms:
        raise ValueError("Expected stage_fill_kernel and wgemm_* on one GPU")
    a, b = union(fills), union(gemms)
    fill = sum(y - x for x, y in a)
    gemm = sum(y - x for x, y in b)
    both = intersection_ns(a, b)
    if not fill or not gemm or both > min(fill, gemm):
        raise ValueError("Invalid kernel time totals")
    return {
        "kernels": dict(sorted(counts.items())),
        "fill_streams": len(streams["fill"]),
        "gemm_streams": len(streams["gemm"]),
        "shared_streams": len(streams["fill"] & streams["gemm"]),
        "fill_ns": fill,
        "gemm_ns": gemm,
        "overlap_ns": both,
        "pct_of_fill": round(100 * both / fill, 3),
        "pct_of_gemm": round(100 * both / gemm, 3),
    }


def analyze(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return summarize(
            db.execute(
                """SELECT k.start, k.end, n.value, k.streamId, k.deviceId
               FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
               JOIN StringIds AS n ON k.shortName = n.id
               WHERE n.value = 'stage_fill_kernel' OR n.value GLOB 'wgemm_*'"""
            )
        )
    finally:
        db.close()


def recorded_run(path):
    """Extract only PLE placement and request counters from Nsight's captured streams."""
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        streams = db.execute(
            """SELECT s.value FROM ProcessStreams AS p
               JOIN StringIds AS s ON p.contentId = s.id"""
        )
        lines = [line for (data,) in streams for line in data.splitlines()]
    finally:
        db.close()
    placement = [
        m[1] for line in lines if (m := re.search(r"qwen4: PLE io=(.+)", line))
    ]
    counters = [line for line in lines if line.startswith("[seppia:perf] ")]
    if len(placement) != 1 or not counters:
        raise ValueError(
            "Expected one Qwen4 placement and at least one performance record"
        )
    return {"ple": placement[0], "requests": counters}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument(
        "--request-log",
        action="store_true",
        help="Show the PLE mode and seppia:perf rows",
    )
    args = parser.parse_args()
    result = recorded_run(args.sqlite) if args.request_log else analyze(args.sqlite)
    print(json.dumps(result, indent=2))
