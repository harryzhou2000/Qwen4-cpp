"""Summarize a Seppia CUDA graph trace without including paths or prompts."""

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

REMAP = "remap_kernel"
FILL = "fill_kernel"
UP = "moe_up_s8tc_persistent_kernel"
DOWN = "moe_down_s8tc_persistent_kernel"


def trace(path):
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return graph_stats(con)
    finally:
        con.close()


def graph_stats(con):
    visits = defaultdict(list)
    launches = defaultdict(list)
    tids = Counter()
    for corr, start, end, stream, name in con.execute(
        """SELECT k.correlationId,k.start,k.end,k.streamId,s.value
           FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
           WHERE k.graphId > 0 ORDER BY k.start"""
    ):
        launches[corr].append((start, end))
        if name in (REMAP, FILL, UP, DOWN):
            visits[corr].append((name, start, end, stream))
            tids[name] += end - start

    apis = list(
        con.execute(
            """SELECT r.start,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
           JOIN StringIds s ON s.id=r.nameId
           WHERE s.value LIKE 'cudaGraphLaunch%' OR s.value LIKE 'cudaGraphInstantiate%'
           OR s.value LIKE 'cudaDeviceSynchronize%'"""
        )
    )
    if not visits:
        raise ValueError(
            "Missing remap and fused S8TC nodes. Use --cuda-graph-trace=node."
        )
    durations, overlap, windows, fill_counts = [], [], [], set()
    gaps = defaultdict(list)
    for corr, nodes in visits.items():
        windows.append(
            (min(p[0] for p in launches[corr]), max(p[1] for p in launches[corr]))
        )
        groups = []
        for node in nodes:
            if node[0] == REMAP:
                groups.append([])
            if not groups:
                raise ValueError(f"Unexpected pre-remap consumer in {corr}")
            groups[-1].append(node)
        if len(groups) != 40:
            raise ValueError(f"Expected 40 layers in replay {corr}")
        for group in groups:
            fills = [n for n in group if n[0] == FILL]
            fill_counts.add(len(fills))
            if len(fills) not in (1, 2) or Counter(n[0] for n in group) != Counter(
                {REMAP: 1, FILL: len(fills), UP: 1, DOWN: 1}
            ):
                raise ValueError(f"Unexpected kernel roster for {corr}")
            up = next(n for n in group if n[0] == UP)
            down = next(n for n in group if n[0] == DOWN)
            if not group[0][1] < fills[0][1] <= up[1] < down[1]:
                raise ValueError("Unexpected launch order")
            # Timestamps can overlap slightly even for consecutive same-stream kernels.
            gaps["remap_to_fill"].append(fills[0][1] - group[0][2])
            gaps["fill_to_up"].append(up[1] - fills[0][2])
            if len(fills) == 2:
                gaps["between_fills"].append(fills[1][1] - fills[0][2])
                overlap.append(
                    max(0, min(fills[1][2], up[2]) - max(fills[1][1], up[1]))
                )
            gaps["last_producer_to_down"].append(down[1] - max(up[2], fills[-1][2]))
            durations.append(down[2] - group[0][1])
    if len(fill_counts) != 1:
        raise ValueError("Mixed schedules need a separate analysis")
    return {
        "replays": len(visits),
        "layer_visits": len(durations),
        "fills_per_visit": fill_counts.pop(),
        "remap_to_down_ms": round(sum(durations) / 1e6, 6),
        "replay_span_ms": round(sum(end - start for start, end in windows) / 1e6, 6),
        "intersecting_visits": sum(x > 0 for x in overlap),
        "fill_up_intersection_ms": round(sum(overlap) / 1e6, 6),
        "timestamp_gaps": {
            k: {"min_ns": min(v), "negative": sum(n < 0 for n in v)}
            for k, v in gaps.items()
        },
        "kernel_sum_ms": {k: round(v / 1e6, 6) for k, v in tids.items()},
        "apis_whole_trace": dict(Counter(name.split("_v")[0] for _, name in apis)),
        "sync_or_instantiation_in_replay": sum(
            any(start <= t < end for start, end in windows)
            for t, n in apis
            if not n.startswith("cudaGraphLaunch")
        ),
    }


def counters(path):
    lines = [
        s
        for s in path.read_text(encoding="utf8", errors="replace").splitlines()
        if s.startswith('"')
    ]
    by_kernel = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(lines):
        name = next(n for n in (FILL, UP, DOWN) if n in r["Kernel Name"])
        by_kernel[name][r["Metric Name"]].append(
            float(r["Metric Value"].replace(",", ""))
        )
    if set(by_kernel) != {FILL, UP, DOWN}:
        raise ValueError("Missing profiled kernel group")
    return {
        k: {
            metric: {"n": len(values), "mean": round(fmean(values), 4)}
            for metric, values in series.items()
        }
        for k, series in by_kernel.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sqlite", type=Path)
    p.add_argument("--ncu", type=Path)
    args = p.parse_args()
    result = {"nsys": trace(args.sqlite)}
    if args.ncu:
        result["ncu"] = counters(args.ncu)
    print(json.dumps(result, indent=2))
