"""Extract the packed 512-row prefill comparisons in Seppia's nn_moe_prefill test."""

import argparse
import csv
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from statistics import median


def intervals(path):
    """Measure first router launch to final combine, including stream waits."""
    sql = """
        SELECT k.start, k.end, k.streamId, s.value
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
        WHERE k.graphId IS NULL
        AND s.value IN ('topk_generic_kernel', 'stage_fill_kernel', 'combine_vec_top8_kernel')
        ORDER BY k.start
    """
    start = None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for a, b, stream, name in db.execute(sql):
            if name == "topk_generic_kernel":
                assert start is None
                start, primary, fills = a, stream, set()
            elif name == "stage_fill_kernel":
                assert start is not None
                fills.add(stream)
            else:
                assert start is not None and stream == primary and len(fills) <= 1
                mode = "resident"
                if fills:
                    mode = "serial" if primary in fills else "pipe"
                yield mode, (b - start) / 1e6
                start = None
    assert start is None


def packed(path):
    # Each shape has eight route patterns. Each pattern runs one resident check
    # and three repetitions of each schedule. The query excludes graph launches.
    spans = list(intervals(path))
    assert len(spans) == 2 * 8 * 7
    it = iter(spans)
    for layout in ("row_major", "packed"):
        for route in ("64", "65", "95", "96", "97", "129", "256", "192_misses"):
            if next(it)[0] != "resident":
                raise ValueError("Unexpected order in the resident control")
            times = {}
            for mode in ("serial", "pipe"):
                times[mode] = []
                for _ in range(3):
                    actual, ms = next(it)
                    assert actual == mode
                    times[mode].append(ms)
            if layout == "packed":
                a, b = times.values()
                yield [route, *a, *b, round(100 * (median(b) / median(a) - 1), 2)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Nsight Systems SQLite export")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["active_experts"]
        + [f"{mode}_{i}_ms" for mode in ("serial", "pipe") for i in range(1, 4)]
        + ["median_time_delta_pct"]
    )
    writer.writerows(packed(args.trace))
