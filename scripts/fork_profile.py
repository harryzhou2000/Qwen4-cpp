"""Summarize per-node Nsight Systems traces from fork_bench --trace."""

import argparse
import csv
import itertools
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"


def measure(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        (start,) = db.execute(
            "SELECT start FROM NVTX_EVENTS JOIN StringIds ON id=textId WHERE value='decode'"
        ).fetchone()
        kernels = db.execute(
            "SELECT start,end,value,gridY FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "JOIN StringIds ON id=shortName WHERE start>=? ORDER BY start",
            (start,),
        ).fetchall()
        api = db.execute(
            "SELECT start,end,value FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "JOIN StringIds ON id=nameId WHERE end>=? AND (value LIKE '%Synchronize%' "
            "OR value LIKE 'cudaGraphLaunch%') ORDER BY start",
            (start,),
        ).fetchall()
        copies = db.execute(
            "SELECT start,end,bytes,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? ORDER BY start",
            (start,),
        ).fetchall()
    starts = [i for i, k in enumerate(kernels) if k[2] == "selector_walk_kernel"]
    total = Counter()
    n = 0
    for i, j in itertools.pairwise(starts[2:]):
        seq = kernels[i + 1 : j + 1]
        if any(k[2] in ("save_delta_kernel", "hybrid_q6_head_kernel") for k in seq):
            continue
        by_name = {k[2]: k for k in seq}
        select = by_name.get("argmax_fast_kernel")
        if not select or select[3] != 8 or "commit_tree_kernel" not in by_name:
            continue
        if sum(k[2] == "argmax_fast_kernel" for k in seq) != 1:
            continue
        if sum(k[2] == "hc_post_combine_vec8_kernel" for k in seq) != 80:
            continue
        left, right = kernels[i][1], kernels[j][1]
        after = by_name["rollback_recurrent_batched_kernel"]
        finish = by_name["commit_tree_kernel"]
        total["period_us"] += right - left
        total["selector_to_target_us"] += seq[0][0] - left
        total["target_through_argmax_us"] += select[1] - seq[0][0]
        total["argmax_to_repair_us"] += after[0] - select[1]
        total["repair_us"] += finish[1] - after[0]
        total["to_next_selector_us"] += right - finish[1]
        for name, key in [
            ("decide_tree_kernel", "decision_us"),
            ("gather_tree_ple_kernel", "ple_us"),
            ("gemv_mma_q6k_cpasync_kernel", "head_us"),
            ("argmax_fast_kernel", "argmax_us"),
        ]:
            total[key] += sum(e - s for s, e, k, _ in seq if k == name)
        calls = [(s, e, k) for s, e, k in api if left <= s < right]
        for name, key in [
            ("cudaStreamSynchronize", "stream_sync"),
            ("cudaEventSynchronize", "event_sync"),
            ("cudaGraphLaunch", "graphs"),
        ]:
            total[key] += sum(k.startswith(name) for _, _, k in calls)
        total["launch_api_us"] += sum(
            e - s for s, e, k in calls if k.startswith("cudaGraphLaunch")
        )
        total["h2d_bytes"] += sum(
            b for s, _, b, k in copies if left <= s < right and k == 1
        )
        total["d2h_bytes"] += sum(
            b for s, _, b, k in copies if left <= s < right and k == 2
        )
        n += 1
    if n < 10:
        raise ValueError((path, n))
    return dict(
        tag=path.stem,
        rounds=n,
        **{
            k: round(v / n / (1000 if k.endswith("_us") else 1), 4)
            for k, v in total.items()
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=DOC / "fork-profile.csv")
    args = p.parse_args()
    rows = [measure(x) for x in args.trace]
    with args.out.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
