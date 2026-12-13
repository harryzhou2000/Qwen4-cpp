"""Sample the beginning of an exact full-length replay with Nsight Systems."""

import argparse
import itertools
import sqlite3
import subprocess
import sys
import threading
from collections import Counter
from contextlib import closing

import replay_django
from branch_match import trial
from coding_bench import inputs
from decode_cycles import union
from profile_32k_export import WORK, write


def capture(case, tag):
    import nvtx

    stream = replay_django.stream

    def measured(*args, **kwargs):
        if args[3] == 4096:

            def first():
                nvtx.mark("decode")
                threading.Timer(1.25, lambda: nvtx.end_range(handle)).start()

            handle = nvtx.start_range("branchmatch")
            kwargs["on_first"] = first
        return stream(*args, **kwargs)

    replay_django.stream = measured
    trial(case, tag, 1, inputs())


def export(case, tag):
    trial(case, tag, 1, None)
    file = WORK / (tag + ".sqlite")
    with closing(sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)) as db:
        marks = dict(
            db.execute(
                "select value,start from NVTX_EVENTS join StringIds on id=textId"
            )
        )
        ks = db.execute(
            "select start,end,value from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on id=shortName where start>=? order by start",
            (marks["decode"],),
        ).fetchall()
    selector = "k_df_selector_tree_iq" if case == "hybrid" else "selector_walk_kernel"
    indices = [i for i, k in enumerate(ks) if k[2] == selector]
    groups = Counter()
    samples = []
    # Skip the first two selector intervals, including any cold graph launch.
    for i, j in itertools.pairwise(indices[2:]):
        seq = ks[i + 1 : j + 1]
        if any(k[2] in ("save_delta_kernel", "hybrid_q6_head_kernel") for k in seq):
            continue
        if (
            sum(
                k[2]
                == (
                    "k_logits_topk64_stage2"
                    if case == "hybrid"
                    else "argmax_fast_kernel"
                )
                for k in seq
            )
            != 1
        ):
            continue
        busy = union((s, e) for s, e, _ in seq)
        samples.append((ks[j][1] - ks[i][1], busy))
        for s, e, name in seq:
            groups[name] += e - s
    assert len(samples) >= 10, (marks, len(indices), len(samples))
    n = len(samples)
    print(
        case,
        n,
        "cycles us / kernel us",
        *[round(sum(v) / (1000 * n), 2) for v in zip(*samples)],
        flush=True,
    )
    rows = [
        {"case": case, "kernel": k, "cycles": n, "mean_us": round(t / (1000 * n), 4)}
        for k, t in groups.most_common()
    ]
    print([(r["kernel"], r["mean_us"]) for r in rows[:15]], flush=True)
    period, active = (round(sum(v) / (1000 * n), 4) for v in zip(*samples))
    return {"case": case, "cycles": n, "period_us": period, "active_us": active}, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", nargs="+")
    p.add_argument("--nsys", default="nsys")
    p.add_argument("--prefix", default="bmtrace")
    p.add_argument("--child", action="store_true")
    p.add_argument("--export-only", action="store_true")
    p.add_argument(
        "--publish-counters",
        action="store_true",
        help="Write all requested cases together to the benchmark directory",
    )
    opts = p.parse_args()
    if not opts.prefix.startswith("bmtrace") or not opts.prefix.isalnum():
        p.error("Use an alphanumeric profiling prefix starting with bmtrace")
    if any(not name.isalnum() for name in opts.cases):
        p.error("Use alphanumeric worker names")
    totals, kernels = [], []
    for case in opts.cases:
        tag = opts.prefix + case
        if opts.child:
            capture(case, tag)
            continue
        if not opts.export_only:
            subprocess.run(
                [
                    opts.nsys,
                    "profile",
                    "--trace=cuda,nvtx",
                    "--sample=none",
                    "--cpuctxsw=none",
                    "--cuda-graph-trace=node",
                    "--capture-range=nvtx",
                    "--nvtx-capture=branchmatch@*",
                    "--capture-range-end=stop",
                    "--export=sqlite",
                    "--output=" + str(WORK / tag),
                    sys.executable,
                    "-X",
                    "utf8",
                    __file__,
                    case,
                    "--prefix",
                    opts.prefix,
                    "--child",
                ],
                check=True,
            )
        total, rows = export(case, tag)
        totals.append(total)
        kernels.extend(rows)
    if opts.publish_counters and not opts.child:
        assert {"hybrid", "lattice"} <= set(opts.cases)
        write("branch-match-profile.csv", totals)
        write("branch-match-kernels.csv", kernels)
