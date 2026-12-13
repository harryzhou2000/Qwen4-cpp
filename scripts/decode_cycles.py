"""Export complete target-selection intervals from the existing Django traces."""

import argparse
import json
import sqlite3
from contextlib import closing
from itertools import pairwise
from statistics import mean, median

from profile_32k_export import WORK, timing, write

BASE = WORK.parent / "prefill"
TAGS = ("qldsm", "stailfork", "stree", "streecost")


def union(intervals):
    """Nanoseconds covered by at least one interval, counting overlap once."""
    busy = right = 0
    for a, b in sorted(intervals):
        busy += max(0, b - max(a, right))
        right = max(right, b)
    return busy


def extract(tag):
    qwen = tag == "qldsm"
    if qwen:
        (folder,) = BASE.glob("tileTrace-32-*-ldsm_qwen4_fast-hybrid-7")
        (r,) = json.loads((folder / "results.json").read_bytes())
        assert (r["prompt"], r["cached"], r["tokens"]) == (40995, 32768, 128)
        dbfile = BASE / "qldsm.sqlite"
        target, selector = "k_logits_topk64_stage2", "k_df_selector_tree_iq"
    else:
        info = timing(tag)
        assert info["traced"] and info["output"] == 128 and info["cached"] == 32790
        dbfile = WORK / (tag + ".sqlite")
        target, selector = "argmax_fast_kernel", "selector_walk_kernel"
    with closing(sqlite3.connect(dbfile.as_uri() + "?mode=ro", uri=True)) as db:
        marks = dict(
            db.execute(
                "SELECT value,start FROM NVTX_EVENTS JOIN StringIds ON id=textId"
            )
        )
        bounds = (marks["request32"], marks["end32"])

        def collect(table, join):
            return list(
                db.execute(
                    "SELECT start,end,"
                    + ("value" if join else "0")
                    + " FROM CUPTI_ACTIVITY_KIND_"
                    + table
                    + (" JOIN StringIds ON id=" + join if join else "")
                    + " WHERE start>=? AND start<? ORDER BY start",
                    bounds,
                )
            )

        kernels = collect("KERNEL", "shortName")
        runtime = collect("RUNTIME", "nameId")
        transfers = collect("MEMCPY", "")
        if db.execute(
            "SELECT count(*) FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMSET'"
        ).fetchone()[0]:
            transfers += collect("MEMSET", "")

    indices = [i for i, k in enumerate(kernels) if k[2] == target]
    assert len(indices) > 2
    if qwen:
        assert abs(127 / (len(indices) - 1) - r["timings"]["spec_avg_accept"]) < 0.01
    else:
        assert len(indices) == 1 + sum(name == selector for _, _, name in kernels)

    for i, (prev, end) in enumerate(pairwise(indices)):
        lo, hi = kernels[prev][1], kernels[end][1]

        def clip(events, lo=lo, hi=hi):
            return [(max(a, lo), min(b, hi)) for a, b, _ in events if b > lo and a < hi]

        # Include work crossing a target boundary, even on a second stream.
        gpu = clip(kernels)
        dma = clip(transfers)
        api = [(a, b, n) for a, b, n in runtime if b > lo and a < hi]
        sync = clip(
            [
                e
                for e in api
                if e[2].startswith(
                    (
                        "cudaStreamSynchronize",
                        "cudaEventSynchronize",
                        "cudaDeviceSynchronize",
                    )
                )
            ]
        )
        inst = clip([e for e in api if e[2].startswith("cudaGraphInstantiate")])
        launch = clip([e for e in api if e[2].startswith("cudaGraphLaunch")])
        (sel,) = [j for j in range(prev + 1, end) if kernels[j][2] == selector]
        start = kernels[sel + 1][0]
        assert lo < start < hi
        verify = union(clip(kernels, start, hi))
        busy = union(gpu)
        active = union(gpu + dma)
        sync_busy = union(sync) + active - union(sync + gpu + dma)
        assert 0 <= verify <= busy <= active <= hi - lo and 0 <= sync_busy <= union(
            sync
        )
        yield {
            "tag": tag,
            "round": i,
            "kernels": end - prev,
            "graphs": sum(
                n.startswith("cudaGraphLaunch") and a >= lo for a, _, n in api
            ),
            "capture": int(bool(inst)),
            "cycle_us": (hi - lo) / 1000,
            "before_verify_us": (start - lo) / 1000,
            "verify_us": (hi - start) / 1000,
            "verify_kernel_us": verify / 1000,
            "other_kernel_us": (busy - verify) / 1000,
            "transfer_only_us": (active - busy) / 1000,
            "gap_us": (hi - lo - active) / 1000,
            "sync_us": union(sync) / 1000,
            "sync_gpu_active_us": sync_busy / 1000,
            "launch_us": union(launch) / 1000,
            "launch_gap_us": (union(launch + gpu + dma) - active) / 1000,
            "instantiate_us": union(inst) / 1000,
        }


def summarize(rows):
    for tag in sorted({r["tag"] for r in rows}):
        all_rows = [r for r in rows if r["tag"] == tag]
        assert [int(r["round"]) for r in all_rows] == list(range(len(all_rows)))
        for r in all_rows:
            vals = {k: float(v) for k, v in r.items() if k.endswith("_us")}
            assert (
                min(vals.values()) >= 0
                and vals["sync_gpu_active_us"] <= vals["sync_us"]
            )
            assert (
                abs(vals["cycle_us"] - vals["before_verify_us"] - vals["verify_us"])
                < 0.002
            )
            assert (
                abs(
                    vals["cycle_us"]
                    - sum(
                        vals[k]
                        for k in (
                            "other_kernel_us",
                            "verify_kernel_us",
                            "transfer_only_us",
                            "gap_us",
                        )
                    )
                )
                < 0.002
            )
        warm = [r for r in all_rows[1:] if int(r["capture"]) == 0]
        print(
            tag,
            len(warm),
            "of",
            len(all_rows),
            "warm cycles, median us",
            median(float(r["cycle_us"]) for r in warm),
            {
                k: round(mean(float(r[k]) for r in warm), 2)
                for k in warm[0]
                if k.endswith("_us") or k in ("kernels", "graphs")
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--path-order", action="store_true")
    args = p.parse_args()
    tags = (*TAGS, "spath") if args.path_order else TAGS
    data = [row for tag in tags for row in extract(tag)]
    summarize(data)
    write("decode-cycles.csv", data)
