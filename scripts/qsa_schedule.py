"""Summarize NVTX-delimited Seppia serial and shared-expert stream captures."""

import csv
import sqlite3
from collections import Counter

from profile_32k_export import WORK, timing, write


def compute():
    # --tail-profile runs the accepted prefix, old behaviour and repair.
    # In each path the kernel appends the seed, proposal and continuation.
    # With four matching launches skipped, IDs 0 and 3 are the two width-8 calls.
    path = WORK.parent / "prefill/qsa-ncu.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert {r["ID"] for r in rows} == {"0", "1", "2", "3"}
    for idx, saved in (("0", 0), ("3", 1)):
        metrics = {r["Metric Name"]: r for r in rows if r["ID"] == idx}
        dur = metrics["Duration"]
        assert "gqa_pack_and_index_append_kernel" in dur["Kernel Name"]
        assert dur["CC"] == "8.9" and dur["Metric Unit"] == "us"
        yield {
            "offset": 2,
            "width": 8,
            "keep": 3,
            "snapshots": saved,
            "duration_us": dur["Metric Value"],
            "blocks": metrics["Grid Size"]["Metric Value"],
            "threads": metrics["Block Size"]["Metric Value"],
            "registers": metrics["Registers Per Thread"]["Metric Value"],
            "spill_requests": metrics["Local Memory Spilling Requests"]["Metric Value"],
        }


def trace(tag, *, detail=False):
    info = timing(tag)
    assert info["traced"] and info["cached"] == 32790
    db = sqlite3.connect((WORK / (tag + ".sqlite")).as_uri() + "?mode=ro", uri=True)
    marks = dict(
        db.execute("SELECT value,start FROM NVTX_EVENTS JOIN StringIds ON id=textId")
    )
    gpu = list(
        db.execute(
            "SELECT value,start,end,gridZ,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "JOIN StringIds ON id=shortName WHERE start>=? AND start<? ORDER BY start",
            (marks["request32"], marks["end32"]),
        )
    )
    first = next(i for i, r in enumerate(gpu) if r[0] == "argmax_fast_kernel")
    begin = gpu[first][2]
    gpu = gpu[first + 1 :]
    runtime = [
        {"build": info["build"], "api": name, "count": n, "ms": round(ns / 1e6, 6)}
        for name, n, ns in db.execute(
            "SELECT value,count(*),sum(end-start) FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "JOIN StringIds ON id=nameId WHERE start>=? AND start<? GROUP BY value ORDER BY 3 DESC",
            (begin, marks["end32"]),
        )
    ]
    db.close()
    selectors = [i + 1 for i, r in enumerate(gpu) if r[0] == "selector_walk_kernel"]
    ends = [i + 1 for i, r in enumerate(gpu) if r[0] == "argmax_fast_kernel"]
    assert len(selectors) == len(ends) and len(ends) > 0
    verification = []
    counts = Counter()
    for i, (a, b) in enumerate(zip(selectors, ends, strict=True)):
        assert a < b and (not i or ends[i - 1] < a)
        work = gpu[a:b]
        (width,) = {
            z for name, _, _, z, _ in work if name == "gqa_decode_tc_split_kernel"
        }
        counts[width] += 1
        sums = Counter()
        right = work[0][1]
        union = 0
        for name, start, end, _, stream in work:
            union += max(0, end - max(start, right))
            right = max(end, right)
            sums[name] += end - start
        total = sums.total()
        span = right - work[0][1]
        assert 0 < union <= span and total >= union
        assert sum(r[0] == "gqa_pack_and_index_append_kernel" for r in work) == 10
        verification.append(
            {
                "build": info["build"],
                "index": i,
                "width": width,
                "first": int(counts[width] == 1),
                "kernels": len(work),
                "streams": len({r[4] for r in work}),
                "span_us": round(span / 1000, 3),
                "kernel_us": round(total / 1000, 3),
                "overlap_us": round((total - union) / 1000, 3),
                "idle_us": round((span - union) / 1000, 3),
                "append_us": round(sums["gqa_pack_and_index_append_kernel"] / 1000, 3),
                "routed_us": round(
                    sum(
                        t
                        for k, t in sums.items()
                        if k.startswith(("moe_up_", "moe_down_"))
                    )
                    / 1000,
                    3,
                ),
            }
        )
        if detail:
            after = gpu[
                b : selectors[i + 1] - 1 if i + 1 < len(selectors) else len(gpu)
            ]

            def us(prefix, work=work):
                return round(
                    sum(
                        end - start
                        for name, start, end, _, _ in work
                        if name.startswith(prefix)
                    )
                    / 1000,
                    3,
                )

            verification[-1].update(
                selector_us=round((gpu[a - 1][2] - gpu[a - 1][1]) / 1000, 3),
                commit_us=us("commit_tree_kernel", after),
                rollback_us=us("rollback_recurrent_batched_kernel", after),
                gdn_us=us("recurrent_step_norm_gated_128_q8_kernel"),
                score_us=us("qsa_score_blocks"),
                attention_us=us("gqa_decode_tc_split_kernel"),
                gemv_us=us("gemv_"),
            )
    return verification, runtime


if __name__ == "__main__":
    write("qsa-ncu.csv", list(compute()))
    data = [trace("s" + name) for name in ("tailcurve", "tailfork")]
    write("qsa-schedule.csv", [r for group, _ in data for r in group])
    write("qsa-runtime.csv", [r for _, group in data for r in group])
