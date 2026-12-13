"""Extract counts and times from the local 4080 Seppia measurements."""

import re
import sqlite3
from collections import Counter, defaultdict
from statistics import median

from prefill_bench import WORK
from profile_32k_export import WORK as NSYS
from profile_32k_export import write


def clocks():
    for path in sorted(WORK.glob("decoder-trace-*/server.log")):
        case = path.parent.name.split("_")[0].split("-", 2)[2]
        log = path.read_text(errors="replace").split("prompt=40995\n")
        assert len(log) == 2
        rows = defaultdict(list)
        for m, advance, draft, verify in re.findall(
            r"^\[width\] (\d+) (\d+) ([\d.]+) ([\d.]+)$", log[-1], re.MULTILINE
        ):
            assert 1 <= int(advance) <= int(m) <= 8
            rows[int(m)].append((int(advance), float(draft), float(verify)))
        assert sum(a for group in rows.values() for a, _, _ in group) == 4095
        for m, group in sorted(rows.items()):
            warm = group[1:]
            yield {
                "case": case,
                "width": m,
                "rounds": len(group),
                "advance": sum(a for a, _, _ in group),
                "full": sum(a == m for a, _, _ in group),
                "draft_us": round(median(d for _, d, _ in warm), 2),
                "verify_us": round(median(v for _, _, v in warm), 2),
                "round_us": round(median(d + v for _, d, v in warm), 2),
            }


def traces():
    db = sqlite3.connect((NSYS / "s2.sqlite").as_uri() + "?mode=ro", uri=True)
    marks = dict(
        db.execute("SELECT value,start FROM NVTX_EVENTS JOIN StringIds ON id=textId")
    )
    (cut,) = db.execute(
        "SELECT min(end) FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON id=shortName "
        "WHERE start>=? AND value='argmax_fast_kernel'",
        (marks["request32"],),
    ).fetchone()
    bounds = cut, marks["end32"]
    rows = list(
        db.execute(
            "SELECT value,start,end,gridZ FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "JOIN StringIds ON id=shortName WHERE start>=? AND start<? ORDER BY start",
            bounds,
        )
    )
    api = list(
        db.execute(
            "SELECT value,count(*),sum(end-start) FROM CUPTI_ACTIVITY_KIND_RUNTIME "
            "JOIN StringIds ON id=nameId WHERE start>=? AND start<? GROUP BY value ORDER BY 3 DESC",
            bounds,
        )
    )
    db.close()
    write(
        "seppia-decode-runtime.csv",
        [{"api": name, "calls": n, "ms": round(ns / 1e6, 6)} for name, n, ns in api],
    )
    starts = [i + 1 for i, r in enumerate(rows) if r[0] == "selector_walk_kernel"]
    ends = [i + 1 for i, r in enumerate(rows) if r[0] == "argmax_fast_kernel"]
    assert len(starts) == len(ends) == 49
    coverage = Counter()
    for i, (a, b) in enumerate(zip(starts, ends, strict=True)):
        assert a < b and (i == 0 or ends[i - 1] < a)
        verify = rows[a:b]
        (m,) = {z for name, _, _, z in verify if name == "gqa_decode_tc_split_kernel"}
        sums = Counter()
        for name, start, end, _ in verify:
            if name.startswith("gemv_"):
                category = (
                    "mma" if "mma" in name else "dp4a" if "dp4a" in name else "other"
                )
            elif name.startswith(("moe_up_", "moe_down_")):
                category = "expert"
            else:
                category = "other"
            sums[category] += end - start
        coverage[m] += 1
        yield dict(
            index=i,
            width=m,
            first=int(coverage[m] == 1),
            kernels=b - a,
            span_us=round((max(r[2] for r in verify) - verify[0][1]) / 1000, 3),
            **{
                k + "_us": round(sums[k] / 1000, 3)
                for k in ("mma", "dp4a", "expert", "other")
            },
        )


if __name__ == "__main__":
    write("seppia-widths.csv", list(clocks()))
    write("seppia-verify.csv", list(traces()))
