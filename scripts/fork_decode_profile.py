"""Export selector-to-selector timings from three private Nsight Systems traces."""

import argparse
import csv
import itertools
import sqlite3
import statistics
from pathlib import Path

from fork_results import DOC

DEST = DOC / "fork-decode-profile.csv"
TRACES = ("fork-xtraceup", "fork-xtraceft", "fork-xtracesplit")
PHASES = ("to_first_us", "layers_us", "head_us", "to_repair_us", "repair_draft_us")


def overlap(rows, left, right, layers):
    a = [r for r in rows if r[2:] == left]
    b = [r for r in rows if r[2:] == right]
    assert len(a) == len(b) == layers
    return sum(
        max(0, min(x[1], y[1]) - max(x[0], y[0])) / 1000
        for x, y in zip(a, b, strict=True)
    )


def samples(folder, tag):
    upstream = tag == TRACES[0]
    path = (folder / (tag + ".sqlite")).resolve()
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        (start,) = db.execute(
            "SELECT start FROM NVTX_EVENTS JOIN StringIds ON id=textId WHERE value='decode'"
        ).fetchone()
        rows = db.execute(
            """SELECT start,end,value,gridX FROM CUPTI_ACTIVITY_KIND_KERNEL
               JOIN StringIds ON id=shortName WHERE start>? ORDER BY start""",
            (start,),
        ).fetchall()
    finally:
        db.close()
    selector = "selector_tree_kernel" if upstream else "selector_walk_kernel"
    markers = [i for i, row in enumerate(rows) if row[2] == selector]
    head = "prep_query_kernel" if upstream else "gemv_mma_q6k_cpasync_kernel"
    decision = "verify_accept_tree_greedy_kernel" if upstream else "argmax_fast_kernel"
    for i, j in itertools.pairwise(markers[3:]):
        seq = rows[i + 1 : j + 1]
        names = [r[2] for r in seq]
        if names.count("hc_post_combine_vec8_kernel") != 80:
            continue
        h, d = names.index(head), names.index(decision)
        assert h < d < len(seq) - 1
        if upstream:
            assert "pass1_plane012_b1_kernel" in names[:d]
            assert "commit_rec_all_layers_kernel" in names[d:]
            assert names[d:].count("int4_g32_gemv_bf16_kernel") == 15
            assert "q4_topk_mma_kernel" in names[d:]
            assert "s8tc_q6k_hot_tail_fast_kernel" in names[d:]
        else:
            assert "commit_tree_kernel" in names[d:]
            assert "q6k_topk_mma_cpasync_kernel" in names[d:]
        cuts = (rows[i][1], seq[0][0], seq[h][0], seq[d][1], seq[d + 1][0], rows[j][1])
        phases = [(b - a) / 1000 for a, b in itertools.pairwise(cuts)]
        result = dict(zip(PHASES, phases, strict=True))
        result["period_us"] = (cuts[-1] - cuts[0]) / 1000
        for column, prefix in (
            ("moe_up_us", "moe_up"),
            ("moe_down_us", "moe_down"),
            ("gqa_us", "gqa_decode"),
            ("qsa_us", "qsa_select"),
            ("draft_attention_us", "block_attention_"),
        ):
            result[column] = sum(
                (b - a) / 1000 for a, b, kernel, _ in seq if kernel.startswith(prefix)
            )
        if not upstream:
            result["gdn_overlap_us"] = overlap(
                seq[:h], ("gdn_project_kernel", 768), ("gemv_dp4a_kernel", 64), 30
            )
            result["index_q_overlap_us"] = overlap(
                seq[:h], ("gemv_mma_q8_split_kernel", 576), ("gemv_mma_kernel", 32), 10
            )
        yield result


def export(folder):
    rows = []
    for tag in TRACES:
        cases = list(samples(folder, tag))
        assert len(cases) > 1
        for metric in ("mean", "median"):
            row = {"trace": tag, "metric": metric, "rounds": len(cases)}
            for key in cases[0]:
                row[key] = round(getattr(statistics, metric)(c[key] for c in cases), 3)
            rows.append(row)
    with DEST.open("w", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, list(rows[-1]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify():
    with DEST.open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    assert [(r["trace"], r["metric"]) for r in rows] == list(
        itertools.product(TRACES, ("mean", "median"))
    )
    for row in rows:
        assert int(row["rounds"]) > 1
        assert all(float(row[k]) > 0 for k in PHASES)
        if row["trace"] != TRACES[0]:
            for key in ("gdn_overlap_us", "index_q_overlap_us"):
                assert (float(row[key]) > 0) == (row["trace"] == TRACES[2])
        if row["metric"] == "mean":
            assert (
                abs(float(row["period_us"]) - sum(float(row[k]) for k in PHASES))
                < 0.004
            )
    print("Verified three narrow decode profiles.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--export", type=Path, help="Directory of private SQLite traces"
    )
    args = parser.parse_args()
    if args.export:
        export(args.export)
    verify()
