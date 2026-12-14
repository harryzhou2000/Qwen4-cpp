"""Export FullTree DFlash2 GPU intervals and audit the modified SM89 object."""

import argparse
import csv
import itertools
import re
import sqlite3
import statistics
import subprocess
from pathlib import Path

from fork_results import DOC

PROFILES = DOC / "fork-draft-profile.csv"
RESOURCES = DOC / "fork-draft-resources.csv"
CASES = {
    "utracer": ("q4_topk_mma_kernel", "s8tc_q6k_hot_tail_fast_kernel", 32),
    "btracer": ("q6k_topk_mma_cpasync_kernel", None, 8),
    "qtracer": ("prefix_topk_kernel", "q6k_topk_mma_cpasync_kernel", 8),
}
FAMILIES = {
    "pack_prefix_kernel": 1,
    "prefix_topk_kernel": 1,
    "q6k_topk_mma_cpasync_kernel": 11,
    "topk_stage2_kernel": 1,
    "block_attention_mma_kernel": 4,
    "block_attention_reduce_kernel": 2,
}


def write(path, records):
    with path.open("w", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def samples(folder, case):
    path = (folder / ("fork-y" + case + ".sqlite")).resolve()
    head, tail, splits = CASES[case]
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        (mark,) = db.execute(
            "SELECT start FROM NVTX_EVENTS JOIN StringIds ON id=textId WHERE value='decode'"
        ).fetchone()
        rows = db.execute(
            """SELECT value, (end-start)/1000.0,gridX,gridZ,start,end FROM CUPTI_ACTIVITY_KIND_KERNEL
               JOIN StringIds ON id=shortName WHERE start>? ORDER BY start""",
            (mark,),
        ).fetchall()
    finally:
        db.close()
    markers = [
        i
        for i, r in enumerate(rows)
        if r[0] in {"selector_tree_kernel", "selector_walk_kernel"}
    ]
    for i, j in itertools.pairwise(markers[3:]):
        seq = rows[i + 1 : j + 1]
        if sum(r[0] == "hc_post_combine_vec8_kernel" for r in seq) != 80:
            continue

        def time(name, count=1, z=1, seq=seq):
            calls = [r for r in seq if r[0] == name]
            assert len(calls) == count and all(r[3] == z for r in calls), (
                name,
                case,
                len(calls),
            )
            return sum(r[1] for r in calls)

        def family(prefix, count, seq=seq):
            calls = [r for r in seq if r[0].startswith(prefix)]
            assert len(calls) == count, (case, prefix, len(calls))
            return sum(r[1] for r in calls)

        upstream = case == "utracer"
        begin = "prep_query_kernel" if upstream else "gemv_mma_q6k_cpasync_kernel"
        decision = (
            "verify_accept_tree_greedy_kernel" if upstream else "argmax_fast_kernel"
        )
        (first,) = [r[4] for r in seq if r[0] == begin]
        (last,) = [r[5] for r in seq if r[0] == decision]
        assert sum(r[0] == "int4_g32_gemv_bf16_kernel" for r in seq) == (
            15 if upstream else 0
        )
        prefix = time(head)
        hot = time(tail) if tail else 0.0
        merge = time("topk_stage2_kernel")
        yield {
            "prefix_or_full_us": prefix,
            "tail_us": hot,
            "merge_us": merge,
            "shortlist_us": prefix + hot + merge,
            "quantize_us": time("quantize_x_q8_1_dflash2_kernel"),
            "attention_us": time("block_attention_mma_kernel", 5, splits)
            + time("block_attention_reduce_kernel", 5),
            "selector_us": seq[-1][1],
            "target_head_to_decision_us": (last - first) / 1000,
            "moe_up_us": family("moe_up_", 40),
            "moe_down_us": family("moe_down_", 40),
            "gqa_decode_us": family("gqa_decode_", 10),
            "qsa_select_us": family("qsa_select_", 10),
        }


def export(folder):
    records = []
    for case in CASES:
        intervals = list(samples(folder, case))
        assert len(intervals) > 40
        for agg in (statistics.mean, statistics.median):
            row = {
                "trace": "fork-y" + case,
                "stat": agg.__name__,
                "rounds": len(intervals),
                "splits": CASES[case][2],
            }
            row.update(
                {k: round(agg(s[k] for s in intervals), 3) for k in intervals[0]}
            )
            records.append(row)
    write(PROFILES, records)


def kernel_resources(obj, ptxas, families, *, select=None):
    def dump(*args):
        return subprocess.check_output(["cuobjdump", *args, obj], text=True)

    usage = dict(
        re.findall(r"Function (\S+):\s*\n\s*(REG:.*)", dump("--dump-resource-usage"))
    )
    cuda = ptxas.read_text(encoding="utf8", errors="replace").replace("\x00", "")
    frames = dict(re.findall(r"Function properties for (\S+)\s*\n\s*([^\n]+)", cuda))
    names = [
        n
        for n in usage
        if any(k in n for k in families) and (select is None or select(n))
    ]
    assert names, obj
    bodies = dump("--dump-sass", "--function", ",".join(names)).split("Function : ")[1:]
    by_name = {s.splitlines()[0].strip(): s for s in bodies}
    for key, count in families.items():
        variants = sorted(n for n in names if key in n)
        assert len(variants) == count, (key, len(variants))
        for variant, n in enumerate(variants):
            fields = dict(re.findall(r"(\w+):(\d+)", usage[n]))
            asm = by_name[n]
            assert frames[n].strip() == (
                "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
            ), n
            yield key, variant, n, fields, asm


def audit(build, ptxas):
    (obj,) = (build / "CMakeFiles").rglob("dflash2_kernels.cu.obj")
    rows = []
    for key, variant, n, fields, asm in kernel_resources(obj, ptxas, FAMILIES):
        rows.append(
            {
                "kernel": key,
                "variant": variant,
                "hot": int(key.startswith("q6k_") and "ELb1EEEv" in n),
                "registers": fields["REG"],
                "shared": fields["SHARED"],
                "stack": fields["STACK"],
                "local": fields["LOCAL"],
                "local_ops": len(re.findall(r"\b(?:LDL|STL)\b", asm)),
                "imma": asm.count("IMMA.16832.S8.S8"),
                "async_copy": asm.count("LDGSTS."),
            }
        )
    write(RESOURCES, rows)


def verify():
    with PROFILES.open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    assert [(r["trace"], r["stat"]) for r in rows] == [
        ("fork-y" + case, metric) for case in CASES for metric in ("mean", "median")
    ]
    for r in rows:
        _, tail, splits = CASES[r["trace"].removeprefix("fork-y")]
        assert int(r["rounds"]) > 40 and int(r["splits"]) == splits
        assert (float(r["tail_us"]) > 0) == bool(tail)
        assert all(
            float(r[k]) > 0
            for k in (
                "attention_us",
                "quantize_us",
                "selector_us",
                "shortlist_us",
                "target_head_to_decision_us",
                "moe_up_us",
                "moe_down_us",
                "gqa_decode_us",
                "qsa_select_us",
            )
        )
        if r["stat"] == "mean":
            parts = sum(
                float(r[k]) for k in ("prefix_or_full_us", "tail_us", "merge_us")
            )
            assert abs(float(r["shortlist_us"]) - parts) < 0.0021
    with RESOURCES.open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    assert [(r["kernel"], int(r["variant"])) for r in rows] == [
        (key, v) for key, n in FAMILIES.items() for v in range(n)
    ]
    assert sum(int(r["hot"]) for r in rows) == 1
    for r in rows:
        assert not any(int(r[k]) for k in ("stack", "local", "local_ops"))
        if r["kernel"] == "prefix_topk_kernel" or int(r["hot"]):
            assert int(r["imma"]) > 0
        if int(r["hot"]):
            assert int(r["async_copy"]) > 0
    print(f"Verified {len(CASES)} traces and {len(rows)} SM89 kernel variants.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces", type=Path)
    p.add_argument("--build", type=Path)
    p.add_argument("--ptxas", type=Path)
    args = p.parse_args()
    if bool(args.build) != bool(args.ptxas):
        p.error("Supply --build and --ptxas together")
    if args.traces:
        export(args.traces)
    if args.build:
        audit(args.build, args.ptxas)
    verify()
