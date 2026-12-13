"""Partition eight-row Nsight Systems samples into non-overlapping GPU work."""

import argparse
import sqlite3
from collections import Counter
from contextlib import closing
from itertools import pairwise

from branch_match import trial
from build_branch import HC_CASES, MIX_CASES, PANEL_CASES
from decode_cycles import union
from profile_32k_export import WORK, write


def profile(case):
    tag = "bmtracephase" + case
    trial(case, tag, 1, None)
    with closing(
        sqlite3.connect((WORK / (tag + ".sqlite")).as_uri() + "?mode=ro", uri=True)
    ) as db:
        marks = dict(
            db.execute(
                "select value,start from NVTX_EVENTS join StringIds on id=textId"
            )
        )
        kernels = db.execute(
            "select start,end,value,gridX,gridY,streamId from CUPTI_ACTIVITY_KIND_KERNEL "
            "join StringIds on id=shortName where start>=? order by start",
            (marks["decode"],),
        ).fetchall()
        # In an eight-row Qwen4 tree the 9,216-byte H2D transfer is the PLE
        # gather. Its stream and the gap to the next kernel are diagnostics,
        # independent of the non-overlapping stage partition.
        ple = db.execute(
            "select start,streamId from CUPTI_ACTIVITY_KIND_MEMCPY "
            "where start>=? and copyKind=1 and bytes=9216 order by start",
            (marks["decode"],),
        ).fetchall()
    hybrid = case == "hybrid"
    selector = "k_df_selector_tree_iq" if hybrid else "selector_walk_kernel"
    choose = "k_logits_topk64_stage2" if hybrid else "argmax_fast_kernel"
    mix = "k_hc_up_mix_q8_fused" if hybrid else "gemv_gated_mix_mma_q6k_16col_kernel"
    if case in HC_CASES:
        mix = "branch_hc_kernel"
    if case in MIX_CASES:
        mix = "panel_mix_kernel"
    combine = "k_hc_combine_cvec_norm_q8" if hybrid else "hc_post_combine_vec8_kernel"
    begin = "k_s8tc_packed_16r_sk8x4_part" if hybrid else "gemv_silu_q8_mma_16_kernel"
    if case in PANEL_CASES:
        begin = "panel_silu_kernel"
    starts = [i for i, k in enumerate(kernels) if k[2] == selector]
    n = 0
    same_stream = overlap_ns = 0
    totals, detail = Counter(), Counter()
    for i, j in pairwise(starts[2:]):
        seq = kernels[i + 1 : j + 1]
        arg = [l for l, k in enumerate(seq) if k[2] == choose]
        if len(arg) != 1 or seq[arg[0]][3 if hybrid else 4] != 8:
            continue
        if any(k[2] in ("save_delta_kernel", "hybrid_q6_head_kernel") for k in seq):
            continue
        up = [l for l, k in enumerate(seq) if k[2] == mix]
        post = [l for l, k in enumerate(seq) if k[2] == combine]
        assert len(up) == len(post) == 80, (case, i, len(up), len(post))
        durations = Counter()
        cut = right = 0

        def add(name, end, seq=seq, durations=durations):
            nonlocal cut, right
            assert cut <= end
            # Attribute overlapping time to the first kernel to start.
            for a, b, *_ in seq[cut:end]:
                durations[name] += max(0, b - max(a, right))
                right = max(right, b)
            cut = end

        for p, (last, finish) in enumerate(zip(up, post, strict=True)):
            assert last < finish
            start = next(l for l in range(cut, last) if seq[l][2] == begin)
            add("embed_ple", start)
            add("hc", last + 1)
            stage = "moe" if p % 2 else "qsa" if p % 8 == 6 else "gdn"
            add(stage, finish + 1)
        add("head", arg[0] + 1)
        add("commit_draft", len(seq))
        active = union((a, b) for a, b, *_ in seq)
        assert sum(durations.values()) == active, (case, i, durations, active)
        durations["active"] = active
        durations["period"] = kernels[j][1] - kernels[i][1]
        durations["after_selector"] = seq[0][0] - kernels[i][1]
        if not hybrid:
            (stream,) = [s for a, s in ple if kernels[i][1] <= a < seq[0][0]]
            same_stream += stream == seq[0][5]
            # Count only concurrent GPU work between routed and shared
            # experts, excluding unrelated kernels on the target stream.
            shared_streams = {
                k[5] for k in seq if k[2] == "gemv_swiglu_q8_mma_split_kernel"
            }
            (shared_stream,) = shared_streams
            shared = [
                (k[0], k[1])
                for k in seq
                if k[5] == shared_stream
                and k[2]
                in ("gemv_swiglu_q8_mma_split_kernel", "gemv_mma_q8_split_kernel")
            ]
            routed = [
                (k[0], k[1])
                for k in seq
                if k[2]
                in (
                    "router_softmax_256_fused_kernel",
                    "moe_up_q8_multi_cpasync_kernel",
                    "moe_down_q4k_bf16_mma_kernel",
                )
            ]
            assert len(shared) == 80 and len(routed) == 120
            overlap_ns += union(shared) + union(routed) - union(shared + routed)
        totals.update(durations)
        n += 1
        for a, b, name, x, y, _ in seq:
            detail[name, x, y] += b - a
    assert n >= 10
    summary = {
        "case": case,
        "cycles": n,
        **{k: round(v / (n * 1000), 4) for k, v in totals.items()},
        "ple_on_target": "" if hybrid else same_stream,
        "expert_overlap": "" if hybrid else round(overlap_ns / (n * 1000), 4),
    }
    print(summary)
    rows = [
        {
            "case": case,
            "kernel": name,
            "grid_x": x,
            "grid_y": y,
            "us": round(t / (n * 1000), 4),
        }
        for (name, x, y), t in detail.most_common()
    ]
    return summary, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    stages, shapes = zip(*(profile(case) for case in args.cases))
    if args.publish:
        assert {"ready", "hybrid", "index", "strided"} <= set(args.cases)
        write("branch-phase-profile.csv", stages)
        write("branch-phase-kernels.csv", [row for rows in shapes for row in rows])
