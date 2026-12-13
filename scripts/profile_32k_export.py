"""Export only counters from the 32K Django controls and Nsight SQLite files."""

import csv
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".runtime/profile32"
DEST = ROOT / "docs/benchmarks/coding"


def write(name, rows):
    with (DEST / name).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def bucket(name):
    if name.startswith(
        (
            "k_moe_gu_silu_s8tc",
            "k_moe_down_s8tc",
            "k_expert_s8tc_wide",
            "wgemm_q8_kernel",
        )
    ):
        return "Routed expert GEMMs"
    if name.startswith(("qsa_score", "qsa_select", "k_qsa_idx_score", "k_qsa_topk")):
        return "Index scoring and selection"
    if name.startswith(("gqa_prefill_sparse", "k_qsa_gqa8")):
        return "Sparse attention"
    if name.startswith(("ampere_", "sm89_xmma_", "Kernel2", "splitKreduce")):
        return "GEMM and split-K"
    if name.startswith(
        (
            "dequant_tile_fp8",
            "scale_bf16",
            "scale_unpad",
            "quantize_act_8bit",
            "k_dequant_s8tc_",
            "k_bf16_to_half",
            "k_half_to_bf16",
        )
    ):
        return "Projection conversions"
    if name.startswith(("prefill_scan_wy", "prefill_prep_wy", "k_pf_gdn_wy")):
        return "GDN WY"
    return "Other"


def kernels(tag, work=WORK):
    # HTTP streaming can buffer several decode rounds before the first SSE event.
    # Stop after the prompt's first target token selection instead.
    db = sqlite3.connect((work / (tag + ".sqlite")).as_uri() + "?mode=ro", uri=True)
    marks = dict(
        db.execute("SELECT value,start FROM NVTX_EVENTS JOIN StringIds ON id=textId")
    )
    totals, counts = Counter(), Counter()
    stop = "argmax_fast_kernel" if tag.startswith("s") else "k_logits_topk64_stage2"
    for name, ns in db.execute(
        "SELECT value,end-start FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON id=shortName "
        "WHERE start>=? AND start<? ORDER BY start",
        (marks["request32"], marks["first32"]),
    ):
        totals[name] += ns
        counts[name] += 1
        if name == stop:
            break
    else:
        raise ValueError(f"Missing prompt selection in {tag}")
    db.close()
    for name, ns in totals.most_common():
        yield {
            "trace": tag,
            "group": bucket(name),
            "kernel": name,
            "launches": counts[name],
            "kernel_ms": round(ns / 1e6, 6),
        }


def timing(tag):
    (folder,) = WORK.glob(tag + "_*-dflash2-7")
    run = json.loads((folder / "request.json").read_bytes())
    log = (folder / "server.log").read_text(errors="replace")
    r = run["request"]
    assert run["prime"]["prompt"] == 32790 and r["prompt"] == 40995
    assert r["tokens"] == (128 if run["trace"] else 4096)
    if tag.startswith("s"):
        assert "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
        assert "ring=2048, format=int8," in log
        adv, sec = re.findall(
            r"reused=32790 prefilled=8205 generated=\d+ accept=([\d.]+)/rnd prefill=([\d.]+)s",
            log,
        )[-1]
        assert r["cached"] == 32790
        advance, chunk, tree = float(adv) + 1, 2048, ""
    else:
        assert "10240/10240" in log and "INT8 KV" in log and r["cached"] == 32768
        chunk = int(re.findall(r"pf_chunk=(\d+)", log)[-1])
        tree = "Lattice-DDTree ON" in log
        assert tree == (not run.get("linear", False))
        advance = r["timings"]["spec_avg_accept"]
        sec = (r["prompt"] - r["cached"]) / r["timings"]["prefill_tokens_per_second"]
    used = max(
        int(row[1])
        for row in csv.reader((folder / "gpu.csv").read_text().splitlines())
        if len(row) == 4 and row[1].strip().isdigit()
    )
    return {
        "tag": tag,
        "engine": folder.name.split("_", 1)[1].split("-")[0],
        "build": run.get("seppia_build")
        or ("pf2048" if run.get("chunk2048") else "default"),
        "traced": run["trace"],
        "capacity": run.get("ctx", 536576),
        "chunk": chunk,
        "tree": tree,
        "prime_s": round(run["prime"]["elapsed"], 5),
        "prompt": r["prompt"],
        "cached": r["cached"],
        "output": r["tokens"],
        "backend_prefill_s": round(float(sec), 5),
        "ttft_s": round(r["ttft"], 5),
        "decode_tps": round(r["tps"], 2),
        "advance": round(advance, 2),
        "total_s": round(r["elapsed"], 5),
        "board_peak_mib": used,
    }


if __name__ == "__main__":
    traces = ["s1", "s2", "q1", "q2"]
    tags = [
        "s536",
        "swarm",
        "srepeat",
        "s262",
        "sstock",
        "sbf16prefill",
        "q536",
        "qrepeat",
        "q524",
        "q262",
        "q131",
        "qbig",
        "qbig2",
        "qline",
    ]
    write("profile32.csv", [timing(tag) for tag in tags + traces])
    write("profile32-kernels.csv", [row for tag in traces for row in kernels(tag)])
