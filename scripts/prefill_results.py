"""Export prefill measurements and regenerate the comparison from tracked CSVs."""

import argparse
import csv
import json
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".runtime/prefill"
DEST = ROOT / "docs/benchmarks/coding"


def measurements(tags=None, *, hybrid=False):
    if tags is None:
        tags = (
            "main",
            "deep",
            "repeat",
            "trace",
            "paired",
            "final",
            "wideA",
            "wideB",
            "launcher",
            "denseA",
            "denseB",
        )
    for folder in sorted(WORK.glob("*-*_*hybrid-7" if hybrid else "*-*_*dflash2-7")):
        fields = folder.name.split("_")[0].split("-", 2)
        if len(fields) != 3:
            continue
        tag, depth, case = fields
        if tag not in tags:
            continue
        data = json.loads((folder / "results.json").read_bytes())
        log = (folder / "server.log").read_text(errors="replace")
        if hybrid:
            assert "Mode: hybrid" in log and "replay.exe" not in log
            assert ("attention1.exe" in log) == case.endswith("-ldsm")
            assert ("mixed.exe" in log) == ("-mix" in case)
            assert ("dflash2_q8.q4iq" in log) == ("-mix8" in case)
            expected = "281.5" if "-mix8" in case else "159.0"
            assert f"Loaded DFlash2 drafter ({expected} MiB" in log
        hits = re.findall(
            r"token-cache\] reused=(\d+) total=(\d+) encode_ms=([\d.]+)", log
        )
        hits = [
            (int(a), float(c)) for a, b, c in hits if int(b) == int(depth) * 1024 + 8227
        ]
        if hits:
            assert len(hits) == len(data)
        with (folder / "gpu.csv").open() as f:
            peak = max(
                int(r[1])
                for r in csv.reader(f)
                if len(r) == 4 and r[1].strip().isdigit()
            )
        for i, r in enumerate(data):
            assert r["cached"] == int(depth) * 1024 + (22 if case == "seppia" else 0)
            assert r["prompt"] == int(depth) * 1024 + 8227
            t = r["timings"]
            yield {
                "tag": tag,
                "depth": depth,
                "case": case,
                "trial": i,
                "cached": r["cached"],
                "prompt": r["prompt"],
                "tokens": r["tokens"],
                "tokenizer_reused": hits[i][0] if hits else "",
                "tokenizer_ms": hits[i][1] if hits else "",
                "prime_s": round(r["prime"]["elapsed"], 5) if i == 0 else "",
                "prefill_ms": round(
                    1000 * (r["prompt"] - r["cached"]) / t["prefill_tokens_per_second"],
                    2,
                ),
                "ttft_ms": round(r["ttft"] * 1000, 2),
                "tps": round(r["tps"], 2),
                "advance": t["spec_avg_accept"],
                "total_s": round(r["elapsed"], 5),
                "peak_mib": peak,
                "text_sha256": r["sha256"],
            }


def decode_trace(path):
    """Count overlapping GPU streams only once for elapsed busy time."""
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    marks = dict(
        db.execute("SELECT value,start FROM NVTX_EVENTS JOIN StringIds ON id=textId")
    )
    kernels = list(
        db.execute(
            "SELECT value,start,end,gridX,gridY,gridZ,blockX FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "JOIN StringIds ON id=shortName WHERE start>=? AND start<? ORDER BY start",
            (marks["request32"], marks["end32"]),
        )
    )
    db.close()
    cut = next(i for i, k in enumerate(kernels) if k[0] == "k_logits_topk64_stage2")
    for phase, events in (
        ("prefill", kernels[: cut + 1]),
        ("decode", kernels[cut + 1 :]),
    ):
        totals, counts = Counter(), Counter()
        busy = 0
        first = last = events[0][1]
        for name, start, end, gx, gy, gz, bx in events:
            key = name, gx, gy, gz, bx
            totals[key] += end - start
            counts[key] += 1
            busy += max(0, end - max(start, last))
            last = max(last, end)
        for (name, gx, gy, gz, bx), duration in totals.most_common():
            yield {
                "trace": path.stem,
                "phase": phase,
                "kernel": name,
                "grid_x": gx,
                "grid_y": gy,
                "grid_z": gz,
                "block_x": bx,
                "launches": counts[name, gx, gy, gz, bx],
                "kernel_ms": round(duration / 1e6, 6),
                "phase_busy_ms": round(busy / 1e6, 6),
                "phase_span_ms": round((last - first) / 1e6, 6),
            }


def runtime_trace(path):
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    marks = dict(
        db.execute("SELECT value,start FROM NVTX_EVENTS JOIN StringIds ON id=textId")
    )
    first, cut = db.execute(
        "SELECT min(start),min(CASE WHEN value='k_logits_topk64_stage2' THEN end END) "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL JOIN StringIds ON id=shortName WHERE start>=?",
        (marks["request32"],),
    ).fetchone()
    for api, n, ns in db.execute(
        "SELECT value,count(*),sum(end-start) FROM CUPTI_ACTIVITY_KIND_RUNTIME "
        "JOIN StringIds ON id=nameId WHERE start>=? AND start<? GROUP BY value ORDER BY value",
        (cut, marks["end32"]),
    ):
        yield {
            "trace": path.stem,
            "request_to_kernel_ms": round((first - marks["request32"]) / 1e6, 4),
            "selection_to_sse_ms": round((marks["first32"] - cut) / 1e6, 4),
            "decode_api": api,
            "calls": n,
            "cpu_api_ms": round(ns / 1e6, 4),
        }
    db.close()


def ncu_rows(source, expected):
    metrics = {
        "Duration": "us",
        "Registers Per Thread": "registers",
        "Compute (SM) Throughput": "sm_pct",
        "DRAM Throughput": "dram_pct",
        "Achieved Occupancy": "occupancy_pct",
        "Eligible Warps Per Scheduler": "eligible",
        "Local Memory Spilling Requests": "spills",
    }
    data = {}
    with (WORK / source).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            name = r["Metric Name"]
            if name not in metrics:
                continue
            if name == "Duration":
                assert r["Metric Unit"] in ("us", "ms")
                if r["Metric Unit"] == "ms":
                    r["Metric Value"] = str(round(float(r["Metric Value"]) * 1000, 3))
            rec = data.setdefault(
                r["ID"],
                {
                    "launch": r["ID"],
                    "kernel": r["Kernel Name"].split("(")[0].removeprefix("void "),
                    "grid": r["Grid Size"],
                    "block": r["Block Size"],
                },
            )
            rec[metrics[name]] = r["Metric Value"]
    assert len(data) == expected and all(
        len(rec) == 4 + len(metrics) for rec in data.values()
    )
    return list(data.values())


def export():
    from profile_32k_export import kernels, write

    write("prefill.csv", list(measurements()))
    traces = sorted(WORK.glob("q*.sqlite"))
    if traces:
        write(
            "tuned-runtime.csv",
            [
                r
                for f in [ROOT / ".runtime/profile32/q2.sqlite", *traces]
                for r in runtime_trace(f)
            ],
        )
        write("prefill-kernels.csv", [r for f in traces for r in kernels(f.stem, WORK)])
        write(
            "tuned-nsys.csv",
            [
                r
                for f in [ROOT / ".runtime/profile32/q2.sqlite", *traces]
                for r in decode_trace(f)
            ],
        )
    write("tuned-ncu.csv", ncu_rows("ncu-details.csv", 22))
    if (WORK / "ncu-wide.csv").exists():
        write("wide-ncu.csv", ncu_rows("ncu-wide.csv", 14))


def export_fp8():
    from profile_32k_export import kernels, write

    rows = list(measurements(("fpA", "fpB")))
    assert len(rows) == 16
    write("fp8-pairs.csv", rows)
    if (WORK / "e4m3.sqlite").exists():
        write("fp8-kernels.csv", list(kernels("e4m3", WORK)))
    if (WORK / "ncu-fp8.csv").exists():
        write("fp8-ncu.csv", ncu_rows("ncu-fp8.csv", 5))


def export_attention():
    from profile_32k_export import kernels, write

    rows = list(measurements(("tileA", "tileB"), hybrid=True))
    assert len(rows) == 8
    write("attention-pairs.csv", rows)
    drafts = list(measurements(("mixA", "mixB"), hybrid=True))
    assert len(drafts) == 8
    write("mixed-draft-pairs.csv", drafts)
    write("attention-ncu.csv", ncu_rows("attention/ncu.csv", 3))
    write("attention-kernels.csv", list(kernels("qldsm", WORK)))


def report():
    with (DEST / "prefill.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    refs = {
        (r["depth"], r["tokens"]): r["text_sha256"]
        for r in rows
        if r["case"] == "reference" and r["tag"] in ("main", "deep")
    }
    groups = defaultdict(list)
    for r in rows:
        if r["tag"] != "trace":
            groups[r["depth"], r["case"]].append(r)
    text = [
        "# qwen4_fast prefill and decode controls",
        "",
        "[Method and interpretation](prefill.md) · [Per-request counters](prefill.csv) · [Kernel counters](prefill-kernels.csv)",
        "",
        "Cases list query limit, prefill expert mode and optional decode mode, chunk size, packed KV conversion and [projection precision](tuned-reproduction.md#additional-scheduling-and-precision-controls). A decode field enables frontend token reuse even for mode 0. The default chunk here is 2,048. Medians exclude profiler runs. Text matches compare SHA-256 against the reference at the same depth and output length.",
        "",
    ]
    for depth in ("32", "512"):
        text.extend(
            [
                f"## {depth}K cached + 8K input",
                "",
                "| Case | Median prime (s) | Backend prefill (ms) | TTFT (ms) | Decode (tok/s) | Peak board (MiB) | Text matches |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for (k, case), g in sorted(
            groups.items(), key=lambda item: (item[0][1] != "reference", item[0][1])
        ):
            if k != depth:
                continue
            valid = [r for r in g if r["trial"] == "0"]
            output = "4096" if depth == "32" else "128"
            assert valid and all(r["tokens"] == output for r in valid)
            matches = sum(r["text_sha256"] == refs[k, r["tokens"]] for r in g)
            comparison = "—" if case == "seppia" else f"{matches}/{len(g)}"
            prime = median(float(r["prime_s"]) for r in valid)
            prefill = median(float(r["prefill_ms"]) for r in g)
            ttft = median(float(r["ttft_ms"]) for r in g)
            decode = median(float(r["tps"]) for r in valid)
            peak = max(int(r["peak_mib"]) for r in g)
            text.append(
                f"| {case} | {prime:.3f} | {prefill:.1f} | {ttft:.1f} | {decode:.1f} | {peak:,} | {comparison} |"
            )
        text.extend(["", f"Decode uses the {output}-token runs only.", ""])
    if (DEST / "tuned-humaneval.csv").exists():
        text.extend(
            (
                "## HumanEval pass@1",
                "",
                "One greedy completion per task. Latency and decode are task medians. Gains and losses list task numbers against stock qwen4_fast.",
                "",
                "| Case | Passed | Same answers | Gained | Lost | TTFT (ms) | Decode (tok/s) |",
                "|---|---:|---:|---|---|---:|---:|",
            )
        )
        scores = defaultdict(list)
        with (DEST / "tuned-humaneval.csv").open() as f:
            for row in csv.DictReader(f):
                scores[row["case"]].append(row)
        for case, subset in scores.items():
            assert sorted(int(r["task"]) for r in subset) == list(range(164))
            assert all(r["cached"] == "0" for r in subset)
            passed = sum(r["result"] == "pass" for r in subset)
            same = sum(int(r["same_answer"]) for r in subset)
            gained = (
                ", ".join(
                    r["task"]
                    for r in subset
                    if r["result"] == "pass" and r["qwen"] != "pass"
                )
                or "—"
            )
            lost = (
                ", ".join(
                    r["task"]
                    for r in subset
                    if r["result"] != "pass" and r["qwen"] == "pass"
                )
                or "—"
            )
            ttft = median(float(r["ttft_ms"]) for r in subset)
            decode = median(float(r["tps"]) for r in subset if r["tps"])
            text.append(
                f"| {case} | {passed}/164 | {same}/164 | {gained} | {lost} | {ttft:.1f} | {decode:.1f} |"
            )
        text.append("")
    (DEST / "prefill-tables.md").write_text("\n".join(text), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--export-fp8", action="store_true")
    parser.add_argument("--export-attention", action="store_true")
    opts = parser.parse_args()
    if opts.export_attention:
        export_attention()
    if opts.export_fp8:
        export_fp8()
    if opts.export:
        export()
    if not (opts.export_fp8 or opts.export_attention) or opts.export:
        report()
