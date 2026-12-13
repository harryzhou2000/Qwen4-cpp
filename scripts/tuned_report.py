"""Rebuild the tuned IQ4 comparison offline from committed counters."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"
PROFILES = (
    (
        "Stock qwen4_fast",
        "#66758d",
        "measurements.csv",
        "main_qwen4_fast-dflash2-7",
        "qwen",
    ),
    (
        "Tuned qwen4_fast",
        "#00786d",
        "tuned-matrix.csv",
        "coding_qwen4_fast-dflash2-7",
        "256-0-0-2048-1",
    ),
    (
        "Wide qwen4_fast",
        "#7441ad",
        "wide-matrix.csv",
        "wide_qwen4_fast-dflash2-7",
        "256-5-0-2048-1",
    ),
    (
        "Seppia BF16 dense",
        "#ac4f0d",
        "precision-speed.csv",
        "seppia-bf16-speed_seppia-dflash2-7",
        "seppia_int8",
    ),
)
DEPTHS = [0, 32, 64, 128, 256, 512]


def read(name):
    with (OUT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def profile_table():
    """Sum short-name buckets only within a single profiled request."""
    old = read("profile32-kernels.csv")
    current = read("prefill-kernels.csv")
    traces = (("q1", old), ("qselected", current), ("qwide", current), ("s2", old))
    totals = {}
    launches = {}
    for tag, source in traces:
        groups = Counter()
        launches[tag] = 0
        for r in source:
            if r["trace"] == tag:
                groups[r["group"]] += float(r["kernel_ms"])
                launches[tag] += int(r["launches"])
        assert groups and launches[tag]
        totals[tag] = groups
    lines = [
        "## 32K prefill in Nsight Systems",
        "",
        "Summed GPU kernel durations in milliseconds through the first target token selection. These separate traces include profiling overhead. Concurrent kernels can overlap. See the [original](profile32-kernels.csv) and [new](prefill-kernels.csv) per-kernel counters.",
        "",
        "| Group | Stock (q1) | Tuned (qselected) | Wide (qwide) | Seppia (s2) |",
        "|---|---:|---:|---:|---:|",
    ]
    groups = list(totals["q1"])
    assert all(set(v) == set(groups) for v in totals.values())
    for group in [*groups, "Sum"]:
        cells = [g.total() if group == "Sum" else g[group] for g in totals.values()]
        lines.append(f"| {group} | " + " | ".join(f"{x:,.1f}" for x in cells) + " |")
    lines.append(
        "| Launches | " + " | ".join(f"{n:,}" for n in launches.values()) + " |"
    )
    return [*lines, ""]


def draw(series):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 335" role="img">',
        "<title>Cached Django on a 32 GiB RTX 4080 with DFlash2</title>",
        '<rect width="840" height="335" fill="#fff"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" fill="#253752" font-size="13">',
        '<text x="24" y="30" font-size="19" font-weight="bold">Django · 8K new input · up to 4,096 generated tokens</text>',
    ]
    for i, (name, color, *_) in enumerate(PROFILES):
        left = 25 + 203 * i
        dashed = ' stroke-dasharray="6 3"' if name.startswith("Wide") else ""
        lines.append(
            f'<path stroke="{color}" stroke-width="4"{dashed} d="M{left} 57h24"/><text x="{left + 32}" y="62">{name}</text>'
        )
    for j, (metric, title, scale) in enumerate(
        [
            ("ttft", "Time to first delta (s) ↓", 4),
            ("tps", "Decode (tokens/s) ↑", 500),
        ]
    ):
        left = 53 + 412 * j
        lines.append(
            f'<text x="{left}" y="94" font-size="15" font-weight="bold">{title}</text>'
        )
        for k in range(0, scale + 1, 1 if j == 0 else 100):
            y = round(272 - 155 * k / scale)
            lines.append(
                f'<path stroke="#dbe1e9" d="M{left} {y}h325"/><text text-anchor="end" x="{left - 9}" y="{y + 4}">{k}</text>'
            )
        for i, depth in enumerate(DEPTHS):
            lines.append(
                f'<text text-anchor="middle" x="{left + i * 65}" y="294">{depth}K</text>'
            )
        for name, color, *_ in PROFILES:
            dashed = ' stroke-dasharray="6 3"' if name.startswith("Wide") else ""
            points = []
            for i, r in enumerate(series[name]):
                value = float(r[metric])
                assert 0 <= value <= scale
                points.append(f"{left + i * 65},{272 - 155 * value / scale:.1f}")
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="3"{dashed} stroke-linejoin="round" points="{" ".join(points)}"/>'
            )
    lines.extend(
        (
            '<text x="420" y="321" text-anchor="middle">Cached prefix · one request per depth · separate campaigns</text>',
            "</g></svg>",
        )
    )
    svg = "\n".join(lines) + "\n"
    assert len(svg.encode()) < 5000
    (OUT / "tuned.svg").write_text(svg, encoding="utf8", newline="\n")


def report():
    refs = read("tuned-he-reference.csv") + read("tuned-humaneval.csv")
    series = {}
    text = [
        "# IQ4 coding comparison on the RTX 4080",
        "",
        "[Methods and paired measurements](prefill.md) · [All controls](prefill-tables.md) · [Tuned requests](tuned-matrix.csv) · [Wide requests](wide-matrix.csv)",
        "",
        "![Time to first delta and output throughput across prefix lengths](tuned.svg)",
        "",
        "## HumanEval",
        "",
        "The accuracy gate uses all 164 tasks at 8K capacity. Timings here follow the original coding matrix at 536,576 capacity, with three repeats each of tasks 0, 32 and 161. TTFT is the median. Decode is the sum of tokens after the first divided by the corresponding total response time after the first delta.",
        "",
        "| Profile | Pass@1 | TTFT (ms) | Decode (tok/s) |",
        "|---|---:|---:|---:|",
    ]
    for name, _, file, run, profile in PROFILES:
        rows = [r for r in read(file) if r["run"] == run]
        swe = [r for r in rows if r["task"] == "swe"]
        he = [r for r in rows if r["task"].startswith("he")]
        assert [int(r["k"]) for r in swe] == DEPTHS and len(he) == 9
        assert all(r["context"] == "536576" for r in rows)
        series[name] = swe
        tasks = [r for r in refs if r.get("profile", r.get("case")) == profile]
        assert sorted(int(r["task"]) for r in tasks) == list(range(164))
        passed = sum(r["result"] == "pass" for r in tasks)
        ttft = 1000 * median(float(r["ttft"]) for r in he)
        rate = sum(int(r["tokens"]) - 1 for r in he) / sum(
            float(r["elapsed"]) - float(r["ttft"]) for r in he
        )
        text.append(f"| {name} | {passed}/164 | {ttft:.1f} | {rate:.1f} |")
    text.extend(
        [
            "",
            "## SWE Django",
            "",
            "Cells give TTFT in seconds, decode tokens/s and output token count. Each row uses the same prompt across engines. qwen4_fast reuses the stated multiple of 1,024. Seppia reuses 22 more tokens on cached requests. The 0K case has no prime. A stop or the remaining context budget can shorten the response.",
            "",
            "| Cached | " + " | ".join(series) + " |",
            "|---:|" + "---:|" * len(series),
        ]
    )
    for i, k in enumerate(DEPTHS):
        cells = [rows[i] for rows in series.values()]
        assert len({r["prompt"] for r in cells}) == 1
        assert [int(r["cached"]) for r in cells] == [
            k * 1024,
            k * 1024,
            k * 1024,
            k * 1024 + 22 * bool(k),
        ]
        text.append(
            f"| {k}K | "
            + " | ".join(
                f"{float(r['ttft']):.3f} / {float(r['tps']):.1f} / {r['tokens']}"
                for r in cells
            )
            + " |"
        )
    text.extend(
        [
            "",
            "The [stock](measurements.csv) and [BF16 dense Seppia](precision-speed.csv) rows are archived runs. Seppia uses FP8 KV and an INT8 draft. All qwen4_fast paths use INT8 KV and the same Q4 draft. Wide changes the prefill expert kernels on top of tuned. The dashed line overlaps tuned where decode speeds agree. These single trajectories can differ in content and acceptance. Compare the [fresh 32K pairs](prefill.md) for interleaved timings.",
            "",
        ]
    )
    text.extend(profile_table())
    (OUT / "tuned.md").write_text("\n".join(text), encoding="utf8")
    draw(series)


if __name__ == "__main__":
    report()
