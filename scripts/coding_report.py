"""Rebuild compact SVG plots and summary from published HTTP measurements."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import geometric_mean, median

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"
NAMES = {
    "seppia": "Seppia",
    "llama": "llama.cpp",
    "qwen4_fast": "qwen4_fast",
    "strata": "Strata",
    "wsl": "WSL2",
}
COLORS = {
    "seppia": "#127457",
    "llama": "#be532a",
    "qwen4_fast": "#265bcc",
    "strata": "#8136b2",
}
DEPTHS = [0, 32, 64, 128, 256, 512]


def load():
    rows = []
    with (BASE / "measurements.csv").open() as f:
        for r in csv.DictReader(f):
            for key in [
                "cap",
                "tokens",
                "prompt",
                "cached",
                "fresh",
                "trial",
                "k",
                "limit",
                "rchunks",
                "chunks",
            ]:
                r[key] = int(r[key])
            for key in ["ttft", "elapsed", "tps", "time"]:
                r[key] = float(r[key])
            assert 0 < r["ttft"] < r["elapsed"] and 1 < r["tokens"] <= r["limit"]
            assert abs((r["tokens"] - 1) / (r["elapsed"] - r["ttft"]) - r["tps"]) < 0.15
            if r["k"]:
                assert r["cached"] - 1024 * r["k"] in (0, 22), r["run"]
                assert r["fresh"] in (8205, 8227), r["run"]
            if r["task"] == "swe":
                assert r["rchunks"] > 0, r["run"]
            else:
                assert not r["rchunks"] and r["chunks"]
            rows.append(r)
    return rows


def primary(rows):
    """Keep original llama.cpp cached repeats and first-use checks in the CSV only."""
    for r in rows:
        if r["stage"] == "check":
            continue
        if r["stage"] == "main" and r["engine"] == "llama" and r["task"] != "swe":
            continue
        if r["stage"] == "he":
            assert r["engine"] == "llama" and r["cached"] == 0
            yield dict(r, stage="main")
        else:
            yield r


def validate_matrix(rows):
    expected = Counter()
    for stage, engines, depths, context in [
        ("main", COLORS, DEPTHS, 536576),
        ("match", ("qwen4_fast", "wsl"), [0, 64], 81920),
    ]:
        for engine in engines:
            modes = [("dflash2", 7)]
            if stage == "main":
                modes.append(("plain", 0))
                if engine != "qwen4_fast":
                    modes.append(("mtp", 3))
            for method, cap in modes:
                profile = stage, engine, method, cap, str(context)
                for task in ("he0", "he32", "he161"):
                    for trial in range(3):
                        expected[profile + (task, 0, trial, 512)] += 1
                for depth in depths:
                    expected[profile + ("swe", depth, 0, 4096)] += 1
    keys = [
        "stage",
        "engine",
        "method",
        "cap",
        "context",
        "task",
        "k",
        "trial",
        "limit",
    ]
    actual = Counter(tuple(r[k] for k in keys) for r in rows if r["stage"] != "cal")
    assert actual == expected, (expected - actual, actual - expected)
    cal = [r for r in rows if r["stage"] == "cal"]
    sweep = Counter()
    for engine in COLORS:
        sweep[engine, "plain", 0] = 2 if engine == "seppia" else 1
        for cap in [7] if engine == "qwen4_fast" else [3, 5, 7]:
            sweep[engine, "dflash2", cap] = (
                3 if engine == "seppia" and cap in (5, 7) else 1
            )
        if engine != "qwen4_fast":
            for cap in [1, 2, 3, 4] if engine == "strata" else [1, 2, 3, 4, 6]:
                contenders = (2, 3) if engine == "strata" else (3, 4)
                sweep[engine, "mtp", cap] = 3 if cap in contenders else 1
    assert Counter((r["engine"], r["method"], r["cap"]) for r in cal) == sweep
    assert len(cal) == 45 and all(
        r["task"] == "swe"
        and r["k"] == 64
        and r["limit"] == 1024
        and r["context"] == "81920"
        for r in cal
    )
    assert all(r["prompt"] == r["fresh"] + r["cached"] for r in rows)
    assert all(r["cached"] == 0 for r in rows if r["task"] != "swe")
    assert len({r["time"] for r in rows}) == len(rows)


def calibration(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["stage"] == "cal":
            groups[r["engine"], r["method"], r["cap"]].append(r["tps"])
    vals = {key: median(g) for key, g in groups.items()}
    lines = [
        "## Speculation calibration",
        "",
        "Median output tokens/s at 64K cached plus 8K fresh. Parentheses show trial counts. A cap excludes the anchor.",
        "",
        "| Method | Cap | Seppia | llama.cpp | Strata | qwen4_fast | Relative speed¹ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for method in ("plain", "mtp", "dflash2"):
        for cap in sorted({c for _, m, c in vals if m == method}):
            cells = []
            ratios = []
            for e in ("seppia", "llama", "strata", "qwen4_fast"):
                key = e, method, cap
                if key not in vals:
                    cells.append("—")
                    continue
                cells.append(f"{vals[key]:.1f} ({len(groups[key])})")
                if e != "qwen4_fast":
                    ratios.append(vals[key] / vals[e, "plain", 0])
            score = f"{geometric_mean(ratios):.3f}×" if len(ratios) == 3 else "—"
            lines.append(f"| {method} | {cap} | " + " | ".join(cells + [score]) + " |")
    lines += [
        "",
        "¹ Geometric mean of speedups over plain on the three engines with adjustable caps. Six-step MTP is exploratory. qwen4_fast has a fixed DFlash2 block.",
        "",
    ]
    return lines


def speed(group):
    return sum(r["tokens"] - 1 for r in group) / sum(
        r["elapsed"] - r["ttft"] for r in group
    )


def table(rows, stage):
    lines = [
        "| Engine | Mode | HE tok/s | HE TTFT ms | "
        + " | ".join(f"{k}K" for k in (DEPTHS if stage == "main" else [0, 64]))
        + " |",
        "|---|---|---:|---:|" + "---:|" * (6 if stage == "main" else 2),
    ]
    engines = list(COLORS) if stage == "main" else ["qwen4_fast", "wsl"]
    for e in engines:
        for mode in ("plain", "mtp", "dflash2"):
            g = [
                r
                for r in rows
                if r["stage"] == stage and r["engine"] == e and r["method"] == mode
            ]
            if not g:
                continue
            he = [r for r in g if r["task"] != "swe"]
            he_rate = f"{speed(he):.1f}" if he else "—"
            he_latency = f"{median(r['ttft'] for r in he) * 1000:.1f}" if he else "—"
            cells = []
            for k in DEPTHS if stage == "main" else [0, 64]:
                s = [r for r in g if r["task"] == "swe" and r["k"] == k]
                cells.append(
                    f"{median(r['ttft'] for r in s):.2f} / {speed(s):.0f}" if s else "—"
                )
            lines.append(
                f"| {NAMES[e]} | {mode} | {he_rate} | {he_latency} | "
                + " | ".join(cells)
                + " |"
            )
    return lines


def longest(rows):
    yield "| Engine | Mode | Hit | New | Prefill tok/s | Generated | Stream end (s) | Peak MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for r in rows:
        if r["stage"] != "main" or r["k"] != 512:
            continue
        rate = f"{float(r['prefill_tps']):.0f}" if r["prefill_tps"] else "—"
        yield (
            f"| {NAMES[r['engine']]} | {r['method']} | {r['cached']} | {r['fresh']} | "
            f"{rate} | {r['tokens']} | {r['elapsed']:.2f} | {r['peak_mib']} |"
        )


def plot(rows, metric):
    from math import ceil

    g = [r for r in rows if r["stage"] == "main" and r["task"] == "swe"]
    if not g:
        return
    unit = (
        "Time to first generated delta (s)"
        if metric == "ttft"
        else "Decode speed (tokens/s)"
    )
    step = 1 if metric == "ttft" else 50
    top = ceil(max(r[metric] for r in g) / step) * step
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="334" viewBox="0 0 1000 334">',
        f"<title>{unit} on RTX 4080 with 8K new Django tokens</title>",
        '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#172537" font-size="13">',
        f'<text x="20" y="25" font-size="17" font-weight="bold">{unit}</text>',
    ]
    for i, e in enumerate(COLORS):
        parts.append(
            f'<text x="{508 + 120 * i}" y="25" fill="{COLORS[e]}" font-weight="bold">{NAMES[e]}</text>'
        )
    for i in range(5):
        y = 260 - i * 46
        parts.append(
            f'<path d="M55 {y}H978" stroke="#e1e5ec"/><text x="44" y="{y + 5}" text-anchor="end">{top * i / 4:g}</text>'
        )
    for j, method in enumerate(["plain", "mtp", "dflash2"]):
        x = 67 + 313 * j
        parts.append(
            f'<text x="{x}" y="60" font-size="16" font-weight="bold">{["Plain", "MTP", "DFlash2"][j]}</text>'
        )
        for i, k in enumerate(DEPTHS):
            parts.append(
                f'<text x="{x + 54 * i}" y="281" text-anchor="middle">{k}K</text>'
            )
        for e, color in COLORS.items():
            p = []
            for i, k in enumerate(DEPTHS):
                a = [
                    r[metric]
                    for r in g
                    if r["method"] == method and r["engine"] == e and r["k"] == k
                ]
                if a:
                    p.append(f"{x + 54 * i},{260 - 184 * median(a) / top:.1f}")
            if p:
                parts.append(
                    f'<polyline fill="none" stroke="{color}" stroke-width="3" stroke-linejoin="round" points="{" ".join(p)}"/>'
                )
    parts += [
        '<text x="500" y="316" text-anchor="middle">Cached Django context + 8K new tokens · RTX 4080 · UD-IQ4_XS · high effort</text></g></svg>'
    ]
    svg = "".join(parts)
    assert len(svg.encode()) < 5000
    (BASE / (metric + ".svg")).write_text(svg + "\n", encoding="utf8")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--partial",
        action="store_true",
        help="allow missing profiles during collection",
    )
    raw = load()
    rows = list(primary(raw))
    if not parser.parse_args().partial:
        validate_matrix(rows)
    output = [
        "# IQ4 coding measurements",
        "",
        "SWE cells show seconds to first generated delta / decode tokens per second. HumanEval aggregates three trials per task across IDs 0, 32 and 161. TTFT is the median. Rates divide total tokens after the first by total streaming seconds after the first delta.",
        "",
        "## Windows, 524K capacity",
        "",
        *table(rows, "main"),
        "",
        "## 512K cache and memory",
        "",
        "Prefill rates use backend counters. Stream end includes TTFT and excludes priming. Memory includes other board usage.",
        "",
        *longest(rows),
        "",
        "## Matched 80K capacity",
        "",
        *table(rows, "match"),
        "",
        *calibration(rows),
    ]
    (BASE / "tables.md").write_text("\n".join(output), encoding="utf8")
    for metric in ("ttft", "tps"):
        plot(rows, metric)
    print(len(raw), "validated requests,", len(rows), "in primary tables")
