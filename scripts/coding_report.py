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
VARIANTS = {
    "seppia-bf16": "Seppia IQ4 · BF16 dense",
    "seppia-bf16-draft": "Seppia IQ4 · BF16 dense + BF16 draft",
    "iq4-bf16": "qwen4_fast IQ4 · BF16 attention",
    "ista": "qwen4_fast ISTA IQ3",
    "ista-bf16": "qwen4_fast ISTA IQ3 · BF16 attention",
}
NAMES.update(VARIANTS)


def load(filename="measurements.csv"):
    rows = []
    with (BASE / filename).open() as f:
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


def variants():
    rows = load("precision-speed.csv")
    expected = Counter()
    for tag in VARIANTS:
        modes = ["dflash2"]
        if tag != "seppia-bf16-draft":
            modes.append("plain")
        if tag == "seppia-bf16":
            modes.append("mtp")
        for m in modes:
            for k in DEPTHS:
                expected[tag, m, "swe", k, 0] += 1
            for trial in range(3):
                for task in ("he0", "he32", "he161"):
                    expected[tag, m, task, 0, trial] += 1
    for r in rows:
        assert r["context"] == "536576" and r["stage"] == "main"
        assert r["cap"] == {"plain": 0, "mtp": 3, "dflash2": 7}[r["method"]]
        assert r["engine"] == (
            "seppia" if r["variant"].startswith("seppia") else "qwen4_fast"
        )
        r["engine"] = r["variant"]
    actual = Counter(
        (r["engine"], r["method"], r["task"], r["k"], r["trial"]) for r in rows
    )
    assert actual == expected, (expected - actual, actual - expected)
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


def accuracy():
    """Index the matched first attempts independently of the timed requests."""
    groups = defaultdict(dict)
    for filename in ("humaneval.csv", "gsq-accuracy.csv", "precision.csv"):
        with (BASE.parent / "followup" / filename).open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                if filename == "precision.csv":
                    if (
                        r["kv"] != "fp8"
                        or r["dense"] != "bf16"
                        or r["build"] not in ("release", "fixed")
                    ):
                        continue
                    engine = (
                        "seppia-bf16-draft"
                        if r["dflash_draft"] == "bf16"
                        else "seppia-bf16"
                    )
                    method, cap = r["mode"].split("-")
                else:
                    engine, method, cap = r["profile"].rsplit("-", 2)
                key = engine, method, int(cap)
                task = int(r["task"])
                assert task not in groups[key]
                groups[key][task] = r["result"] == "pass"
    assert len(groups) == 21 and all(set(g) == set(range(164)) for g in groups.values())
    return {key: sum(g.values()) for key, g in groups.items()}


def table(rows, stage):
    scores = accuracy() if stage == "main" else {}
    lines = [
        "| Engine | Mode | "
        + ("HE / 164 | " if scores else "")
        + "HE tok/s | HE TTFT ms | "
        + " | ".join(f"{k}K" for k in (DEPTHS if stage == "main" else [0, 64]))
        + " |",
        "|---|---|---:|---:|" + "---:|" * (7 if stage == "main" else 2),
    ]
    engines = [*COLORS, *VARIANTS] if stage == "main" else ["qwen4_fast", "wsl"]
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
            score = f"{scores[e, mode, g[0]['cap']]} | " if scores else ""
            lines.append(
                f"| {NAMES[e]} | {mode} | {score}{he_rate} | {he_latency} | "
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


def precision_plot(rows, metric):
    """Small multiples for attention and dense controls, keeping baselines in view."""
    from math import ceil

    series = [
        ("seppia", "Seppia IQ4", "#007562", ""),
        ("seppia-bf16", "BF16 dense", "#007562", "8 4"),
        ("seppia-bf16-draft", "+ BF16 draft", "#007562", "2 3"),
        ("qwen4_fast", "qwen4_fast IQ4", "#265bcc", ""),
        ("iq4-bf16", "BF16 attention", "#265bcc", "8 4"),
        ("ista", "qwen4_fast ISTA IQ3", "#ab4705", ""),
        ("ista-bf16", "BF16 attention", "#ab4705", "8 4"),
    ]
    values = {
        (r["engine"], r["method"], r["k"]): r[metric]
        for r in rows
        if r["stage"] == "main" and r["task"] == "swe"
    }
    label = "Decode (tokens/s)" if metric == "tps" else "First delta (seconds)"
    s = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 397">',
        f"<title>{label} by cached Django context and model precision</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#152938">',
        f'<text x="19" y="27" font-size="18" font-weight="bold">{label} · RTX 4080 · 8K new tokens</text>',
    ]
    for i, (_, name, color, dash) in enumerate(series):
        col = 0 if i < 3 else 1 if i < 5 else 2
        x, y = 22 + col * 347, 50 + 19 * (i - (0, 3, 5)[col])
        s.append(
            f'<path stroke="{color}" stroke-width="3" stroke-dasharray="{dash or "none"}" d="M{x} {y}h36"/><text x="{x + 45}" y="{y + 5}">{name}</text>'
        )
    for j, (method, name) in enumerate(
        [("plain", "Plain"), ("mtp", "MTP-3"), ("dflash2", "DFlash2-7")]
    ):
        x = 55 + j * 346
        lines = [
            (color, dash, [values[e, method, k] for k in DEPTHS])
            for e, _, color, dash in series
            if (e, method, 0) in values
        ]
        step = 50 if metric == "tps" else 0.5
        top = ceil(max(max(v) for _, _, v in lines) / step) * step
        s.append(f'<text x="{x}" y="122" font-weight="bold">{name}</text>')
        for tick in (0, 2, 4):
            y = 334 - 48 * tick
            s.append(
                f'<path d="M{x} {y}h270" stroke="#dce4eb"/><text x="{x - 7}" y="{y + 5}" text-anchor="end">{top * tick / 4:g}</text>'
            )
        s.append(
            f'<text x="{x}" y="357" text-anchor="middle">'
            + "".join(
                f'<tspan x="{x + 54 * i}">{k}K</tspan>' for i, k in enumerate(DEPTHS)
            )
            + "</text>"
        )
        for color, dash, vals in lines:
            coords = " ".join(
                f"{x + 54 * i},{334 - round(192 * v / top)}" for i, v in enumerate(vals)
            )
            style = f' stroke-dasharray="{dash}"' if dash else ""
            s.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.5"{style} points="{coords}"/>'
            )
    s.append(
        '<text x="525" y="385" text-anchor="middle">Cached Django tokens · scales vary by panel</text></g></svg>'
    )
    svg = "".join(s) + "\n"
    assert len(svg.encode()) < 5000, len(svg.encode())
    (BASE / f"variants-{metric}.svg").write_text(svg, encoding="utf8")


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
    extra = variants()
    output = [
        "# IQ4 and ISTA IQ3 coding measurements",
        "",
        "Original rows use Unsloth IQ4. The added [precision and weight comparisons](variants.md) use FP8 target KV on Seppia and INT8 on qwen4_fast. Seppia’s DFlash2 draft is INT8 unless marked BF16. [HumanEval accuracy](../followup/scores.md)",
        "",
        "SWE cells show seconds to first generated delta / decode tokens per second. HumanEval accuracy covers 164 tasks at 8K capacity. Timing aggregates three trials per task across IDs 0, 32 and 161. TTFT is the median. Rates divide total tokens after the first by total streaming seconds after the first delta.",
        "",
        "## Windows, 524K capacity",
        "",
        *table(rows + extra, "main"),
        "",
        "![Decode by precision and weight](variants-tps.svg)",
        "",
        "![TTFT by precision and weight](variants-ttft.svg)",
        "",
        "## 512K cache and memory",
        "",
        "Prefill rates use backend counters. Stream end includes TTFT and excludes priming. Memory includes other board usage.",
        "",
        *longest(rows + extra),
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
        precision_plot(rows + extra, metric)
    print(
        len(raw) + len(extra),
        "validated requests,",
        len(rows) + len(extra),
        "in primary tables",
    )
