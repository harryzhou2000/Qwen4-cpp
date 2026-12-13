"""Render the matched replay groups with Python's standard library."""

import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"


def plot():
    with (ROOT / "branch-match-matched.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    dots = []

    def x(t):
        return round(190 + (t - 280) * 5.2, 1)

    def label(left, y, s, attrs=""):
        dots.append(f'<text x="{left}" y="{y}"{attrs}>{s}</text>')

    dots.append(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 692" role="img">'
        "<title>Matched branch-order replay throughput on the RTX 4080</title>"
        '<rect width="880" height="692" rx="10" fill="#f6f8fb"/>'
        '<g font-family="system-ui,sans-serif" font-size="14" fill="#17283d">'
    )
    label(
        24,
        32,
        "Same 4,096 tokens on cached 32K + 8K Django",
        ' font-size="21" font-weight="700"',
    )
    label(
        24,
        56,
        "RTX 4080  ·  Dots show four runs per worker. The vertical tick marks their mean.",
    )
    label(780, 88, "Mean tok/s", ' font-weight="600"')
    for t in range(280, 391, 20):
        p = x(t)
        dots.append(f'<path d="M{p} 98V651" stroke="#d9e0e9"/>')
        label(p, 88, t, ' text-anchor="middle"')
    dots.append(
        f'<path d="M{x(382.2)} 98V651" stroke="#9c5821" stroke-dasharray="4 3"/>'
    )
    label(
        24,
        677,
        "Dashed line at 382.2 tok/s marks the historical qwen4_fast hybrid mean.",
        ' fill="#884713"',
    )
    groups = (
        ("bmpaired", "compact"),
        ("bmfollow", "handoff"),
        ("bmsteady", "ready"),
        ("bmequal", "handoff", "ready"),
    )
    dots.append('<g stroke-linecap="round" stroke-width="2">')
    for i, (tag, *new) in enumerate(groups):
        top = 109 + i * 132
        extra = " · PLE reader on" if tag == "bmequal" else ""
        label(24, top, f"Pairing {i + 1}{extra}", ' fill="#566878" font-size="12"')
        for j, worker in enumerate(("lattice", *new, "hybrid")):
            color = {"lattice": "#69778d", "hybrid": "#2850b3"}.get(worker, "#087971")
            runs = [
                r for r in rows if r["engine"] == worker and r["tag"].startswith(tag)
            ]
            assert len(runs) == 4
            rates = [float(r["tps"]) for r in runs]
            assert min(rates) >= 280 and max(rates) <= 390
            avg = mean(rates)
            y = top + 22 + j * 33
            label(
                24, y + 5, "qwen4_fast hybrid" if worker == "hybrid" else worker.title()
            )
            label(798, y + 5, f"{avg:.1f}", ' font-weight="700"')
            # A round line cap on a short segment draws a dot. Keep each
            # trial at its own vertical offset even where rates coincide.
            path = "".join(
                f"M{x(rate)} {y + dy}h.1"
                for rate, dy in zip(rates, (-9, -3, 3, 9), strict=True)
            )
            dots.append(
                f'<g stroke="{color}"><path d="M{x(min(rates))} {y}H{x(max(rates))}M{x(avg)} {y - 13}v26"/>'
                f'<path d="{path}" stroke-width="6"/></g>'
            )
    dots.append("</g></g></svg>")
    data = "".join(dots).encode("utf8")
    assert len(data) < 5000
    return data


def phase_plot():
    """Keep unprofiled rates and the diagnostic trace in separate panels."""
    with (ROOT / "branch-phase-matched.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["tag"].startswith("bmphasepair")]
    with (ROOT / "branch-phase-profile.csv").open(encoding="utf8") as f:
        traces = {r["case"]: r for r in csv.DictReader(f)}
    svg = [
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 480" role="img">'
            "<title>Fixed Django replay and time spent in eight-row verification</title>"
            '<rect width="820" height="480" fill="#f6f8fb" rx="12"/>'
            '<g font-family="system-ui,sans-serif" font-size="14" fill="#17283d">'
        )
    ]

    def label(x, y, s, attr=""):
        svg.append(f'<text x="{x}" y="{y}"{attr}>{s}</text>')

    def pos(rate):
        return round(190 + 10 * (rate - 340), 1)

    title = ' font-size="19" font-weight="700"'
    label(24, 32, "Fixed 4,096-token replay on the RTX 4080", title)
    label(
        24,
        56,
        "Dots show both requests in each order. The dashed line marks the historical 382.2 tok/s.",
    )
    for t in range(340, 391, 10):
        x = pos(t)
        svg.append(f'<path d="M{x} 88v120" stroke="#ced9e4"/>')
        label(x, 81, t, ' text-anchor="middle"')
    label(722, 81, "Mean tok/s")
    svg.append(
        f'<path d="M{pos(382.2)} 88v120" stroke="#945512" stroke-dasharray="4 3"/>'
    )
    for i, (case, name, color) in enumerate(
        (
            ("lattice", "Seppia Lattice", "#67748a"),
            ("strided", "Seppia Strided", "#02766d"),
            ("hybrid", "qwen4_fast hybrid", "#2950b0"),
        )
    ):
        y = 107 + i * 40
        vals = [float(r["tps"]) for r in rows if r["engine"] == case]
        assert 340 <= min(vals) <= max(vals) <= 390
        label(24, y + 5, name)
        label(736, y + 5, f"{mean(vals):.1f}", ' font-weight="700"')
        for rate, dy in zip(vals, (-12, -4, 4, 12), strict=True):
            svg.append(
                f'<circle cx="{pos(rate)}" cy="{y + dy}" r="3.5" fill="{color}"/>'
            )
    label(24, 239, "Strided minus qwen4_fast per eight-row round", title)
    label(
        24,
        261,
        "Nsight Systems · Active GPU time in microseconds. Positive values mean Strided took longer.",
    )
    svg.append('<path d="M360 274v189" stroke="#94a4ba"/>')
    for i, (key, name) in enumerate(
        (
            ("gdn", "Linear attention"),
            ("hc", "Hyperconnections"),
            ("moe", "MoE"),
            ("qsa", "Sparse attention"),
            ("embed_ple", "Embedding and PLE"),
            ("commit_draft", "Commit and draft"),
            ("head", "Output head"),
        )
    ):
        y = 289 + 27 * i
        diff = float(traces["strided"][key]) - float(traces["hybrid"][key])
        x = round(360 + diff * 1.55, 1)
        color = "#ad561f" if diff > 0 else "#02766d"
        svg.append(f'<path d="M360 {y}H{x}" stroke="{color}" stroke-width="12"/>')
        label(24, y + 5, name)
        label(734, y + 5, f"{diff:+.1f}")
    svg.append("</g></svg>")
    data = "".join(svg).encode("utf8")
    assert len(data) < 5000
    return data


def carry_plot():
    """Show the paired controls again beside each candidate as the clock rate varies."""
    with (ROOT / "branch-phase-matched.csv").open(encoding="utf8") as f:
        runs = list(csv.DictReader(f))
    with (ROOT / "branch-phase-live.csv").open(encoding="utf8") as f:
        live = [
            r for r in csv.DictReader(f) if r["tag"].startswith("bmphasefulltreelive")
        ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 830 688" role="img">',
        "<title>Four fixed Django replay comparisons and separate natural generations</title>",
        '<rect width="830" height="688" rx="12" fill="#f7f9fc"/>',
        '<g font-family="system-ui,sans-serif" font-size="14" fill="#16283e">',
    ]

    def label(x, y, value, attr=""):
        svg.append(f'<text x="{x}" y="{y}"{attr}>{value}</text>')

    def x(rate):
        return round(180 + (rate - 320) * 6.6, 1)

    title = ' font-size="19" font-weight="700"'
    bold = ' font-weight="700"'
    label(
        22, 31, "Cached 32K + 8K Django · 4,096 identical tokens on the RTX 4080", title
    )
    label(
        22,
        55,
        "Four trials per worker in the first two groups, eight below. Dashed line at historical 382.2 tok/s.",
    )
    for tick in range(320, 401, 20):
        svg.append(f'<path stroke="#d1d9e4" d="M{x(tick)} 86v395"/>')
        label(x(tick), 79, tick, ' text-anchor="middle"')
    svg.append(
        f'<path d="M{x(382.2)} 86v395" stroke="#995022" stroke-dasharray="4 4"/>'
    )
    label(731, 79, "Mean tok/s")
    colors = ("#6b788d", "#03766a", "#3154af")
    names = {
        "treeconv": "TreeConv",
        "fulltree": "FullTree",
        "hybrid": "qwen4_fast hybrid",
    }
    for i, worker in enumerate(("delta", "carry", "treeconv", "fulltree")):
        prefix = "bmphase" + worker + "pair"
        tags = {prefix + "a", prefix + "b"}
        if worker == "treeconv":
            tags.update(("bmphaseconfirmtreea", "bmphaseconfirmtreeb"))
        elif worker == "fulltree":
            tags.update(("bmphaseconfirmfulla", "bmphaseconfirmfullb"))
        pair = [r for r in runs if r["tag"] in tags]
        if i:
            svg.append(f'<path d="M22 {82 + i * 102}h782" stroke="#d1d9e4"/>')
        for j, case in enumerate(("lattice", worker, "hybrid")):
            y = 102 + i * 102 + j * 30
            vals = [float(r["tps"]) for r in pair if r["engine"] == case]
            assert 320 <= min(vals) <= max(vals) <= 400
            label(
                22,
                y + 5,
                names.get(case, case.title()),
                bold if j == 1 else "",
            )
            label(744, y + 5, f"{mean(vals):.2f}", bold if j == 1 else "")
            offsets = (
                (-10, -7, -4, -1, 2, 5, 8, 11) if len(tags) == 4 else (-9, -3, 3, 9)
            )
            dots = "".join(
                f"M{x(rate)} {y + dy}h.1"
                for rate, dy in zip(vals, offsets, strict=True)
            )
            svg.append(
                f'<path stroke="{colors[j]}" stroke-width="{4 if len(tags) == 4 else 5.5}" stroke-linecap="round" d="{dots}"/>'
            )
    label(22, 513, "Live generation · different text, same prompt", title)
    for x0, name in zip(
        (22, 210, 418, 602),
        ("Worker", "TTFT range, ms", "Mean tok/s", "Longest repeat, chars"),
        strict=True,
    ):
        label(x0, 541, name, bold)
    for j, case in enumerate(("lattice", "fulltree", "hybrid")):
        pair = [r for r in live if r["engine"] == case]
        assert len(pair) == 2
        lo, hi = sorted(float(r["ttft_ms"]) for r in pair)
        y = 570 + j * 30
        label(22, y, names.get(case, case.title()))
        label(210, y, f"{lo:.0f}–{hi:.0f}")
        label(418, y, f"{mean(float(r['tps']) for r in pair):.1f}")
        label(602, y, f"{int(pair[0]['longest_nonoverlap']):,}")
    label(
        22,
        665,
        "All live streams ended in reasoning. Repeated passages make these live rates hard to compare.",
    )
    data = ("".join(svg) + "</g></svg>").encode("utf8")
    assert len(data) < 5000
    return data


if __name__ == "__main__":
    (ROOT / "branch-match.svg").write_bytes(plot())
    (ROOT / "branch-phase.svg").write_bytes(phase_plot())
    (ROOT / "branch-carry.svg").write_bytes(carry_plot())
