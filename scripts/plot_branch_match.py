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
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 527" role="img">'
        "<title>Matched branch-order replay throughput on the RTX 4080</title>"
        '<rect width="880" height="527" rx="10" fill="#f6f8fb"/>'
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
        dots.append(f'<path d="M{p} 98V486" stroke="#d9e0e9"/>')
        label(p, 88, t, ' text-anchor="middle"')
    dots.append(
        f'<path d="M{x(382.2)} 98V486" stroke="#9c5821" stroke-dasharray="4 3"/>'
    )
    label(
        24,
        512,
        "Dashed line at 382.2 tok/s marks the historical qwen4_fast hybrid mean.",
        ' fill="#884713"',
    )
    for i, (tag, new) in enumerate(
        (("bmpaired", "compact"), ("bmfollow", "handoff"), ("bmsteady", "ready"))
    ):
        top = 109 + i * 132
        label(24, top, f"Pairing {i + 1}", ' fill="#566878" font-size="12"')
        for j, (worker, color) in enumerate(
            (("lattice", "#69778d"), (new, "#087971"), ("hybrid", "#2850b3"))
        ):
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
            dots.append(
                f'<g fill="{color}"><path d="M{x(min(rates))} {y}H{x(max(rates))}" stroke="{color}" opacity=".45"/>'
            )
            for rate, dy in zip(rates, (-8, -3, 3, 8), strict=True):
                dots.append(f'<circle cx="{x(rate)}" cy="{y + dy}" r="3.4"/>')
            dots.append(
                f'<rect x="{round(x(avg) - 1.2, 1)}" y="{y - 12}" width="2.4" height="24"/></g>'
            )
    dots.append("</g></svg>")
    data = "".join(dots).encode("utf8")
    assert len(data) < 5000
    return data


if __name__ == "__main__":
    (ROOT / "branch-match.svg").write_bytes(plot())
