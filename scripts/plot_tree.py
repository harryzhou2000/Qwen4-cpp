"""Compare live and matched-continuation DFlash2 throughput using public CSVs."""

import csv
from pathlib import Path
from statistics import mean
from xml.etree.ElementTree import fromstring

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"


def pair(build, source):
    path = BASE / ("tree-replay.csv" if source else "tree-live.csv")
    with path.open(encoding="utf8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if (
                r["engine"] == build and r["source"] == source
                if source
                else r["case"] == build + "-int8" and r["tag"] in ("ta", "tb")
            )
        ]
    assert len(rows) == 2 and len({r["text_sha256"] for r in rows}) == 1
    return mean(float(r["tps"]) for r in rows), rows[0]["text_sha256"]


def render():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="320" viewBox="0 0 840 320">',
        "<title>Adaptive tree vs linear DFlash2 on RTX 4080</title>",
        '<rect width="840" height="320" fill="#f8fafc"/>',
        '<g font-family="Arial,sans-serif" font-size="15" fill="#16324a">',
        '<text x="22" y="32" font-size="21" font-weight="bold">Branching improved replay speed and slowed live generation</text>',
        '<text x="22" y="60">RTX 4080 · Seppia IQ4 · 32K cached + 8K Django · Two trials per dot · Output tokens/s</text>',
        '<circle cx="28" cy="89" r="6" fill="#485987"/><text x="42" y="94">Linear</text>',
        '<circle cx="125" cy="89" r="6" fill="#008274"/><text x="139" y="94">Adaptive tree</text>',
        '<text x="753" y="94" font-weight="bold">Change</text>',
    ]

    def x(v):
        return round(260 + (v - 340) * 8.8)

    for v in range(340, 391, 10):
        svg.append(
            f'<path stroke="#d4dee6" d="M{x(v)} 112v142"/><text x="{x(v)}" y="274" text-anchor="middle">{v}</text>'
        )
    for i, (label, source) in enumerate(
        (
            ("Live generation", ""),
            ("Replay · qwen4_fast text", "wide"),
            ("Replay · Seppia text", "seppia"),
        )
    ):
        y = 134 + i * 49
        a, orig = pair("tailfork", source)
        b, test = pair("treecost", source)
        assert (orig == test) == bool(source)
        lo, hi = sorted((a, b))
        assert 340 < lo < hi < 390
        color = "#00685e" if b > a else "#a43725"
        svg.extend(
            [
                f'<text x="22" y="{y + 5}">{label}</text>',
                f'<path stroke="#94b6bb" stroke-width="4" d="M{x(a)} {y}H{x(b)}"/>',
                f'<circle cx="{x(a)}" cy="{y}" r="7" fill="#485987"/><circle cx="{x(b)}" cy="{y}" r="7" fill="#008274"/>',
                f'<text x="{x(lo) - 13}" text-anchor="end" y="{y + 5}">{lo:.1f}</text>',
                f'<text x="{x(hi) + 13}" y="{y + 5}">{hi:.1f}</text>',
                f'<text x="757" y="{y + 5}" font-weight="bold" fill="{color}">{b / a - 1:+.1%}</text>',
            ]
        )
    svg.append(
        '<text x="22" y="305" fill="#455e70">Live answers differed. Each replay verified the same 4,096 token IDs and streamed bytes.</text></g></svg>'
    )
    data = "".join(svg).encode("utf8")
    fromstring(data)
    assert len(data) < 5000
    (BASE / "tree.svg").write_bytes(data)


if __name__ == "__main__":
    render()
