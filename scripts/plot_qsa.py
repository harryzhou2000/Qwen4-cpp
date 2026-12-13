"""Build the standalone paired decode plot using public CSVs only."""

import csv
from pathlib import Path
from statistics import mean
from xml.etree.ElementTree import fromstring

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"


def pair(build, source):
    with (BASE / ("qsa-tail-replay.csv" if source else "qsa-tail.csv")).open() as f:
        if source:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["engine"] == build and r["source"] == source
            ]
        else:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["case"] == build + "-int8" and r["tag"] in ("c", "d")
            ]
    assert len(rows) == 2
    return mean(float(r["tps"]) for r in rows), {r["text_sha256"] for r in rows}


def render():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="840" height="320" viewBox="0 0 840 320">',
        "<title>Shared expert overlap on RTX 4080 at 32K cached plus 8K new input</title>",
        '<rect width="840" height="320" fill="#f8fafc"/>',
        '<g font-family="Arial,sans-serif" font-size="15" fill="#16324a">',
        '<text x="22" y="33" font-size="21" font-weight="bold">Seppia gained about 10 tokens/s on each continuation</text>',
        '<text x="22" y="60">RTX 4080   ·   IQ4   ·   32K cached + 8K Django   ·   Two trials per dot   ·   Output tokens/s</text>',
        '<circle cx="28" cy="89" r="6" fill="#485987"/><text x="42" y="94">One stream</text>',
        '<circle cx="183" cy="89" r="6" fill="#008274"/><text x="197" y="94">Two streams</text>',
        '<text x="754" y="94" font-weight="bold">Change</text>',
    ]

    def x(v):
        return round(256 + (v - 330) * 8.8, 1)

    for value in range(330, 381, 10):
        pos = x(value)
        svg.append(
            f'<path stroke="#d4dee6" d="M{pos} 112v142"/><text x="{pos}" y="274" text-anchor="middle">{value}</text>'
        )
    for i, (name, source) in enumerate(
        (
            ("Live generation", ""),
            ("Replay · qwen4_fast text", "wide"),
            ("Replay · Seppia text", "seppia"),
        )
    ):
        y = 134 + i * 49
        a, ref = pair("tailcurve", source)
        b, test = pair("tailfork", source)
        assert len(ref) == 1 and ref == test and 330 < a < b < 380
        svg.extend(
            [
                f'<text x="22" y="{y + 5}">{name}</text>',
                f'<path stroke="#94b6bb" stroke-width="4" d="M{x(a)} {y}H{x(b)}"/>',
                f'<circle cx="{x(a)}" cy="{y}" r="7" fill="#485987"/><circle cx="{x(b)}" cy="{y}" r="7" fill="#008274"/>',
                f'<text text-anchor="end" x="{x(a) - 13}" y="{y + 5}">{a:.1f}</text>',
                f'<text x="{x(b) + 13}" y="{y + 5}">{b:.1f}</text>',
                f'<text x="759" y="{y + 5}" font-weight="bold" fill="#00685e">{b / a - 1:+.1%}</text>',
            ]
        )
    svg.append(
        '<text x="22" y="305" fill="#455e70">Within each row, all four outputs matched. Only the first row measures free generation.</text></g></svg>'
    )
    data = "".join(svg).encode("utf8")
    fromstring(data)
    assert len(data) < 5000
    (BASE / "qsa-schedule.svg").write_bytes(data)


if __name__ == "__main__":
    render()
