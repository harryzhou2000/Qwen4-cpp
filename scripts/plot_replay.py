"""Offline paired throughput plot with one scale for both supplied streams."""

import csv
from pathlib import Path
from statistics import mean
from xml.etree.ElementTree import fromstring

HERE = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"
NAMES = {
    "seppia": "Seppia BF16 dense",
    "suffix": "Seppia + wide lookup",
    "guard": "Seppia + guarded lookup",
    "linear8": "qwen4_fast fixed linear",
    "linear": "Adaptive linear",
    "adaptive": "Adaptive tree",
    "wide": "Full tree",
    "hybrid": "Full tree + lookup",
}


def render():
    with (HERE / "crossed-replay.csv").open(encoding="utf8") as f:
        rows = [r for r in csv.DictReader(f) if r["tag"] == "cross"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="870" height="430" viewBox="0 0 870 430">',
        "<title>Paired RTX 4080 decode rates on two fixed 4096-token Django continuations</title>",
        '<rect width="870" height="430" fill="#f8fafc"/>',
        '<g font-family="Arial,sans-serif" font-size="15" fill="#17344d">',
        '<text x="22" y="33" font-size="21" font-weight="bold">How fast is decode on identical tokens?</text>',
        '<text x="22" y="59">RTX 4080 · 32K cached + 8K input · Two runs per cell · Output tokens per second</text>',
        '<g font-weight="bold"><text x="22" y="96">Verification policy</text>',
        '<text x="248" y="96" fill="#266693">qwen4_fast continuation</text>',
        '<text x="558" y="96" fill="#087063">Seppia continuation</text></g>',
        '<path stroke="#c4d1dd" d="M22 107H848M22 211H848"/>',
    ]
    for i, (case, label) in enumerate(NAMES.items()):
        y = 131 + i * 34
        svg.append(f'<text x="22" y="{y}">{label}</text>')
        for source, x, color in (("wide", 248, "#3976a6"), ("seppia", 558, "#128274")):
            pair = [
                float(r["tps"])
                for r in rows
                if r["source"] == source and r["engine"] == case
            ]
            assert len(pair) == 2
            v = mean(pair)
            svg.append(
                f'<path stroke="{color}" stroke-width="14" d="M{x} {y - 5}h{v * 0.5:.1f}"/>'
            )
            svg.append(f'<text x="{x + 237}" y="{y}">{v:.1f}</text>')
    svg.append(
        '<text x="22" y="407" fill="#465e70">Diagnostic replay supplies the next token after verification. Only live generation is graded.</text></g></svg>'
    )
    content = "".join(svg).encode()
    fromstring(content)
    assert len(content) < 5000
    (HERE / "crossed-replay.svg").write_bytes(content)


def live():
    """Plot the six live Django requests for each selected serving profile."""

    def read(name):
        with (HERE / (name + ".csv")).open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    series = (
        (
            "Seppia BF16 dense",
            "#38568c",
            "stock-int8",
            "seppia-curve-matrix",
            "seppia-decode-he",
        ),
        (
            "Wide hybrid",
            "#0b826f",
            "256-5-0-2048-1-ldsm",
            "hybrid-ldsm-matrix",
            "attention-humaneval",
        ),
        (
            "Mixed hybrid",
            "#b95520",
            "256-5-0-2048-1-3-mix4-fp8",
            "hybrid-mixed-ldsm-matrix",
            "mixed-draft-he",
        ),
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="890" height="416" viewBox="0 0 890 416">',
        "<title>Live IQ4 timing by cached Django prefix length</title>",
        '<rect width="890" height="416" fill="#f8fafc"/>',
        '<g font-family="Arial,sans-serif" font-size="14" fill="#17344d">',
        '<text x="22" y="33" font-size="21" font-weight="bold">RTX 4080 · IQ4 live generation by cached prefix</text>',
        '<text x="22" y="60">One Django run per depth · 8K new input · Legend shows the separate HumanEval pass count</text>',
    ]
    for x, title, step, lo in (
        (64, "Time to first token (s) ↓", 0.2, 0.6),
        (499, "Decode (tokens/s) ↑", 50, 250),
    ):
        svg.append(f'<text x="{x}" y="134" font-weight="bold">{title}</text>')
        for i in range(5):
            y = 345 - i * 46
            svg.append(
                f'<path stroke="#d9e1eb" d="M{x} {y}h340"/><text x="{x - 11}" text-anchor="end" y="{y + 5}">{lo + step * i:g}</text>'
            )
        for i, k in enumerate(("0", "32K", "64K", "128K", "256K", "512K")):
            svg.append(
                f'<text x="{x + 68 * i}" y="369" text-anchor="middle">{k}</text>'
            )
    for i, (label, color, case, matrix, he) in enumerate(series):
        x = (23, 343, 600)[i]
        rows = [r for r in read(matrix) if r["task"] == "swe" and r["variant"] == case]
        scores = [r for r in read(he) if r["case"] == case]
        assert len(scores) == 164 and [int(r["k"]) for r in rows] == [
            0,
            32,
            64,
            128,
            256,
            512,
        ]
        count = sum(r["result"] == "pass" for r in scores)
        svg.append(
            f'<g fill="{color}"><path d="M{x} 88h25" stroke="{color}" stroke-width="4"/><text x="{x + 32}" y="93">{label} · {count}/164</text>'
        )
        for key, x, step, lo in (("ttft", 64, 0.2, 0.6), ("tps", 499, 50, 250)):
            pts = [
                (x + 68 * j, 345 - (float(r[key]) - lo) * 46 / step)
                for j, r in enumerate(rows)
            ]
            path = " ".join(f"{u},{v:.1f}" for u, v in pts)
            svg.append(
                f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.7"/>'
            )
            svg.extend(f'<circle cx="{u}" cy="{v:.1f}" r="4"/>' for u, v in pts)
        svg.append("</g>")
    svg.append(
        '<text x="22" y="400" fill="#465e70">Both qwen4_fast profiles use matrix loads and a Q4 draft. Outputs differ across profiles.</text></g></svg>'
    )
    data = "".join(svg).encode()
    fromstring(data)
    assert len(data) < 5000, len(data)
    (HERE / "attention.svg").write_bytes(data)


if __name__ == "__main__":
    render()
    live()
