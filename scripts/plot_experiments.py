"""Render the 32K comparison from tracked counters, using the standard library."""

import csv
from pathlib import Path
from statistics import mean
from xml.etree.ElementTree import fromstring

HERE = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"
WIDE = "256-5-0-2048-1"
NAMES = {
    WIDE: "qwen4_fast wide",
    WIDE + "-fp8": "Wide + FP8",
    WIDE + "-3-fp8": "Wide + FP8, BF16 GDN input",
    "release-int4": "Seppia release, INT4 draft",
    "stock-int8": "Seppia stock, INT8 draft",
    "curve-int8": "Seppia curve, INT8 draft",
    "stock-bf16": "Seppia stock, BF16 draft",
    "curve-bf16": "Seppia curve, BF16 draft",
}


def read(*files):
    for stem in files:
        with (HERE / (stem + ".csv")).open(encoding="utf8") as f:
            yield from csv.DictReader(f)


def render():
    speed = list(read("fp8-pairs", "seppia-decode"))
    scores = list(read("fp8-humaneval", "tuned-humaneval", "seppia-decode-he"))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="850" height="413" viewBox="0 0 850 413">',
        "<title>IQ4 on RTX 4080, paired Django speed and HumanEval passes</title>",
        '<rect width="850" height="413" fill="#f8fafc"/>',
        '<g font-family="Arial,sans-serif" font-size="15" fill="#17344d">',
        '<text x="22" y="34" font-size="21" font-weight="bold">RTX 4080 · IQ4 · 32K cached + 8K Django input</text>',
        '<text x="22" y="59">Means of two 4,096-token runs · Seppia uses BF16 dense and FP8 KV</text>',
        '<g font-weight="bold"><text x="22" y="94">Configuration</text>',
        '<text x="265" y="94">TTFT (ms) ↓</text><text x="485" y="94">Decode (tok/s) ↑</text>',
        '<text x="710" y="94">HumanEval ↑</text></g>',
        '<path stroke="#c4d1dd" d="M22 105H827M22 215H827"/>',
    ]
    for i, (case, label) in enumerate(NAMES.items()):
        rows = [r for r in speed if r["case"] == case and r["tokens"] == "4096"]
        grades = [r for r in scores if r["case"] == case]
        assert len(rows) == 2 and len(grades) == 164
        passed = sum(r["result"] == "pass" for r in grades)
        ms = mean(float(r["ttft_ms"]) for r in rows)
        rate = mean(float(r["tps"]) for r in rows)
        y = 130 + i * 36
        svg.extend(
            (
                f'<text x="22" y="{y}">{label}</text>',
                f'<path stroke="#3976a6" stroke-width="14" d="M265 {y - 5}h{ms * 0.15:.1f}"/>',
                f'<path stroke="#128274" stroke-width="14" d="M485 {y - 5}h{rate * 0.35:.1f}"/>',
                f'<text x="419" y="{y}">{ms:.0f}</text>',
                f'<text x="636" y="{y}">{rate:.1f}</text>',
                f'<text x="713" y="{y}">{passed} / 164</text>',
            )
        )
    svg.append("</g></svg>")
    data = "".join(svg).encode()
    fromstring(data)
    assert len(data) < 5000
    (HERE / "experiments.svg").write_bytes(data)


if __name__ == "__main__":
    render()
