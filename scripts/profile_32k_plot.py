"""Rebuild the compact prefill chart from the public kernel counters."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"
groups = {
    "Routed expert GEMMs": ("Experts", "#2455a5"),
    "GEMM and split-K": ("GEMM + casts", "#008273"),
    "Sparse attention": ("Sparse attention", "#e8a343"),
    "Index scoring and selection": ("Index", "#b45076"),
    "GDN WY": ("GDN WY", "#7670bd"),
    "Other": ("Other", "#bac6d5"),
}
data = defaultdict(Counter)
with (DEST / "profile32-kernels.csv").open(encoding="utf8") as f:
    for r in csv.DictReader(f):
        g = r["group"]
        if g == "Projection conversions":
            g = "GEMM and split-K"
        assert g in groups
        data[r["trace"]][g] += float(r["kernel_ms"])

svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 278" font-family="Segoe UI,Arial,sans-serif" fill="#172b46" font-size="14">',
    '<rect width="910" height="278" fill="white" rx="12"/>',
    '<text x="20" y="32" font-size="20" font-weight="bold">GPU prefill kernels · 32K cached + 8K input</text>',
    '<text x="20" y="56">Summed kernel durations in ms · RTX 4080 · IQ4 · 536,576-token capacity</text>',
]
for i, (tag, label) in enumerate(
    (
        ("q1", "qwen4_fast · 512"),
        ("q2", "qwen4_fast · 2,048"),
        ("s2", "Seppia · 2,048"),
    )
):
    y, x = 80 + i * 46, 170
    svg.append(f'<text x="20" y="{y + 20}">{label}</text>')
    for g, (title, color) in groups.items():
        ms = data[tag][g]
        width = ms * 0.39
        svg.append(
            f'<rect x="{x:.1f}" y="{y}" width="{width:.1f}" height="30" fill="{color}"><title>{title} {ms:.1f} ms</title></rect>'
        )
        if g == "Routed expert GEMMs":
            svg.append(
                f'<text x="{x + width / 2:.1f}" y="{y + 20}" fill="white" text-anchor="middle">{ms:.0f}</text>'
            )
        x += width
    svg.append(
        f'<text x="{x + 9:.1f}" y="{y + 20}" font-weight="bold">{sum(data[tag].values()):,.0f}</text>'
    )
for x, (title, color) in zip(
    (20, 148, 317, 501, 611, 747), groups.values(), strict=True
):
    svg.append(
        f'<rect x="{x}" y="235" width="14" height="14" rx="3" fill="{color}"/><text x="{x + 21}" y="247">{title}</text>'
    )
svg.append("</svg>")
content = "".join(svg)
assert len(content.encode()) < 5000
(DEST / "profile32.svg").write_text(content, encoding="utf8")
