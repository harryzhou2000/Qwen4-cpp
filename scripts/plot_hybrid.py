"""Draw the paired live and matched-continuation summaries from committed CSVs."""

import csv
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def chart():
    live = read("hybrid-live")
    fixed = read("hybrid-replay")
    repeated = {
        r["case"]: float(r["distinct_512_pct"]) for r in read("hybrid-repetition")
    }
    he = read("hybrid-he") + read("tree-path-he") + read("qsa-tail-he")
    names = {
        "path": "Branch order",
        "tailfork": "Linear",
        "repair": "Repair",
        "budget": "Cost-aware",
        "batch": "Tiled head",
        "bridge": "Direct copy",
        "lattice": "Lattice ×6",
        "resident": "Resident BF16",
        "graph": "Graph result",
        "packed": "Cached FP8 ×4",
    }
    cases = []
    for key, label in names.items():
        case = key + "-int8"
        tags = ("hxrefa", "hxrefb", "hxfinala", "hxfinalb")
        if key in ("lattice", "packed"):
            tags += (
                "hxfinalcachea",
                "hxfinalcacheb",
                "hxfinalconfirma",
                "hxfinalconfirmb",
            )
        pairs = [r for r in live if r["case"] == case and r["tag"] in tags]
        if not pairs:
            continue
        assert len(pairs) == {"lattice": 6, "packed": 4}.get(key, 2)
        obs = [r for r in fixed if r["engine"] == key and r["tag"] in ("ref", "final")]
        assert len(obs) == 4
        tests = [r for r in he if r["case"] == case]
        assert len(tests) == 164
        tps = [mean(float(r["tps"]) for r in pairs)]
        for source in ("wide", "seppia"):
            tps.append(mean(float(r["tps"]) for r in obs if r["source"] == source))
        cases.append(
            (
                label,
                tps,
                mean(float(r["ttft_ms"]) for r in pairs),
                sum(r["result"] == "pass" for r in tests),
                repeated[case],
            )
        )
    h = 146 + len(cases) * 37
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 930 {h}" font-family="system-ui,sans-serif" font-size="14" fill="#172737">',
        '<rect width="100%" height="100%" fill="#f7fafc"/>',
        '<text x="18" y="27" font-size="18" font-weight="700">IQ4 on RTX 4080 · Cached 32K + 8K Django · Reasoning throughput</text>',
        '<text x="18" y="53">Mean tok/s</text><text x="137" y="53" fill="#006552">● Live</text>',
        '<text x="220" y="53" fill="#335bb2">◆ qwen4_fast text</text>',
        '<text x="390" y="53" fill="#a14412">■ Seppia text</text>',
        '<text x="617" y="79">Live</text><text x="681" y="79">TTFT</text>',
        '<text x="760" y="79">HE /164</text><text x="841" y="79">Distinct</text>',
    ]

    def x(v):
        return round(150 + (v - 300) * 2.85)

    for tick in (300, 325, 350, 375, 400, 425, 445):
        out.append(
            f'<path stroke="#c2d0dc" d="M{x(tick)} 87v{37 * len(cases)}"/><text x="{x(tick)}" y="79" text-anchor="middle">{tick}</text>'
        )
    for i, (name, (a, b, c), ttft, passed, distinct) in enumerate(cases):
        y = 106 + i * 37
        out.append(
            f'<text x="18" y="{y + 5}">{name}</text><path fill="#335bb2" d="M{x(b)} {y - 12}l5 5-5 5-5-5Z"/><path fill="#a14412" d="M{x(c) - 4} {y + 3}h8v8h-8Z"/><circle fill="#006552" cx="{x(a)}" cy="{y}" r="5"/>'
        )
        out.append(
            f'<text y="{y + 5}"><tspan x="617">{a:.1f}</tspan><tspan x="681">{ttft:.0f} ms</tspan><tspan x="760">{passed}</tspan><tspan x="841">{distinct:.1f}%</tspan></text>'
        )
    out.append(
        f'<text x="18" y="{h - 18}">Distinct measures unique 512-character windows. Matched runs force text after verification. Only live runs count toward speed targets.</text></svg>'
    )
    svg = "".join(out) + "\n"
    ElementTree.fromstring(svg)
    assert len(svg.encode()) < 5000
    (ROOT / "hybrid.svg").write_bytes(svg.encode())


if __name__ == "__main__":
    chart()
