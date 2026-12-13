"""Regenerate the 32K cached IQ4 comparison from public measurements only."""

import csv
from pathlib import Path
from statistics import mean
from xml.etree.ElementTree import fromstring

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"
CASES = [
    ("Seppia · stock", "stock-int8", "seppia-decode", "seppia-decode-he"),
    ("Seppia · two streams", "tailfork-int8", "tree-path-live", "qsa-tail-he"),
    ("Seppia · adaptive tree", "treecost-int8", "tree-path-live", "tree-he"),
    ("Seppia · branch order", "path-int8", "tree-path-live", "tree-path-he"),
    (
        "qwen4_fast · mixed",
        "256-5-0-2048-1-3-mix4-fp8",
        "mixed-draft-pairs",
        "mixed-draft-he",
    ),
    (
        "qwen4_fast · wide",
        "256-5-0-2048-1-ldsm",
        "attention-pairs",
        "attention-humaneval",
    ),
]


def load(file, case):
    with (ROOT / (file + ".csv")).open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f) if r["case"] == case]


def data():
    for label, case, perf, he in CASES:
        pair = [r for r in load(perf, case) if r["tokens"] == "4096"]
        tasks = load(he, case)
        assert len(pair) == 2 and len({r["text_sha256"] for r in pair}) == 1
        assert all((r["prompt"], r["tokens"]) == ("40995", "4096") for r in pair)
        assert all(
            r["cached"] == ("32768" if case.startswith("256-") else "32790")
            for r in pair
        )
        assert sorted(int(r["task"]) for r in tasks) == list(range(164))
        assert all(r["cached"] == "0" for r in tasks)
        yield (
            label,
            mean(float(r["ttft_ms"]) for r in pair),
            mean(float(r["tps"]) for r in pair),
            sum(r["result"] == "pass" for r in tasks),
        )


def render():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="860" height="390" viewBox="0 0 860 390">',
        "<title>Qwen4-35B-A3B IQ4 on the 32 GiB RTX 4080</title>",
        '<rect width="860" height="390" fill="#f6f9fc"/>',
        '<g font-family="Arial,sans-serif" font-size="15" fill="#16324a">',
        '<text x="20" y="32" font-size="22" font-weight="bold">Qwen4 IQ4 on the RTX 4080</text>',
        '<text x="20" y="59">32K cached + 8K Django · Two live requests per setting · One greedy attempt per HumanEval task</text>',
        '<g font-weight="bold"><text x="20" y="94">Worker</text><text x="212" y="94">First token, ms ↓</text>',
        '<text x="466" y="94">Output, tok/s ↑</text><text x="712" y="94">HumanEval ↑</text></g>',
    ]
    for i, (label, ttft, tps, passed) in enumerate(data()):
        y = 123 + i * 40
        print(label, round(ttft, 2), round(tps, 2), passed)
        parts.extend(
            [
                f'<text x="20" y="{y + 5}">{label}</text>',
                f'<rect x="212" y="{y - 7}" width="{round(ttft * 0.184)}" height="14" rx="3" fill="#536c9f"/>',
                f'<text x="398" y="{y + 5}">{ttft:.0f}</text>',
                f'<rect x="466" y="{y - 7}" width="{round(tps * 0.38)}" height="14" rx="3" fill="#087d73"/>',
                f'<text x="650" y="{y + 5}">{tps:.1f}</text>',
                f'<text x="726" y="{y + 5}" font-weight="bold">{passed}/164</text>',
            ]
        )
    parts.append(
        '<text x="20" y="370" fill="#455e70">Stock and qwen4_fast are earlier pairs. Each worker generated its own answer. Both bar scales start at zero.</text></g></svg>'
    )
    payload = "".join(parts).encode("utf8")
    fromstring(payload)
    assert len(payload) < 5000
    (ROOT / "tree-path.svg").write_bytes(payload)


if __name__ == "__main__":
    render()
