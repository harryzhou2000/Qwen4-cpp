"""Render paired comparisons offline from exported Seppia results."""

import csv
from math import comb
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "docs/benchmarks/followup"
MODES = ("plain-0", "dflash2-7", "mtp-3")


def paired(a, b):
    wins, losses = [], []
    changed = 0
    for i in range(164):
        assert a[i]["prompt"] == b[i]["prompt"]
        changed += a[i]["sha256"] != b[i]["sha256"]
        x, y = a[i]["result"] == "pass", b[i]["result"] == "pass"
        if x != y:
            (wins if y else losses).append(i)
    n = len(wins) + len(losses)
    p = min(
        1, 2 * sum(comb(n, i) for i in range(min(len(wins), len(losses)) + 1)) / 2**n
    )
    return changed, wins, losses, p


def render():
    groups = {}
    with (DEST / "precision.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            key = (r["build"], r["mode"], r["dense"], r["kv"])
            group = groups.setdefault(key, {})
            i = int(r["task"])
            assert i not in group
            group[i] = r
    assert len(groups) == 27 and all(set(g) == set(range(164)) for g in groups.values())

    def data(mode, d="fp8", k="fp8", build="release"):
        return groups[build, mode, d, k]

    def score(g):
        return sum(r["result"] == "pass" for r in g.values())

    def ids(seq):
        return ", ".join(map(str, seq)) or "–"

    lines = [
        "# Seppia IQ4 HumanEval precision controls",
        "",
        "Each score counts first-attempt passes out of 164. Changes compare raw completion hashes. Gains and losses list task IDs. The two-sided exact McNemar p-values are descriptive, without correction for multiple comparisons. See [protocol and interpretation](precision.md).",
        "",
    ]

    def table(label):
        lines.extend(
            [
                "## " + label,
                "",
                "| Mode | Comparison | Passes | Text changes | Gains | Losses | p |",
                "|---|---|---:|---:|---|---|---:|",
            ]
        )

    def line(mode, label, a, b):
        changed, w, l, p = paired(a, b)
        lines.append(
            f"| {mode} | {label} | {score(a)} → {score(b)} | {changed} | {ids(w)} | {ids(l)} | {p:.3f} |"
        )

    table("Release defaults, relative to FP8 dense and FP8 KV (DFlash2 follows dense)")
    for mode in MODES:
        for d, k in (("bf16", "fp8"), ("fp8", "bf16"), ("bf16", "bf16")):
            line(mode, f"{d} dense, {k} KV", data(mode), data(mode, d, k))
    lines.append("")
    table("DFlash2 with explicit precision controls")
    mode = "dflash2-7"
    for k in ("fp8", "bf16"):
        f = data(mode, "fp8", k)
        b = data(mode, "bf16", k, "fixed")
        line(mode, f"{k} KV, INT8 draft, FP8 → BF16 dense", f, b)
        line(
            mode,
            f"{k} KV, FP8 dense, INT8 → BF16 draft",
            f,
            data(mode, "fp8", k, "fixed"),
        )
        line(mode, f"{k} KV, BF16 dense, INT8 → BF16 draft", b, data(mode, "bf16", k))
    lines.append("")
    table("Source builds, FP8 dense and FP8 KV")
    for mode in MODES:
        s = data(mode, build="stock")
        line(mode, "Release → local stock", data(mode), s)
        line(mode, "Local stock → bf16prefill", s, data(mode, build="bf16prefill"))
        if mode != "plain-0":
            line(mode, "Local stock → snap32", s, data(mode, build="snap32"))
    lines.append("")
    table("BF16 PLE projections only, FP8 target KV and INT8 DFlash2 draft")
    for mode in MODES:
        ple = data(mode, build="plebf16")
        dense = data(mode, "bf16", build="fixed" if mode == "dflash2-7" else "release")
        stock = data(mode, build="stock")
        if mode == "dflash2-7":
            assert all(
                r["dflash_draft"] == "int8"
                for group in (stock, ple, dense)
                for r in group.values()
            )
        line(mode, "Local stock → BF16 PLE only", stock, ple)
        line(mode, "BF16 PLE only → BF16 dense", ple, dense)
    lines.append("")
    table("Speculation relative to plain at the same precision")
    for d, k in (("fp8", "fp8"), ("bf16", "fp8"), ("fp8", "bf16"), ("bf16", "bf16")):
        for mode in MODES[1:]:
            line(mode, f"{d} dense, {k} KV", data(MODES[0], d, k), data(mode, d, k))
    for build in ("stock", "snap32"):
        for mode in MODES[1:]:
            line(
                mode,
                f"Local stock plain → {build}",
                data(MODES[0], build="stock"),
                data(mode, build=build),
            )
    (DEST / "precision-pairs.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    render()
