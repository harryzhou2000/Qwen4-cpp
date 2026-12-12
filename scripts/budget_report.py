"""Offline validation and paired plots for the measured board budget."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/followup"
DEPTHS = [0, 32, 64, 128, 256, 512]
ENGINES = ["qwen4_fast", "seppia", "strata", "llama"]
LABELS = ["qwen4_fast", "Seppia", "Strata", "llama.cpp"]
PROFILES = [
    f"{e}-{m}"
    for e in ENGINES
    for m in ["plain-0", "mtp-3", "dflash2-7"]
    if e != "qwen4_fast" or m != "mtp-3"
]


def read(path):
    with (BASE / path).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["task"], int(r["k"]), int(r["trial"])


def speed(rows):
    return sum(int(r["tokens"]) - 1 for r in rows) / sum(
        float(r["elapsed"]) - float(r["ttft"]) for r in rows
    )


def load(partial):
    high = defaultdict(dict)
    for r in read("../coding/measurements.csv"):
        if (
            r["stage"] == "main"
            and (r["engine"] != "llama" or r["task"] == "swe")
            or r["stage"] == "he"
        ):
            high["-".join([r["engine"], r["method"], r["cap"]])][key(r)] = r
    attempts = {r["run"]: r for r in read("attempts.csv")}
    low = defaultdict(dict)
    for r in read("budget.csv"):
        a = attempts[r["run"]]
        p = a["profile"]
        assert (
            a["accepted"] == "1"
            and a["status"] in ("ok", "runtime limit")
            and 0 < int(a["peak_mib"]) <= 16384
        )
        assert int(a["ctx"]) == 536576 and int(a["samples"]) > 0
        task, k, _t = key(r)
        assert abs(speed([r]) - float(r["tps"])) < 0.15
        assert 1 < int(r["tokens"]) <= int(r["limit"]) and 0 < float(r["ttft"]) < float(
            r["elapsed"]
        )
        assert int(r["cached"]) - k * 1024 in ((0, 22) if k else (0,))
        assert int(r["prompt"]) == int(high[p][key(r)]["prompt"])
        assert bool(int(r["rchunks"])) == (task == "swe")
        if k:
            assert float(r["prime_s"]) > 0
        if task != "swe" and r["run"].startswith("long_"):
            continue
        assert key(r) not in low[p]
        low[p][key(r)] = r
    if not partial:
        assert set(high) == set(low) == set(PROFILES)
        for p in PROFILES:
            assert set(high[p]) == set(low[p]) and len(low[p]) == 15, (
                p,
                high[p].keys() - low[p].keys(),
            )
    return high, low, attempts


def summary(high, low, attempts):
    lines = [
        "# Measured 16 GiB budget",
        "",
        "SWE cells show first generated delta in seconds / decode tokens per second. K = 1,024 cached tokens before the fixed 8,192-token message. HE uses three passes per task, pooled decode speed and median TTFT. Peak includes startup and other board use.",
        "",
        "| Profile | Peak MiB | HE tok/s | HE ms | "
        + " | ".join(f"{k}K" for k in DEPTHS)
        + " |",
        "|---|" + "---:|" * 9,
    ]
    extra = [
        "",
        "## Comparison with the 32 GiB run",
        "",
        "Both configurations reserve 536,576 positions. Each cell is budgeted decode speed as a percentage of full-memory speed. The last column gives budgeted 512K priming seconds, which can include earlier prefix reuse.",
        "",
        "| Profile | HE | " + " | ".join(f"{k}K" for k in DEPTHS) + " | Prime s |",
        "|---|" + "---:|" * 8,
    ]
    for p in PROFILES:
        if p not in low:
            continue
        g = low[p]
        he = [r for r in g.values() if r["task"] != "swe"]
        ref = [r for r in high[p].values() if r["task"] != "swe"]
        peak = max(int(attempts[r["run"]]["peak_mib"]) for r in g.values())
        cells = [
            p,
            str(peak),
            f"{speed(he):.1f}",
            f"{1000 * median(float(r['ttft']) for r in he):.1f}",
        ]
        ratios = [p, f"{100 * speed(he) / speed(ref):.0f}%"]
        for k in DEPTHS:
            r = g.get(("swe", k, 0))
            cells.append(
                f"{float(r['ttft']):.2f} / {float(r['tps']):.1f}" if r else "—"
            )
            ratios.append(
                f"{100 * float(r['tps']) / float(high[p]['swe', k, 0]['tps']):.0f}%"
                if r
                else "—"
            )
        ratios.append(f"{float(r['prime_s']):.1f}" if r else "—")
        lines.append("| " + " | ".join(cells) + " |")
        extra.append("| " + " | ".join(ratios) + " |")
    (BASE / "performance.md").write_text(
        "\n".join(lines + extra) + "\n", encoding="utf8"
    )


def plot(high, low, k):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 412" width="820" height="412">',
        '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" font-size="14" fill="#20314d">',
        f'<text x="16" y="26" font-size="18" font-weight="bold">Decode tokens/s · {k}K cached + 8K fresh</text>',
        '<text x="495" y="26" fill="#056858">● 16 GiB budget</text><text x="654" y="26" fill="#5c7394">● 32 GiB board</text>',
    ]
    for j, p in enumerate(PROFILES):
        if p not in low or ("swe", k, 0) not in low[p]:
            continue
        y = 56 + 31 * j
        e, m, _n = p.split("-")
        name = (
            LABELS[ENGINES.index(e)]
            + " "
            + {"plain": "plain", "mtp": "MTP", "dflash2": "DFlash2"}[m]
        )
        a, b = [float(d[p]["swe", k, 0]["tps"]) for d in (low, high)]
        x, z = 182 + 1.39 * a, 182 + 1.39 * b
        lines.append(
            f'<text x="16" y="{y + 4}">{name}</text><path d="M182 {y}H{z:.1f}" stroke="#bacce1" stroke-width="11"/><path d="M182 {y}H{x:.1f}" stroke="#056858" stroke-width="8"/><text x="707" y="{y + 4}">{a:.0f} / {b:.0f}</text>'
        )
    lines.append("</g></svg>")
    content = "".join(lines) + "\n"
    assert len(content.encode()) < 5000
    (BASE / f"budget-{k}.svg").write_text(content, encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    high, low, attempts = load(parser.parse_args().partial)
    summary(high, low, attempts)
    for k in [64, 512]:
        plot(high, low, k)
    print(sum(map(len, low.values())), "validated requests")
