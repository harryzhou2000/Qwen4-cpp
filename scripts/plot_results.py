"""Rebuild the matched 4080 charts from the committed CSV, offline."""

import csv
import math
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/2026-12-12-unsloth"
with BASE.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
ink = "#102942"
blue = "#20549d"
green = "#006e63"
groups = [
    ("seppia", "Seppia", ["dflash2", "plain", "mtp"]),
    ("qwen4_fast", "qwen4_fast", ["dflash2", "plain"]),
    ("llama", "llama.cpp", ["dflash2", "plain", "mtp"]),
]
depths = [32, 64, 128, 512]
methods = {"dflash2": "DFlash2", "plain": "Plain", "mtp": "MTP"}


def average(engine, mode, quant, depth, workload, metric):
    values = {}
    for row in rows:
        if (row["engine"], row["method"], row["quant"], int(row["prefix_target"])) != (
            engine,
            mode,
            quant,
            depth * 1024,
        ):
            continue
        task = row["workload"]
        if (
            task in values
            or int(row["cached_tokens"]) < depth * 1024
            or int(row["output_tokens"]) != 128
        ):
            raise ValueError(f"Unexpected measurement: {row}")
        values[task] = float(row[metric])
    if set(values) != {"code", "books"}:
        raise ValueError(
            f"Missing paired measurements: {engine} {mode} {quant} {depth}"
        )
    return mean(values.values()) if workload == "mean" else values[workload]


def chart(work):
    fig = plt.figure(figsize=(13.4, 9.15), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1340)
    ax.set_ylim(915, 0)
    ax.axis("off")

    def put(x, y, label, size=11, color=ink, bold=False, center=False):
        ax.text(
            x,
            y,
            label,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            ha="center" if center else "left",
            va="center",
        )

    put(
        44,
        36,
        "QWEN4-35B-A3B     /     RTX 4080  ·  32 GiB     /     12 DEC 2026",
        10,
        blue,
        True,
    )
    put(
        42,
        83,
        {
            "mean": "Cached follow-ups across four context depths",
            "code": "Code review  /  Inference engine source",
            "books": "Comparative reading  /  Book excerpts",
        }[work],
        23,
        ink,
        True,
    )
    put(
        44,
        126,
        (
            "Mean of code and books"
            if work == "mean"
            else "One request per configuration"
        )
        + "   ·   8,192 new input tokens   ·   128 output tokens   ·   Darker cells are better within each metric",
        11,
        "#486177",
    )
    starts = [405, 866]
    for x, label, c in zip(
        starts,
        ["First visible text  /  seconds  ↓", "Output  /  tokens per second  ↑"],
        [blue, green],
    ):
        put(x, 176, label, 14, c, True)
        for j, n in enumerate(depths):
            put(x + 52 + j * 108, 214, str(n) + "K", 11, ink, True, True)
    for x, t in [(44, "Engine"), (199, "Drafting"), (321, "Quant")]:
        put(x, 214, t, 10, "#466079", True)
    y = 235
    for engine, title, modes in groups:
        group_y = y
        for mode in modes:
            for q in ["iq4"] if engine == "seppia" else ["iq4", "iq3"]:
                if group_y == y:
                    put(44, y + 20, title, 12, ink, True)
                if q == "iq4":
                    put(199, y + 20, methods[mode], 11, ink, True)
                put(321, y + 20, q.upper(), 11, ink)
                for j, n in enumerate(depths):
                    for i, key in enumerate(["ttft_s", "output_tps"]):
                        v = average(engine, mode, q, n, work, key)
                        strength = max(
                            0,
                            min(
                                1,
                                math.log(8 / v) / math.log(8 / 0.72)
                                if i == 0
                                else (v - 50) / 315,
                            ),
                        )
                        c = LinearSegmentedColormap.from_list(
                            "metric",
                            ["#f0f5fa" if i == 0 else "#ecf7f3", [blue, green][i]],
                        )(float(strength))
                        x = starts[i] + 108 * j
                        ax.add_patch(Rectangle((x, y), 104, 39, facecolor=c))
                        put(
                            x + 52,
                            y + 19.5,
                            f"{v:.2f}" if i == 0 else f"{v:.0f}",
                            12,
                            "white" if strength > 0.59 else "#081f34",
                            True,
                            True,
                        )
                y += 42
            if mode != modes[-1]:
                ax.plot([197, 383], [y - 1, y - 1], color="#e2e9ef", lw=0.7)
        y += 11
        ax.plot([44, 1294], [y - 6, y - 6], color="#c6d4df", lw=0.8)
    put(
        44,
        842,
        "IQ4 = Unsloth UD-IQ4_XS     ·     IQ3 = Unsloth UD-IQ3_XXS     ·     All plotted requests had verified prefix reuse.",
        10,
        ink,
        True,
    )
    put(
        44,
        874,
        "Seppia v0.6.4 rejected IQ3. The patched qwen4_fast worker supports DFlash2 and plain decoding. TTFT colors use a log scale.",
        10,
        "#486177",
    )
    return fig


def overview():
    lines = [
        "# RTX 4080 · Qwen4-35B-A3B · cached follow-ups",
        "",
        (
            "Each cell shows **seconds to first text / output tokens per second**. "
            "Values average one code review and one reading task, with 8K new input and 128 output tokens. "
            "Bars show 512K decode speed, one block per 20 tok/s rounded to the nearest block."
        ),
        "",
        "| Engine | Method | Quant | 32K | 64K | 128K | 512K | 512K output |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for engine, title, modes in groups:
        for mode in modes:
            for quant in ["iq4"] if engine == "seppia" else ["iq4", "iq3"]:
                cells = [title, methods[mode], quant.upper()]
                for depth in depths:
                    ttft = average(engine, mode, quant, depth, "mean", "ttft_s")
                    tps = average(engine, mode, quant, depth, "mean", "output_tps")
                    cells.append(f"{ttft:.2f} / {tps:.0f}")
                cells.append("█" * round(tps / 20))
                lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            (
                "Seppia v0.6.4 rejected Unsloth IQ3 at load. qwen4_fast used the patched prefix cache. "
                "All 104 requests had confirmed reuse. [Data](2026-12-12-unsloth.csv) · "
                "[Analysis and comparisons](analysis.md) · [Rebuild all figures](../../README.md#rebuild-the-charts)"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    BASE.with_suffix(".md").write_text(overview(), encoding="utf-8", newline="\n")
    with PdfPages(
        BASE.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None}
    ) as pdf:
        for mode in ("mean", "code", "books"):
            fig = chart(mode)
            pdf.savefig(fig)
            if mode == "mean":
                fig.savefig(BASE.with_suffix(".png"), dpi=150)
            plt.close(fig)
