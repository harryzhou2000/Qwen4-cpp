"""Build the qualified RTX 4080 comparison charts from the redacted records."""

import argparse
import csv
import itertools
import json
import math
import re
import statistics
import tempfile
from pathlib import Path

from fork_bursts import MANIFEST, config, rounded, tables
from fork_coding import GATE, save_svg
from fork_draft_profile import write
from fork_gdn import (
    BASES,
    BLOCKS,
    NATIVE_BLOCKS,
    SEEDS,
    STACKED_BLOCKS,
    STACKED_SUMMARY,
    UPDATE_BLOCKS,
)
from fork_results import (
    DOC,
)

CURRENT_SEEDS = DOC / "fork-4080-current-seeds.svg"
UPDATE_SEEDS = DOC / "fork-4080-update-seeds.svg"
NATIVE_SEEDS = DOC / "fork-4080-native-seeds.svg"
NATIVE_BURSTS = DOC / "fork-4080-native-bursts.csv"
STACKED = DOC / "fork-4080-stacked.svg"
STACKED_SEEDS = DOC / "fork-4080-stacked-seeds.svg"
STACKED_QUEUE = DOC / "fork-4080-stacked-queue.svg"
STACKED_BURSTS = DOC / "fork-4080-stacked-bursts.csv"
TIMELINE = DOC / "fork-4080-clients.svg"
COLORS = ("#536983", "#007664")
TRIO = ("Main", "Control", "Fast")
PLANS = ("resident", "elastic", "fixed")
LABELS = ("Resident", "16 GiB growing", "16 GiB fixed")
ACCENT = "#152c42"


def read(path):
    with path.open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def median(rows, key):
    return statistics.median(float(r[key]) for r in rows)


def compare_clients(series):
    """Pair simultaneous submissions by client and prompt hash, irrespective of arrival order."""
    trials = json.loads(MANIFEST.read_bytes())
    batches, _ = tables(trials)
    reports = {r["tag"]: r for r in batches}
    upstream, fork = BASES[series]
    by_key = {}
    for t in trials:
        if t["revision"] not in (upstream, fork) or reports[t["tag"]]["min_slot_mib"]:
            continue
        if reports[t["tag"]]["base_seed"] != 42 or t["hybrid"]:
            continue
        role = (
            "upstream"
            if t["revision"] == upstream
            else ("fork" if "SEPPIA_QWEN4_TREE_IO" in t["options"] else "control")
        )
        assert re.search(r"-b1-n[1248]$", t["tag"])
        key = (bool(t["budget"]), t["clients"], role)
        assert key not in by_key
        by_key[key] = t
    compare = ("upstream", "control") if series == "m" else ("upstream",)
    budgets = (False,) if series == "m" else (False, True)
    for name in compare:
        for capped, n in itertools.product(budgets, (1, 2, 4, 8)):
            a, b = (by_key[capped, n, role] for role in (name, "fork"))
            assert a["host"] == b["host"] and a["budget"] == b["budget"]
            assert a["host"] == ("off" if series == "c" else "7168mb")
            assert a["disk"] == b["disk"] == (series == "c" or n == 8)
            assert (
                reports[a["tag"]]["min_slot_mib"]
                == reports[b["tag"]]["min_slot_mib"]
                == 0
            )
            assert config(b).control(upstream) == config(a).control(upstream)
            assert (b["options"].get("SEPPIA_QWEN4_HC_FOUR_WARPS") == "1") == (
                series == "c"
            )
            if name == "control":
                assert a["binary_sha256"] == b["binary_sha256"]
                assert set(a["options"]) - {
                    "SEPPIA_PREFILL_CHUNK",
                    "SEPPIA_KV_HOST_BUDGET",
                    "SEPPIA_PLE_PREFAULT",
                    "SEPPIA_QWEN4_TREE",
                } == {"SEPPIA_QWEN4_GDN_SINGLE_STAGE", "SEPPIA_QWEN4_ORDERED_SPARSE"}
            else:
                assert config(a) == config(a).control(upstream)
            assert reports[b["tag"]]["he_gate"]
            assert a["hits"] == b["hits"] == n
            assert a["ctx"] == b["ctx"] and a["max_tokens"] == b["max_tokens"]
            refs = {r["client"]: r for r in a["rows"]}
            same, work, same_position = 0, 0, 0
            ratios = []
            for y in b["rows"]:
                x = refs[y["client"]]
                for field in (
                    "prefix_sha256",
                    "fresh_sha256",
                    "sampling",
                    "cached",
                    "prompt",
                ):
                    assert x[field] == y[field]
                equal = all(x[k] == y[k] for k in ("text_sha256", "tokens", "finish"))
                same += equal
                work += equal and all(
                    x["timings"][k] == y["timings"][k]
                    for k in ("spec_rounds", "draft_n_accepted")
                )
                same_position += x["order"] == y["order"]
                ratios.append(100 * (y["tps"] / x["tps"] - 1))
            result = {
                "comparison": name,
                "placement": "elastic" if capped else "resident",
                "baseline_tag": a["tag"],
                "baseline_he": reports[a["tag"]]["he_pass"],
                "fork_he": reports[b["tag"]]["he_pass"],
                "fork_tag": b["tag"],
                "clients": n,
                "parking": "SSD" if a["host"] == "off" else "RAM",
                "host": a["host"],
                "disk_overflow": bool(a["disk"] and a["host"] != "off"),
                "same_text": same,
                "same_work": work,
                "same_position": same_position,
                "median_paired_decode_gain_pct": statistics.median(ratios),
                "service_gain_pct": 100 * (b["service_tps"] / a["service_tps"] - 1),
            }
            for key in (
                "service_tps",
                "median_decode_tps",
                "median_client_tps",
                "median_queued_s",
                "median_ttft_s",
                "last_ttft_s",
                "wall_s",
                "repeated",
            ):
                result["baseline_" + key] = a[key]
                result["fork_" + key] = b[key]
            for key in (
                "median_server_ttft_after_queue_s",
                "slowest_client_tps",
                "fastest_client_tps",
                "first_ttft_s",
                "peak_simultaneous_streams",
                "peak_mib",
            ):
                result["baseline_" + key] = reports[a["tag"]][key]
                result["fork_" + key] = reports[b["tag"]][key]
            yield rounded(result)


def parking_label(row):
    assert row["parking"] == "SSD"
    tier = "16 GiB + SSD" if row["placement"] == "elastic" else "Resident + SSD"
    return f"{tier}  ·  {row['clients']}×"


def text(x, y, label, extra=""):
    return f'<text x="{x}" y="{y}"{extra}>{label}</text>'


def plot_timeline(path, cases):
    title = "When eight clients share a Seppia worker"
    bound = 30 * math.ceil(max(t["wall_s"] for t in cases) / 30)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="970" height="470" viewBox="0 0 970 470" font-family="Arial,sans-serif" font-size="14" fill="{ACCENT}">',
        f"<title>{title}</title>",
        '<rect width="970" height="470" fill="white"/>',
        text(19, 32, title, ' font-size="23" font-weight="700"'),
        text(
            19,
            58,
            "RTX 4080  ·  Fast  ·  64K parked + 8K fresh per client  ·  temperature 1  ·  4,096-token limit",
        ),
        '<path stroke="#edf3f7" d="M14 101H956" stroke-width="46"/>',
        text(621, 31, "Queued"),
        text(718, 31, "To first token"),
        text(864, 31, "Streaming"),
    ]
    marks = [["M594 26h20"], ["M691 26h20"], ["M837 26h20"]]
    for i, (label, t) in enumerate(
        zip(("Resident · SSD", "16 GiB · SSD"), cases, strict=True)
    ):
        offset = 480 * i
        x0 = offset + 57
        svg += [
            text(offset + 21, 107, label, ' font-weight="700" font-size="17"'),
            text(
                offset + 215,
                106,
                f"{t['wall_s']:.1f} s total  ·  {t['service_tps']:.1f} service tok/s",
            ),
            text(offset + 20, 148, "ID"),
            text(offset + 362, 148, "First"),
            text(offset + 417, 148, "Tok/s"),
        ]
        for tick in range(4):
            x = x0 + 94 * tick
            svg.append(text(x, 148, f"{bound * tick // 3}s", ' text-anchor="middle"'))
            svg.append(f'<path d="M{x} 155v246" stroke="#dee5eb"/>')
        for j, row in enumerate(t["rows"]):
            y = 170 + 31 * j
            svg += [
                text(offset + 23, y + 5, row["client"]),
                text(offset + 361, y + 5, f"{row['ttft']:.1f}s"),
                text(offset + 418, y + 5, f"{row['tokens'] / row['elapsed']:.1f}"),
            ]
            times = (0, row["queued_s"], row["ttft"], row["last"])
            xs = [x0 + round(282 * (row["start_s"] + s) / bound) for s in times]
            for k, (start, end) in enumerate(itertools.pairwise(xs)):
                if start < end:
                    marks[k].append(f"M{start} {y}H{end}")
    for color, lines in zip(("#bdcad6", "#b86417", COLORS[1]), marks, strict=True):
        svg.append(f'<path d="{"".join(lines)}" stroke="{color}" stroke-width="13"/>')
    svg += [
        text(
            19,
            429,
            "Each panel shows one burst. IDs identify the same prompts even if service order changes.",
        ),
        text(
            19,
            452,
            "First counts time to first streamed text. Client tok/s includes queueing and prefill. The server reports the queue duration.",
        ),
    ]
    save_svg(svg + ["</svg>"], path)


def seed_chart(path, revision, records):
    """Keep paired observations visible when changes in generated text dominate."""
    rows = {
        (r["test"], int(r["seed"])): r
        for r in records
        if r["placement"] == "resident" and r["mode"] == "sample-4096"
    }
    seeds = sorted(SEEDS[4096])
    assert set(rows) == set(itertools.product(("live32", "live64"), seeds))
    assert all(str(r["control_same_work"]) == "True" for r in rows.values())
    fields = ("fast_vs_main_pct", "fast_vs_control_pct")
    bound = max(abs(float(r[k])) for k in fields for r in rows.values())
    extent = max(10, math.ceil(bound / 5) * 5)
    title = "Live decode speed change by sampling seed"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="970" height="472" font-family="Arial,sans-serif" font-size="15" fill="{ACCENT}" viewBox="0 0 970 472">',
        f"<title>{title}</title>",
        '<rect width="970" height="472" fill="white"/>',
        text(20, 33, title, ' font-size="23" font-weight="700"'),
        text(
            20,
            60,
            f"RTX 4080  ·  resident experts  ·  Django + 8K  ·  main {revision}  ·  temperature 1  ·  4,096-token limit",
        ),
        text(697, 32, "vs Main"),
        text(817, 32, "vs Control"),
        text(23, 97, "Seed", ' font-weight="700"'),
        '<path stroke="#eef3f7" stroke-width="32" d="M14 155H956M14 219H956M14 283H956M14 347H956"/>',
    ]
    marks = [["M677 27h.1"], ["M794 27h15"]]
    for i, seed in enumerate(seeds):
        svg.append(text(25, 160 + 32 * i, seed))
    for depth, cx in ((32, 300), (64, 735)):
        svg.append(
            text(cx, 97, f"{depth}K cached", ' text-anchor="middle" font-weight="700"')
        )
        for dx, label in ((-190, f"−{extent}%"), (0, "0%"), (190, f"+{extent}%")):
            svg.append(text(cx + dx, 127, label, ' text-anchor="middle"'))
        svg.append(f'<path stroke="#aab9c6" d="M{cx} 136v258"/>')
        arm = [rows[f"live{depth}", seed] for seed in seeds]
        for i, r in enumerate(arm):
            for j, field in enumerate(fields):
                x = cx + round(float(r[field]) * 190 / extent)
                y = 155 + i * 32
                marks[j].append(f"M{x} {y - 4}h.1" if not j else f"M{x - 7} {y + 5}h14")
        medians = [median(arm, key) for key in fields]
        svg.append(
            text(
                cx,
                420,
                f"Median vs Main {medians[0]:+.2f}%   ·   vs Control {medians[1]:+.2f}%",
                ' text-anchor="middle" font-weight="700"',
            )
        )
    svg += [
        f'<path stroke="{COLORS[0]}" stroke-width="10" stroke-linecap="round" d="{"".join(marks[0])}"/>',
        f'<path stroke="{COLORS[1]}" stroke-width="5" d="{"".join(marks[1])}"/>',
        text(
            24,
            454,
            "Right of zero means faster decode. Control produced identical text with the same work. Main can produce different text.",
        ),
    ]
    save_svg(svg + ["</svg>"], path)


def panel(
    path, title, subtitle, headers, limits, labels, rows, notes, legend=("Main", "Fork")
):
    colors = COLORS if len(legend) == 2 else (COLORS[0], "#b86417", COLORS[1])
    limits = [
        max(lower, max(max(row[i]) for row in rows)) for i, lower in enumerate(limits)
    ]
    buf = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="970" height="526" viewBox="0 0 970 526" font-family="Arial,sans-serif" font-size="15" fill="{ACCENT}">',
        f"<title>{title}</title>",
        '<rect width="970" height="526" fill="white"/>',
        text(23, 35, title, ' font-weight="700" font-size="24"'),
        text(23, 62, subtitle),
        '<path stroke="#edf3f7" stroke-width="113" d="M13 177H957M13 413H957"/>',
    ]
    for i, caption in enumerate(legend):
        x = 945 + (i - len(legend)) * 103
        buf.append(f'<path stroke="{colors[i]}" stroke-width="10" d="M{x} 29h21"/>')
        buf.append(text(x + 28, 34, caption))
    axes = (200, 457, 714)
    for x, name in zip(axes, headers, strict=True):
        buf.append(text(x, 101, name, ' font-weight="700"'))
    bars = [[] for _ in legend]
    for i, (label, row) in enumerate(zip(labels, rows, strict=True)):
        y = 150 + i * 59
        buf.append(text(24, y + 5, label))
        for x, pair, limit in zip(axes, row, limits, strict=True):
            assert len(pair) == len(legend)
            for j, value in enumerate(pair):
                length = round(170 * value / limit)
                assert 0 < length <= 182
                pos = y - 10 + 20 * j if len(legend) == 2 else y - 16 + 16 * j
                bars[j].append(f"M{x} {pos}h{length}")
                buf.append(
                    text(
                        x + length + 5,
                        pos + 5,
                        f"{value:.2f}" if limit < 10 else f"{value:.1f}",
                    )
                )
    for c, lines in zip(colors, bars, strict=True):
        buf.append(f'<path stroke="{c}" stroke-width="12" d="{"".join(lines)}"/>')
    for i, line in enumerate(notes):
        buf.append(text(23, 490 + i * 21, line, ' font-size="14"'))
    save_svg(buf + ["</svg>"], path)


def single_panel(path, series, summary):
    values = {(r["placement"], r["mode"], r["test"]): r for r in read(summary)}
    (main_score,) = {r["main_he"] for r in values.values()}
    (fast_score,) = {r["fast_he"] for r in values.values()}
    revision = BASES[series][0][:7]
    rows = []
    for policy in PLANS:
        for depth, tape in ((32, "path"), (64, "main64")):
            live = values[policy, "sample-4096", f"live{depth}"]
            replay = values[policy, "replay", tape]
            for r in (live, replay):
                assert int(r["control_he"]) >= GATE and int(r["fast_he"]) >= GATE
                assert int(r["control_same_work"]) == int(r["n"])
            rows.append(
                [
                    [float(r[f"{key.lower()}_{k}"]) / scale for key in TRIO]
                    for r, k, scale in (
                        (live, "tps", 1),
                        (replay, "tps", 1),
                        (live, "ttft_ms", 1000),
                    )
                ]
            )
    panel(
        path,
        "Qwen4 coding decode on Seppia main and fork",
        "RTX 4080  ·  32K or 64K cached + 8K fresh  ·  UD-IQ4_XS  ·  DFlash2  ·  4,096-token budget",
        ("Sampled live · tok/s", "Matched replay · tok/s", "Live first token · s"),
        (375, 425, 2.5),
        [f"{label}  ·  {depth}K" for label in LABELS for depth in (32, 64)],
        rows,
        (
            f"Main {revision} scored {main_score}/164. Control changes arithmetic. Fast adds the optimizations. Both scored {fast_score}.",
            "Live seeds (temperature 1) / replay blocks  ·  8 / 3 resident  ·  3 / 3 growing  ·  1 / 1 fixed.",
        ),
        legend=TRIO,
    )


def current_panels(folder):
    for series, blocks, chart in (
        ("g", BLOCKS, CURRENT_SEEDS),
        ("w", UPDATE_BLOCKS, UPDATE_SEEDS),
        ("m", NATIVE_BLOCKS, NATIVE_SEEDS),
        ("c", STACKED_BLOCKS, STACKED_SEEDS),
    ):
        seed_chart(folder / chart.name, BASES[series][0][:7], read(blocks))
    single_panel(folder / STACKED.name, "c", STACKED_SUMMARY)
    paired_queue(folder, STACKED_BURSTS, STACKED_QUEUE, "c")
    write(folder / NATIVE_BURSTS.name, list(compare_clients("m")))
    trials = {r["tag"]: r for r in json.loads(MANIFEST.read_bytes())}
    cases = [trials[f"multi-c{cap}-fast-b1-n8"] for cap in ("r", "e")]
    plot_timeline(folder / TIMELINE.name, cases)


def paired_queue(folder, table, chart, series):
    bursts = list(compare_clients(series))
    write(folder / table.name, bursts)
    bursts = [r for r in bursts if r["clients"] > 1]
    revision = BASES[series][0]
    panel(
        folder / chart.name,
        "Independent 64K prompts on one worker",
        f"Main {revision[:7]}  ·  Django  ·  8K fresh per client  ·  temperature 1  ·  4,096-token limit  ·  all prefixes restored",
        ("Service · tok/s", "Median client · tok/s", "Last first token · s"),
        (350, 300, 150),
        [parking_label(r) for r in bursts],
        [
            [
                (r["baseline_" + k], r["fork_" + k])
                for k in ("service_tps", "median_client_tps", "last_ttft_s")
            ]
            for r in bursts
        ],
        (
            "One burst per cell. Service rate counts all tokens over wall time. Each client rate includes its own queue and prefill time.",
            "The last column measures from the first send until the last client starts receiving tokens. Compare like parking tiers.",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        current_panels(out)
        for path in (
            CURRENT_SEEDS,
            UPDATE_SEEDS,
            NATIVE_SEEDS,
            NATIVE_BURSTS,
            STACKED,
            STACKED_SEEDS,
            STACKED_QUEUE,
            STACKED_BURSTS,
            TIMELINE,
        ):
            data = (out / path.name).read_bytes()
            if args.check:
                if path.read_bytes() != data:
                    raise ValueError(f"Stale {path.name}")
            else:
                path.write_bytes(data)
            print(path.name, len(data), "bytes")


if __name__ == "__main__":
    main()
