"""Reproduce the Qwen4 expert-transfer comparison from public, text-free evidence."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding/offload"
ARMS = ("stock", "split")
LIMITS = (10752, 14848, 27648)


def file(suffix):
    return BASE / ("decode-fill" + suffix)


def check(test, key):
    if not test:
        raise ValueError(f"Evidence mismatch in {key}")


def load():
    data = json.loads(file(".json").read_bytes())
    for path, expected in [
        (file("-perf.txt"), data["perf_sha256"]),
        (file("-humaneval.csv"), data["humaneval"]["sha256"]),
    ]:
        check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, path.name)
    with file("-humaneval.csv").open(encoding="utf8") as stream:
        cases = list(csv.DictReader(stream))
    check([int(r["task"]) for r in cases] == list(range(164)), "HumanEval task order")
    check(
        all(
            r["finish"] == "stop" and re.fullmatch("[0-9a-f]{64}", r["answer_sha256"])
            for r in cases
        ),
        "HumanEval completions",
    )
    logs = defaultdict(list)
    for line in file("-perf.txt").read_text(encoding="utf8").splitlines():
        key, body = line.split(" ", 1)
        label, seq = key.rsplit("/", 1)
        check(
            int(seq) == len(logs[label]) + 1 and body.startswith("[seppia:perf] "), key
        )
        logs[label].append(dict(re.findall(r"(\w+)=(\S+)", body)))
    for arm in ARMS:
        check(sum(r["grade"] == "pass" for r in cases) == data["humaneval"][arm], arm)
        checks = data["checks"][arm]
        check(len(logs.pop("memory-" + arm)) == 8 and len(checks["memory"]) == 2, arm)
        for run in checks["memory"]:
            check(
                all(
                    run[k] == 0
                    for k in ("exit_code", "vram_leak_mb", "orphan_count", "oom_killed")
                ),
                arm,
            )
        for fmt in ("fp8", "seal4"):
            d = checks[fmt]
            check(d["passed"] == (fmt == "seal4"), fmt)
            check(
                d["report_sha256"] == data["checks"]["stock"][fmt]["report_sha256"], fmt
            )
            check(
                all(s["stages"] == s["top1_matches"] for s in d["shapes"].values()), fmt
            )
        trace = data["profile"][arm]["nsys"]
        check(trace["replays"] == 66 and trace["layer_visits"] == 2640, arm)
        check(trace["sync_or_instantiation_in_replay"] == 0, arm)
    split = data["profile"]["split"]["nsys"]
    check(
        split["intersecting_visits"] == 2640
        and split["timestamp_gaps"]["last_producer_to_down"]["negative"] == 0,
        "down dependency",
    )
    live = {}
    for r in data["live"]:
        key = r["id"]
        rec = logs.pop(key)
        check(
            len(rec) == 2 and r["prime"]["cached"] == 0 and r["prime"]["tokens"] == 1,
            key,
        )
        check(r["cached"] == r["prime"]["prompt"] == 1024 * r["depth"] + 22, key)
        check(
            r["prompt"] - r["cached"] == 8205 and int(rec[1]["reused"]) == r["cached"],
            key,
        )
        check(r["tokens"] == int(rec[1]["generated"]), key)
        check(
            math.isclose(r["tps"], (r["tokens"] - 1) / (r["elapsed"] - r["ttft"])), key
        )
        check(r["sampling"]["temperature"] == int(r["run"].startswith("t")), key)
        coords = (r["placement_mib"], r["depth"], r["run"], r["arm"])
        check(coords not in live and r["sampling"]["seed"] == 42, key)
        live[coords] = r
    check(len(live) == 50, "live count")
    bench = {}
    for r in data["cli"]:
        key = r["id"]
        rows = logs.pop(key)
        check(r["bench"]["runs"] == 2 and r["bench"]["prompt_tokens"] == 6168, key)
        check(
            len(rows) == 6 and all(int(x["generated"]) == 512 for x in rows[3::2]), key
        )
        expected = 0 if r["placement_mib"] == 8704 else 6160
        check(all(int(x["reused"]) == expected for x in rows[3::2]), key)
        bench[r["gpu"], r["placement_mib"], r["block"], r["arm"]] = r
    check(len(bench) == 24 and not logs, "bench coverage")
    return live, bench


def coding(live):
    for b in LIMITS:
        for depth in (32, 64):
            rows = [live[b, depth, run, arm] for arm in ARMS for run in ("g1", "g2")]
            check(
                len({x["output_sha256"] for x in rows}) == 1
                and all(x["tokens"] == 4096 for x in rows),
                (b, depth),
            )
            check(
                all(x["repetition"] == rows[0]["repetition"] for x in rows), (b, depth)
            )
            for i in (0, 1):
                check(
                    rows[i]["spec_rounds"] == rows[i + 2]["spec_rounds"], rows[i]["id"]
                )
            before, after = [
                fmean(x["tps"] for x in group) for group in (rows[:2], rows[2:])
            ]
            ta, tb = [fmean(x["ttft"] for x in group) for group in (rows[:2], rows[2:])]
            yield b, depth, before, after, (after / before - 1) * 100, ta, tb


def tables(live, bench):
    out = [
        "| Placement MiB | Cached prefix | Stock tok/s | Split tok/s | Change | Stock TTFT | Split TTFT |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b, depth, a, z, delta, ta, tb in coding(live):
        out.append(
            f"| {b:,} | {depth}K | {a:.2f} | {z:.2f} | {delta:+.2f}% | {ta:.3f} s | {tb:.3f} s |"
        )
    out += [
        "",
        "### Public 8K benchmark",
        "",
        "| Device | Placement MiB | Stock tok/s, both blocks | Split tok/s, both blocks | Stock → split peak MiB |",
        "|---|---:|---:|---:|---:|",
    ]
    for gpu, budgets in (
        ("rtx4080", (8704, 27648)),
        ("a100", (10752, 14848, 19456, 27648)),
    ):
        for b in budgets:
            groups = [[bench[gpu, b, i, arm]["bench"] for i in (1, 2)] for arm in ARMS]
            labels = [
                ", ".join(format(r["decode_at_depth_tok_s"], ".2f") for r in pair)
                for pair in groups
            ]
            peaks = [max(r["peak_vram_mib"] for r in pair) for pair in groups]
            model = "RTX 4080" if gpu == "rtx4080" else "A100"
            out.append(
                f"| {model} | {b:,} | {labels[0]} | {labels[1]} | {peaks[0]:,.1f} → {peaks[1]:,.1f} |"
            )
    out += [
        "",
        "### Sampled responses",
        "",
        "| Placement MiB | Prefix | Identical responses | Output lengths, stock / split |",
        "|---:|---:|---:|---|",
    ]
    for b in LIMITS:
        for k in (32, 64):
            pairs = [
                (live[b, k, run, "stock"], live[b, k, run, "split"])
                for run in ("t1", "t2", "t3")
                if (b, k, run, "stock") in live
            ]
            same = sum(a["output_sha256"] == z["output_sha256"] for a, z in pairs)
            lengths = ", ".join(f"{a['tokens']} / {z['tokens']}" for a, z in pairs)
            out.append(f"| {b:,} | {k}K | {same}/{len(pairs)} | {lengths} |")
    return "\n".join(out)


def chart(live):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 367" role="img" aria-labelledby="title desc">',
        '<title id="title">Expert transfer overlap on A100 PCIe</title>',
        '<desc id="desc">Mean output tokens per second on two matched 4,096-token Django continuations at each cached depth. Approximately 6 percent faster at 10,752 MiB and 4 percent at 14,848 MiB. Fully resident performance is flat.</desc>',
        '<rect width="820" height="367" fill="#fbfcfe"/><g font-family="Segoe UI,Arial,sans-serif" fill="#172c44" font-size="14">',
        '<text x="24" y="34" font-size="22" font-weight="700">Decode speed with overlapping expert transfers</text>',
        '<text x="24" y="58" fill="#41566d">A100 PCIe · Django + 8K input · two matched 4,096-token runs per configuration</text>',
        '<g font-weight="600" fill="#455a71"><text x="24" y="96">Placement</text><text x="159" y="96">Cached</text><text x="250" y="96">Stock → split (tok/s)</text><text x="455" y="96">Change in output rate</text></g>',
        '<path d="M24 108H796M24 184H796M24 260H796" stroke="#cfdae4"/>',
    ]
    for i, (limit, k, a, b, gain, _, _) in enumerate(coding(live)):
        y = 133 + i * 38
        color = "#087d79" if i < 4 else "#667990"
        width = abs(gain) * 41
        x = 464 if gain >= 0 else 464 - width
        out.append(
            f'<text x="24" y="{y}">{limit:,} MiB</text><text x="161" y="{y}">{k}K</text><text x="250" y="{y}">{a:.2f} → {b:.2f}</text><rect x="{x:.1f}" y="{y - 12}" width="{width:.1f}" height="13" fill="{color}"/><text x="791" y="{y}" fill="{color}" text-anchor="end" font-weight="600">{gain:+.2f}%</text>'
        )
    out.append(
        '<path d="M464 114V334" stroke="#62768a"/><text x="24" y="352" font-size="12" fill="#52657a">Software placement budgets. The 27,648 MiB runs kept all experts resident.</text></g></svg>'
    )
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    live, bench = load()
    text = tables(live, bench)
    svg = chart(live)
    check(len(svg.encode()) < 5000, "chart size")
    if args.check:
        check(file(".md").read_text(encoding="utf8").count(text) == 1, "tables")
        check(file(".svg").read_bytes() == svg.encode(), "chart")
    else:
        print(text)
        file(".svg").write_bytes(svg.encode())


if __name__ == "__main__":
    main()
