"""Audit and summarize the packed-expert RTX 4080 trials without a GPU."""

import argparse
import csv
import io
import json
import re
from itertools import pairwise
from statistics import median

from fork_results import (
    DOC,
    OUTPUT,
    PACKED_EXPERTS,
    UPSTREAM_MOE,
    check_generation,
    thinking_sampling,
    verify,
    verify_manifest,
)
from route_cache import read_bias

PREFIX = "fork-m89-"
TARGET = 153
DEPTHS = (32, 64)
PLACEMENT = {
    "r": "Resident",
    "e": "Growing",
    "f": "Fixed",
    "g": "Smaller cache pilot",
    "a": "Larger bounded cache",
}
SEEDS = (42, 97, 1234)
FINALISTS = {"r": "speed", "e": "spipe", "f": "spipe"}
GROWING = (
    "main",
    "off",
    "speed",
    "elastic",
    "freq",
    "bias",
    "plane",
    "split",
    "stage",
    "pipe",
)
SPEED = {"FIXED_EIGHT": "1", "HC_EIGHT": "1", "TREE_IO": "direct"}
BIAS = ",".join(map(str, read_bias(DOC / "fork-coding-costs.csv")))
ELASTIC = SPEED | {"MOE_ELASTIC": "1"}
FREQUENCY = ELASTIC | {"MOE_FREQUENCY": "1"}
BIASED = FREQUENCY | {"MOE_BIAS": BIAS}
PIPELINE = {"PREFILL_PIPELINE": "1"}
GDN = {"GDN_SINGLE_STAGE": "1"}
ORDERED = {"ORDERED_SPARSE": "grouped"}
HC = {"HC_FOUR_WARPS": "1"}
ARMS = {
    "main": {},
    "off": {},
    "goh": GDN | ORDERED | HC,
    "go": GDN | ORDERED,
    "gdn": GDN,
    "hc": HC,
    "fixed": {"FIXED_EIGHT": "1"},
    "hc8": {"HC_EIGHT": "1"},
    "io": {"TREE_IO": "direct"},
    "speed": SPEED,
    "elastic": ELASTIC,
    "freq": FREQUENCY,
    "bias": BIASED,
    "plane": BIASED | {"MOE_OVERLAP": "1"},
    "split": BIASED | {"MOE_OVERLAP": "split"},
    "stage": BIASED | {"MOE_OVERLAP": "stage"},
    "spipe": BIASED | {"MOE_OVERLAP": "split"} | PIPELINE,
    "pipe": BIASED | {"MOE_OVERLAP": "stage"} | PIPELINE,
}


def options(cap, arm):
    flags = {"SEPPIA_QWEN4_" + name: value for name, value in ARMS[arm].items()}
    flags.update(SEPPIA_QWEN4_TREE="off", SEPPIA_KV_HOST_BUDGET="off")
    if cap != "r":
        flags["SEPPIA_PREFILL_CHUNK"] = "4096"
    if cap == "f":
        flags.pop("SEPPIA_QWEN4_MOE_ELASTIC", None)
    return flags


def primary_pairs(cap):
    repeats = 1 if cap == "f" else 3
    result = {
        "Matched": range(1, repeats + 1),
        "Sampled": SEEDS[:repeats],
        "Greedy": (1,),
    }
    if cap != "f":
        result["Budgeted"] = (42,)
    return result


def blocks():
    """Original launch order, including the initial screen and separate pilots."""

    def group(cap, entries):
        return [f"{PREFIX}{cap}-{entry}" for entry in entries.split()]

    def alternate(cap, trials, reverse=False):
        for i, trial in enumerate(trials.split()):
            pair = [f"{PREFIX}{cap}-{arm}-{trial}" for arm in ("main", FINALISTS[cap])]
            yield pair[::-1] if (i % 2 == 1) ^ reverse else pair

    yield group("r", "main-h off-h goh-h go-h hc-h gdn-h speed-h")
    yield group("r", "main-p speed-p off-p speed-m main-m off-m")
    yield from alternate("r", "s42 l")
    yield group("e", "main-h stage-h main-p")
    yield from alternate("r", "p2 m2 s97", reverse=True)
    yield from alternate("r", "p3 m3 s1234")
    yield group("r", "fixed-p hc8-p io-p io-m hc8-m fixed-m")
    yield from alternate("r", "b42")
    yield group("g", "main-p")
    yield [f"{PREFIX}e-{arm}-p" for arm in GROWING[1:]]
    yield [f"{PREFIX}e-{arm}-m" for arm in reversed(GROWING)]
    yield group("e", "spipe-m spipe-p spipe-h")
    yield from alternate("e", "p2 m2 s42", reverse=True)
    yield from alternate("e", "p3 m3 s97")
    yield from alternate("e", "l s1234", reverse=True)
    yield from alternate("f", "h p m l s42")
    yield from alternate("e", "b42")
    yield group("a", "spipe-h spipe-p spipe-m")


def expected_tags():
    ordered = [tag for block in blocks() for tag in block]
    assert len(set(ordered)) == len(ordered)
    return set(ordered)


def records(runs):
    """Key pairs by the declared block or seed, never by measured throughput."""
    suites, data, binaries = {}, {}, {}
    for r in runs:
        tag = r["tag"]
        cap, arm, trial = tag.removeprefix(PREFIX).split("-")
        assert cap in PLACEMENT and r["options"] == options(cap, arm), tag
        assert r["revision"] == (UPSTREAM_MOE if arm == "main" else PACKED_EXPERTS)
        key = (r["revision"], r["test"] == "replay")
        assert binaries.setdefault(key, r["exe_sha256"]) == r["exe_sha256"]
        if trial == "h":
            assert r["test"] == "he"
            suites[cap, arm] = r
            continue
        if trial[0] in "pm":
            assert re.fullmatch("[pm][23]?", trial) and r["test"] == "replay"
            kind, pair = "Matched", int(trial[1:] or 1)
            assert len(r["rows"]) == 1
            assert r["rows"][0]["source"] == {"p": "path", "m": "main64"}[trial[0]]
        else:
            assert r["test"] == "live" and r["depths"] == list(DEPTHS)
            assert r["request_tokens"] == 4096 and r["repeat"] == 1
            if trial == "l":
                assert "sampling" not in r
                kind, pair = "Greedy", 1
            else:
                assert re.fullmatch("[sb](42|97|1234)", trial)
                pair = int(trial[1:])
                budget = trial.startswith("b")
                assert r["sampling"] == thinking_sampling(
                    pair, 2048 if budget else None
                )
                kind = "Budgeted" if budget else "Sampled"
        for row in r["rows"]:
            d, rem = divmod(row["cached"] - 22, 1024)
            assert rem == 0 and d in DEPTHS and row["prompt"] == row["cached"] + 8205
            key = cap, arm, kind, d, pair
            assert key not in data
            assert row["spec_graph_replays"] > 0
            if kind == "Matched":
                assert row["tokens"] == 4096
                assert row["verified_rows"] == row["rounds"] * 8
                assert (
                    row["branched_rounds"] == row["rounds"] and not row["lookup_rounds"]
                )
                ttft = row["ttft_ms"]
            else:
                check_generation(row, r["request_tokens"])
                ttft = 1000 * row["ttft"]
                assert row["rchunks"] > 0
                assert bool(row["chunks"]) == (row["visible"] is not None)
                assert 0 <= row["duplicates_in_input"] <= row["duplicate_windows"]
            slots = r["expert_slots"][0] if cap != "r" else 256
            mapped = ""
            if "cache_index" in row:
                _, slots, kv_bytes, _ = r["cache_maps"][row["cache_index"]]
                mapped = kv_bytes / 2**20
            data[key] = {
                "tag": tag,
                "placement": PLACEMENT[cap],
                "planner_mib": r.get("budget") or "",
                "arm": arm,
                "mode": kind,
                "depth": d,
                "pair": pair,
                "tps": row["tps"],
                "ttft_ms": ttft,
                "tokens": row["tokens"],
                "elapsed_s": ttft / 1000 + (row["tokens"] - 1) / row["tps"],
                "rounds": row["rounds"],
                "verified_rows": row.get("verified_rows", ""),
                "rounds_s": row["rounds"] * row["tps"] / (row["tokens"] - 1),
                "repeat_chars": row.get("longest_nonoverlap", ""),
                "repeated_512": row.get("duplicate_windows", ""),
                "repeated_512_from_input": row.get("duplicates_in_input", ""),
                "first_content_s": row.get("visible", ""),
                "reasoning_tokens": row.get("reasoning_tokens", ""),
                "answer_chars": row.get("answer_stats", {}).get("chars", ""),
                "answer_repeat": row.get("answer_stats", {}).get(
                    "longest_nonoverlap", ""
                ),
                "finish": row.get("finish", ""),
                "text_sha256": row.get("sha256") or row["text_sha256"],
                "peak_mib": r["peak_mib"],
                "board_samples": r["board_samples"],
                "max_sample_gap_ms": r["max_sample_gap_ms"],
                "initial_slots": r["expert_slots"][0] if cap != "r" else 256,
                "avg_slots": slots,
                "mapped_kv_mib": mapped,
            }
    return suites, data


def accuracy(suites):
    out = []
    for (cap, arm), run in sorted(suites.items()):
        control = "e" if cap == "a" else cap
        ref = verify(suites[control, "main"])
        got = verify(run)
        changed = [
            i
            for i, (a, b) in enumerate(zip(ref, got, strict=True))
            if a["sha256"] != b["sha256"]
        ]
        old = {i for i, t in enumerate(ref) if t["result"] == "pass"}
        now = {i for i, t in enumerate(got) if t["result"] == "pass"}
        score = run["rows"][0]["passed"]
        assert len(now) == score
        out.append(
            {
                "tag": run["tag"],
                "placement": PLACEMENT[cap],
                "arm": arm,
                "compared_with": suites[control, "main"]["tag"],
                "passed": score,
                "answers_changed": len(changed),
                "gains": " ".join(map(str, sorted(now - old))),
                "losses": " ".join(map(str, sorted(old - now))),
                "tps": run["rows"][0]["tps"],
                "peak_mib": run["peak_mib"],
                "suite_sha256": run["digest"],
            }
        )
    return out


def paired(data, cap, a, b, kind, d, pairs):
    before = [data[cap, a, kind, d, i] for i in pairs]
    after = [data[cap, b, kind, d, i] for i in pairs]
    grouped = list(zip(before, after, strict=True))

    def med(rows, field):
        return median(r[field] for r in rows)

    def pct(field):
        return 100 * median(y[field] / x[field] - 1 for x, y in grouped)

    delta = [100 * (y["tps"] / x["tps"] - 1) for x, y in grouped]
    same = sum(x["text_sha256"] == y["text_sha256"] for x, y in grouped)
    if kind == "Matched":
        assert same == len(grouped)
    return {
        "placement": PLACEMENT[cap],
        "mode": kind,
        "depth": d,
        "baseline": a,
        "candidate": b,
        "pairs": len(grouped),
        "before_tps": med(before, "tps"),
        "after_tps": med(after, "tps"),
        "paired_pct": pct("tps"),
        "min_pct": min(delta),
        "max_pct": max(delta),
        "wins": sum(x > 0 for x in delta),
        "same_text": same,
        "before_ms": med(before, "ttft_ms"),
        "after_ms": med(after, "ttft_ms"),
        "delta_ms": median(y["ttft_ms"] - x["ttft_ms"] for x, y in grouped),
        "saved_s": median(x["elapsed_s"] - y["elapsed_s"] for x, y in grouped),
        "before_rounds": med(before, "rounds"),
        "after_rounds": med(after, "rounds"),
        "rounds_s_pct": pct("rounds_s"),
        "before_peak": max(x["peak_mib"] for x in before),
        "after_peak": max(x["peak_mib"] for x in after),
        "before_repeat": max(x["repeat_chars"] for x in before),
        "after_repeat": max(x["repeat_chars"] for x in after),
    }


def csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
        )
    return stream.getvalue()


def chart(rows):
    """Draw the paired rates on a common zero-based axis."""
    matched = [r for r in rows if r["mode"] == "Matched"]
    assert len(matched) == 6
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 404" role="img" aria-labelledby="t d">',
        '<title id="t">Matched Django decode on the RTX 4080</title>',
        (
            '<desc id="d">Median tokens per second on identical 4096-token continuations. '
            "The percent change is the median of paired changes. Fixed KV has one pair.</desc>"
        ),
        '<rect width="740" height="404" fill="#f8fafc"/>',
        '<g font-family="system-ui,sans-serif" font-size="13" fill="#152738">',
        '<text x="20" y="29" font-size="19" font-weight="700">Django · 8K fresh · 4,096 matched tokens</text>',
        '<text x="20" y="51">RTX 4080  /  UD-IQ4_XS  /  DFlash2</text>',
        '<path stroke="#64748b" stroke-width="9" d="M430 46h19"/>',
        '<text x="455" y="51">Main</text>',
        '<path stroke="#00766d" stroke-width="9" d="M510 46h19"/>',
        '<text x="535" y="51">Fork</text>',
        '<text x="20" y="81">Experts and KV</text><text x="642" y="81">Paired Δ</text>',
    ]
    for x in range(0, 401, 100):
        pos = 166 + x
        parts += [
            f'<path stroke="#d7e0ea" d="M{pos} 88V360"/>',
            f'<text x="{pos}" y="81" text-anchor="middle">{x}</text>',
        ]
    for i, r in enumerate(matched):
        y = 110 + i * 45
        assert (
            0
            < min(r["before_tps"], r["after_tps"])
            <= max(r["before_tps"], r["after_tps"])
            < 430
        )
        parts.append(
            f'<text x="20" y="{y + 4}">{r["placement"]} · {r["depth"]}K</text>'
        )
        for field, offset, color in (
            ("before_tps", -8, "#64748b"),
            ("after_tps", 8, "#00766d"),
        ):
            value = r[field]
            parts += [
                f'<path stroke="{color}" stroke-width="11" d="M166 {y + offset}h{value:.1f}"/>',
                f'<text x="{172 + value:.1f}" y="{y + offset + 4}">{value:.1f}</text>',
            ]
        parts.append(
            f'<text x="642" y="{y + 4}" font-weight="700">{r["paired_pct"]:+.1f}%</text>'
        )
    parts += [
        '<text x="20" y="385">Median tok/s · 3 pairs for resident and growing, 1 for fixed · 16 GiB sampled limit on growing and fixed</text>',
        "</g></svg>\n",
    ]
    svg = "".join(parts)
    assert len(svg.encode("utf8")) < 5000
    return svg


def tables(runs):
    verify_manifest(runs)
    tags = {r["tag"] for r in runs}
    assert tags == expected_tags(), sorted(tags ^ expected_tags())
    suites, data = records(runs)
    primary, confirmation, ablations = [], [], []
    series = {
        "r": [("main", "off")]
        + [("off", key) for key in ("fixed", "hc8", "io", "speed")],
        "e": [*pairwise(GROWING), ("split", "spipe"), ("spipe", "pipe")],
        "f": [("main", FINALISTS["f"])],
    }
    for cap, arm in FINALISTS.items():
        for a in ("main", arm):
            gate = suites[cap, a]
            assert gate["rows"][0]["passed"] >= TARGET
            assert gate["digest"] == suites["r", "main"]["digest"]
        for mode, pairs in primary_pairs(cap).items():
            for depth in DEPTHS:
                primary.append(paired(data, cap, "main", arm, mode, depth, pairs))
        if cap != "f":
            for depth in DEPTHS:
                confirmation.append(
                    paired(data, cap, "main", arm, "Matched", depth, [2, 3])
                )
        for base, candidate in series[cap]:
            for depth in DEPTHS:
                ablations.append(
                    paired(data, cap, base, candidate, "Matched", depth, [1])
                )
    assert suites["r", "off"]["digest"] == suites["r", "main"]["digest"]
    assert suites["a", "spipe"]["digest"] == suites["e", "main"]["digest"]
    return {
        "accuracy": accuracy(suites),
        "trials": [data[k] for k in sorted(data)],
        "paired": primary,
        "confirmation": confirmation,
        "components": ablations,
    }


def export_text(ending, content, check):
    path = DOC / ("fork-4080-packed" + ending)
    if check:
        if content != path.read_text(encoding="utf8"):
            raise ValueError(f"Regenerate {path.name}")
    else:
        path.write_text(content, newline="\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--tags", action="store_true")
    group.add_argument(
        "--blocks", action="store_true", help="print original launch order"
    )
    args = parser.parse_args()
    runs = [r for r in json.loads(OUTPUT.read_bytes()) if r["tag"].startswith(PREFIX)]
    if args.tags:
        print("\n".join(r["tag"] for r in runs))
        return
    results = tables(runs)
    if args.blocks:
        for block in blocks():
            print(" ".join(block))
        return
    for key, rows in results.items():
        export_text("-" + key + ".csv", csv_text(rows), args.check)
    export_text(".svg", chart(results["paired"]), args.check)
    print(
        f"Verified {len(runs)} packed expert runs across {len(results['trials'])} extensions."
    )


if __name__ == "__main__":
    main()
