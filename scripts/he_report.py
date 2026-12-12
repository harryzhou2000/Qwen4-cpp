"""Rebuild pass@1 and paired comparisons from public first-attempt data."""

import csv
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/followup"
NAMES = {
    "qwen4_fast": "qwen4_fast",
    "strata": "Strata",
    "seppia": "Seppia",
    "llama": "llama.cpp",
}


def rows(name):
    with (BASE / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def ids(vals):
    return ", ".join(map(str, sorted(vals))) or "—"


def precision_rows():
    labels = {
        "iq4-bf16": "qwen4_fast IQ4 · BF16 attention",
        "ista": "qwen4_fast ISTA IQ3",
        "ista-bf16": "qwen4_fast ISTA IQ3 · BF16 attention",
        "seppia": "Seppia IQ4 · BF16 dense",
        "plebf16": "Seppia IQ4 · BF16 PLE only",
    }
    groups = defaultdict(dict)
    for r in rows("gsq-accuracy.csv"):
        tag, mode, cap = r["profile"].rsplit("-", 2)
        assert int(r["cached"]) == 0
        groups[tag, mode + "-" + cap][int(r["task"])] = r
    for r in rows("precision.csv"):
        if r["kv"] != "fp8":
            continue
        if r["build"] == "plebf16":
            tag = "plebf16"
        elif r["dense"] == "bf16" and r["build"] in ("release", "fixed"):
            tag = "seppia"
        else:
            continue
        mode = r["mode"]
        if r["dflash_draft"]:
            mode += " / " + r["dflash_draft"].upper()
        groups[tag, mode][int(r["task"])] = r
    assert len(groups) == 13
    for tag, label in labels.items():
        base = groups[tag, "plain-0"]
        for (name, mode), g in sorted(groups.items(), reverse=True):
            if name != tag:
                continue
            assert set(g) == set(range(164))
            n = sum(r["result"] == "pass" for r in g.values())
            diff = sum(r["sha256"] != base[i]["sha256"] for i, r in g.items())
            wins = sum(
                r["result"] == "pass" and base[i]["result"] != "pass"
                for i, r in g.items()
            )
            losses = sum(
                r["result"] != "pass" and base[i]["result"] == "pass"
                for i, r in g.items()
            )
            limit = sum(r["finish"] == "length" for r in g.values())
            yield f"| {label} | {mode} | {n} | {100 * n / 164:.2f}% | {diff} | {wins} | {losses} | {limit} |"


def report():
    tasks = set(range(164))
    groups = defaultdict(dict)
    for r in rows("humaneval.csv"):
        g = groups[r["profile"]]
        i = int(r["task"])
        assert i not in g and 0 < int(r["tokens"]) <= 512 and len(r["sha256"]) == 64
        assert int(r["cached"]) == 0 and r["finish"] in ("stop", "length")
        g[i] = r
    expected = {
        e + "-" + m
        for e in NAMES
        for m in ["plain-0", "mtp-3", "dflash2-7"]
        if e != "qwen4_fast" or m != "mtp-3"
    }
    assert set(groups) == expected and all(set(g) == tasks for g in groups.values())
    passed = {
        p: {i for i, r in g.items() if r["result"] == "pass"} for p, g in groups.items()
    }
    online = defaultdict(set)
    for r in rows("online.csv"):
        if int(r["passed"]):
            online[r["engine"]].add(int(r["task"]))
    assert len(online) == 2 and all(len(v) == 151 for v in online.values())
    lines = [
        "# HumanEval correctness",
        "",
        "One greedy completion per task. Changes count different raw text hashes versus the same engine in plain mode. Wins and losses compare test outcomes on the same task.",
        "",
        "| Engine | Mode | Passed / 164 | Pass@1 | Changed | Wins | Losses | At limit |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for e, label in NAMES.items():
        base = e + "-plain-0"
        for method in ["plain-0", "mtp-3", "dflash2-7"]:
            p = e + "-" + method
            if p not in groups:
                continue
            g = groups[p]
            n = len(passed[p])
            changed = sum(g[i]["sha256"] != groups[base][i]["sha256"] for i in tasks)
            lines.append(
                f"| {label} | {method} | {n} | {100 * n / 164:.2f}% | {changed} | {len(passed[p] - passed[base])} | {len(passed[base] - passed[p])} | {sum(r['finish'] == 'length' for r in g.values())} |"
            )
    added = list(precision_rows())
    lines.extend(added)
    common = tasks - set.union(*passed.values())
    lines += [
        "",
        "The added profiles use their own plain baseline. See [the timing comparison](../coding/tables.md), [precision settings](../coding/variants.md) and [PLE ablation](precision.md). The failure and online analyses below cover the original eleven IQ4 profiles.",
        "",
        f"All original profiles passed {len(set.intersection(*passed.values()))} tasks. Shared failures were {ids(common)}.",
        "",
        "## Failures by profile",
        "",
        "| Profile | Assertion | Syntax | Exception | Timeout | Additional failed IDs beyond shared failures |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for p, g in groups.items():
        c = Counter(r["result"] for r in g.values())
        lines.append(
            f"| {p} | {c['assertion']} | {c['syntax']} | {c['exception']} | {c['timeout']} | {ids(tasks - passed[p] - common)} |"
        )
    lines += [
        "",
        "## Published RTX 3090 IQ4 comparison",
        "",
        "Both published runs passed 151. Gains and losses list task IDs relative to that engine’s published result. See the [protocol notes](README.md) before interpreting differences.",
        "",
        "| Local profile | Gains | Losses |",
        "|---|---|---|",
    ]
    for p in groups:
        e = p.split("-")[0].replace("qwen4_fast", "qwen4")
        if e in online:
            lines.append(
                f"| {p} | {ids(passed[p] - online[e])} | {ids(online[e] - passed[p])} |"
            )
    (BASE / "scores.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with (BASE / "pairs.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["a", "b", "same_output", "both_pass", "both_fail", "a_only", "b_only"]
        )
        for a, b in combinations(groups, 2):
            w.writerow(
                [
                    a,
                    b,
                    sum(
                        groups[a][i]["sha256"] == groups[b][i]["sha256"] for i in tasks
                    ),
                    len(passed[a] & passed[b]),
                    len(tasks - passed[a] - passed[b]),
                    ids(passed[a] - passed[b]),
                    ids(passed[b] - passed[a]),
                ]
            )
    print("Validated", (len(groups) + len(added)) * 164, "first completions")


if __name__ == "__main__":
    report()
