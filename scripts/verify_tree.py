"""Audit the Seppia tree experiment offline with only Python's standard library."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

TREES = {"tree", "treecost", "ordered"}
BUILDS = TREES | {"orderline", "tailfork"}


def read(stem):
    path = (
        Path(__file__).resolve().parents[1] / "docs/benchmarks/coding" / (stem + ".csv")
    )
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def group(stem, key="case"):
    out = defaultdict(list)
    for row in read(stem):
        out[row[key]].append(row)
    return out


def check_accuracy():
    controls = group("qsa-tail-he")["tailfork-int8"]
    builds = group("tree-he")
    assert set(builds) == {f"{c}-int8" for c in BUILDS - {"tailfork"}}
    for case, rows in builds.items():
        assert [int(r["task"]) for r in rows] == list(range(164))
        assert (
            sum(r["result"] == "pass" for r in rows)
            == {
                "tree-int8": 155,
                "treecost-int8": 155,
                "orderline-int8": 153,
                "ordered-int8": 152,
            }[case]
        )
        diffs, flips = [], []
        for r, old in zip(rows, controls, strict=True):
            assert r["cached"] == "0" and 0 < int(r["tokens"]) <= 512
            assert r["finish"] in ("length", "stop")
            assert r["result"] in (
                "pass",
                "syntax",
                "assertion",
                "timeout",
                "exception",
            )
            for k in ("task", "prompt", "prompt_sha256"):
                assert r[k] == old[k]
            if r["sha256"] != old["sha256"]:
                diffs.append(int(r["task"]))
            else:
                assert r["program_sha256"] == old["program_sha256"]
            if (r["result"] == "pass") != (old["result"] == "pass"):
                flips.append(int(r["task"]))
            if r["program_sha256"] == old["program_sha256"]:
                assert r["result"] == old["result"]
        print(
            case,
            sum(r["result"] == "pass" for r in rows),
            "of 164",
            "median TTFT, TPS",
            *[median(float(r[k]) for r in rows) for k in ("ttft_ms", "tps")],
            "changed texts",
            len(diffs),
            "pass flips",
            flips,
        )


def check_live():
    groups = group("tree-live")
    assert set(groups) == {f"{c}-int8" for c in BUILDS}
    refs = {r["case"]: r["text_sha256"] for r in read("tree-repetition")}
    refs["tailfork-int8"] = group("qsa-tail")["tailfork-int8"][0]["text_sha256"]
    for case, rows in groups.items():
        expected = (
            "abcd"
            if case == "tailfork-int8"
            else "ab"
            if case.startswith("tree")
            else "cd"
        )
        assert [r["tag"] for r in rows] == ["t" + key for key in expected]
        for r in rows:
            assert r["text_sha256"] == refs[case]
            assert (r["cached"], r["prompt"], r["tokens"]) == ("32790", "40995", "4096")
            assert (
                abs(
                    float(r["ttft_ms"]) / 1000
                    + 4095 / float(r["tps"])
                    - float(r["total_s"])
                )
                < 0.001
            )
        print(
            case,
            "live TTFT, decode, total, advance",
            *[
                round(mean(float(r[k]) for r in rows), 3)
                for k in ("ttft_ms", "tps", "total_s", "advance")
            ],
        )


def check_replay():
    refs = {r["source"]: r for r in read("crossed-replay") if r["tag"] == "capture"}
    assert set(refs) == {"wide", "seppia"}
    proposals = read("tree-proposal")
    pairs = read("tree-replay")
    assert len(proposals) == 4 and len(pairs) == 20
    for r in proposals + pairs:
        assert (r["cached"], r["prompt"], r["tokens"]) == ("32790", "40995", "4096")
        for k in ("ids_sha256", "text_sha256"):
            assert r[k] == refs[r["source"]][k]
        n = int(r["rounds"])
        assert n <= int(r["verified_rows"]) <= 8 * n
        assert 0 <= int(r["branched_rounds"]) <= n
        assert math.isclose(4095 / n, float(r["advance"]), abs_tol=0.000006)
        if "policy" in r:
            assert 0 < int(r["side_hits"]) <= int(r["branched_rounds"])
        else:
            assert r["lookup_rounds"] == "0"
            assert math.isclose(
                float(r["tps"]) * float(r["ms_per_round"]), 4095000 / n, abs_tol=0.01
            )
    assert {(r["policy"], r["source"]) for r in proposals} == {
        (p, s) for p in ("cost", "fixed") for s in refs
    }
    groups = group("tree-replay", "engine")
    assert set(groups) == BUILDS
    for case, rows in groups.items():
        assert [r["source"] for r in rows] == ["wide", "seppia", "seppia", "wide"]
        for source in refs:
            both = [r for r in rows if r["source"] == source]
            assert len({r["rounds"] for r in both}) == 1
            assert (int(both[0]["branched_rounds"]) > 0) == (case in TREES)
            print(
                case,
                source,
                "TPS, advance, ms, rows/round",
                *[
                    round(mean(float(r[k]) for r in both), 4)
                    for k in ("tps", "advance", "ms_per_round")
                ],
                round(int(both[0]["verified_rows"]) / int(both[0]["rounds"]), 3),
            )


def check_paths(ordered):
    paths = read("tree-paths-ordered" if ordered else "tree-paths")
    assert len(paths) == 128
    failures = 0
    assert {
        (int(r["position"]) > 2048, int(r["position"]) % 4, int(r["node"]))
        for r in paths
    } == {(s, a, n) for s in (True, False) for a in range(4) for n in range(8)}
    for r in paths:
        pos, n, kept = (int(r[k]) for k in ("position", "node", "kept"))
        assert kept == [1, 2, 3, 3, 4, 4, 5, 5][n]
        assert int(r["blocks"]) == (pos + kept) // 4 - pos // 4
        assert int(r["rounded"]) == int(n == 7)
        failures += any(
            int(r[k]) != 0 for k in ("state", "logits", "taps", "kv", "pool")
        )
    print("Branch vs linear differences", failures, "of", len(paths))
    assert failures == (0 if ordered else 39)
    resources = read("tree-ordered-resources" if ordered else "tree-resources")
    assert (len(resources), len({r["kernel"] for r in resources})) == (
        (4, 1) if ordered else (25, 11)
    )
    assert all(
        int(r[k]) == 0
        for r in resources
        for k in ("spill_instructions", "stack", "local")
    )


def check_traces():
    traces = group("tree-schedule", "build")
    assert set(traces) == {"tree", "tailfork", "treecost"}
    runtime = group("tree-runtime", "build")
    for build, rows in traces.items():
        assert sum(
            int(r["count"])
            for r in runtime[build]
            if r["api"].startswith("cudaGraphLaunch")
        ) == 3 * len(rows)
        assert [int(r["index"]) for r in rows] == list(range(len(rows)))
        for r in rows:
            assert (
                abs(
                    float(r["span_us"])
                    - float(r["kernel_us"])
                    + float(r["overlap_us"])
                    - float(r["idle_us"])
                )
                < 0.003
            )
            assert (float(r["commit_us"]) > 0) == (
                build != "tailfork" and int(r["width"]) > 1
            )
        for w in (0, 8):
            warm = [
                r for r in rows if r["first"] == "0" and (not w or int(r["width"]) == w)
            ]
            assert warm
            print(
                build,
                "width",
                w or "all",
                len(warm),
                {
                    k: round(mean(float(r[k]) for r in warm), 2)
                    for k in rows[0]
                    if k.endswith("_us")
                },
            )


def check_moe():
    ncu = read("tree-ncu")
    assert [r["reduction"] for r in ncu] == ["default", "ordered"]
    for row in ncu:
        assert (
            row["rows"] == "8"
            and row["experts"] == "38"
            and row["spill_requests"] == "0"
        )
        assert 0 < float(row["compute_pct"]) < float(row["dram_pct"]) <= 100
    moe = group("tree-moe", "experts")
    assert set(moe) == {"38", "54"}
    for n, rows in moe.items():
        assert [int(r["trial"]) for r in rows] == list(range(1, 7))
        assert [r["reduction"] for r in rows] == [
            "stock",
            "ordered",
            "ordered",
            "stock",
            "stock",
            "ordered",
        ]
        for row in rows:
            assert (
                abs(
                    float(row["weight_gbs"])
                    - int(n) * 2048 * 288 / (float(row["graph_us"]) * 1000)
                )
                < 0.2
            )
        print(
            n,
            "experts, median graph us, stock/ordered",
            *[
                median(float(r["graph_us"]) for r in rows if r["reduction"] == mode)
                for mode in ("stock", "ordered")
            ],
        )


if __name__ == "__main__":
    check_accuracy()
    check_live()
    check_replay()
    check_paths(False)
    check_paths(True)
    check_moe()
    check_traces()
