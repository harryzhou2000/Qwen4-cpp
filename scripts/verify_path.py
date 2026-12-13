"""Offline tests for branch-specific warp ordering, estimates and paired evidence."""

import argparse
import csv
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, median


def read(name):
    path = (
        Path(__file__).resolve().parents[1] / "docs/benchmarks/coding" / (name + ".csv")
    )
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def group(name, key="case"):
    groups = defaultdict(list)
    for row in read(name):
        groups[row[key]].append(row)
    return groups


def check_plans():
    # CPU analogue of make_path_plan. Compare term order AND warp boundaries
    # with an independent first-seen walk on a left-packed path.
    rng = Random(4080)
    shapes = nodes = 0
    for width in range(4, 9):
        for parents in product(*(range(i) for i in range(1, width))):
            shapes += 1
            # Rotate between complete overlap, high reuse, sparse reuse and disjoint experts.
            universe = (8, 16, 256, 0)[shapes % 4]
            routed = [
                rng.sample(range(universe), 8)
                if universe
                else list(range(8 * j, 8 * j + 8))
                for j in range(width)
            ]
            masks = {}
            for row, experts in enumerate(routed):
                for slot, expert in enumerate(experts):
                    masks[expert] = masks.get(expert, 0) | (1 << (row * 8 + slot))
            paths = [[0]]
            for row, parent in enumerate(parents, 1):
                paths.append([*paths[parent], row])
            for token, path in enumerate(paths):
                nodes += 1
                visible = sum(255 << (8 * j) for j in path)
                first = {e: (m & visible) & -(m & visible) for e, m in masks.items()}
                starts = sum(first.values())
                keys = {}
                for e, mask in masks.items():
                    slot = (mask >> (token * 8)) & 255
                    if slot:
                        rank = (starts & (first[e] - 1)).bit_count()
                        k = (rank & 7) * 8 + (rank >> 3)
                        keys[k] = slot.bit_length() - 1
                assert len(keys) == 8
                bits = sum(1 << k for k in keys)
                actual = [None] * 8
                for k, slot in keys.items():
                    pos = (bits & ((1 << k) - 1)).bit_count()
                    last = ((bits >> k) & ((255 >> (k & 7)) & ~1)) == 0
                    actual[pos] = (slot, last)
                order = list(dict.fromkeys(e for j in path for e in routed[j]))
                expect = []
                for warp in range(8):
                    terms = [
                        routed[token].index(e)
                        for e in order[warp::8]
                        if e in routed[token]
                    ]
                    expect.extend((t, i == len(terms) - 1) for i, t in enumerate(terms))
                assert actual == expect, (parents, token, actual, expect)
    print("CPU reduction plans", shapes, "topologies", nodes, "node checks")


def check_paths():
    rows = read("tree-paths-linear")
    assert len(rows) == 128
    assert {
        (int(r["position"]) > 2048, int(r["position"]) % 4, int(r["node"]))
        for r in rows
    } == {(s, a, n) for s in (True, False) for a in range(4) for n in range(8)}
    for r in rows:
        pos, n, kept = (int(r[k]) for k in ("position", "node", "kept"))
        assert kept == [1, 2, 3, 3, 4, 4, 5, 5][n] and int(r["rounded"]) == int(n == 7)
        assert int(r["blocks"]) == (pos + kept) // 4 - pos // 4
        assert all(int(r[k]) == 0 for k in ("state", "logits", "taps", "kv", "pool"))
    resources = read("tree-path-resources")
    assert len(resources) == 4 and all(
        int(r[k]) == 0
        for r in resources
        for k in ("stack", "local", "spill_instructions")
    )
    print("GPU differential", len(rows), "cases, all matched")


def check_accuracy():
    rows = read("tree-path-he")
    assert [int(r["task"]) for r in rows] == list(range(164))
    assert sum(r["result"] == "pass" for r in rows) == 156
    for source, case in [
        ("qsa-tail-he", "tailfork-int8"),
        ("tree-he", "treecost-int8"),
    ]:
        ref = group(source)[case]
        flips = []
        changed = 0
        for r, b in zip(rows, ref, strict=True):
            assert (
                r["case"] == "path-int8"
                and r["cached"] == "0"
                and 0 < int(r["tokens"]) <= 512
            )
            assert r["finish"] in ("stop", "length") and r["result"] in (
                "pass",
                "assertion",
                "timeout",
                "syntax",
                "exception",
            )
            assert all(r[k] == b[k] for k in ("task", "prompt", "prompt_sha256"))
            if r["sha256"] != b["sha256"]:
                changed += 1
            else:
                assert r["program_sha256"] == b["program_sha256"]
            if r["program_sha256"] == b["program_sha256"]:
                assert r["result"] == b["result"]
            if (r["result"] == "pass") != (b["result"] == "pass"):
                flips.append((r["task"], r["result"]))
        assert (changed, flips) == (
            (44, [("93", "pass")])
            if case == "tailfork-int8"
            else (4, [("132", "pass")])
        )
        print(
            "Path vs",
            case,
            sum(r["result"] == "pass" for r in rows),
            "/164",
            changed,
            "texts changed",
            flips,
            "median TTFT, TPS",
            *[median(float(r[k]) for r in rows) for k in ("ttft_ms", "tps")],
        )


def check_bench():
    live = group("tree-path-live")
    assert set(live) == {"tailfork-int8", "treecost-int8", "path-int8"}
    refs = {r["case"]: r["text_sha256"] for r in read("tree-live")}
    (repeat,) = read("tree-path-repetition")
    refs[repeat["case"]] = repeat["text_sha256"]
    replay = group("tree-path-replay", "engine")
    assert set(replay) == {"path", "treecost"}
    originals = {
        r["source"]: r for r in read("crossed-replay") if r["tag"] == "capture"
    }
    for case, rows in live.items():
        assert [r["tag"] for r in rows] == ["pa", "pb"]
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
            "live mean TTFT, TPS, total s, advance",
            *[
                mean(float(r[k]) for r in rows)
                for k in ("ttft_ms", "tps", "total_s", "advance")
            ],
        )
    for case, rows in replay.items():
        assert [r["source"] for r in rows] == ["wide", "seppia", "seppia", "wide"]
        for r in rows:
            assert (r["cached"], r["prompt"], r["tokens"]) == ("32790", "40995", "4096")
            assert all(
                r[k] == originals[r["source"]][k] for k in ("text_sha256", "ids_sha256")
            )
            n = int(r["rounds"])
            assert (
                0 < int(r["branched_rounds"]) <= n <= int(r["verified_rows"]) <= 8 * n
            )
            assert math.isclose(4095 / n, float(r["advance"]), abs_tol=0.000006)
            assert math.isclose(
                4095000 / n, float(r["tps"]) * float(r["ms_per_round"]), abs_tol=0.01
            )
        for s in originals:
            both = [r for r in rows if r["source"] == s]
            assert len({r["rounds"] for r in both}) == 1
            print(
                case,
                s,
                "TPS, advance, ms/round",
                *[
                    mean(float(r[k]) for r in both)
                    for k in ("tps", "advance", "ms_per_round")
                ],
            )


def check_matrix():
    rows = read("tree-path-matrix")
    control = group("qsa-tail-matrix", "variant")["tailfork-int8"]
    assert len(rows) == len(control) == 15
    assert [int(r["k"]) for r in rows[9:]] == [0, 32, 64, 128, 256, 512]
    for r, old in zip(rows, control, strict=True):
        assert r["variant"] == "path-int8"
        for key in (
            "task",
            "k",
            "trial",
            "context",
            "limit",
            "prompt",
            "cached",
            "fresh",
        ):
            assert r[key] == old[key], (r["task"], key, r[key], old[key])
        if r["task"] != "swe":
            assert r["cached"] == "0" and 0 < int(r["tokens"]) <= 512
            continue
        k = int(r["k"])
        assert int(r["tokens"]) == (4053 if k == 512 else 4096)
        assert int(r["cached"]) == (k * 1024 + 22 if k else 0)
        assert int(r["fresh"]) == (8205 if k else 8214)
        if k == 32:
            assert (
                r["text_sha256"]
                == group("tree-path-live")["path-int8"][0]["text_sha256"]
            )
        print(
            "Cached K, prime, TTFT ms, TPS, same text",
            k,
            r["prime_s"],
            round(float(r["ttft"]) * 1000, 1),
            round(float(r["tps"]), 1),
            r["text_sha256"] == old["text_sha256"],
        )


def check_schedule():
    trials = read("graph-overhead")
    assert [r["mode"] for r in trials] == [
        "plain",
        "graph",
        "node",
        "node",
        "graph",
        "plain",
    ]
    assert len({r["text_sha256"] for r in trials}) == 1
    times = defaultdict(list)
    for r in trials:
        assert (r["cached"], r["prompt"], r["tokens"], r["rounds"]) == (
            "32790",
            "40995",
            "128",
            "36",
        )
        assert abs(127000 / float(r["tps"]) - float(r["decode_ms"])) < 0.01
        assert abs(float(r["decode_ms"]) - 36 * float(r["per_round_ms"])) < 0.002
        assert r["graph_launches"] == ("" if r["mode"] == "plain" else "108")
        times[r["mode"]].append(float(r["per_round_ms"]))
    print("128-token request ms per round", {k: mean(v) for k, v in times.items()})
    cycles = group("decode-cycles", "tag")
    assert set(cycles) == {"qldsm", "stailfork", "stree", "streecost", "spath"}
    for tag, rows in cycles.items():
        assert [int(r["round"]) for r in rows] == list(range(len(rows)))
        warm = [r for r in rows[1:] if r["capture"] == "0"]
        for r in rows:
            v = {k: float(x) for k, x in r.items() if k.endswith("_us")}
            assert min(v.values()) >= 0 and v["sync_gpu_active_us"] <= v["sync_us"]
            assert v["launch_gap_us"] <= min(v["gap_us"], v["launch_us"])
            assert abs(v["cycle_us"] - v["verify_us"] - v["before_verify_us"]) < 0.002
            assert (
                abs(
                    v["cycle_us"]
                    - sum(
                        v[k]
                        for k in (
                            "verify_kernel_us",
                            "other_kernel_us",
                            "gap_us",
                            "transfer_only_us",
                        )
                    )
                )
                < 0.002
            )
        print(
            tag,
            len(warm),
            "warm cycles",
            {
                k: round(mean(float(r[k]) for r in warm), 2)
                for k in rows[0]
                if k.endswith("_us")
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plans-only", action="store_true")
    args = p.parse_args()
    check_plans()
    check_paths()
    if not args.plans_only:
        check_accuracy()
        check_bench()
        check_matrix()
        check_schedule()
