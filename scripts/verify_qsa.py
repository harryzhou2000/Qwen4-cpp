"""Recheck the published rollback, scheduling and replay measurements offline."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"
REF = {
    "observe-int8": "stock-int8",
    "tail-int8": "stock-int8",
    "tailcurve-int8": "curve-int8",
    "tailfork-int8": "curve-int8",
}


def read(name):
    with (BASE / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def group(name, key="case"):
    data = defaultdict(list)
    for r in read(name):
        data[r[key]].append(r)
    return data


def differential():
    tests = read("qsa-tail-test")
    assert len(tests) == 224
    cases = {
        (r["kv"], int(r["offset"]), int(r["width"]), int(r["keep"])): r for r in tests
    }
    bad = 0
    for kv in ("bf16", "fp8"):
        for offset in range(4):
            for width in range(2, 9):
                for keep in range(1, width):
                    r = cases[kv, offset, width, keep]
                    end = offset + keep
                    expected = int(end % 4 != 0 and end // 4 != (offset + width) // 4)
                    assert int(r["old_pool_bad"]) == int(r["old_tail_bad"]) == expected
                    assert r["new_pool_bad"] == r["new_tail_bad"] == "0"
                    bad += expected
    print(
        "Differential cases with stale tail and wrong pool", bad, "-> 0 of", len(tests)
    )


def human():
    old = group("seppia-decode-he")
    new = group("qsa-tail-he")
    assert set(new) == set(REF)
    for case, rows in new.items():
        assert [int(r["task"]) for r in rows] == list(range(164))
        for r, t in zip(rows, old[REF[case]], strict=True):
            assert r["cached"] == "0" and 0 < int(r["tokens"]) <= 512
            for k in (
                "task",
                "prompt",
                "prompt_sha256",
                "sha256",
                "program_sha256",
                "result",
                "tokens",
                "finish",
            ):
                assert r[k] == t[k], (case, r["task"], k)
        print(
            case,
            sum(r["result"] == "pass" for r in rows),
            "/164, all answers match",
            REF[case],
            "medians",
            median(float(r["ttft_ms"]) for r in rows),
            median(float(r["tps"]) for r in rows),
        )


def live():
    timings = group("qsa-tail")
    assert set(timings) == set(REF)
    hashes = {r["case"]: r["text_sha256"] for r in read("qsa-tail-repetition")}
    assert set(hashes) == set(REF) - {"tailfork-int8"}
    hashes["tailfork-int8"] = hashes["tailcurve-int8"]
    assert (
        hashes["observe-int8"] == group("seppia-decode")["stock-int8"][0]["text_sha256"]
    )
    for case, rows in timings.items():
        expected = {"tailcurve-int8": "abcd", "tailfork-int8": "cd"}.get(case, "ab")
        assert sorted(r["tag"] for r in rows) == list(expected)
        for r in rows:
            assert (r["cached"], r["prompt"], r["tokens"]) == ("32790", "40995", "4096")
            assert r["text_sha256"] == hashes[case]
            assert 0 < int(r["exposed"]) <= int(r["partial"]) <= int(r["rounds"])
            assert abs(4095 / int(r["rounds"]) - float(r["advance"])) < 0.006
            assert (
                abs(
                    float(r["total_s"])
                    - float(r["ttft_ms"]) / 1000
                    - 4095 / float(r["tps"])
                )
                < 0.001
            )
        for tags in ("ab", "cd"):
            pair = [r for r in rows if r["tag"] in tags]
            if pair:
                print(
                    case,
                    tags,
                    *(
                        round(mean(float(r[key]) for r in pair), 3)
                        for key in ("ttft_ms", "tps", "total_s")
                    ),
                )
    sweep = group("qsa-tail-matrix", "variant")
    assert set(sweep) == {"tail-int8", "tailcurve-int8", "tailfork-int8"}
    for r, t in zip(sweep["tailcurve-int8"], sweep["tailfork-int8"], strict=True):
        for key in ("task", "k", "trial", "text_sha256", "tokens", "finish"):
            assert r[key] == t[key]
    for case, rows in sweep.items():
        assert len(rows) == 15
        assert all(r["cached"] == "0" for r in rows[:9])
        assert [int(r["k"]) for r in rows[9:]] == [0, 32, 64, 128, 256, 512]
        for r in rows[9:]:
            depth = int(r["k"])
            assert int(r["cached"]) == (1024 * depth + 22 if depth else 0)
            assert int(r["prompt"]) == int(r["cached"]) + (8205 if depth else 8214)
            assert int(r["tokens"]) == (4053 if depth == 512 else 4096)
            if depth == 32:
                assert r["text_sha256"] == hashes[case]
            print(
                case, depth, round(1000 * float(r["ttft"])), round(float(r["tps"]), 1)
            )


def replay():
    original = {r["source"]: r for r in read("crossed-replay") if r["tag"] == "capture"}
    data = group("qsa-tail-replay", "engine")
    assert set(data) == {"seppia", "tail", "tailcurve", "tailfork"}
    for r, t in zip(data["tailcurve"], data["tailfork"], strict=True):
        for key in ("rounds", "verified_rows", "ids_sha256", "text_sha256"):
            assert r[key] == t[key]
    for case, rows in data.items():
        assert [r["source"] for r in rows] == ["wide", "seppia", "seppia", "wide"]
        for i, r in enumerate(rows):
            assert int(r["trial"]) == i
            assert (r["prompt"], r["cached"], r["tokens"]) == ("40995", "32790", "4096")
            for key in ("ids_sha256", "text_sha256"):
                assert r[key] == original[r["source"]][key]
            assert math.isclose(
                float(r["advance"]), 4095 / int(r["rounds"]), abs_tol=0.000006
            )
            assert math.isclose(
                float(r["ms_per_round"]),
                4095000 / float(r["tps"]) / int(r["rounds"]),
                abs_tol=0.00005,
            )
        for source in original:
            pair = [r for r in rows if r["source"] == source]
            print(
                case,
                source,
                *(
                    round(mean(float(r[key]) for r in pair), 3)
                    for key in ("tps", "advance", "ms_per_round")
                ),
            )
    cost = {
        int(r["width"]): float(r["round_us"])
        for r in read("seppia-widths")
        if r["case"] == "clock-int8"
    }
    leaves = group("qsa-leaves", "source")
    assert set(leaves) == set(original)
    for source, rows in leaves.items():
        assert source in original and [int(r["drafts"]) for r in rows] == list(range(8))
        for r in rows:
            assert (
                0
                <= int(r["confident_hit"])
                <= int(r["best_leaf_hit"])
                <= int(r["second_hit"])
                <= int(r["rounds"]) - int(r["full"])
            )
            assert int(r["confident_hit"]) <= int(r["confident"]) <= int(r["rounds"])
        assert 4088 <= sum(int(r["advance"]) for r in rows) <= 4095
        duration = sum(cost[k + 1] * int(r["rounds"]) for k, r in enumerate(rows))
        advance = sum(int(r["advance"]) for r in rows)
        for widths in (range(1, 7), range(3, 6)):
            extra = sum(
                (cost[k + 2] - cost[k + 1]) * int(rows[k]["rounds"]) for k in widths
            )
            gain = sum(int(rows[k]["best_leaf_hit"]) for k in widths)
            ratio = (1 + gain / advance) / (1 + extra / duration)
            print(
                source,
                widths,
                "estimated advance, cost, net rate changes (%)",
                *(
                    round(100 * x, 3)
                    for x in (gain / advance, extra / duration, ratio - 1)
                ),
            )
        print(
            source,
            "all slots",
            *(
                sum(int(r[k]) for r in rows)
                for k in ("rounds", "advance", "second_hit", "best_leaf_hit")
            ),
        )
        print(
            source,
            "spare slots",
            *(
                sum(int(r[k]) for r in rows[1:7])
                for k in (
                    "rounds",
                    "advance",
                    "second_hit",
                    "best_leaf_hit",
                    "confident",
                    "confident_hit",
                )
            ),
        )


def traces():
    counters = read("qsa-ncu")
    assert [r["snapshots"] for r in counters] == ["0", "1"]
    for r in counters:
        assert (r["width"], r["threads"], r["blocks"]) == ("8", "128", "1")
        assert float(r["duration_us"]) > 0 and r["spill_requests"] == "0"
    groups = group("qsa-schedule", "build")
    assert set(groups) == {"tailcurve", "tailfork"}
    assert [r["width"] for r in groups["tailcurve"]] == [
        r["width"] for r in groups["tailfork"]
    ]
    for build, rows in groups.items():
        assert {r["streams"] for r in rows} == {"1" if build == "tailcurve" else "2"}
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
        warm = [r for r in rows if r["first"] == "0"]
        print(
            build,
            len(rows),
            "rounds",
            *(
                round(mean(float(r[key]) for r in warm), 2)
                for key in (
                    "span_us",
                    "kernel_us",
                    "overlap_us",
                    "idle_us",
                    "append_us",
                    "routed_us",
                )
            ),
        )
        api = group("qsa-runtime", "build")[build]
        for r in api:
            if r["api"].startswith(
                ("cudaGraphLaunch", "cudaStreamSynchronize", "cudaGraphInstantiate")
            ):
                print(r["api"], r["count"], r["ms"])


if __name__ == "__main__":
    differential()
    human()
    live()
    replay()
    traces()
