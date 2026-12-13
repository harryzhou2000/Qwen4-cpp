"""Verify public hybrid results without a GPU, weights, private text or third-party packages."""

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    assert rows and all(None not in r and None not in r.values() for r in rows)
    return rows


def group(name, field="case"):
    groups = defaultdict(list)
    for r in read(name):
        groups[r[field].removesuffix("-int8")].append(r)
    return groups


def accuracy():
    suites = group("hybrid-he")
    suites["path"] = read("tree-path-he")
    suites["tailfork"] = group("qsa-tail-he")["tailfork"]
    verdicts = {}
    scores = {}
    for name, rows in suites.items():
        assert len(rows) == 164
        flips = []
        changed = 0
        for i, (row, base) in enumerate(zip(rows, suites["path"], strict=True)):
            assert int(row["task"]) == i and row["case"] == name + "-int8"
            assert row["cached"] == "0" and 0 < int(row["tokens"]) <= 512
            assert row["finish"] in ("stop", "length")
            for key in ("prompt_sha256", "prompt"):
                assert row[key] == base[key]
            for key in ("program_sha256", "sha256", "prompt_sha256"):
                assert re.fullmatch("[0-9a-f]{64}", row[key])
            result = row["result"]
            assert result in {"pass", "assertion", "syntax", "exception", "timeout"}
            assert verdicts.setdefault(row["program_sha256"], result) == result
            changed += row["sha256"] != base["sha256"]
            if (result == "pass") != (base["result"] == "pass"):
                flips.append(("+" if result == "pass" else "-") + str(i))
        scores[name] = sum(r["result"] == "pass" for r in rows)
        print(name, scores[name], "of 164, changed vs path", changed, "flips", *flips)
    assert scores == {
        "path": 156,
        "tailfork": 155,
        "repair": 155,
        "batch": 155,
        "budget": 157,
        "bridge": 157,
        "lattice": 157,
        "resident": 157,
        "packed": 157,
        "graph": 157,
    }
    for ref, case in (
        ("repair", "batch"),
        ("lattice", "resident"),
        ("lattice", "packed"),
        ("lattice", "graph"),
    ):
        assert all(
            (r["sha256"], r["program_sha256"]) == (s["sha256"], s["program_sha256"])
            for r, s in zip(suites[ref], suites[case], strict=True)
        )
    return scores


def counters(r):
    assert (r["prompt"], r["cached"], r["tokens"]) == ("40995", "32790", "4096")
    history(r)


def history(r):
    if not r["wide"]:
        assert not r["direct"]
        return
    wide, proposed, accepted, repairs, retained = map(
        int, (r[k] for k in ("wide", "proposed", "accepted", "repairs", "retained"))
    )
    assert 0 <= int(r["first_hits"]) <= int(r["grafts"])
    assert 0 <= repairs <= wide and 0 <= accepted <= proposed
    assert 16 * wide <= proposed + wide <= 64 * wide and (proposed + wide) % 16 == 0
    assert repairs <= retained <= 63 * repairs
    assert accepted + wide <= int(r["tokens"]) - 1
    complete = accepted + wide - retained
    assert 16 * (wide - repairs) <= complete <= 64 * (wide - repairs)
    assert complete % 16 == 0
    assert int(r["direct"]) >= 0
    assert bool(wide) == (float(r["wide_ms"]) > 0)
    assert bool(repairs) == (float(r["repair_ms"]) > 0)


def compare(scores):
    texts = {r["case"].removesuffix("-int8"): r for r in read("hybrid-repetition")}
    live = group("hybrid-live")
    replay = group("hybrid-replay", "engine")
    assert sum(map(len, live.values())) == 34
    assert sum(map(len, replay.values())) == 56
    assert set(live) == set(replay) == set(texts)
    assert set(live) == set(scores) | {"graft", "lookup", "prompt"}
    copies = {(r["case"], r["tag"]): r for r in read("hybrid-copies")}
    assert set(copies) == {
        (r["case"], r["tag"])
        for rows in live.values()
        for r in rows
        if r["tag"].startswith("hxfinal")
    }
    originals = {r["source"]: r for r in read("tree-path-replay")}
    assert set(originals) == {"wide", "seppia"}
    for name, rows in live.items():
        inspect = texts[name]
        assert int(inspect["cached"]) == 32790 and int(inspect["tokens"]) == 4096
        for n in (32, 128, 512):
            assert (
                0 < float(inspect[f"distinct_{n}_pct"]) <= 100
                and int(inspect[f"max_{n}_count"]) >= 1
            )
        for r in rows:
            counters(r)
            assert int(r["peak_mib"]) < 32768 and int(r["reasoning_chunks"]) > 0
            assert int(r["answer_chunks"]) == 0
            cache = int(r["resident_weights"]), int(r["resident_bytes"])
            if name == "packed":
                assert cache == (310, 1582087680)
            else:
                assert cache == ((390, 3494379520) if name == "resident" else (0, 0))
            key = (r["case"], r["tag"])
            if key in copies:
                counts = copies[key]
                assert counts["text_sha256"] == r["text_sha256"]
                assert int(counts["windows"]) == int(inspect["chars"]) - 511
                assert (
                    0
                    <= int(counts["duplicates_in_input"])
                    <= min(int(counts["in_input"]), int(counts["duplicate_windows"]))
                )
                assert (
                    0 <= int(counts["longest_nonoverlap"]) <= int(counts["chars"]) // 2
                )
                assert (
                    abs(
                        100
                        * (
                            1
                            - int(counts["duplicate_windows"]) / int(counts["windows"])
                        )
                        - float(inspect["distinct_512_pct"])
                    )
                    < 0.0051
                )
            assert r["text_sha256"] == inspect["text_sha256"]
            assert (
                abs(
                    float(r["ttft_ms"]) / 1000
                    + 4095 / float(r["tps"])
                    - float(r["total_s"])
                )
                < 0.001
            )
        extra = ("hxfinalcachea", "hxfinalcacheb", "hxfinalconfirma", "hxfinalconfirmb")
        if name in ("lattice", "packed"):
            added = [r for r in rows if r["tag"] in extra]
            assert sorted(r["tag"] for r in added) == sorted(extra)
            print(
                name,
                "cache experiment mean TTFT / TPS, median TTFT / TPS",
                *(
                    round(fn(float(r[k]) for r in added), 2)
                    for fn in (mean, median)
                    for k in ("ttft_ms", "tps")
                ),
            )
        tags = (
            extra if name == "packed" else ("hxrefa", "hxrefb", "hxfinala", "hxfinalb")
        )
        pairs = [r for r in rows if r["tag"] in tags]
        if name == "lattice":
            trials = pairs + [r for r in rows if r["tag"] in extra]
            assert len(trials) == 6
            assert all(
                float(r["ttft_ms"]) <= 800 and float(r["tps"]) >= 400 for r in trials
            )
            print(
                "Lattice, all six paired trials, mean TTFT / TPS",
                *(
                    round(mean(float(r[k]) for r in trials), 2)
                    for k in ("ttft_ms", "tps")
                ),
            )
        assert bool(pairs) == (name in scores)
        if pairs:
            assert sorted(r["tag"][-1] for r in pairs) == (
                ["a", "a", "b", "b"] if name == "packed" else ["a", "b"]
            )
            assert name in scores
            assert [
                r["source"] for r in replay[name] if r["tag"] in ("final", "ref")
            ] == ["wide", "seppia", "seppia", "wide"]
        values = pairs or rows
        sources = defaultdict(list)
        for r in replay[name]:
            counters(r)
            original = originals[r["source"]]
            for key in ("text_sha256", "ids_sha256"):
                assert r[key] == original[key]
            n = int(r["rounds"])
            assert 0 <= int(r["branched_rounds"]) <= n <= int(r["verified_rows"])
            assert int(r["lookup_rounds"]) == int(r["wide"] or 0)
            assert math.isclose(4095 / n, float(r["advance"]), abs_tol=0.000006)
            assert math.isclose(
                4095000 / n, float(r["tps"]) * float(r["ms_per_round"]), abs_tol=0.012
            )
            if r["tag"] in ("ref", "final") or not any(
                q["tag"] in ("ref", "final") for q in replay[name]
            ):
                sources[r["source"]].append(r)
        assert set(sources) == set(originals)
        for samples in sources.values():
            assert len({r["rounds"] for r in samples}) == 1
            assert len(samples) == (2 if pairs else 1)
        print(
            name,
            "paired" if pairs else "pilot",
            "TTFT / live / wide / seppia / distinct512",
            round(mean(float(r["ttft_ms"]) for r in values), 2),
            round(mean(float(r["tps"]) for r in values), 2),
            *(
                round(mean(float(r["tps"]) for r in sources[key]), 2)
                for key in ("wide", "seppia")
            ),
            inspect["distinct_512_pct"],
        )


def depth(scores):
    assert set(group("hybrid-matrix", "variant")) == {
        "budget",
        "lattice",
        "resident",
        "packed",
    }
    for case, rows in group("hybrid-matrix", "variant").items():
        assert case in scores and len(rows) == 15
        live = group("hybrid-live")[case]
        assert [(r["task"], int(r["trial"])) for r in rows[:9]] == [
            (task, trial) for trial in range(3) for task in ("he0", "he32", "he161")
        ]
        assert [int(r["k"]) for r in rows[9:]] == [0, 32, 64, 128, 256, 512]
        for r in rows:
            k = int(r["k"])
            assert (r["method"], r["cap"], r["tree_nodes"]) == ("hybrid", "63", "7")
            assert int(r["context"]) == 536576
            # Short HE requests can fall between 500 ms telemetry samples.
            if r["task"] == "swe" or r["peak_mib"]:
                assert 0 < int(r["peak_mib"]) < 32768
            assert int(r["cached"]) == (k * 1024 + 22 if k else 0)
            assert int(r["prompt"]) == int(r["fresh"]) + int(r["cached"])
            values = {
                key.removeprefix("history_"): v
                for key, v in r.items()
                if key.startswith("history_")
            }
            if r["task"] == "swe":
                assert r["finish"] == "length" and r["chunks"] == "0"
                assert values["wide"]
                history(dict(values, tokens=r["tokens"]))
            else:
                assert not any(values.values())
            if k:
                assert int(r["fresh"]) == 8205 and float(r["prime_s"]) > 0
                assert int(r["tokens"]) == min(4096, 536576 - 8 - int(r["prompt"]))
                if k == 32:
                    assert r["text_sha256"] == live[0]["text_sha256"]
                    assert all(
                        v == live[0][key]
                        for key, v in values.items()
                        if not key.endswith("_ms")
                    )
            assert re.fullmatch("[0-9a-f]{64}", r["text_sha256"])
    matrix = group("hybrid-matrix", "variant")
    for case in ("resident", "packed"):
        assert [r["text_sha256"] for r in matrix[case]] == [
            r["text_sha256"] for r in matrix["lattice"]
        ]


def crossed():
    rows = read("hybrid-cross")
    assert len(rows) == 22
    natural = {r["case"].removesuffix("-int8"): r for r in read("hybrid-repetition")}
    recorded = {r["source"]: r for r in rows if r["tag"] == "capture"}
    assert set(recorded) == {"lattice", "path"}
    for key, capture in recorded.items():
        assert capture["engine"] == key
        assert capture["text_sha256"] == natural[key]["text_sha256"]
        assert re.fullmatch("[0-9a-f]{64}", capture["ids_sha256"])
    for r in rows:
        assert r["tag"] in ("cross", "capture")
        assert (r["prompt"], r["tokens"]) == ("40995", "4096")
        if r["engine"] == "hybrid":
            assert r["cached"] == "32768"
        else:
            counters(r)
            assert int(r["lookup_rounds"]) == int(r["wide"] or 0)
        for field in ("text_sha256", "ids_sha256"):
            assert r[field] == recorded[r["source"]][field]
        assert math.isclose(
            float(r["advance"]), 4095 / int(r["rounds"]), abs_tol=0.000006
        )
        assert math.isclose(
            4095000 / int(r["rounds"]),
            float(r["tps"]) * float(r["ms_per_round"]),
            abs_tol=0.012,
        )
    for name in ("path", "tailfork", "lattice", "prompt", "hybrid"):
        timed = [r for r in rows if r["tag"] == "cross" and r["engine"] == name]
        assert [r["source"] for r in timed] == ["lattice", "path", "path", "lattice"]
        print(
            name,
            "on Lattice / path text",
            *(
                round(mean(float(r["tps"]) for r in timed if r["source"] == source), 2)
                for source in ("lattice", "path")
            ),
        )


def profile():
    phases = group("hybrid-profile")
    kernels = group("hybrid-kernels")
    live = group("hybrid-live")
    assert set(phases) == set(kernels) == {"lattice", "resident", "packed"}
    for name, rows in phases.items():
        assert [r["width"] for r in rows] == [r["width"] for r in phases["lattice"]]
        ref = live[name][0]
        assert len(rows) == int(ref["wide"])
        assert sum(int(r["width"]) - 1 for r in rows) == int(ref["proposed"])
        for i, r in enumerate(rows):
            assert r["text_sha256"] == ref["text_sha256"]
            assert int(r["round"]) == i and int(r["width"]) in (16, 32, 64)
            assert 0 < float(r["busy_ms"]) <= float(r["elapsed_ms"])
            assert math.isclose(
                float(r["elapsed_ms"]),
                float(r["busy_ms"]) + float(r["no_kernel_ms"]),
                abs_tol=0.000002,
            )
        k = {r["kernel"]: r for r in kernels[name]}
        assert int(k["save_delta_kernel"]["launches"]) == len(rows) * 30
        assert int(k["hybrid_q6_head_kernel"]["launches"]) == len(rows)
        assert sum(int(r["launches"]) for r in rows) == sum(
            int(r["launches"]) for r in kernels[name]
        )
        dequant = [r for key, r in k.items() if key.startswith("dequant_")]
        assert sum(int(r["dequant"]) for r in rows) == sum(
            int(r["launches"]) for r in dequant
        )
        assert math.isclose(
            sum(float(r["dequant_ms"]) for r in rows),
            sum(float(r["total_ms"]) for r in dequant),
            abs_tol=0.00003,
        )
        print(
            name,
            "traced elapsed / busy / dequant ms",
            *(
                round(sum(float(r[key]) for r in rows), 2)
                for key in ("elapsed_ms", "busy_ms", "dequant_ms")
            ),
        )


def gpu():
    rows = read("hybrid-state")
    assert len(rows) == 496
    assert not any(int(r[k]) for r in rows for k in ("gdn", "ple", "tail_layers"))
    assert {
        (
            int(r["position"]) > 2048,
            int(r["position"]) % 4,
            int(r["width"]),
            int(r["keep"]),
        )
        for r in rows
    } == {
        (sparse, alignment, width, keep)
        for sparse in (False, True)
        for alignment in range(4)
        for width in (16, 32, 64)
        for keep in (1, 3, 4, 7, 8, 9, 15, 16, 31, 32, 33, width - 1, width)
        if keep <= width
    }
    resources = read("hybrid-resources")
    assert len(resources) == 10
    head = [r for r in resources if r["kernel"] == "hybrid_q6_head_kernel"]
    assert sorted(int(r["imma_16832_s8"]) for r in head) == [8, 16]
    assert all(int(r["async_copy"]) > 0 for r in head)
    assert not any(
        int(r[k]) for r in resources for k in ("stack", "local", "spill_instructions")
    )
    checks = read("hybrid-head")
    assert sum(int(r["logits"]) for r in checks) == 317849600
    assert [int(r["width"]) for r in checks] == [16, 32, 64]
    times = group("hybrid-head-time", "width")
    for row in checks:
        assert int(row["mismatches"]) == 0 and int(row["passes"]) > 0
        assert int(row["logits"]) == int(row["width"]) * int(row["passes"]) * 248320
        samples = times[row["width"]]
        assert len(samples) == int(checks[-1]["passes"])
        print(
            row["width"],
            "median ms, slices / tiled",
            *(
                round(
                    median(
                        float(r[k + "_" + side]) for r in samples for side in ("a", "b")
                    ),
                    4,
                )
                for k in ("slices", "tiled")
            ),
        )


if __name__ == "__main__":
    scores = accuracy()
    compare(scores)
    depth(scores)
    gpu()
    profile()
    crossed()
    print("Hybrid evidence verified")
