"""Check the crossed token streams offline. Print paired round costs and rates."""

import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"


def read(stem):
    with (DATA / f"{stem}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check():
    sources = {"wide": "256-5-0-2048-1", "seppia": "stock-int8"}
    stock = {r["case"]: r["text_sha256"] for r in read("django-repetition")}
    data = read("crossed-replay")
    assert len(data) == 34
    refs = {r["source"]: r for r in data if r["tag"] == "capture"}
    assert refs.keys() == sources.keys()
    assert len({r["ids_sha256"] for r in refs.values()}) == 2
    groups = defaultdict(list)
    for r in data:
        case, source = r["engine"], r["source"]
        assert (
            case
            in (
                "wide",
                "seppia",
                "hybrid",
                "linear",
                "adaptive",
                "linear8",
                "suffix",
                "guard",
            )
            and source in sources
        )
        assert r["tag"] in ("capture", "cross")
        assert r["prompt"] == "40995" and r["tokens"] == "4096"
        assert r["cached"] == (
            "32790" if case in ("seppia", "guard", "suffix") else "32768"
        )
        assert re.fullmatch("[0-9a-f]{64}", r["ids_sha256"])
        assert r["ids_sha256"] == refs[source]["ids_sha256"]
        assert r["text_sha256"] == stock[sources[source]]
        rounds = int(r["rounds"])
        assert 0 < rounds <= 4095
        assert math.isclose(float(r["advance"]), 4095 / rounds, abs_tol=0.000006)
        assert math.isclose(
            float(r["ms_per_round"]),
            4095000 / float(r["tps"]) / rounds,
            abs_tol=0.00005,
        )
        if case not in ("hybrid", "suffix", "guard"):
            assert r["lookup_rounds"] == "0"
        else:
            assert 0 < int(r["lookup_rounds"]) <= rounds
        if case in ("seppia", "linear", "linear8", "guard", "suffix"):
            assert r["branched_rounds"] == "0"
        if case in ("linear8", "wide"):
            assert int(r["verified_rows"]) == rounds * 8
        if case == "linear":
            assert 2 * rounds <= int(r["verified_rows"]) < 8 * rounds
        if case == "adaptive":
            assert 4 * rounds <= int(r["verified_rows"]) < 8 * rounds
        if r["tag"] == "capture":
            assert case == source
        else:
            if case == source:
                delta = rounds - int(refs[source]["rounds"])
                print(case, "self replay minus capture, rounds", delta)
            groups[case, source].append(r)
    assert len(groups) == 16
    for (case, source), pair in sorted(groups.items()):
        assert sorted(int(r["trial"]) for r in pair) == (
            [0, 3] if source == "wide" else [1, 2]
        )
        print(
            case,
            source,
            *(
                "/".join(r[k] for r in pair)
                for k in (
                    "rounds",
                    "verified_rows",
                    "lookup_rounds",
                    "branched_rounds",
                    "advance",
                )
            ),
            round(mean(float(p["ms_per_round"]) for p in pair), 3),
            *(round(float(p["tps"]), 1) for p in pair),
            round(mean(float(p["tps"]) for p in pair), 1),
        )
    return groups


def live():
    wide = "256-5-0-2048-1"
    mixed = wide + "-3-fp8"
    hashes = {r["case"]: r["text_sha256"] for r in read("django-repetition")}
    paired = read("qwen-hybrid")
    he = read("hybrid-humaneval")
    assert len(paired) == 8 and len(he) == 328
    for case, build in ((wide, "wide"), (mixed, "mixed")):
        trials = [r for r in paired if r["case"] == case]
        assert [int(r["trial"]) for r in trials] == list(range(4))
        assert [r["mode"] for r in trials] == ["dflash2", "hybrid", "hybrid", "dflash2"]
        for r in trials:
            assert r["text_sha256"] == hashes[case]
            assert (r["cached"], r["prompt"], r["tokens"]) == ("32768", "40995", "4096")
            assert math.isclose(
                float(r["total_s"]),
                float(r["ttft_ms"]) / 1000 + 4095 / float(r["tps"]),
                abs_tol=0.0002,
            )
        for mode in ("dflash2", "hybrid"):
            print(
                build,
                mode,
                *(
                    round(mean(float(r[key]) for r in trials if r["mode"] == mode), 3)
                    for key in ("ttft_ms", "tps", "advance", "total_s")
                ),
            )
        ref = {
            r["task"]: r
            for r in read("tuned-humaneval" if case == wide else "fp8-humaneval")
            if r["case"] == case
        }
        rows = [r for r in he if r["case"] == case]
        assert sorted(int(r["task"]) for r in rows) == list(range(164))
        for r in rows:
            b = ref[r["task"]]
            assert all(
                r[k] == b[k]
                for k in (
                    "prompt",
                    "prompt_sha256",
                    "qwen",
                    "seppia_int8",
                    "seppia_bf16",
                )
            )
            assert r["cached"] == "0" and r["finish"] in ("stop", "length")
            assert 0 < int(r["tokens"]) <= 512
            assert r["result"] in (
                "pass",
                "assertion",
                "exception",
                "timeout",
                "syntax",
            )
            assert all(
                re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("sha256", "program_sha256")
            )
            if r["program_sha256"] == b["program_sha256"]:
                assert r["result"] == b["result"]
        print(
            build,
            sum(r["result"] == "pass" for r in rows),
            "passes",
            sum(r["sha256"] == ref[r["task"]]["sha256"] for r in rows),
            "same text as matching DFlash2",
            [
                r["task"]
                for r in rows
                if (r["result"] == "pass") != (ref[r["task"]]["result"] == "pass")
            ],
            "changed pass",
            median(float(r["ttft_ms"]) for r in rows),
            "median ms",
            median(float(r["tps"]) for r in rows if r["tps"]),
            "median tps",
        )
        matrix = read(f"hybrid-{build}-matrix")
        assert len(matrix) == 15
        expected = [
            (f"he{i}", 0, trial) for trial in range(3) for i in (0, 32, 161)
        ] + [("swe", k, 0) for k in (0, 32, 64, 128, 256, 512)]
        for r, key in zip(matrix, expected, strict=True):
            assert (r["task"], int(r["k"]), int(r["trial"])) == key
            assert (
                r["variant"] == case
                and r["method"] == "hybrid"
                and r["context"] == "536576"
            )
            assert re.fullmatch("[0-9a-f]{64}", r["text_sha256"])
            assert int(r["cached"]) == key[1] * 1024
            assert float(r["ttft"]) > 0 and 0 < int(r["tokens"]) <= int(r["limit"])
            assert math.isclose(
                float(r["tps"]) * (float(r["elapsed"]) - float(r["ttft"])),
                int(r["tokens"]) - 1,
                abs_tol=0.002,
            )
            if key[0] == "swe":
                assert int(r["fresh"]) == (8227 if key[1] else 8214)
                if key[1] == 32:
                    assert r["text_sha256"] == hashes[case]
                print(
                    build,
                    key[1],
                    r["ttft"],
                    r["tps"],
                    r["tokens"],
                    r["advance_per_round"],
                )


def suffix():
    pairs = read("seppia-suffix")
    reps = {r["case"]: r for r in read("suffix-repetition")}
    assert len(pairs) == 4 and set(reps) == {"guard-int8", "suffix-int8"}
    for case, rep in reps.items():
        trials = [r for r in pairs if r["case"] == case]
        assert sorted(r["tag"] for r in trials) == ["a", "b"]
        for r in [*trials, rep]:
            assert (r["cached"], r["prompt"], r["tokens"]) == ("32790", "40995", "4096")
            assert r["text_sha256"] == rep["text_sha256"]
        for r in trials:
            assert int(r["proposed"]) >= int(r["accepted"]) > 0
            assert 0 < int(r["replays"]) <= int(r["wide_rounds"])
            assert math.isclose(
                float(r["total_s"]),
                float(r["ttft_ms"]) / 1000 + 4095 / float(r["tps"]),
                abs_tol=0.0004,
            )
        print(
            case,
            *(
                round(mean(float(r[k]) for r in trials), 2)
                for k in ("ttft_ms", "tps", "wide_host_ms")
            ),
            rep["distinct_512_pct"],
        )
    sweep = read("seppia-suffix-matrix")
    assert len(sweep) == 15 and [r["k"] for r in sweep if r["task"] == "swe"] == [
        "0",
        "32",
        "64",
        "128",
        "256",
        "512",
    ]
    for r in sweep:
        assert r["method"] == "hybrid" and r["variant"] == "guard-int8"
        assert int(r["cached"]) == (int(r["k"]) * 1024 + 22 if int(r["k"]) else 0)
        if int(r["k"]):
            assert r["fresh"] == "8205"
        if r["k"] == "32":
            assert r["text_sha256"] == reps["guard-int8"]["text_sha256"]


def attention():
    pairs = read("attention-pairs")
    ref = next(r for r in read("qwen-hybrid") if r["mode"] == "hybrid")
    assert len(pairs) == 8
    for n in ("128", "4096"):
        part = [r for r in pairs if r["tokens"] == n]
        assert len({r["text_sha256"] for r in part}) == 1
        if n == "4096":
            assert part[0]["text_sha256"] == ref["text_sha256"]
        for tail in ("", "-ldsm"):
            case = ref["case"] + tail
            rows = [r for r in part if r["case"] == case]
            assert sorted(r["tag"] for r in rows) == ["tileA", "tileB"]
            assert all(
                (r["cached"], r["tokenizer_reused"], r["prompt"])
                == ("32768", "32773", "40995")
                for r in rows
            )
            print(
                case,
                n,
                *(
                    round(mean(float(r[k]) for r in rows), 2)
                    for k in ("ttft_ms", "tps", "prefill_ms")
                ),
            )
    ncu = read("attention-ncu")
    assert len(ncu) == 3
    for i, r in enumerate(ncu):
        assert r["kernel"] == f"k_qsa_gqa8_f16tc_iq<1, 1, {i}>"
        assert r["spills"] == "0" and float(r["us"]) > 0
    for file, tag in (("prefill-kernels", "qwide"), ("attention-kernels", "qldsm")):
        group = [
            r
            for r in read(file)
            if r["trace"] == tag and r["kernel"] == "k_qsa_gqa8_f16tc_iq"
        ]
        assert len(group) == 1 and group[0]["launches"] == "50"
        print(tag, group[0]["kernel_ms"], "ms of GQA")
    baseline = {
        r["task"]: r for r in read("hybrid-humaneval") if r["case"] == ref["case"]
    }
    he = read("attention-humaneval")
    assert sorted(int(r["task"]) for r in he) == list(range(164))
    for r in he:
        assert r["case"] == ref["case"] + "-ldsm"
        b = baseline[r["task"]]
        assert all(
            r[k] == b[k]
            for k in (
                "cached",
                "prompt_sha256",
                "prompt",
                "qwen",
                "seppia_int8",
                "seppia_bf16",
            )
        )
    print(
        "LDSM",
        sum(r["result"] == "pass" for r in he),
        "passes",
        sum(r["sha256"] == baseline[r["task"]]["sha256"] for r in he),
        "matching answers",
    )


def drafts():
    ref = "256-5-0-2048-1-3-fp8"
    base = {r["task"]: r for r in read("hybrid-humaneval") if r["case"] == ref}
    sha = next(r["text_sha256"] for r in read("qwen-hybrid") if r["case"] == ref)
    pairs = read("mixed-draft-pairs")
    he = read("mixed-draft-he")
    assert len(pairs) == 8 and len(he) == 328
    for n in ("128", "4096"):
        assert len({r["text_sha256"] for r in pairs if r["tokens"] == n}) == 1
    for bits in (4, 8):
        case = ref.replace("-fp8", f"-mix{bits}-fp8")
        trials = [r for r in pairs if r["case"] == case]
        assert sorted((r["tag"], r["tokens"]) for r in trials) == [
            (t, n) for t in ("mixA", "mixB") for n in ("128", "4096")
        ]
        for r in trials:
            assert (r["cached"], r["tokenizer_reused"], r["prompt"]) == (
                "32768",
                "32773",
                "40995",
            )
            if r["tokens"] == "4096":
                assert r["text_sha256"] == sha
            assert math.isclose(
                float(r["total_s"]),
                float(r["ttft_ms"]) / 1000 + (int(r["tokens"]) - 1) / float(r["tps"]),
                abs_tol=0.00025,
            )
        rows = [r for r in he if r["case"] == case]
        assert sorted(int(r["task"]) for r in rows) == list(range(164))
        print(
            case,
            sum(r["result"] == "pass" for r in rows),
            "passes",
            sum(r["sha256"] == base[r["task"]]["sha256"] for r in rows),
            "same answers",
            [
                r["task"]
                for r in rows
                if (r["result"] == "pass") != (base[r["task"]]["result"] == "pass")
            ],
            "changed pass",
            *(
                round(mean(float(r[k]) for r in trials if r["tokens"] == "4096"), 3)
                for k in ("ttft_ms", "tps", "advance", "prefill_ms")
            ),
        )


def sweeps():
    for new, old, case in (
        ("ldsm", "wide", "256-5-0-2048-1-ldsm"),
        ("mixed-ldsm", "mixed", "256-5-0-2048-1-3-mix4-fp8"),
    ):
        rows = read("hybrid-" + new + "-matrix")
        ref = read("hybrid-" + old + "-matrix")
        assert len(rows) == len(ref) == 15
        for r, b in zip(rows, ref, strict=True):
            assert r["variant"] == case
            for key in (
                "task",
                "k",
                "trial",
                "method",
                "context",
                "limit",
                "prompt",
                "cached",
                "fresh",
                "tokens",
                "finish",
                "text_sha256",
            ):
                assert r[key] == b[key], (new, r["task"], r["k"], key)
            assert math.isclose(
                float(r["tps"]) * (float(r["elapsed"]) - float(r["ttft"])),
                int(r["tokens"]) - 1,
                abs_tol=0.002,
            )
            if r["task"] == "swe":
                print(
                    new,
                    r["k"],
                    r["ttft"],
                    r["tps"],
                    "TTFT saved (ms)",
                    round(1000 * (float(b["ttft"]) - float(r["ttft"])), 2),
                )
        short = rows[:9]
        print(
            new,
            "short median ms",
            round(median(float(r["ttft"]) for r in short) * 1000, 2),
            "aggregate tps",
            round(
                sum(int(r["tokens"]) - 1 for r in short)
                / sum(float(r["elapsed"]) - float(r["ttft"]) for r in short),
                1,
            ),
        )


if __name__ == "__main__":
    check()
    live()
    suffix()
    attention()
    drafts()
    sweeps()
