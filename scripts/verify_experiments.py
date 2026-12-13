"""Offline integrity checks and paired summaries for the projection and draft trials."""

import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks"
WIDE = "256-5-0-2048-1"
FP8 = {WIDE + "-fp8", WIDE + "-3-fp8"}
SEP = {"release-int4", "curve-bf16", "curve-int8", "stock-int8", "stock-bf16"}


def read(name):
    with (BASE / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def check_accuracy(extra=False):
    prompts = {r["task"]: r["prompt_sha256"] for r in read("coding/tuned-humaneval")}
    refs = {
        ("qwen", r["task"]): r
        for r in read("followup/humaneval")
        if r["profile"] == "qwen4_fast-dflash2-7"
    }
    for r in read("followup/precision"):
        if (r["mode"], r["dense"], r["kv"]) == ("dflash2-7", "bf16", "fp8") and r[
            "build"
        ] in ("fixed", "release"):
            key = r["dflash_draft"], r["task"]
            assert key not in refs
            refs[key] = r
    assert len(refs) == 3 * 164
    grades = {}
    runs = [("seppia-decode-he", SEP), ("fp8-humaneval", FP8)]
    if extra:
        runs.extend(
            [
                ("seppia-suffix-he", {"suffix-int8", "guard-int8"}),
                ("hybrid-humaneval", {WIDE, WIDE + "-3-fp8"}),
                ("attention-humaneval", {WIDE + "-ldsm"}),
                ("mixed-draft-he", {WIDE + "-3-mix4-fp8", WIDE + "-3-mix8-fp8"}),
            ]
        )
    for name, cases in runs:
        is_sep = name.startswith("seppia-")
        groups = defaultdict(list)
        for r in read("coding/" + name):
            case, i = r["case"], r["task"]
            groups[case].append(r)
            if case in ("stock-int8", "stock-bf16"):
                assert refs[case.split("-")[1], i]["sha256"] == r["sha256"]
            assert r["prompt_sha256"] == prompts[i]
            assert r["cached"] == "0" and 0 < int(r["tokens"]) <= 512
            assert r["finish"] in ("stop", "length")
            assert r["result"] in (
                "pass",
                "exception",
                "syntax",
                "assertion",
                "timeout",
            )
            assert all(
                re.fullmatch("[0-9a-f]{64}", r[key])
                for key in ("sha256", "program_sha256", "prompt_sha256")
            )
            assert grades.setdefault(r["program_sha256"], r["result"]) == r["result"]
            for ref in ("int8", "bf16", "qwen"):
                base = refs[ref, i]
                assert r["prompt"] == base["prompt"]
                if ref == "qwen" and is_sep:
                    continue
                key = (
                    (ref + "_result")
                    if is_sep
                    else ("qwen" if ref == "qwen" else "seppia_" + ref)
                )
                assert r[key] == base["result"]
                same = base["sha256"] == r["sha256"]
                if same:
                    assert r["result"] == base["result"]
                if is_sep or ref == "qwen":
                    assert int(r["same_" + ref if is_sep else "same_answer"]) == int(
                        same
                    )
        assert set(groups) == cases
        for case, group in sorted(groups.items()):
            assert sorted(int(r["task"]) for r in group) == list(range(164))
            ref = "qwen" if not is_sep else "bf16" if case.endswith("-bf16") else "int8"
            gains, losses = [], []
            for r in group:
                before = refs[ref, r["task"]]["result"] == "pass"
                after = r["result"] == "pass"
                if before != after:
                    (gains if after else losses).append(r["task"])
            same = sum(refs[ref, r["task"]]["sha256"] == r["sha256"] for r in group)
            print(
                case,
                sum(r["result"] == "pass" for r in group),
                "/164",
                same,
                "identical to",
                ref,
                "gains",
                gains,
                "losses",
                losses,
                "median ms",
                round(median(float(r["ttft_ms"]) for r in group), 2),
                "median tok/s",
                round(median(float(r["tps"]) for r in group if r["tps"]), 2),
            )


def check_django():
    hashes = {}
    n = 0
    for name, tags, cases, sizes in (
        (
            "seppia-decode",
            ["a", "b"],
            SEP | {"release-int8", "release-bf16", "stock-int8", "stock-bf16"},
            [4096],
        ),
        ("fp8-pairs", ["fpA", "fpB"], FP8 | {WIDE, "seppia"}, [128, 4096]),
    ):
        groups = defaultdict(list)
        for r in read("coding/" + name):
            case, tag, count = r["case"], r["tag"], int(r["tokens"])
            assert r["prompt"] == "40995"
            qwen = case in FP8 or case == WIDE
            assert int(r["cached"]) == (32768 if qwen else 32790)
            if qwen:
                assert int(r["tokenizer_reused"]) == 32773
            assert re.fullmatch("[0-9a-f]{64}", r["text_sha256"])
            assert (
                abs(
                    (float(r["total_s"]) - float(r["ttft_ms"]) / 1000) * float(r["tps"])
                    - count
                    + 1
                )
                < 0.2
            )
            common = (
                "release-int8"
                if case == "seppia"
                else case.replace("stock-", "release-").replace("clock-", "release-")
            )
            assert (
                hashes.setdefault((common, count), r["text_sha256"]) == r["text_sha256"]
            )
            n += 1
            if tag == "trace":
                assert case in ("clock-int8", "clock-bf16")
                continue
            groups[case, count].append(r)
        assert set(groups) == {(c, l) for c in cases for l in sizes}
        for (case, count), subset in sorted(groups.items()):
            assert sorted(r["tag"] for r in subset) == tags
            if count == 4096:
                print(
                    case,
                    *[
                        f"{r['ttft_ms']} ms / {r['tps']} tok/s / {r['advance']} tokens per round"
                        for r in subset
                    ],
                )
    print(n, "cached Django requests checked")
    return hashes


def check_sweeps(hashes):
    matrix = read("coding/seppia-curve-matrix")
    assert len(matrix) == 30
    zero = {r["case"]: r for r in read("coding/seppia-uncached")}
    assert set(zero) == {"stock-int8", "curve-int8"}
    for case in ("stock-int8", "curve-int8"):
        group = [r for r in matrix if r["variant"] == case]
        assert len(group) == 15
        assert zero[case]["text_sha256"] == group[9]["text_sha256"]
        assert zero[case]["cached"] == "0" and zero[case]["tokens"] == "4096"
        assert [(r["task"], int(r["trial"])) for r in group[:9]] == [
            ("he" + str(t), i) for i in range(3) for t in (0, 32, 161)
        ]
        for r in group:
            assert (
                r["context"] == "536576"
                and r["cap"] == "7"
                and r["method"] == "dflash2"
            )
            assert 0 < int(r["tokens"]) <= int(r["limit"])
            assert r["finish"] in ("stop", "length") and re.fullmatch(
                "[0-9a-f]{64}", r["text_sha256"]
            )
            if r["k"] == "0":
                assert int(r["cached"]) == 0
        for depth, r in zip((0, 32, 64, 128, 256, 512), group[9:], strict=True):
            assert int(r["k"]) == depth and r["task"] == "swe"
            assert int(r["fresh"]) == (8205 if depth else 8214)
            assert int(r["cached"]) == (depth * 1024 + 22 if depth else 0)
            assert int(r["prompt"]) == int(r["cached"]) + int(r["fresh"])
            if depth == 32:
                ref = "release-int8" if case == "stock-int8" else case
                assert r["text_sha256"] == hashes[ref, 4096]
        print(case, "six Django depths and nine short timing requests verified")
    copies = read("coding/django-repetition")
    assert len(copies) == 7
    assert {r["case"] for r in copies} == FP8 | {
        WIDE,
        "stock-int8",
        "curve-int8",
        "stock-bf16",
        "curve-bf16",
    }
    for r in copies:
        case = r["case"]
        assert int(r["cached"]) == (32768 if case.startswith("256-") else 32790)
        assert r["prompt"] == "40995" and r["tokens"] == "4096"
        assert r["text_sha256"] == hashes[case.replace("stock-", "release-"), 4096]
    for r in [*copies, *zero.values()]:
        assert int(r["chars"]) >= 512
        for width in (32, 128, 512):
            assert 0 < float(r[f"distinct_{width}_pct"]) <= 100
            assert int(r[f"max_{width}_count"]) > 0
    print("Nine repetition checks matched the original streamed answers")


def check_profile():
    rows = read("coding/seppia-widths")
    assert len(rows) == 16
    for draft in ("int8", "bf16"):
        group = [r for r in rows if r["case"] == "clock-" + draft]
        assert sorted(int(r["width"]) for r in group) == list(range(1, 9))
        assert sum(int(r["advance"]) for r in group) == 4095
        assert all(
            int(r["rounds"]) <= int(r["advance"]) <= int(r["rounds"]) * int(r["width"])
            for r in group
        )
    trace = read("coding/seppia-verify")
    assert [int(r["index"]) for r in trace] == list(range(49))
    assert sum(int(r["first"]) for r in trace) == 6
    api = {
        r["api"].split("_")[0]: int(r["calls"])
        for r in read("coding/seppia-decode-runtime")
    }
    assert api["cudaGraphLaunch"] == 147 and api["cudaStreamSynchronize"] == 98
    ncu = read("coding/fp8-ncu")
    assert len(ncu) == 5 and all(int(r["spills"]) == 0 for r in ncu)
    kernels = read("coding/fp8-kernels")
    assert (
        sum(
            int(r["launches"])
            for r in kernels
            if r["kernel"].startswith("sm89_xmma_gemm_e4m3")
        )
        == 1200
    )
    for name in ("pack", "scale"):
        assert sum(int(r["launches"]) for r in kernels if r["kernel"] == name) == 1200
    for width in (3, 4):
        steady = [r for r in trace if int(r["width"]) == width and not int(r["first"])]
        print(
            "width",
            width,
            "medians in us",
            {
                k: round(median(float(r[k]) for r in steady), 1)
                for k in ("span_us", "mma_us", "dp4a_us", "expert_us")
            },
        )


if __name__ == "__main__":
    check_profile()
    check_sweeps(check_django())
    check_accuracy(extra=True)
