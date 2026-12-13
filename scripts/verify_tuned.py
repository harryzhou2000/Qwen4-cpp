"""Audit the published IQ4 cache hits and matched outputs without loading models."""

import csv
import re
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks"
TUNED = "256-0-0-2048-1"
WIDE = "256-5-0-2048-1"


def read(name, folder="coding"):
    with (BASE / folder / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def human_eval():
    stock = {
        int(r["task"]): r
        for r in read("humaneval", "followup")
        if r["profile"] == "qwen4_fast-dflash2-7"
    }
    references = {(r["profile"], int(r["task"])): r for r in read("tuned-he-reference")}
    assert len(stock) == 164 and len(references) == 3 * 164
    cases = defaultdict(dict)
    prompts = {}
    for r in read("tuned-humaneval"):
        case, i = r["case"], int(r["task"])
        assert i not in cases[case], (case, i)
        assert r["cached"] == "0" and 0 < int(r["tokens"]) <= 512
        assert r["finish"] in ("stop", "length")
        for key in ("prompt_sha256", "sha256", "program_sha256"):
            assert re.fullmatch("[0-9a-f]{64}", r[key])
        assert prompts.setdefault(i, r["prompt_sha256"]) == r["prompt_sha256"]
        for profile in ("qwen", "seppia_int8", "seppia_bf16"):
            ref = references[profile, i]
            assert r[profile] == ref["result"] and r["prompt"] == ref["prompt"]
        match = r["sha256"] == stock[i]["sha256"]
        assert int(r["same_answer"]) == match
        if match:
            assert r["program_sha256"] == stock[i]["program_sha256"]
            assert r["result"] == stock[i]["result"]
        cases[case][i] = r
    for case, tasks in cases.items():
        assert sorted(tasks) == list(range(164)), case
        passed = sum(t["result"] == "pass" for t in tasks.values())
        same = sum(int(t["same_answer"]) for t in tasks.values())
        print(f"{case}  {passed}/164 passed, {same} matching stock answers")
    for suffix in ("", "-3"):
        for i in range(164):
            a, b = cases[TUNED + suffix][i], cases[WIDE + suffix][i]
            for key in ("sha256", "program_sha256", "result"):
                assert a[key] == b[key], (suffix, i, key)
    assert all(r["same_answer"] == "1" for r in cases[WIDE].values())
    assert len(cases[WIDE + "-resident"]) == 164
    assert all(r["same_answer"] == "1" for r in cases[WIDE + "-resident"].values())


def django():
    rows = read("prefill")
    keys, pairs = set(), defaultdict(set)
    hashes = defaultdict(set)
    for r in rows:
        case, tag = r["case"], r["tag"]
        depth, count = int(r["depth"]), int(r["tokens"])
        key = tag, case, depth, int(r["trial"])
        assert key not in keys, key
        keys.add(key)
        assert int(r["cached"]) == depth * 1024 + (22 if case == "seppia" else 0)
        assert int(r["prompt"]) == depth * 1024 + 8227
        assert re.fullmatch("[0-9a-f]{64}", r["text_sha256"])
        if case.startswith(WIDE):
            assert int(r["tokenizer_reused"]) == depth * 1024 + 5
        if tag in ("wideA", "wideB", "launcher", "denseA", "denseB") and count == 4096:
            pairs[tag].add(case)
        if case in ("reference", TUNED, WIDE, "256-6-0-2048-1", WIDE + "-resident"):
            hashes[depth, count].add(r["text_sha256"])
    assert pairs["wideA"] == pairs["wideB"] == {TUNED, WIDE, "seppia"}
    assert pairs["launcher"] == {WIDE, WIDE + "-3"}
    assert pairs["denseA"] == pairs["denseB"] == {WIDE, WIDE + "-resident"}
    assert ("deep", WIDE, 512, 0) in keys
    for key in ((32, 128), (32, 4096), (512, 128)):
        assert len(hashes[key]) == 1, key
    for name in ("tuned-matrix", "wide-matrix"):
        sweep = read(name)
        assert len(sweep) == 15
        assert [int(r["k"]) for r in sweep if r["task"] == "swe"] == [
            0,
            32,
            64,
            128,
            256,
            512,
        ]
        for r in sweep:
            assert int(r["cached"]) == int(r["k"]) * 1024
            if int(r["k"]):
                assert int(r["fresh"]) == 8227
    print(f"{len(rows)} Django controls and both 15-request sweeps verified")


if __name__ == "__main__":
    human_eval()
    django()
