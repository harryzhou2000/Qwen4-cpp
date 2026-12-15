"""Export PR 223 verification data or check the public records offline."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from offload_report import ADAPT, CACHE, DEST, read, table

OUT = DEST / "verification"
RESIZE = re.compile(
    r"kv-(grow|shrink) (\d+) -> (\d+) tokens, moe-cache (\d+) -> (\d+)/256 slots"
)
SPILL = ["file", "arch", "mangled_stem", "regs", "stack", "local", "stl", "ldl", "smem"]
FIELDS = [
    "name",
    "task",
    "prompt",
    "cached",
    "tokens",
    "finish",
    "prompt_sha256",
    "sha256",
    "program_sha256",
    "result",
]
REVISIONS = {
    "sub": "c502159b74bb0840304ec46303c1419e15480878",
    "main": "3fb6439c872963ba0428705b598226811525828f",
    "pr": "2b42e3bd747a20946404964c134097ab7e38f282",
    "v4-main": "6e87c56c6aeeeb10b7d37c087c29d58d21a93256",
    "v4-pr": "628ef0b0a0a2b2889930a20dda4f2dbfda257771",
}


def export_model(folder):
    """Whitelist public values. Never include generated code, paths, keys or prompts."""
    run = folder.name
    arm, case, _ = run.rsplit("-", 2)
    cfg = read(folder / "settings.json")
    cmd = cfg["args"]
    env = cfg["flags"]
    log = (folder / "server.log").read_text(errors="replace")
    rows = read(folder / "graded.json")
    ple = env["SEPPIA_PLE_IO"]
    assert f"PLE io={ple} (" in log and "expert=iq4_xs/q4_k" in log
    assert ("zero-copy GPU gather" in log) == (ple == "ram")
    assert (case == "pressure") == ("PR223 mapped=" in log)
    if case == "pressure":
        limits = re.findall(
            r"PR223 mapped=(\d+) limit=(\d+) physical_free=(\d+) simulated_free=(\d+)",
            log,
        )
        assert limits and int(limits[0][1]) - int(limits[0][0]) == 320 << 20
        for mapped, limit, physical, simulated in limits:
            assert limit == limits[0][1]
            assert int(simulated) == min(
                int(physical), max(0, int(limit) - int(mapped))
            )
    assert (case == "pressure") == ("seppia-pressure" in cmd[0])
    assert cmd[cmd.index("--vram-budget") + 1] == "10752mb"
    assert cmd[cmd.index("--quant") + 1] == "dense=bf16,kv=bf16,draft=int8"
    assert env["SEPPIA_DFLASH2_SUFFIX"] == "0" and env["SEPPIA_PREFILL_CHUNK"] == "4096"
    assert cmd[cmd.index("--draft-tokens") + 1] == "7"
    assert cfg["mode"] == env.get("SEPPIA_QWEN4_OFFLOAD", "main")
    assert cfg["mode"] == ("main" if arm.endswith("main") else "adaptive")
    assert "kv_format=bf16" in log and "NVIDIA A100 80GB PCIe" in log
    assert not (folder / ".key").exists()
    perf = re.findall(
        r"^\[seppia:perf\].*reused=(\d+) prefilled=(\d+) generated=(\d+)",
        log,
        re.MULTILINE,
    )
    assert [(int(a), int(b), int(c)) for a, b, c in perf] == [
        (r["cached"], r["prompt"], r["tokens"])
        for r in (read(folder / "warmup.json"), read(folder / "prime.json"), *rows)
    ]
    assert perf[1] == ("0", "2952", "1")
    slots, layers = map(int, CACHE.search(log).groups())
    assert layers == 40
    calibration = ADAPT.findall(log)
    assert len(calibration) == (cfg["mode"] == "adaptive")
    events = RESIZE.findall(log)
    run_info = {
        "run": run,
        "source_commit_or_tree": REVISIONS[arm],
        "mode": cfg["mode"],
        "test": cfg["case"],
        "ple": ple,
        "codebooks": re.search(r"codebooks=(\w+)\(", log)[1],
        "slots": slots,
        "calibration": [int(n) for n in calibration[0]] if calibration else [],
        "pressure": case == "pressure",
        "pressure_limit_bytes": int(limits[0][1]) if case == "pressure" else None,
        "input_sha256": cfg["input_sha256"],
        "exe_sha256": cfg["exe_sha256"],
    }
    grades = [dict(run=run, **{k: r[k] for k in FIELDS}) for r in rows]
    changes = [
        {
            "run": run,
            "event": i,
            "direction": d,
            "old_tokens": a,
            "tokens": b,
            "old_slots": c,
            "slots": e,
        }
        for i, (d, a, b, c, e) in enumerate(events)
    ]
    return run_info, grades, changes


def export(root):
    OUT.mkdir(exist_ok=True)
    runs, grades, events = [], [], []
    for file in sorted(root.glob("*-1/graded.json")):
        cfg, rows, changes = export_model(file.parent)
        runs.append(cfg)
        grades.extend(rows)
        events.extend(changes)
    table(OUT, "answers", grades)
    table(OUT, "resize", events)
    (OUT / "runs.json").write_text(json.dumps(runs, indent=2) + "\n", encoding="utf8")
    records = root / "records"
    for name in (
        "cold.csv",
        "cold-telemetry.csv",
        "cold.log",
        "a100.csv",
        "a100-telemetry.csv",
        "a100.log",
        "gpu-run.log",
        "gap-test_kernels_moe_cache.json",
        "gap-test_nn_moe_prefill.json",
    ):
        (OUT / name).write_bytes((records / name).read_bytes())
    checks = []
    for test in ("pr-l0", "main-cpu", "pr-cpu", "pr-lint"):
        log = (records / f"linux-{test}.txt").read_text(encoding="utf8")
        checks.append(f"[6e87c56 vs merged 628ef0b, Linux SM80, {test}]")
        checks.extend(
            line.rstrip()
            for line in log.splitlines()
            if re.match(
                r"^\s*\d+/\d+ Test\s+#|^\d+% tests passed|^models_registry: UNCAUGHT"
                r"|^Summary: 40/40 real bugs detected",
                line,
            )
        )
    (OUT / "linux-tests.txt").write_text("\n".join(checks) + "\n", encoding="utf8")
    (OUT / "model.sha256").write_text(
        (root / "model.sha256").read_text(), encoding="ascii"
    )
    probe = (root / "fp8-probe.log").read_text(errors="replace")
    lines = re.findall(r"^PROBE,([0-9.,]+)$", probe, re.MULTILINE)
    assert len(lines) == 3
    (OUT / "fp8.csv").write_text(
        "tokens,samples,original,rounded_input,rounded_both\n"
        + "\n".join(lines)
        + "\n",
        encoding="ascii",
    )
    spills, counts = [], []
    for tag, path in (
        ("main-12.8", "base-spills.json"),
        ("pr-12.8", "spills-12.8.1.json"),
        ("pr-13.4", "spills-13.4.3.json"),
    ):
        data = read(records / path)
        assert (
            not data["uninspected"] and len(data["spills"]) == data["hot_spill_count"]
        )
        counts.append(
            {
                "tag": tag,
                "entries": data["total_entries"],
                "hot": data["hot_spill_count"],
                "arch": " ".join(data["arches"]),
            }
        )
        for row in data["spills"]:
            assert row["hot"] and not row["sass_unknown"]
            spills.append(dict(tag=tag, **{k: row[k] for k in SPILL}))
    table(OUT, "spills", spills)
    table(OUT, "builds", counts)


def data(name):
    with (OUT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    runs = read(OUT / "runs.json")
    expected = {"sub-amp-1", "sub-pressure-1"}
    for prefix, cases in (
        ("", ("amp", "ram", "pressure", "cycle")),
        ("v4-", ("amp", "pressure", "cycle")),
    ):
        expected.update(
            f"{prefix}{arm}-{case}-1" for arm in ("main", "pr") for case in cases
        )
    assert {r["run"] for r in runs} == expected and len(runs) == len(expected)
    assert len({r["input_sha256"] for r in runs}) == 1
    answers, changes = defaultdict(list), defaultdict(list)
    for row in data("answers"):
        answers[row["run"]].append(row)
        assert not int(row["cached"]) and 0 < int(row["tokens"]) <= 512
        assert row["result"] in {"pass", "assertion", "exception", "syntax", "timeout"}
        assert all(
            re.fullmatch("[0-9a-f]{64}", row[f]) for f in FIELDS if "sha256" in f
        )
    for row in data("resize"):
        changes[row["run"]].append(row)
    assert set(answers) == {r["run"] for r in runs} and set(changes) <= set(answers)
    print("Run, passes, tests, resize events, failed tasks")
    for r in runs:
        run = r["run"]
        assert r["source_commit_or_tree"] == REVISIONS[run.rsplit("-", 2)[0]]
        if r["mode"] == "adaptive":
            start, lo, hi, used, budget = r["calibration"]
            assert start == r["slots"] and lo < start < hi and used <= budget
        rows = answers[run]
        tasks = list(range(164)) if r["test"] == "he" else [0, 161, 32, 161] * 2
        assert [int(x["task"]) for x in rows] == tasks
        failed = [x["task"] for x in rows if x["result"] != "pass"]
        trace = changes[run]
        print(run, len(rows) - len(failed), len(rows), len(trace), ",".join(failed))
        if r["test"] == "cycle":
            assert [int(x["prompt"]) for x in rows] == [32962, 172, 65872, 172] * 2
            pos, slots = 16384, r["slots"]
            resets = []
            for i, e in enumerate(trace):
                assert (
                    i == int(e["event"])
                    and pos == int(e["old_tokens"])
                    and slots == int(e["old_slots"])
                )
                if e["direction"] == "shrink":
                    resets.append((pos, slots))
                    assert int(e["tokens"]) == 16384 and int(e["slots"]) == r["slots"]
                pos, slots = int(e["tokens"]), int(e["slots"])
            if r["pressure"]:
                assert [p for p, _ in resets] == [40960, 73728] * 2
                assert all(s < r["slots"] for _, s in resets)
                assert len(trace) == 24
            else:
                assert not trace
            print("  before reset", resets)
        if run.rsplit("-", 2)[0] in ("pr", "v4-pr"):
            base = answers[run.replace("pr-", "main-")]
            assert [x["prompt_sha256"] for x in base] == [
                x["prompt_sha256"] for x in rows
            ]
            print(
                "  main vs PR changes",
                {
                    k: sum(a[k] != b[k] for a, b in zip(base, rows, strict=True))
                    for k in ("sha256", "program_sha256", "result")
                },
            )
    with (DEST / "submission/humaneval.csv").open(encoding="utf8", newline="") as f:
        original = [r for r in csv.DictReader(f) if r["tag"] == "of-12-adaptive-he-12"]
    for label, a, b in (
        ("Older resident vs submission", data("resident-a6af8e6"), original),
        ("RTX 4080 vs A100", original, answers["sub-amp-1"]),
        ("A100 mmap vs ram", answers["pr-amp-1"], answers["pr-ram-1"]),
    ):
        pairs = list(zip(a, b, strict=True))
        assert all(x["prompt_sha256"] == y["prompt_sha256"] for x, y in pairs)
        print(
            label,
            "changed answers",
            sum(x["sha256"] != y["sha256"] for x, y in pairs),
            "changed grades",
            [x["task"] for x, y in pairs if x["result"] != y["result"]],
        )
    spills = defaultdict(Counter)
    for row in data("spills"):
        spills[row["tag"]][tuple(row[k] for k in SPILL)] += 1
    for build in data("builds"):
        assert spills[build["tag"]].total() == int(build["hot"])
    assert spills["main-12.8"] == spills["pr-12.8"] and not spills["pr-13.4"]
    for name in ("kernels_moe_cache", "nn_moe_prefill"):
        result = read(OUT / f"gap-test_{name}.json")
        assert result["passed"] and len(result["runs"]) == 2
        assert all(r["vram_leak_mb"] == 0 for r in result["runs"])
    assert (OUT / "gpu-run.log").read_text(encoding="utf8").count(
        "0 errors, 0 warnings"
    ) == 2
    checks = (OUT / "linux-tests.txt").read_text(encoding="utf8")
    assert len(re.findall(r"^\s*\d+/26 Test\s+#", checks, re.MULTILINE)) == 26
    assert len(re.findall(r"^\s*\d+/42 Test\s+#", checks, re.MULTILINE)) == 84
    assert checks.count("100% tests passed, 0 tests failed out of 26") == 1
    assert checks.count("98% tests passed, 1 tests failed out of 42") == 2
    assert checks.count("unsupported block_count=28 (expected 24)") == 2
    assert "40/40 real bugs detected, 3/3 clean controls passed" in checks
    assert [int(r["tokens"]) for r in data("fp8")] == [64, 200, 600]
    for name in ("cold", "a100"):
        check_transfers(name)


def check_transfers(test):
    print(test)
    assert "PASS all transferred bytes" in (OUT / (test + ".log")).read_text()
    rates = {}
    for r in data(test):
        us = median(float(r[f"us{i}"]) for i in range(1, 6))
        assert us > 0
        if r["operation"].startswith(("device", "mapped")):
            size = int(r["bytes"]) // (2 if r["operation"].startswith("device") else 1)
            assert int(r["slices"]) * size > (80 if test == "a100" else 64) << 20
        rates.setdefault(r["operation"], {})[r["mode"]] = int(r["bytes"]) / us / 1000
    assert len(rates) == 12
    for name, result in rates.items():
        print(name, *(f"{k}={v:.2f}" for k, v in result.items()), end=" ")
        if "cold_graph" in result:
            assert set(result) == {"eager", "warm_graph", "cold_graph"}
            ref = "h2d" if name.startswith("mapped") else "copy"
            print(f"{result['cold_graph'] / rates[ref]['eager']:.2%} of {ref}")
        else:
            print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect", type=Path, help="Private grading and profiler directory"
    )
    args = parser.parse_args()
    if args.collect:
        export(args.collect)
    verify()
