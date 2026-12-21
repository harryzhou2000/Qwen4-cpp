"""Verify the single-request checkpoint and Seal4 measurements after Seppia #483."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "docs/benchmarks/coding/semantic-checkpoints"
PROBE = HERE / "seppia_checkpoint_slots.py"
ARMS = ("stock", "limit")
VARIANTS = ("original", "fixed", "out19", "out20", "host", "mtphost")


def require(ok, label):
    if not ok:
        raise ValueError(f"Evidence mismatch in {label}")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def probe(variant):
    """Render the precise worker probe used for a one-variable control."""
    s = PROBE.read_bytes()
    values = []
    if variant == "fixed":
        values.append((b'"--kv-grow",\n        "on",', b'"--kv-grow",\n        "off",'))
    if variant.startswith("out"):
        values.append((b'"max_tokens": 24', b'"max_tokens": ' + variant[3:].encode()))
    if variant == "mtphost":
        values.append(
            (
                b'"--drafter",\n        "none",',
                b'"--drafter",\n        "mtp",\n        "--draft-tokens",\n        "4",',
            )
        )
    if variant.endswith("host"):
        values.append(
            (
                b'"--kv-host-budget",\n        "off",',
                b'"--kv-host-budget",\n        "8g",',
            )
        )
    for old, new in values:
        require(s.count(old) == 1, variant)
        s = s.replace(old, new)
    return s


def telemetry(content):
    logs = defaultdict(list)
    for line in content.decode().splitlines():
        label, row = line.split(" ", 1)
        name, num = label.rsplit("/", 1)
        require(
            int(num) == len(logs[name]) + 1 and row.startswith("[seppia:perf] "), label
        )
        logs[name].append(dict(re.findall(r"(\w+)=(\S+)", row)))
    return logs


def page_test(c):
    require(
        digest((HERE / "seppia_seal_483.patch").read_bytes()) == c["patch_sha256"],
        "CPU probe",
    )
    rows = c["rows"]
    require(len(rows) == len({tuple(r[:4]) for r in rows}) == 40, "page matrix")
    for (
        fmt,
        initial,
        slots,
        tokens,
        mapped,
        active,
        free,
        cached,
        states,
        evictions,
        edit,
        repeat,
    ) in rows:
        require(
            mapped == active + free + cached
            and active == math.ceil((18174 + tokens - 1) / 16),
            "page totals",
        )
        require(cached == (15 * states if fmt == "seal4" else 0), "tail pages")
        require((mapped, initial) in [(1152, 128), (2048, 2048)], "growth")
        full = fmt == "seal4" and initial == 128
        retained = not full or tokens <= 19
        require(repeat == (18160 if retained else 0), "repeat boundary")
        require(edit == (8192 if slots == 4 and not full else 0), "edit boundary")
        require(states + evictions == (2 if slots == 4 else 1), "ownership")


def live_runs(d, logs):
    for name, r in d["edits"].items():
        arm, fmt, mode = name.split("-")
        require(arm in ARMS and fmt in ("fp8", "seal4"), name)
        variant = (
            "fixed"
            if mode.startswith("fixed")
            else (
                mode.removeprefix("second")
                if mode.removeprefix("second") in VARIANTS
                else "original"
            )
        )
        require(r["probe_sha256"] == digest(probe(variant)), name)
        pool = r["pool"]
        count = (
            2
            if arm == "stock" or mode in {"default", "auto"}
            else 0
            if mode in {"0", "off"}
            else 4
        )
        require(
            (pool["active"], pool["fitted"], pool["reserved"]) == (1, count, 2048), name
        )
        require(r["shared"] == 8976 and r["clamp_notice"] == (mode == "off"), name)
        require(r["env_slots"] == (None if mode == "default" else 4), name)
        controls = r["config"]
        for flag, value in (
            ("--max-batch", "1"),
            ("--ctx", "32768"),
            ("--prefill-chunk", "2048"),
            ("--kv-grow", "off" if variant == "fixed" else "on"),
            ("--kv-host-budget", "8g" if mode.endswith("host") else "off"),
            ("--drafter", "mtp" if mode.endswith("mtphost") else "none"),
            ("--quant", f"dense=bf16,kv={fmt}"),
            ("--cache-isolation", "off" if mode == "off" else "tenant"),
            (
                "--vram-budget",
                "27648mb"
                if mode.endswith("host") or mode == "grow27648"
                else "16384mb",
            ),
        ):
            require(controls[controls.index(flag) + 1] == value, (name, flag))
        if mode in ("auto", "0", "4"):
            require(controls[controls.index("--checkpoint-slots") + 1] == mode, name)
        elif mode.endswith("mtphost"):
            require(controls[controls.index("--draft-tokens") + 1] == "4", name)
        rows = logs.pop(name)
        require(len(rows) == len(r["turns"]) and len(rows) in (3, 6), name)
        for j, (t, raw) in enumerate(zip(r["turns"], rows, strict=True)):
            step = ("original", "edit", "repeat")[j % 3]
            require(
                t["trial"] == j // 3 and t["step"] == step and t["prompt"] == 18174,
                name,
            )
            require(
                t["generated"]
                == int(raw["generated"])
                == (int(mode[3:]) if mode.startswith("out") else 24),
                name,
            )
            require(
                t["reused"]
                == int(raw["reused"])
                == t["prompt"] - int(raw["prefilled"]),
                name,
            )
            require(0 < t["ttft_ms"] <= t["wall_ms"] and raw["kv_format"] == fmt, name)
            if step == "original" or count == 0:
                require(t["reused"] == 0, name)
            if mode.endswith("host"):
                if step == "repeat":
                    require(
                        raw["reuse"] == ("parked" if fmt == "seal4" else "checkpoint"),
                        name,
                    )
                    require(t["reused"] == 18160, name)
                if step == "edit":
                    require(
                        t["reused"] == (8192 if fmt == "fp8" and count == 4 else 0),
                        name,
                    )
                continue
            expected = 0
            if step == "edit" and count == 4 and (fmt == "fp8" or variant == "fixed"):
                expected = 8192
            if (
                step == "repeat"
                and count
                and (fmt == "fp8" or variant in ("fixed", "out19"))
            ):
                expected = 18160
            require(t["reused"] == expected, (name, step))


def load():
    d = json.loads((BASE / "explicit-limit.json").read_bytes())
    content = (BASE / "explicit-limit-perf.txt").read_bytes()
    require(
        digest(content) == d["perf_sha256"]
        and digest(probe("original")) == d["probe_sha256"],
        "hashes",
    )
    logs = telemetry(content)
    require(
        len(d["edits"]) == 36
        and sum(len(u["turns"]) for u in d["edits"].values()) == 150,
        "live matrix",
    )
    require(
        set(d["validation"])
        == {"a100-fp8", "a100-seal4", "rtx4080-fp8", "rtx4080-seal4"}
        and len(d["bench"]) == 8,
        "GPU checks",
    )
    live_runs(d, logs)
    for label, r in d["profiles"].items():
        require(len(r["runs"]) == 2 and len(logs.pop(label)) == 8, label)
        for run in r["runs"]:
            require(
                all(
                    run[k] == 0
                    for k in ("exit_code", "orphan_count", "vram_leak_mb", "oom_killed")
                ),
                label,
            )
    require(len(d["profiles"]) == 4, "profiles")
    c = d["controls"]
    require(
        c["release"] == [80, 80, 42] and c["asan"] == [80] and c["tsan"] == [80, 42],
        "CPU gates",
    )
    require("got 3 vs 2" in c["red"] and c["rollback_repeats"] == 30, "fault controls")
    require(c["sm80_hot_count"] == 29 and c["sm89_hot_count"] == 0, "spills")
    page_test(c["page_test"])
    integration = d["integration"]
    cases = integration["passed_profile_fixtures"]
    require(
        len(cases["normal"]) == 34
        and len(cases["private"]) == 9
        and len(set(cases["normal"] + cases["private"])) == 43,
        "profile fixture split",
    )
    require(
        len(integration["passed_tests"]) == 6
        and set(integration["branches"]) == {"limit", "split", "rollback"},
        "integration checks",
    )
    require(
        digest(
            (HERE / "seppia_profile_host_cases.py").read_text(encoding="utf8").encode()
        )
        == integration["probe_sha256"],
        "profile runner",
    )
    for label, x in d["validation"].items():
        require(x["reports"]["stock"] == x["reports"]["limit"], label)
        require(x["shapes"]["m1"]["max_abs_diff"] == 0, label)
        require(
            all(r["stages"] == r["top1_matches"] for r in x["shapes"].values()), label
        )
        require(x["reports"]["stock"]["rc"] == int(label == "a100-fp8"), label)
    for name, r in d["bench"].items():
        require(
            [int(t["generated"]) for t in logs[name]] == [8, 8, 512, 512, 151, 512],
            name,
        )
        require(
            r["pool"][:2] == [1, 4 if name.endswith("limit") else 2]
            and len(logs.pop(name)) == 6
            and r["summary"]["prompt_tokens"] == 6168,
            name,
        )
    require(not logs, "orphan telemetry")
    return d


def metric(rows, step, key):
    return fmean(t[key] for t in rows if t["step"] == step)


def tables(d):
    rows = d["edits"]
    out = [
        "| KV and configuration | Trials, stock / four | Edit hit, stock → four | Mean edit TTFT, ms | Change | Exact repeat hit, stock → four |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for fmt, label, modes in (
        ("fp8", "FP8, growth on", ["env", "repeat16384"]),
        ("seal4", "Seal4, growth on", ["env", "repeat16384"]),
        ("seal4", "Seal4, growth off", ["fixed16384", "fixedagain"]),
        ("seal4", "Seal4, higher budget", ["grow27648"]),
        ("seal4", "Seal4, host parking", ["host", "secondhost"]),
        ("seal4", "Seal4, parking and MTP", ["mtphost", "secondmtphost"]),
        ("fp8", "FP8, parking and MTP", ["mtphost", "secondmtphost"]),
    ):
        require(all(f"{a}-{fmt}-{m}" in rows for a in ARMS for m in modes), label)
        pairs = [
            [x for m in modes for x in rows[f"{a}-{fmt}-{m}"]["turns"]] for a in ARMS
        ]
        hits = []
        for step in ("edit", "repeat"):
            seq = [
                {x["reused"] for x in sample if x["step"] == step} for sample in pairs
            ]
            require(all(len(s) == 1 for s in seq), (fmt, step))
            hits.append(" → ".join(f"{next(iter(s)):,}" for s in seq))
        a, b = [metric(x, "edit", "ttft_ms") for x in pairs]
        change = 100 * (b / a - 1)
        pct = f"{change:+.1f}%" if abs(change) >= 0.05 else "≈0%"
        samples = " / ".join(str(len(x) // 3) for x in pairs)
        out.append(
            f"| {label} | {samples} | {hits[0]} | {a:,.1f} → {b:,.1f} | {pct} | {hits[1]} |"
        )
    if d["bench"]:
        out.extend(
            [
                "",
                "| 4080, 6,168 input tokens | Prefill tok/s | TTFT ms | Decode tok/s | Peak MiB |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for arm in ARMS:
            runs = [d["bench"][f"rtx4080-{i}-{arm}"]["summary"] for i in (1, 2, 3, 4)]
            pre, ttft, tps = [
                median(x[k] for x in runs)
                for k in ("prefill_tok_s", "ttft_ms", "decode_at_depth_tok_s")
            ]
            peak = max(x["peak_vram_mib"] for x in runs)
            out.append(
                f"| {arm.title()} | {pre:,.1f} | {ttft:.2f} | {tps:.2f} | {peak:,.1f} |"
            )
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument(
        "--write-probe",
        choices=VARIANTS,
        help="Print a pinned probe variant on stdout.",
    )
    args = p.parse_args()
    if args.write_probe:
        sys.stdout.buffer.write(probe(args.write_probe))
        return
    text = tables(load())
    if args.check:
        require(
            (BASE / "explicit-limit.md").read_text(encoding="utf8").count(text) == 1,
            "published tables",
        )
    else:
        print(text)


if __name__ == "__main__":
    main()
