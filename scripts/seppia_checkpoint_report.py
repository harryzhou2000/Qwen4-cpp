"""Recompute the single-request checkpoint comparison from text-free measurements."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

DOC = (
    Path(__file__).resolve().parents[1] / "docs/benchmarks/coding/semantic-checkpoints"
)
NAMES = {
    "main": "Main",
    "rollback": "Rollback",
    "slots": "Four states",
    "slots_auto": "Slots patch, default",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, where):
    if not condition:
        raise ValueError(f"Evidence mismatch in {where}")


def load():
    data = json.loads((DOC / "checkpoint-fixes.json").read_bytes())
    perf = DOC / "checkpoint-fixes-perf.txt"
    require(sha(perf) == data["perf_sha256"], "telemetry")
    require(
        sha(Path(__file__).with_name("seppia_checkpoint_slots.py"))
        == data["probe_sha256"],
        "probe",
    )
    logs = defaultdict(list)
    for line in perf.read_text(encoding="utf8").splitlines():
        key, row = line.split(" ", 1)
        label, index = key.rsplit("/", 1)
        require(
            int(index) == len(logs[label]) + 1 and row.startswith("[seppia:perf] "), key
        )
        logs[label].append(dict(re.findall(r"(\w+)=(\S+)", row)))
    require(len(data["edits"]) == 11 and len(data["bench"]) == 28, "run count")
    for key, entry in data["edits"].items():
        rows = logs.pop("edit-" + key)
        arm, fmt, mode = key.split("-")
        count = (
            4
            if arm == "slots" and mode in ("env", "4")
            else 0
            if mode in ("0", "off")
            else 1
        )
        require(
            entry["pool"]
            == {"active": 1, "fitted": count, "mapped": 128, "reserved": 2048},
            key,
        )
        require(entry["env_slots"] == (None if mode == "default" else 4), key)
        require(entry["clamp_notice"] == (mode == "off"), key)
        require(
            entry["shared"] == 8976
            and len(entry["turns"]) == len(rows) == (6 if mode == "env" else 3),
            key,
        )
        for i, (turn, log) in enumerate(zip(entry["turns"], rows, strict=True)):
            hit = (0, 8192 if count == 4 else 0, 18160 if count else 0)[i % 3]
            require(
                turn["step"] == ("original", "edit", "repeat")[i % 3]
                and turn["trial"] == i // 3,
                key,
            )
            require(
                turn["prompt"] == 18174 and turn["reused"] == int(log["reused"]) == hit,
                key,
            )
            require(
                turn["generated"] == int(log["generated"]) == 24
                and turn["ttft_ms"] > 0,
                key,
            )
            require(
                log["kv_format"] == fmt and int(log["prefilled"]) + hit == 18174, key
            )
    for key, entry in data["memory"].items():
        require(len(logs.pop("profile-" + key)) == 8 and len(entry["runs"]) == 2, key)
        for run in entry["runs"]:
            require(
                all(
                    run[x] == 0
                    for x in ("exit_code", "orphan_count", "vram_leak_mb", "oom_killed")
                ),
                key,
            )
    for key, entry in data["bench"].items():
        m = entry["summary"]
        rows = logs.pop(key)[2:]
        require(m["prompt_tokens"] == 6168 and len(rows) == m["runs"] * 2, key)
        require(entry["pool"][:2] == [1, 4 if entry["arm"] == "slots" else 1], key)
        generated = {
            "rtx4080": (48,) * (2 * m["runs"]),
            "rtx4080_long": (512, 512, 151, 512),
            "a100": (512,) * 4,
        }[entry["hardware"]]
        require(len(rows) == len(generated), key)
        for i, log in enumerate(rows):
            require(int(log["reused"]) == (6160 if i % 2 else 0), key)
            require(
                int(log["generated"]) == generated[i],
                key,
            )
    require(not logs and len(data["memory"]) == 6, "extra logs")
    for key, entry in data["validation"].items():
        reports = entry["reports"]
        require(
            set(reports) == set(data["revisions"])
            and len({r["sha256"] for r in reports.values()}) == 1,
            key,
        )
        for value in reports.values():
            require(value["exit"] == int(key == "a100-fp8"), key)
        for shape, total in (("m1", 27), ("m8", 24), ("r20", 96)):
            row = entry["shapes"][shape]
            require(row["top1_matches"] == row["stages"] == total, key)
            require(row["pass"] == (key != "a100-fp8" or shape != "r20"), key)
    require(
        len(data["validation"]) == 4
        and data["controls"]["rollback_repeat_passes"] == 30,
        "coverage",
    )
    return data


def tables(data):
    out = [
        "| KV | Configuration | Edit hit | Edit TTFT | Exact repeat hit | Repeat TTFT |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for fmt in ("fp8", "seal4"):
        for arm in ("main", "rollback", "slots"):
            rows = data["edits"][f"{arm}-{fmt}-env"]["turns"]
            edit, repeat = rows[1::3], rows[2::3]
            out.append(
                f"| {fmt.upper()} | {NAMES[arm]} | {edit[0]['reused']:,} | {fmean(r['ttft_ms'] for r in edit):,.1f} ms | {repeat[0]['reused']:,} | {fmean(r['ttft_ms'] for r in repeat):,.1f} ms |"
            )
    for hw, title in (
        ("rtx4080", "RTX 4080, 48 follow-up tokens"),
        ("rtx4080_long", "RTX 4080, 512 follow-up tokens"),
        ("a100", "A100 PCIe, 512 follow-up tokens"),
    ):
        out.extend(
            [
                "",
                f"### {title}",
                "",
                "| Configuration | Prefill tok/s | TTFT ms | Decode tok/s | Follow-up TTFT ms | Peak MiB |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, name in NAMES.items():
            if arm == "slots_auto" and hw == "rtx4080":
                continue
            blocks = (2, 3, 4) if hw == "rtx4080" else (1, 2)
            rows = [data["bench"][f"{hw}-{i}-{arm}"]["summary"] for i in blocks]
            means = [
                fmean(row[k] for row in rows)
                for k in (
                    "prefill_tok_s",
                    "ttft_ms",
                    "decode_at_depth_tok_s",
                    "followup_ttft_ms",
                )
            ]
            peak = max(r["peak_vram_mib"] for r in rows)
            out.append(
                f"| {name} | {means[0]:,.1f} | {means[1]:.2f} | {means[2]:.2f} | {means[3]:.2f} | {peak:,.1f} |"
            )
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    body = tables(load())
    if args.check:
        report = (DOC / "checkpoint-fixes.md").read_text(encoding="utf8")
        require(report.count(body) == 1, "published tables")
    else:
        print(body)


if __name__ == "__main__":
    main()
