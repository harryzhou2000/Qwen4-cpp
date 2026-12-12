"""Collect completed runs and compact counters. Never export prompts or completions."""

import csv
import hashlib
import json
import re
import statistics
from datetime import datetime

from coding_inputs import inputs
from swe_pilot import REV, ROOT, TASK, D

OUT = ROOT / "docs/benchmarks/coding"


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def pilot():
    turns = []
    for line in (D / "trajectory.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        turns.append(
            dict(
                turn=r["turn"],
                action=r["answer"].splitlines()[0],
                response_sha256=digest(r["answer"]),
                seconds=round(r["seconds"], 4),
                **r["usage"],
            )
        )
    assert turns[-1]["action"] == "FINAL"
    manifest = {
        "task": TASK,
        "base_commit": REV,
        "input_sha256": {k: digest(v) for k, v in inputs().items()},
        "turns": turns,
    }
    (OUT / "pilot.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )


def read(folder):
    samples = []
    for raw in (folder / "gpu.csv").read_text().splitlines():
        try:
            stamp, mem, _util, power = raw.split(",")
            samples.append(
                (
                    datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp(),
                    int(mem),
                    float(power),
                )
            )
        except ValueError:
            continue
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    stats = re.findall(
        r"reused=(\d+) prefilled=(\d+) generated=(\d+) accept=([\d.]+)/rnd prefill=([\d.]+)s",
        log,
    )
    positions = re.findall(
        r"draft acceptance = [\d.]+ \(\s*(\d+) accepted /\s*(\d+) generated\), mean len =\s*([\d.]+)\r?\n[^\n]*acc per pos = \(([\d., ]+)\)",
        log,
    )
    for line in (folder / "rows.jsonl").read_text().splitlines():
        r = json.loads(line)
        tm = r.pop("timings")
        # The first Strata calibration recorded the raw --spec window, anchor included.
        if folder.name.startswith("sc_strata-mtp-"):
            r["cap"] -= 1
        end = r["time"]
        window = [s for s in samples if end - r["elapsed"] <= s[0] <= end]
        r["run"] = folder.name
        r["peak_mib"] = max((s[1] for s in window), default=None)
        r["mean_w"] = statistics.mean(s[2] for s in window) if window else None
        r["fresh"] = r["prompt"] - r["cached"]
        r["drafted"] = tm.get("draft_n")
        r["accepted"] = tm.get("draft_n_accepted")
        r["accept_per_round"] = None
        r["advance_per_round"] = tm.get("spec_avg_accept")
        r["accept_by_position"] = None
        if r["engine"] == "llama" and r["drafted"]:
            for i, (accepted, drafted, length, per_pos) in enumerate(positions):
                if (int(accepted), int(drafted)) == (r["accepted"], r["drafted"]):
                    r.update(
                        advance_per_round=float(length), accept_by_position=per_pos
                    )
                    positions.pop(i)
                    break
        r["prefill_s"] = tm["prompt_ms"] / 1000 if "prompt_ms" in tm else None
        if r["engine"] == "seppia":
            for i, (reuse, fresh, gen, acc, sec) in enumerate(stats):
                if (int(reuse), int(fresh), int(gen)) == (
                    r["cached"],
                    r["fresh"],
                    r["tokens"],
                ):
                    r.update(accept_per_round=float(acc), prefill_s=float(sec))
                    stats.pop(i)
                    break
        r["prefill_tps"] = tm.get("prefill_tokens_per_second") or tm.get(
            "prompt_per_second"
        )
        if not r["prefill_tps"] and r["prefill_s"]:
            r["prefill_tps"] = r["fresh"] / r["prefill_s"]
        yield {k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    pilot()
    # Early Strata smoke test forced a second generation for the visible answer.
    rows = [
        r
        for path in sorted(D.glob("*/rows.jsonl"))
        if path.parent.name != "cal_strata-plain-0"
        for r in read(path.parent)
    ]
    with (OUT / "measurements.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "measurements")
