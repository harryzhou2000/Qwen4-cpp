"""Export startup-to-shutdown budget checks separately from valid rows."""

import csv
import itertools
import json
import re
from datetime import datetime

from he_collect import WORK
from he_export import write


def export():
    attempts = []
    results = []
    for summary in sorted((WORK / "budget").glob("*/summary.json")):
        folder = summary.parent
        meta = json.loads(summary.read_text())
        sample = []
        with (folder / "gpu.csv").open() as f:
            for row in csv.reader(f):
                if len(row) != 4:
                    continue
                stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                sample.append((stamp, int(row[1]), float(row[3])))
        assert len(sample) == meta["samples"]
        peak = max(s[1] for s in sample)
        assert peak == meta["peak"]
        gap = max(b[0] - a[0] for a, b in itertools.pairwise(sample))
        accepted = (
            not meta["probe"]
            and meta["status"] in ("ok", "runtime limit")
            and peak <= 16384
        )
        run = folder.name
        attempts.append(
            {
                "run": run,
                "profile": meta["profile"],
                "knob": meta["value"],
                "ctx": meta["ctx"],
                "start": round(meta["start"], 3),
                "duration": round(meta["end"] - meta["start"], 3),
                "ready_s": round(meta.get("ready_s", 0), 3) or None,
                "samples": len(sample),
                "max_gap_s": round(gap, 3),
                "peak_mib": peak,
                "status": meta["status"],
                "accepted": int(accepted),
            }
        )
        if not accepted:
            continue
        for line in (folder / "rows.jsonl").read_text().splitlines():
            r = json.loads(line)
            window = [
                s for s in sample if r["time"] - r["elapsed"] <= s[0] <= r["time"]
            ]
            result = {
                "run": run,
                **{
                    k: r[k]
                    for k in (
                        "task",
                        "k",
                        "trial",
                        "limit",
                        "prompt",
                        "cached",
                        "tokens",
                        "finish",
                        "rchunks",
                        "chunks",
                        "prime_s",
                        "ttft",
                        "visible",
                        "tps",
                        "elapsed",
                        "time",
                    )
                },
            }
            result["peak_mib"] = max((s[1] for s in window), default=None)
            result["mean_w"] = (
                sum(s[2] for s in window) / len(window) if window else None
            )
            results.append(
                {
                    k: round(v, 6) if isinstance(v, float) else v
                    for k, v in result.items()
                }
            )
    write("attempts.csv", sorted(attempts, key=lambda r: r["start"]))
    write("budget.csv", results)
    cold = []
    for path in sorted((WORK / "cold").glob("*/result.json")):
        record = json.loads(path.read_text())
        assert (
            record["prompt"] == 524310
            and not record["cached"]
            and record["tokens"] == 1
        )
        cold.append(
            {
                "run": path.parent.name,
                "board_gib": record["budget"],
                "prompt": record["prompt"],
                "cached": record["cached"],
                "seconds": round(record["elapsed"], 6),
                "peak_mib": record["peak_mib"],
            }
        )
    # The standalone long run already supplied a zero-reuse llama.cpp prime.
    name = "long_llama-plain-0"
    folder = WORK / "budget" / name
    if (folder / "summary.json").exists():
        assert re.search(
            r"prompt eval time =\s*[\d.]+ ms /\s*524310 tokens",
            (folder / "server.log").read_text(encoding="utf8", errors="replace"),
        )
        req = next(r for r in results if r["run"] == name and r["task"] == "swe")
        cold.append(
            {
                "run": name,
                "board_gib": 16,
                "prompt": 524310,
                "cached": 0,
                "seconds": req["prime_s"],
                "peak_mib": json.loads((folder / "summary.json").read_text())["peak"],
            }
        )
    if cold:
        write("cold.csv", cold)
    print(len(attempts), "attempts", len(results), "measurements")


if __name__ == "__main__":
    export()
