"""Compute late-prime vs decode medians for the sampled llama.cpp MTP run."""

import csv
from datetime import datetime
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parents[1] / "docs/benchmarks/followup"


def read(name):
    with (BASE / name).open() as f:
        return list(csv.DictReader(f))


r = next(
    r
    for r in read("budget.csv")
    if r["run"] == "long_llama-mtp-3" and r["task"] == "swe"
)
end = float(r["time"])
start = end - float(r["elapsed"])
first = start + float(r["ttft"])
trace = read("pcie.csv")


def stamp(row):
    return datetime.fromisoformat(row["time"]).timestamp()


for phase, left, right in [
    ("late prime", start - float(r["prime_s"]), start - 2),
    ("decode", first + 2, end - 2),
]:
    rows = [row for row in trace if left <= stamp(row) <= right]
    assert len(rows) > 10 and all(
        int(row["gen"]) == 4 and int(row["width"]) == 16 for row in rows
    )
    cores = (float(rows[-1]["cpu_seconds"]) - float(rows[0]["cpu_seconds"])) / (
        stamp(rows[-1]) - stamp(rows[0])
    )
    print(
        phase,
        len(rows),
        "samples, mean CPU logical cores",
        round(cores, 2),
        {
            k: median(float(row[k]) for row in rows)
            for k in ["gpu_pct", "rx_mbs", "tx_mbs", "power_w"]
        },
    )
