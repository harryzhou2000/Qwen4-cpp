"""Export relative GPU samples and check them against paired 32K process data."""

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from statistics import mean, median

from seppia_pr_summary import ROOT, bench_label

FIELDS = (
    "base",
    "block",
    "arm",
    "elapsed_ms",
    "device_mib",
    "temp_c",
    "power_w",
    "sm_mhz",
    "util_pct",
    "link_gen",
    "link_width",
)


def manifest(root, bases):
    entries = {}
    for base in bases:
        path = root / f"rtx4080-{base}-bench.csv"
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["window"] != "32K" or row["budget_mib"] != "8192":
                    continue
                key = (base, row["block"], row["arm"])
                assert key not in entries and row["arm"] in {"prefill", "main"}
                assert row["chunk"] == "4096" and row["runs"] == "2"
                entries[key] = row
    assert {b for b, _, _ in entries} == set(bases)
    for base, block, arm in entries:
        other = "prefill" if arm == "main" else "main"
        assert (base, block, other) in entries
    return entries


def export(root, sources, output):
    """Drop absolute times, use milliseconds from the first sample in each process."""
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(FIELDS)
    for key, row in manifest(root, sources).items():
        with (sources[key[0]] / (bench_label(row) + ".csv")).open(newline="") as f:
            origin = None
            for fields in csv.reader(f, skipinitialspace=True):
                if not fields:
                    continue
                stamp, *values = fields
                assert len(values) == 7 and all(
                    x.replace(".", "", 1).isdigit() for x in values
                )
                t = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
                origin = origin or t
                elapsed = round((t - origin).total_seconds() * 1000)
                writer.writerow((*key, elapsed, *values))


def summarize(root, source):
    samples = defaultdict(list)
    reader = csv.DictReader(source)
    assert tuple(reader.fieldnames) == FIELDS
    for row in reader:
        key = row["base"], row["block"], row["arm"]
        assert row["base"].isdigit() and row["block"].isdigit()
        series = samples[key]
        elapsed = int(row["elapsed_ms"])
        assert (elapsed > int(series[-1]["elapsed_ms"])) if series else (elapsed == 0)
        assert 0 <= int(row["util_pct"]) <= 100
        series.append(row)
    entries = manifest(root, dict.fromkeys(key[0] for key in samples))
    assert samples and entries.keys() == samples.keys()
    print(
        "Base, block, arm, largest gap (ms), selected samples, low activity, mean GPU %, low at 95/97/100% of peak memory"
    )
    for key, series in samples.items():
        record = entries[key]
        peak = max(int(s["device_mib"]) for s in series)
        assert peak == int(record["peak_device_mib"])
        assert max(int(s["temp_c"]) for s in series) == int(record["peak_temp_c"])
        busy = [
            s for s in series if int(s["util_pct"]) >= 85 and float(s["power_w"]) > 80
        ]
        assert len(busy) == int(record["busy_samples"])
        assert median(int(s["sm_mhz"]) for s in busy) == float(
            record["busy_median_sm_mhz"]
        )
        assert round(median(float(s["power_w"]) for s in busy), 2) == float(
            record["busy_median_watts"]
        )
        gap = max(
            int(b["elapsed_ms"]) - int(a["elapsed_ms"]) for a, b in pairwise(series)
        )
        low = []
        for fraction in (0.95, 0.97, 1.0):
            util = [
                int(s["util_pct"])
                for s in series
                if int(s["device_mib"]) >= peak * fraction
            ]
            low.append(sum(u <= 10 for u in util))
            if fraction == 0.97:
                n, pct = len(util), round(mean(util), 1)
        print(*key, gap, n, low[1], pct, low)
    return {key[0] for key in samples}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the evidence checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=ROOT, help="Directory with benchmark CSV files"
    )
    parser.add_argument(
        "--export",
        nargs="+",
        metavar="BASE=DIR",
        help="Print a CSV from matching raw nvidia-smi logs",
    )
    args = parser.parse_args()
    if args.export:
        directories = {}
        for value in args.export:
            number, folder = value.split("=", 1)
            assert number.isdigit() and number not in directories
            directories[number] = Path(folder)
        export(args.root, directories, sys.stdout)
    else:
        with (args.root / "rtx4080-8192-activity.csv").open(
            encoding="utf-8", newline=""
        ) as f:
            summarize(args.root, f)
