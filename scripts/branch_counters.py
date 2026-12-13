"""Nsight Compute sample of a real narrow Q4_K projection, outside timed pairs."""

import argparse
import csv
import io
import shutil
import subprocess
import sys
from types import SimpleNamespace

from coding_bench import inputs, run, stream
from prefill_bench import CTX, WORK
from profile_32k_export import WORK as TRACES
from profile_32k_export import write
from seppia_decode import PROFILE, check, setup

KERNEL = "moe_down_q4k_bf16_mma_kernel"
NCU = shutil.which("ncu") or "ncu"
METRICS = (
    "gpu__time_duration.sum",
    "dram__bytes_read.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
)


def request():
    data = inputs()
    config = SimpleNamespace(root=WORK, tag="bmcounters", ctx=CTX, stage="main")

    def sample(base, model, out):
        prefix = [{"role": "user", "content": data["32"]}]
        prime = stream(base, model, prefix, 1, True)
        assert prime["prompt"] == 32790
        prompt = [
            *prefix,
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": data["swe"]},
        ]
        r = stream(base, model, prompt, 64, True)
        assert (r["prompt"], r["cached"], r["tokens"]) == (40995, 32790, 64)

    run(config, PROFILE, data, callback=sample, configure=setup("compact-int8"))
    check(WORK / (config.tag + "_" + PROFILE), "compact-int8")


def collect():
    path = TRACES / "bmcounters"
    subprocess.run(
        [
            NCU,
            "--target-processes",
            "all",
            "--clock-control",
            "none",
            "--cache-control",
            "none",
            "--kernel-name",
            "regex:" + KERNEL,
            "--launch-skip",
            "200",
            "--launch-count",
            "1",
            "--graph-profiling",
            "node",
            "--metrics",
            ",".join(METRICS),
            "-o",
            str(path),
            sys.executable,
            "-B",
            "-X",
            "utf8",
            __file__,
            "--child",
        ],
        check=True,
    )


def export():
    (path,) = TRACES.glob("bmcounters.ncu-rep*")
    raw = subprocess.check_output(
        [NCU, "--import", str(path), "--csv", "--page", "raw", "--print-units", "base"],
        text=True,
    )
    lines = list(csv.reader(io.StringIO(raw)))
    header, units, sample = [r for r in lines if len(r) > len(METRICS)]
    name = sample[header.index("Kernel Name")]
    assert KERNEL in name
    records = []
    for key in METRICS:
        i = header.index(key)
        records.append(
            {
                "case": "compact",
                "kernel": KERNEL,
                "metric": key,
                "units": units[i],
                "value": float(sample[i].replace(",", "")),
            }
        )
    write("branch-match-ncu.csv", records)
    print(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if args.child:
        request()
    else:
        if not args.export_only:
            collect()
        export()
