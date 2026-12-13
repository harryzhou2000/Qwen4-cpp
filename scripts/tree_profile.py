"""Export tree timings from the 32K+8K Django GPU traces."""

import csv
import re

from profile_32k_export import WORK, write
from qsa_schedule import trace


def ncu():
    for tag in ("default", "ordered"):
        path = WORK.parent / f"prefill/moe-{tag}.csv"
        with path.open(encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f))
        assert all(
            r["ID"] == "0"
            and r["CC"] == "8.9"
            and "moe_down_q4k_bf16_mma_kernel" in r["Kernel Name"]
            for r in data
        )
        values = {r["Metric Name"]: r["Metric Value"] for r in data}
        assert values["Grid Size"] == "128" and values["Block Size"] == "256"
        assert any(
            r["Metric Name"] == "Duration" and r["Metric Unit"] == "us" for r in data
        )
        yield {
            "reduction": tag,
            "rows": 8,
            "experts": 38,
            "duration_us": values["Duration"],
            "dram_pct": values["DRAM Throughput"],
            "compute_pct": values["Compute (SM) Throughput"],
            "occupancy_pct": values["Achieved Occupancy"],
            "registers": values["Registers Per Thread"],
            "spill_requests": values["Local Memory Spilling Requests"],
        }


def moe():
    for i, mode in enumerate(
        ("stock", "ordered", "ordered", "stock", "stock", "ordered"), 1
    ):
        text = (WORK.parent / f"prefill/moe-{i}-{mode}.log").read_text(encoding="utf8")
        assert "sms=76 sm=8.9" in text and "kernels_moe_experts: PASS" in text
        for n, us, bandwidth in re.findall(
            r"Qwen4 IQ4_XS/Q4_K.*?down M=8 \(u=(\d+)\)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)",
            text,
        ):
            yield {
                "trial": i,
                "reduction": mode,
                "rows": 8,
                "experts": n,
                "graph_us": us,
                "weight_gbs": bandwidth,
            }


if __name__ == "__main__":
    write("tree-moe.csv", list(moe()))
    write("tree-ncu.csv", list(ncu()))
    groups = [
        trace("s" + build, detail=True) for build in ("tailfork", "tree", "treecost")
    ]
    write("tree-schedule.csv", [r for group, _ in groups for r in group])
    write("tree-runtime.csv", [r for _, group in groups for r in group])
