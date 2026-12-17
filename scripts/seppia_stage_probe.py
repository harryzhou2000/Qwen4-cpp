"""Emit a standalone, matched MoE staging probe from the #223 numerical test.

Pass the #223 checkout and either "main" or "prefill". Build the output as a
replacement for tests/l0/nn_primitives.cpp in a disposable copy of that arm.
The upstream arm calls the original prefill signature. The #223 arm provides
the transfer stream and two events, just as Qwen4 does for prefill.
"""
import argparse
import csv
import math
import statistics
from pathlib import Path


def source(pr, arm):
    unit = (pr / "tests/l0/nn_moe_prefill.cpp").read_text(encoding="utf-8")
    setup, rest = unit.split("    auto run = ", 1)
    setup = setup.replace("bool packed, bool fast", "int tokens")
    setup = setup.replace("constexpr int tokens = 512;", "constexpr bool packed = true, fast = false;")
    if "int tokens)" not in setup or "constexpr bool packed = true" not in setup:
        raise ValueError("Unexpected fixture layout. Use the pinned #223 revision.")
    if arm == "main":
        setup = (
            setup[: setup.index("    auto aux = ")]
            + unit[unit.index("    Rng rng{") : unit.index("    auto run = ")]
        )
    route = rest[
        rest.index("        const int start = ") : rest.index("        SEPPIA_TEST_CHECK(ref == compute")
    ]
    transfer = ", nullptr, &pipeline" if arm == "prefill" else ""
    return '#include <cstdio>\n' + setup + """
    auto run = [&](nn::Ctx& ctx) {
        mod.prefill(ctx, input, router.get(), output, {}, &t, RouterScore::softmax""" + transfer + r""");
    };
    auto measure = nn::Ctx::measure();
    run(measure);
    cuda::DeviceBuffer arena(measure.peak_bytes);
    auto resident = mod;
    resident.experts.w13 = all_up.get();
    resident.experts.w2 = all_down.get();
    for (int active : {slots, slots + 65, experts}) {
""" + route + r"""
        for (int trial = 0; trial < 5; ++trial) {
            out.poison_nan(stream);
            const double us = graph_avg_us(stream, 4, [&](int) { run(c); });
            SEPPIA_TEST_CHECK(ref == out.download());
            std::printf("stage,%d,%d,%d,%zu,%.3f\n", tokens, active - slots, trial,
                        measure.peak_bytes, us);
        }
    }
}
}

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("stage_probe", [] {
        GpuContext gpu;
        for (int tokens : {512, 2048, 4096}) compare_prefill(gpu, tokens);
    });
}
"""


def summarize(path):
    """Check that all matched blocks are complete before printing medians."""
    arms = ("main", "prefill", "prefill", "main")
    samples = {}
    rows = (512, 2048, 4096)
    misses = (0, 65, 192)
    with path.open(newline="", encoding="utf-8") as stream:
        for item in csv.DictReader(stream):
            key = tuple(int(item[k]) for k in ("block", "rows", "misses", "sample"))
            block, n, m, trial = key
            us = float(item["us"])
            if (
                block not in range(1, 5)
                or item["arm"] != arms[block - 1]
                or n not in rows
                or m not in misses
                or trial not in range(5)
                or key in samples
                or not math.isfinite(us)
                or us <= 0
            ):
                raise ValueError(f"Invalid or duplicate observation {key}")
            samples[key] = us
    if len(samples) != len(arms) * len(rows) * len(misses) * 5:
        raise ValueError("Missing stage observations")
    print("rows,misses,main_us,prefill_us,latency_delta_pct")
    for n in rows:
        for m in misses:
            a, b = (
                statistics.median(
                    samples[block, n, m, trial] for block in blocks for trial in range(5)
                )
                for blocks in ((1, 4), (2, 3))
            )
            print(f"{n},{m},{a:.2f},{b:.2f},{100 * (b / a - 1):+.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    emit = sub.add_parser("emit", help="Generate C++ for a disposable checkout")
    emit.add_argument("pr", type=Path)
    emit.add_argument("arm", choices=("main", "prefill"))
    emit.add_argument("output", type=Path)
    sub.add_parser("summary", help="Recompute the timing table").add_argument("csv", type=Path)
    args = parser.parse_args()
    if args.operation == "summary":
        summarize(args.csv)
    else:
        args.output.write_text(source(args.pr, args.arm), encoding="utf-8", newline="\n")
