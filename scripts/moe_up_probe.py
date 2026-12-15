"""Compare IQ4_XS gate/up launch shapes on the same routed Django expert IDs."""

import argparse
import csv
import hashlib
import itertools
import shutil
import statistics
import struct
import subprocess
from pathlib import Path

from fork_results import DOC, UPSTREAM_WY
from ple_lookup import MODELS, tensor_index

REPORT = DOC / "fork-4080-up.csv"
PROFILE = DOC / "fork-4080-up-ncu.csv"
MODEL = MODELS / "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SHAPES = ((20, 2), (12, 2), (16, 2), (18, 2), (22, 2), (24, 2), (16, 4), (20, 4))
LAYERS = ((7, 20), (32, 28), (0, 41))
METRICS = {
    "gpu__time_duration.sum": ("duration_ns", "ns"),
    "dram__bytes_read.sum": ("dram_read_bytes", "byte"),
    "dram__bytes_write.sum": ("dram_write_bytes", "byte"),
    "launch__registers_per_thread": ("registers", "register/thread"),
    "sm__warps_active.avg.pct_of_peak_sustained_active": ("occupancy_pct", "%"),
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": ("sm_pct", "%"),
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": ("dram_pct", "%"),
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": (
        "tensor_pct",
        "%",
    ),
    "lts__t_sector_hit_rate.pct": ("l2_hit_pct", "%"),
}


def prepare(repo, out):
    """Extract the pinned implementation and vary only its warp count and grid."""
    data = subprocess.check_output(
        ["git", "-C", repo, "archive", "--format=zip", UPSTREAM_WY]
    )
    out.mkdir(parents=True, exist_ok=False)
    archive = out / "source.zip"
    archive.write_bytes(data)
    shutil.unpack_archive(archive, out)
    src = (out / "src/kernels/moe/up.cu").read_text(encoding="utf8")
    body = src[: src.index("void launch_up_q8_multi_cpasync")].rsplit("template <", 1)[
        0
    ]
    pos = body.rindex("template <", 0, body.index("moe_up_q8_multi_cpasync_kernel"))
    trial = body[pos:]
    assert trial.count("k_up_cpasync_warps<k_fmt>") == 2
    assert trial.count("l2::Evict E>") == 1
    trial = trial.replace("l2::Evict E>", "l2::Evict E, int Warps>")
    trial = trial.replace("moe_up_q8_multi_cpasync_kernel", "up_warp_variant")
    trial = trial.replace("k_up_cpasync_warps<k_fmt>", "Warps")
    (out / "up_variants.cuh").write_text(body + trial + "\n}\n}\n", encoding="utf8")
    shutil.copyfile(Path(__file__).with_suffix(".cu"), out / "probe.cu")
    index = tensor_index(MODEL, {})
    offsets = []
    for i, plane in itertools.product(range(40), ("gate", "up")):
        shape, kind, offset = index[f"blk.{i}.ffn_{plane}_exps.weight"]
        assert shape == (2048, 512, 256) and kind == 23
        assert offset + 256 * 512 * 8 * 136 <= MODEL.stat().st_size
        offsets.append(str(offset))
    assert len(set(offsets)) == 80
    (out / "offsets.txt").write_text("\n".join(offsets) + "\n", encoding="ascii")


def run(out, paths, profile=False):
    with (DOC / "fork-coding-routes.csv").open(encoding="ascii") as f:
        expected = {
            int(row["rounds"]): row["route_sha256"] for row in csv.DictReader(f)
        }
    for n, path in zip((1141, 1103), paths, strict=True):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected[n]
    with paths[0].open("rb") as f:
        ids = f.read(40 * 64 * 4)
    for layer, count in LAYERS:
        assert len(set(struct.unpack_from("<64i", ids, layer * 64 * 4))) == count
    cmd = [out / "probe.exe", MODEL, out / "offsets.txt", *paths]
    if profile:
        log = out / "up-profile.csv"
        if log.exists():
            raise FileExistsError(log)
        profiler = shutil.which("ncu")
        if not profiler:
            raise FileNotFoundError("Put the Nsight Compute CLI (ncu) on PATH")
        subprocess.run(
            [
                profiler,
                "--target-processes",
                "all",
                "--clock-control",
                "none",
                "--cache-control",
                "all",
                "--launch-count",
                "6",
                "--metrics",
                ",".join(METRICS),
                "--csv",
                "--log-file",
                log,
                *cmd,
                "profile",
            ],
            check=True,
        )
        verify_counters(counters(log))
        return
    output = out / "times.csv"
    with output.open("xb") as f:
        subprocess.run(cmd, stdout=f, check=True)
    check(output)


def counters(path):
    rows = [
        {"layer": layer, "unique_experts": count, "warps": warps}
        for layer, count in LAYERS
        for warps in (20, 16)
    ]
    with path.open(encoding="utf8") as f:
        for data in csv.DictReader(line for line in f if line.startswith('"')):
            index = int(data["ID"])
            assert 0 <= index < len(rows)
            row = rows[index]
            stock = row["warps"] == 20
            name = "moe_up_q8_multi_cpasync_kernel" if stock else "up_warp_variant"
            params = "2048, 512, 256, 13, 1, 0, 0" + ("" if stock else ", 16")
            assert f"::{name}<{params}>" in data["Kernel Name"]
            assert data["Grid Size"] == "(152, 1, 1)" and data["CC"] == "8.9"
            assert data["Block Size"] == f"({32 * row['warps']}, 1, 1)"
            name, unit = METRICS[data["Metric Name"]]
            assert data["Metric Unit"] == unit and name not in row
            row[name] = data["Metric Value"].replace(",", "")
    return rows


def verify_counters(rows):
    expected = itertools.product(LAYERS, (20, 16))
    for row, ((layer, count), warps) in zip(rows, expected, strict=True):
        assert set(row) == {"layer", "unique_experts", "warps"} | {
            name for name, unit in METRICS.values()
        }
        assert int(row["warps"]) == warps and int(row["layer"]) == layer
        assert int(row["unique_experts"]) == count
        assert int(row["registers"]) == (48 if warps == 20 else 63)
        assert int(row["duration_ns"]) > 0 and int(row["dram_write_bytes"]) >= 0
        weight_bytes = count * 2 * 512 * 8 * 136
        assert weight_bytes <= int(row["dram_read_bytes"]) <= weight_bytes + 2**20
        for name, unit in METRICS.values():
            if unit == "%":
                assert 0 <= float(row[name]) <= 100
        assert float(row["tensor_pct"]) == 0


def check(path):
    with path.open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    n = len(SHAPES)
    assert len(rows) == 2 * n * n
    times = {}
    devices = {}
    for row, (depth, block, pos) in zip(
        rows, itertools.product((32, 64), range(n), range(n)), strict=True
    ):
        assert int(row["depth_k"]) == depth
        assert int(row["offset"]) == (0 if depth == 32 else 256)
        assert int(row["block"]) == block and int(row["position"]) == pos
        assert int(row["rounds"]) == 96
        assert int(row["checked_words"]) == 8 * 40 * 64 * 512
        shape = int(row["warps"]), int(row["blocks_per_sm"])
        assert shape == SHAPES[(pos + block) % n]
        props = tuple(
            int(row[k])
            for k in ("resident_blocks", "registers", "shared_bytes", "local_bytes")
        )
        assert props == devices.setdefault(shape[0], props) and min(props[:3]) > 0
        t = float(row["us_per_40_layers"])
        assert 0 < t < 1e6
        times[depth, block, shape] = t
    for depth, shape in itertools.product((32, 64), SHAPES):
        values = [times[depth, i, shape] for i in range(n)]
        ratios = [times[depth, i, SHAPES[0]] / t for i, t in enumerate(values)]
        print(
            depth,
            shape,
            devices[shape[0]],
            f"{statistics.median(values):.1f} us",
            f"{100 * (statistics.median(ratios) - 1):+.2f}%",
            sum(r > 1 for r in ratios),
            "wins",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", nargs=2, type=Path, metavar=("SEPPIA", "OUT"))
    action.add_argument(
        "--run", nargs=3, type=Path, metavar=("OUT", "PATH32", "PATH64")
    )
    action.add_argument(
        "--profile", nargs=3, type=Path, metavar=("OUT", "PATH32", "PATH64")
    )
    action.add_argument("--collect", type=Path, metavar="OUT")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(*args.prepare)
    elif args.run:
        run(args.run[0].resolve(), args.run[1:])
    elif args.profile:
        run(args.profile[0].resolve(), args.profile[1:], profile=True)
    elif args.collect:
        source = args.collect / "times.csv"
        check(source)
        rows = counters(args.collect / "up-profile.csv")
        verify_counters(rows)
        with PROFILE.open("w", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        REPORT.write_text(
            source.read_text(encoding="ascii"), encoding="ascii", newline="\n"
        )
    else:
        check(REPORT)
        with PROFILE.open(encoding="ascii") as f:
            verify_counters(csv.DictReader(f))


if __name__ == "__main__":
    main()
