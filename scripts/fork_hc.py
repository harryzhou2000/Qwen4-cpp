"""Benchmark the fixed eight-row HC projection on the 80 Q8_0 matrices from the IQ4 GGUF."""

import argparse
import csv
import hashlib
import os
import re
import shutil
import statistics
import subprocess
from pathlib import Path

from fork_draft_profile import write
from fork_results import DOC, HC_REDUCTION, STACKED_HC
from moe_up_probe import METRICS, MODEL
from ple_lookup import tensor_index

REVISIONS = {8: STACKED_HC, 4: HC_REDUCTION}
ORDER = ("cold_graph", "warm_graph", "cold_eager")
STREAM = ("read", "copy", "d2d")
STALLS = (
    "barrier",
    "branch_resolving",
    "dispatch_stall",
    "drain",
    "imc_miss",
    "lg_throttle",
    "long_scoreboard",
    "math_pipe_throttle",
    "membar",
    "mio_throttle",
    "misc",
    "no_instruction",
    "not_selected",
    "short_scoreboard",
    "sleeping",
    "tex_throttle",
    "wait",
)
PROFILE = {
    **METRICS,
    **{
        name + ".avg.pct_of_peak_sustained_elapsed": (label + "_pct", "%")
        for name, label in (
            ("l1tex__throughput", "l1tex"),
            ("lts__throughput", "l2"),
            ("sm__pipe_fma_cycles_active", "fma"),
            ("sm__inst_executed_pipe_xu", "xu"),
            ("sm__inst_executed_pipe_lsu", "lsu"),
        )
    },
    **{
        f"smsp__warp_issue_stalled_{name}_per_warp_active.pct": ("stall_" + name, "%")
        for name in STALLS
    },
}


def weight_offsets():
    """Check the loader's same-storage requirement independently of GPU timings."""
    index = tensor_index(MODEL, {})
    size = MODEL.stat().st_size
    offsets = []
    recurrent = 0
    for i in range(40):
        layer = f"blk.{i}."
        qkv = index.get(layer + "attn_qkv_gate.weight")
        ba = index.get(layer + "ssm_beta_alpha.weight")
        if qkv or ba:
            assert qkv and qkv[:2] == ((2048, 12288), 13)  # Q5_K
            assert ba and ba[:2] == ((2048, 64), 8)  # Q8_0
            recurrent += 1
        for kind in ("attn", "ffn"):
            shape, typ, offset = index[layer + f"hc_{kind}_down_inject.weight"]
            assert shape == (8192, 260) and typ == 8
            assert 0 < offset <= size - 260 * 8192 // 32 * 34
            offsets.append(str(offset))
    assert recurrent == 30 and len(set(offsets)) == 80
    print("Verified 30 mixed Q5_K/Q8_0 GDN projection pairs and 80 Q8_0 HC matrices.")
    return offsets


def prepare(repo, scratch, warps):
    """Use the same libraries as the L0 dense test from a native SM89 Ninja build."""
    build = repo / "build/sm89"
    assert os.name == "nt" and (build / "test_kernels_dense_gemv.exe").exists()
    assert (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        == REVISIONS[warps]
    )
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "src", "include", "tests"],
        cwd=repo,
        check=True,
    )
    scratch.mkdir(exist_ok=True, parents=True)
    edges = (build / "build.ninja").read_text(encoding="utf8")
    edge = edges.split("build test_kernels_dense_gemv.exe:", 1)[1].split("\n\n", 1)[0]
    flags = dict(
        re.findall(r"^  (LINK_LIBRARIES|LINK_PATH) = (.+)$", edge, re.MULTILINE)
    )
    assert "seppia_kernels_dense.lib" in flags["LINK_LIBRARIES"]
    obj = scratch / "hc.obj"
    cmd = [
        "nvcc",
        "-std=c++20",
        "-O3",
        "-arch=sm_89",
        "-DNOMINMAX",
        "-DWIN32_LEAN_AND_MEAN",
        "-DSPDLOG_COMPILED_LIB",
        "-Xcompiler=/MD,/EHsc,/bigobj,/utf-8,/Zc:__cplusplus",
        "-c",
        str(Path(__file__).with_name("fork_hc_probe.cu").resolve()),
        "-o",
        str(obj),
    ]
    if warps == 4:
        cmd.append("-DHC_FOUR_WARPS")
    for subdir in (
        "include",
        "src",
        "tests/common",
        "tests/l0",
        "third_party",
        "third_party/spdlog/include",
    ):
        cmd += ["-I", str(repo / subdir)]
    subprocess.run(cmd, check=True)
    rsp = scratch / "hc.rsp"
    rsp.write_text(
        flags["LINK_LIBRARIES"] + "\n" + flags["LINK_PATH"] + "\n", encoding="ascii"
    )
    subprocess.run(
        [
            "link.exe",
            "/nologo",
            "/OUT:" + str(scratch / "hc.exe"),
            str(obj),
            "@" + str(rsp),
        ],
        check=True,
        cwd=build,
    )
    (scratch / "offsets.txt").write_text(
        "\n".join(weight_offsets()) + "\n", encoding="ascii"
    )


def timing(text, digest, warps):
    records = []
    bw = {}
    for row in csv.reader(text.splitlines()):
        if not row:
            continue
        if row[0] == "BW":
            _, mode, size, us = row
            assert int(size) == 512 << 20
            bw[STREAM[int(mode)] + "_gbps"] = round(int(size) / float(us) / 1000, 4)
        elif row[0] == "OK":
            _, count, size, l2 = row
            assert len(bw) == 3
            common = {
                "revision": REVISIONS[warps],
                "warps_per_tile": warps,
                "probe_sha256": digest,
                "matrices": count,
                "packed_bytes": size,
                "l2_bytes": l2,
                **bw,
            }
        else:
            name, mode, block, side, fixed, us = row
            assert name == "HC"
            records.append(
                {
                    **common,
                    "mode": ORDER[int(mode)],
                    "block": block,
                    "side": side,
                    "fixed": fixed,
                    "us": us,
                }
            )
    return records


def counters(path, digest, warps):
    by_id = {}
    with path.open(encoding="utf8") as f:
        for row in csv.DictReader(line for line in f if line.startswith('"')):
            idx = int(row["ID"])
            fixed = idx % 2
            assert row["Grid Size"] == "(9, 8, 1)"
            assert row["Block Size"] == f"({warps * 64}, 1, 1)"
            assert row["CC"] == "8.9"
            kernel = row["Kernel Name"]
            assert "s8tc_silu_q8_fused_kernel<" in kernel
            args = (
                kernel.split("s8tc_silu_q8_fused_kernel<")[1].split(">")[0].split(", ")
            )
            assert len(args) == 5 and args[2] == str(warps)
            assert args[-1] in (("1", "true") if fixed else ("0", "false"))
            record = by_id.setdefault(
                idx,
                {
                    "revision": REVISIONS[warps],
                    "warps_per_tile": warps,
                    "probe_sha256": digest,
                    "matrix": idx // 2,
                    "fixed": fixed,
                },
            )
            key, unit = PROFILE[row["Metric Name"]]
            assert unit == row["Metric Unit"] and key not in record
            record[key] = row["Metric Value"].replace(",", "")
    return [by_id[i] for i in range(len(by_id))]


def verify(samples, profile, warps):
    digests = {r["probe_sha256"] for r in samples + profile}
    assert len(digests) == 1 and re.fullmatch(r"[a-f0-9]{64}", next(iter(digests)))
    assert all(r["revision"] == REVISIONS[warps] for r in samples + profile)
    assert all(int(r["warps_per_tile"]) == warps for r in samples + profile)
    assert len(samples) == 72 and len(profile) == 20
    assert len({tuple(r[k] for k in ("mode", "block", "side")) for r in samples}) == 72
    for r in samples:
        assert int(r["matrices"]) == 80 and int(r["packed_bytes"]) * 80 > 2 * int(
            r["l2_bytes"]
        )
        assert (
            r["mode"] in ORDER
            and int(r["block"]) in range(12)
            and int(r["side"]) in (0, 1)
        )
        assert int(r["fixed"]) == int(r["side"]) ^ (int(r["block"]) & 1)
        assert float(r["us"]) > 0 and min(float(r[k + "_gbps"]) for k in STREAM) > 0
    for i, r in enumerate(profile):
        assert (int(r["matrix"]), int(r["fixed"])) == divmod(i, 2)
        assert float(r["dram_read_bytes"]) > 0 and float(r["duration_ns"]) > 0
        for key, unit in PROFILE.values():
            if unit == "%":
                assert 0 <= float(r[key]) <= 100
    for mode in ORDER:
        data = {
            (int(r["block"]), int(r["fixed"])): float(r["us"])
            for r in samples
            if r["mode"] == mode
        }
        delta = [100 * (data[i, 0] / data[i, 1] - 1) for i in range(12)]
        print(
            mode,
            [
                round(statistics.median(data[i, j] for i in range(12)), 4)
                for j in (0, 1)
            ],
            f"µs, paired throughput {statistics.median(delta):+.2f}%",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", type=Path, metavar="SEPPIA_SOURCE")
    group.add_argument(
        "--weights", action="store_true", help="Read local GGUF metadata only"
    )
    group.add_argument("--run", action="store_true")
    group.add_argument("--check", action="store_true")
    p.add_argument("--scratch", type=Path)
    p.add_argument(
        "--four-warps", action="store_true", help="Use the opt-in four-warp reduction"
    )
    p.add_argument("--out", type=Path, default=DOC)
    args = p.parse_args()
    warps = 4 if args.four_warps else 8
    stem = "fork-4080-hc4" if args.four_warps else "fork-4080-hc"
    times_csv = args.out / (stem + ".csv")
    ncu_csv = args.out / (stem + "-ncu.csv")
    if args.weights:
        weight_offsets()
        return
    if args.check:
        data = []
        for path in (times_csv, ncu_csv):
            with path.open(encoding="ascii") as f:
                data.append(list(csv.DictReader(f)))
        verify(*data, warps)
        return
    if args.scratch is None:
        p.error("Specify a private --scratch directory for binaries and raw profiles")
    scratch = args.scratch.resolve()
    if args.build:
        prepare(args.build.resolve(), scratch, warps)
        return
    exe = scratch / "hc.exe"
    assert (scratch / "offsets.txt").read_text(
        encoding="ascii"
    ).splitlines() == weight_offsets()
    cmd = [exe, MODEL, scratch / "offsets.txt"]
    digest = hashlib.sha256(exe.read_bytes()).hexdigest()
    marker = scratch / "hc.sha256"
    if marker.exists():
        if marker.read_text(encoding="ascii").strip() != digest:
            raise ValueError("Use a new scratch directory for a different probe binary")
    else:
        marker.write_text(digest + "\n", encoding="ascii")
    log = scratch / "hc-times.txt"
    if not log.exists():
        log.write_text(subprocess.check_output(cmd, text=True), encoding="ascii")
    samples = timing(log.read_text(encoding="ascii"), digest, warps)
    raw = scratch / "hc-ncu.csv"
    if not raw.exists():
        ncu = shutil.which("ncu")
        if not ncu:
            raise FileNotFoundError("Put the Nsight Compute CLI on PATH")
        subprocess.run(
            [
                ncu,
                "--clock-control",
                "none",
                "--cache-control",
                "all",
                "--kernel-name",
                "s8tc_silu_q8_fused_kernel",
                "--launch-count",
                "20",
                "--metrics",
                ",".join(PROFILE),
                "--csv",
                "--log-file",
                raw,
                *cmd,
                "profile",
            ],
            check=True,
        )
    profile = counters(raw, digest, warps)
    verify(samples, profile, warps)
    write(times_csv, samples)
    write(ncu_csv, profile)


if __name__ == "__main__":
    main()
