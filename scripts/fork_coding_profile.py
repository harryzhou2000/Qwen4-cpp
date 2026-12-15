"""Measure where verification time changes in separate, untimed Nsight Systems runs."""

import argparse
import bisect
import csv
import hashlib
import itertools
import os
import re
import sqlite3
import statistics
import subprocess
import sys
from collections import Counter, namedtuple
from dataclasses import dataclass
from pathlib import Path

from fork_draft_profile import kernel_resources, write
from fork_results import (
    DOC,
    HC_REDUCTION,
    MERGED_NATIVE,
    ORDERED_SPARSE,
    PREFILL_PIPELINE,
    ROOT,
    RUNTIME,
    SAMPLED_IO,
    STAGED,
    UPSTREAM_FP8,
    collect,
    thinking_sampling,
    verify,
)
from route_cache import read_bias

OUTPUT = DOC / "fork-coding-profile.csv"
RESOURCES = DOC / "fork-coding-resources.csv"
METRICS = DOC / "fork-coding-ncu.csv"
Kernel = namedtuple("Kernel", "name start end x y full stream")
# CUPTI node timestamps differ slightly even for dependent same-stream launches.
SKEW_NS = 512
WINDOW = 90
SAMPLE_TEXT = "c37d3228ac8e7a4329e52d310acb718ad902a731565ad22823b3975ee24b35b7"


@dataclass(frozen=True)
class Profile:
    revision: str
    letter: str
    report: str
    tags: tuple[str, str]
    grouped: bool
    hc_warps: int = 0


PROFILES = {
    "ordered": Profile(
        ORDERED_SPARSE,
        "o",
        "current",
        ("fork-s89-qsbase-42", "fork-s89-qsfast-42"),
        False,
    ),
    "grouped": Profile(
        MERGED_NATIVE,
        "m",
        "native",
        ("fork-s89-mr-gdn-42", "fork-s89-mr-fast-42"),
        True,
    ),
    "stacked": Profile(
        HC_REDUCTION,
        "c",
        "stacked",
        ("fork-s89-cr-gdn-42", "fork-s89-cr-fast-42"),
        True,
        4,
    ),
}


def cache_counters(folder, binary, revision, suffix):
    """Export hits/misses from a --cache-report executable, never timings."""
    if revision != STAGED:
        raise ValueError("Use the pinned cache diagnostic revision")
    bias = read_bias(DOC / "fork-coding-costs.csv")
    counts = RUNTIME / "prefill/replay/cache-counts.csv"
    rows = []
    for (ctx, slots), tape, case in itertools.product(
        ((536576, 90), (81920, 161)),
        ("path", "main64"),
        ("lru", "frequency", "adjusted"),
    ):
        tag = f"fork-cd-count-{slots}-{tape}-{case}{suffix}"
        path = folder / f"{tag}.csv"
        env = {k: v for k, v in os.environ.items() if not k.startswith("SEPPIA_")}
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", SEPPIA_KV_HOST_BUDGET="off")
        if case != "lru":
            env["SEPPIA_QWEN4_MOE_FREQUENCY"] = "1"
        if case == "adjusted":
            env.update(
                SEPPIA_QWEN4_MOE_BIAS=",".join(map(str, bias)),
                SEPPIA_QWEN4_MOE_OVERLAP="stage",
                SEPPIA_QWEN4_FIXED_EIGHT="1",
                SEPPIA_QWEN4_HC_EIGHT="1",
            )
        if not path.exists():
            if not binary:
                raise FileNotFoundError(path)
            if counts.exists():
                raise FileExistsError(
                    f"Save or move previous diagnostic output first: {counts}"
                )
            print(tag, flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "scripts/fork_bench.py",
                    "replay",
                    "off",
                    tag,
                    str(binary.resolve(strict=True)),
                    "--revision",
                    revision,
                    "--fixed",
                    "--budget",
                    "14848",
                    "--ctx",
                    str(ctx),
                    "--tape",
                    tape,
                ],
                check=True,
                cwd=ROOT,
                env=env,
            )
            with path.open("xb") as f:
                f.write(counts.read_bytes())
            counts.unlink()
        trial = collect(tag)
        verify(trial)
        assert trial["revision"] == revision and trial["ctx"] == ctx
        assert trial["expert_slots"] == [slots, 256, 40] and trial["budget"] == 14848
        assert trial["options"] == {
            **{k: v for k, v in env.items() if k.startswith("SEPPIA_")},
            "SEPPIA_QWEN4_TREE": "off",
        }
        (sample,) = trial["rows"]
        assert (
            sample["source"] == tape and sample["rounds"] == sample["branched_rounds"]
        )
        with path.open(encoding="ascii") as f:
            layers = [
                {k: int(v) for k, v in item.items()} for item in csv.DictReader(f)
            ]
        assert len(layers) == 40
        for i, layer in enumerate(layers):
            assert layer["layer"] == i
            assert layer["slots"] == slots + (bias[i] if case == "adjusted" else 0)
            assert layer["stride"] == 1703936
            assert (
                0
                <= layer["misses"]
                < layer["misses"] + layer["hits"]
                <= 64 * sample["rounds"]
            )
        hits = sum(t["hits"] for t in layers)
        misses = sum(t["misses"] for t in layers)
        record = {
            "revision": revision,
            "exe_sha256": trial["exe_sha256"],
            "source": tape,
            "ids_sha256": sample["ids_sha256"],
            "rounds": sample["rounds"],
            "slots": slots,
            "policy": case,
            "hits": hits,
            "misses": misses,
            "requested_bytes": misses * layers[0]["stride"],
        }
        print(record, flush=True)
        rows.append(record)
    write(DOC / "fork-coding-cache.csv", rows)


def capture(
    folder,
    binary,
    revision,
    name,
    cap,
    options,
    steady,
    *,
    graph=False,
    short=False,
    chunk=2048,
    sampled=False,
    depth=32,
    expected_text=SAMPLE_TEXT,
):
    tag = f"fork-ns89-{name}" if sampled else f"fork-cd-ns-{name}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEPPIA_")}
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", SEPPIA_KV_HOST_BUDGET="off")
    for option in options:
        key, _, value = option.partition("=")
        env["SEPPIA_QWEN4_" + key] = value or "1"
    if chunk != 2048:
        env.update(SEPPIA_QWEN4_WIDE_PREFILL="1", SEPPIA_PREFILL_CHUNK=str(chunk))
    args = [
        "nsys",
        "profile",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-graph-trace=graph" if graph else "--cuda-graph-trace=node",
        "--capture-range=nvtx",
        "--nvtx-capture=forkbench@*",
        "--capture-range-end=stop",
        "--export=sqlite",
        "--output=" + str((folder / tag).resolve()),
        sys.executable,
        "-X",
        "utf8",
        "scripts/fork_bench.py",
        "live",
        "off",
        tag,
        str(binary.resolve(strict=True)),
        "--revision",
        revision,
        "--depth",
        str(depth),
        "--trace",
        "--tokens",
        "4096" if steady else "512",
    ]
    if steady:
        args += ["--trace-chunks", "448", "700", "824"]
    if sampled:
        args += ["--sample-seed", "42"]
    if cap:
        args += ["--fixed", "--budget", "14848"]
    if short:
        args += ["--ctx", "81920"]
    subprocess.run(args, cwd=ROOT, env=env, check=True)
    trial = collect(tag)
    verify(trial)
    assert trial["trace"] and trial["rows"][0]["cached"] == depth * 1024 + 22
    if sampled:
        assert trial["rows"][0]["sha256"] == expected_text
    elif steady:
        assert trial["rows"][0]["sha256"] == (
            "f19147bd3b758685bd96199aae06475749e94db85da9e22eb8113624f465ce3d"
        )


def kernels(path, *, before_decode=False):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        (mark,) = db.execute(
            "SELECT start FROM NVTX_EVENTS JOIN StringIds ON id=textId WHERE value='decode'"
        ).fetchone()
        comparison = "<" if before_decode else ">"
        return list(
            map(
                Kernel._make,
                db.execute(
                    f"""SELECT s.value, k.start,k.end,k.gridX,k.gridY,d.value,k.streamId
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON s.id=k.shortName JOIN StringIds d ON d.id=k.demangledName
            WHERE k.start{comparison}? ORDER BY k.start""",
                    (mark,),
                ),
            )
        )
    finally:
        db.close()


def prefill_intervals(path, chunk, pipe):
    """Pair each expert transfer with its consumer and check buffer reuse."""
    calls = kernels(path, before_decode=True)
    starts = [i for i, k in enumerate(calls) if k.name == "split_tiles_kernel"]
    ends = [i for i, k in enumerate(calls) if k.name == "combine_vec_top8_kernel"]
    chunks = [min(chunk, 8201 - i) for i in range(0, 8201, chunk)] + [4]
    assert [calls[i].x for i in ends] == [size for size in chunks for _ in range(40)]
    span = overlap = fill_time = gemm_time = fills = gemms = 0
    tails = {4: 0, 9: 0}
    for first, last in zip(starts, ends, strict=True):
        group = calls[first:last]
        assert group and calls[first].end <= calls[last].start
        duration = calls[last].end - calls[first].start
        span += duration
        if calls[last].x in tails:
            tails[calls[last].x] += duration
        fill = [k for k in group if k.name == "stage_fill_kernel"]
        gemm = [k for k in group if k.name == "wgemm_q8_kernel"]
        n = len(fill) // 2
        assert n > 0 and 2 * n == len(fill) == len(gemm) - 2
        fills += len(fill)
        gemms += len(gemm)
        fill_time += sum(k.end - k.start for k in fill)
        gemm_time += sum(k.end - k.start for k in gemm)
        parallel = pipe and calls[last].x >= 512
        for i in (0, 1):
            weights = fill[i * n : (i + 1) * n]
            products = gemm[i * (n + 1) : (i + 1) * (n + 1)]
            for j, copy in enumerate(weights):
                assert (copy.stream != products[0].stream) == parallel
                assert copy.end <= products[j + 1].start + SKEW_NS
                if parallel and j >= 2:
                    assert products[j - 1].end <= copy.start + SKEW_NS
                if not parallel:
                    assert products[j].end <= copy.start + SKEW_NS
                else:
                    for k in products:
                        overlap += max(
                            0, min(k.end, copy.end) - max(k.start, copy.start)
                        )
    assert 0 <= overlap <= min(fill_time, gemm_time)
    assert bool(overlap) == pipe
    return {
        "chunk": chunk,
        "pipeline": int(pipe),
        "chunk_rows": " ".join(map(str, chunks)),
        "layers": len(starts),
        "fill_calls": fills,
        "gemm_calls": gemms,
        "fill_ms": round(fill_time / 1e6, 3),
        "gemm_ms": round(gemm_time / 1e6, 3),
        "concurrent_ms": round(overlap / 1e6, 3),
        "split_to_combine_ms": round(span / 1e6, 3),
        "tail_9_ms": round(tails[9] / 1e6, 3),
        "prompt_4_ms": round(tails[4] / 1e6, 3),
        "revision": PREFILL_PIPELINE,
    }


def profile_prefill(folder, binary, revision, suffix):
    if binary and revision != PREFILL_PIPELINE:
        raise ValueError("Use the pinned prefill pipeline revision")
    shared = [
        "FIXED_EIGHT",
        "HC_EIGHT",
        "TREE_IO=direct",
        "MOE_FREQUENCY",
        "MOE_OVERLAP=stage",
        "MOE_BIAS=" + ",".join(map(str, read_bias(DOC / "fork-coding-costs.csv"))),
    ]
    rows = []
    for chunk, pipe in itertools.product((2048, 4096, 8192, 8320), (False, True)):
        name = f"prefill-{chunk}-{int(pipe)}{suffix}"
        path = folder / f"fork-cd-ns-{name}.sqlite"
        if binary and not path.exists():
            options = shared + (["PREFILL_PIPELINE"] if pipe else [])
            capture(folder, binary, revision, name, True, options, False, chunk=chunk)
        if not path.is_file():
            raise FileNotFoundError(path)
        rows.append(prefill_intervals(path, chunk, pipe))
    write(DOC / "fork-coding-prefill.csv", rows)


def audit(build, log, cache, cache_log):
    (dense,) = (build / "CMakeFiles").rglob("s8tc.cu.obj")
    rows = []
    for obj, ptxas, families, select in (
        (cache, cache_log, {"seed_kernel": 1, "remap_kernel": 4}, None),
        (
            dense,
            log,
            {"s8tc_gemv_16r_sk_kernel": 8},
            re.compile(r"ELb0ELi(16|64|128)EEEv").search,
        ),
        (
            dense,
            log,
            {"s8tc_gated_mix_kernel": 2, "s8tc_silu_q8_fused_kernel": 2},
            re.compile(r"EvictE[01]ELb1EEEv").search,
        ),
    ):
        for key, variant, n, fields, asm in kernel_resources(
            obj, ptxas, families, select=select
        ):
            label = ""
            if key == "remap_kernel":
                label = "frequency" if "ILb1E" in n else "lru"
                if re.search(r"ILb[01]ELb1E", n):
                    label += "_split"
            if key == "s8tc_gemv_16r_sk_kernel":
                fmt = {"6": "q8_0", "8": "q5_k"}[re.search(r"DenseFormatE(\d+)", n)[1]]
                blocks = int(re.search(r"ELb0ELi(\d+)EEEv", n)[1])
                evict = int(re.search(r"EvictE(\d+)", n)[1])
                label = f"{fmt}_k{32 * blocks}_evict{evict}"
            elif key.startswith("s8tc_"):
                fmt = {"6": "q8_0", "9": "q6_k"}[re.search(r"DenseFormatE(\d+)", n)[1]]
                evict = int(re.search(r"EvictE(\d+)", n)[1])
                label = f"{fmt}_hc_evict{evict}"
            row = {
                "kernel": key,
                "variant": variant,
                "mode": label,
                "registers": fields["REG"],
                "shared": fields["SHARED"],
                "stack": fields["STACK"],
                "local": fields["LOCAL"],
                "local_ops": len(re.findall(r"\b(?:LDL|STL)\b", asm)),
                "imma": asm.count("IMMA.16832.S8.S8"),
            }
            assert not any(int(row[k]) for k in ("stack", "local", "local_ops"))
            assert bool(row["imma"]) == key.startswith("s8tc_")
            rows.append(row)
    write(RESOURCES, rows)


def audit_down(build, ptxas):
    (obj,) = (build / "CMakeFiles").rglob("moe/down.cu.obj")
    rows = []
    for _, _, name, fields, asm in kernel_resources(
        obj, ptxas, {"moe_down_q4k_bf16_mma_kernel": 10}
    ):
        conv, evict, order = map(
            int,
            re.search(
                r"Li2048ELi512ELi256ELb([01])E.*EvictE([01])E.*DownOrderE([0-3])E", name
            ).groups(),
        )
        row = {
            "mode": ("batch", "branch", "stage", "merge")[order],
            "tree_conv": conv,
            "evict": evict,
            "registers": fields["REG"],
            "shared": fields["SHARED"],
            "stack": fields["STACK"],
            "local": fields["LOCAL"],
            "local_ops": len(re.findall(r"\b(?:LDL|STL)\b", asm)),
            "bf16_hmma": len(re.findall(r"HMMA\.\S*BF16", asm)),
        }
        assert not any(int(row[k]) for k in ("stack", "local", "local_ops"))
        assert row["bf16_hmma"] > 0
        rows.append(row)
    write(DOC / "fork-coding-down.csv", rows)


def ncu(path, hc=False):
    metrics = {
        "dram__bytes_read.sum": "dram_read_bytes",
        "launch__registers_per_thread": "registers",
        "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy_pct",
        "sm__throughput.avg.pct_of_peak_sustained_elapsed": "sm_pct",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct",
        "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": "tensor_pct",
        "lts__t_sector_hit_rate.pct": "l2_hit_pct",
    }
    rows = {}
    with path.open(encoding="utf8") as f:
        for sample in csv.DictReader(line for line in f if line.startswith('"')):
            assert sample["CC"] == "8.9"
            kernel, params = re.search(
                r"::(s8tc_\w+_kernel)<([^>]+)>", sample["Kernel Name"]
            ).groups()
            fields = tuple(map(int, params.split(",")))
            if hc:
                if kernel == "s8tc_silu_q8_fused_kernel":
                    assert (
                        fields == (6, 0, 4, 0, 1) and sample["Grid Size"] == "(9, 8, 1)"
                    )
                    fmt, k = "q8_0", 8192
                else:
                    assert kernel == "s8tc_gated_mix_kernel" and fields == (9, 1, 0, 1)
                    assert sample["Grid Size"] == "(64, 1, 1)"
                    fmt, k = "q6_k", 256
            else:
                assert (
                    kernel == "s8tc_gemv_16r_sk_kernel"
                    and sample["Grid Size"] == "(1, 128, 1)"
                )
                kind, bt, warps, out, evict, single, blocks = fields
                assert (bt, warps, out, evict, single) == (1, 4, 0, 0, 0)
                fmt, k = {6: "q8_0", 8: "q5_k"}[kind], 32 * blocks
            row = rows.setdefault(sample["ID"], {"kernel": kernel, "fmt": fmt, "k": k})
            if key := metrics.get(sample["Metric Name"]):
                row[key] = float(sample["Metric Value"].replace(",", ""))
    assert len(rows) == (2 if hc else 4)
    assert all(set(metrics.values()) <= row.keys() for row in rows.values())
    return list(rows.values())


def commit_lengths(db, starts):
    # Each proposal commits one 20 KiB row of taps per token. Align by the
    # actual per-round lengths to tolerate a chunk in flight at the NVTX mark.
    commits = db.execute(
        """SELECT start, bytes/20480 FROM CUPTI_ACTIVITY_KIND_MEMCPY
           WHERE copyKind=8 AND bytes BETWEEN 20480 AND 163840 AND bytes%20480=0
           ORDER BY start"""
    )
    sizes = [0] * len(starts)
    for start, count in commits:
        i = bisect.bisect_right(starts, start) - 1
        if 0 <= i < len(starts) - 1:
            assert sizes[i] == 0
            sizes[i] = count
    return sizes


def matched_window(db, starts, *, sampled=False, anchor=None):
    sizes = commit_lengths(db, starts)
    if anchor is None:
        anchor = (
            [3, 2, 1, 5, 2, 2, 3, 2, 4, 6, 8, 8]
            if sampled
            else [4, 5, 2, 1, 2, 2, 5, 2, 2, 5, 3, 3]
        )
    (offset,) = [i for i in range(len(sizes)) if sizes[i : i + len(anchor)] == anchor]
    window = sizes[offset : offset + WINDOW]
    assert len(window) == WINDOW and min(window) > 0
    return offset, hashlib.sha256(bytes(window)).hexdigest()


def graph_periods(path, case, *, sampled=False, anchor=None):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        (mark,) = db.execute(
            "SELECT start FROM NVTX_EVENTS JOIN StringIds ON id=textId WHERE value='decode'"
        ).fetchone()
        graphs = list(
            db.execute(
                "SELECT start,end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE start>? ORDER BY start",
                (mark,),
            )
        )
        stages = [i for i, (a, b) in enumerate(graphs) if b - a > 3000000]
        stages = [i for i in stages if i > 0]
        offset, digest = matched_window(
            db, [graphs[i - 1][1] for i in stages], sampled=sampled, anchor=anchor
        )
        launches = list(
            db.execute(
                """SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
               JOIN StringIds s ON k.shortName=s.id WHERE k.start>? ORDER BY k.start""",
                (mark,),
            )
        )
        transfers = list(
            db.execute(
                "SELECT start,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>? AND copyKind IN (1,2) ORDER BY start",
                (mark,),
            )
        )
        periods = []
        for i, j in itertools.pairwise(stages[offset : offset + WINDOW + 1]):
            assert j == i + 3
            start = graphs[i - 1][1]
            a, b = graphs[i]
            end = graphs[j - 1][1]
            relevant = [k for k in launches if a <= k[0] < end]
            policy = "topk" if sampled else "greedy"
            assert relevant[0][2] == f"verify_accept_tree_{policy}_kernel"
            assert relevant[1][2] in {
                "compact_rows_u16_kernel",
                "commit_conv_all_layers_kernel",
            }
            uploads = [n for t, k, n in transfers if start <= t < a and k == 1]
            later = [n for t, k, n in transfers if a <= t < end and k == 1]
            assert all(n == 2048 for n in later), (case, later)
            downloads = [n for t, k, n in transfers if start <= t < end and k == 2]
            assert uploads == ([32] if case == "packed" else [16, 8]), (case, uploads)
            assert downloads == ([] if case in ("direct", "packed") else [8, 32]), (
                case,
                downloads,
            )
            periods.append(
                {
                    "h2d_calls": len(uploads),
                    "later_h2d_bytes": sum(later),
                    "d2h_calls": len(downloads),
                    "before_target_us": (a - start) / 1000,
                    "target_us": (b - a) / 1000,
                    "accept_us": (relevant[0][1] - relevant[0][0]) / 1000,
                    "after_accept_us": (relevant[1][0] - relevant[0][1]) / 1000,
                    "until_draft_graphs_us": (graphs[i + 1][0] - relevant[0][1]) / 1000,
                    "period_us": (end - start) / 1000,
                }
            )
        assert len(periods) == WINDOW
        return {
            "case": case,
            "rounds": len(periods),
            "commit_sha256": digest,
            "later_h2d_bytes_total": sum(s.pop("later_h2d_bytes") for s in periods),
            **{
                k: round(statistics.median(s[k] for s in periods), 2)
                for k in periods[0]
            },
        }
    finally:
        db.close()


def staging(folder, binary, revision, suffix):
    """Measure the same commit window with both projections partitioned."""
    shared = [
        "FIXED_EIGHT",
        "HC_EIGHT",
        "MOE_FREQUENCY",
        "MOE_BIAS=" + ",".join(map(str, read_bias(DOC / "fork-coding-costs.csv"))),
    ]
    rows = []
    pairs = {}
    for slots, mode in itertools.product((90, 161), ("split", "stage")):
        name = f"bias-{slots}-{mode}{suffix}"
        path = folder / f"fork-cd-ns-{name}.sqlite"
        if binary and not path.exists():
            if revision != STAGED:
                raise ValueError("Use the pinned staging revision")
            capture(
                folder,
                binary,
                revision,
                name,
                True,
                [*shared, "MOE_OVERLAP=" + mode],
                True,
                short=slots == 161,
            )
        if not path.is_file():
            raise FileNotFoundError(path)
        calls = kernels(path)
        marks = [i for i, k in enumerate(calls) if k.name == "selector_tree_kernel"]
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            offset, digest = matched_window(db, [calls[i].start for i in marks])
        finally:
            db.close()
        stats = []
        layer_times = []
        for i, j in itertools.pairwise(marks[offset : offset + WINDOW + 1]):
            seq = calls[i:j]
            remap = [k for k in seq if k.name == "remap_kernel"]
            fill = [k for k in seq if k.name == "fill_kernel"]
            up = [k for k in seq if k.name == "moe_up_q8_multi_cpasync_kernel"]
            down = [k for k in seq if k.name == "moe_down_q4k_bf16_mma_kernel"]
            stage = mode == "stage"
            assert len(remap) == 40 and len(up) == len(fill) == 80
            assert len(down) == 40 * (1 + stage)
            hidden = span = 0
            for layer, dispatch in enumerate(remap):
                gate, value = fill[2 * layer : 2 * layer + 2]
                hits, misses = up[2 * layer : 2 * layer + 2]
                last = down[(1 + stage) * (layer + 1) - 1]
                assert dispatch.end <= hits.start + SKEW_NS
                assert gate.end <= misses.start + SKEW_NS
                assert max(misses.end, value.end) <= last.start + SKEW_NS
                span += last.end - dispatch.start
                layer_times.append(
                    (
                        (gate.end - gate.start + value.end - value.start) / 1000,
                        (last.end - dispatch.start) / 1000,
                    )
                )
                if stage:
                    early = down[2 * layer]
                    assert early.stream == hits.stream == misses.stream
                    assert hits.start < early.start < misses.start
                    for transfer in (gate, value):
                        hidden += max(
                            0,
                            min(transfer.end, early.end)
                            - max(transfer.start, early.start),
                        )
            stats.append(
                {
                    "remap_to_down_us": span / 1000,
                    "fill_us": sum(k.end - k.start for k in fill) / 1000,
                    "staged_us": sum(k.end - k.start for k in down[::2] if stage)
                    / 1000,
                    "staged_and_fill_us": hidden / 1000,
                    "final_down_us": sum(
                        k.end - k.start for k in down[int(stage) :: 1 + stage]
                    )
                    / 1000,
                    "period_us": (calls[j].start - calls[i].start) / 1000,
                }
            )
        assert len(stats) == WINDOW
        pairs[slots, mode] = layer_times
        row = {
            "slots": slots,
            "case": mode,
            "rounds": WINDOW,
            "commit_sha256": digest,
            **{k: round(statistics.mean(s[k] for s in stats), 2) for k in stats[0]},
        }
        print(row, flush=True)
        rows.append(row)
    assert len({r["commit_sha256"] for r in rows}) == 1
    write(DOC / "fork-coding-staging.csv", rows)
    bands = []
    for slots in (90, 161):
        aligned = list(zip(pairs[slots, "split"], pairs[slots, "stage"], strict=True))
        assert len(aligned) == 40 * WINDOW
        for low, high in ((0, 20), (20, 95), (95, float("inf"))):
            sample = [(a, b) for a, b in aligned if low <= min(a[0], b[0]) < high]
            bands.append(
                {
                    "slots": slots,
                    "fill_min_us": low,
                    "fill_max_exclusive_us": high,
                    "layers": len(sample),
                    "split_median_us": round(
                        statistics.median(a[1] for a, _ in sample), 2
                    ),
                    "stage_median_us": round(
                        statistics.median(b[1] for _, b in sample), 2
                    ),
                    "median_saved_us": round(
                        statistics.median(a[1] - b[1] for a, b in sample), 2
                    ),
                    "mean_saved_us": round(
                        statistics.mean(a[1] - b[1] for a, b in sample), 3
                    ),
                }
            )
    write(DOC / "fork-coding-fill.csv", bands)


def node_overlap(seq, end):
    """Partition one round by simultaneous kernel intervals, counting wall time once."""
    events = []
    for i, call in enumerate(seq):
        assert seq[0].start <= call.start < call.end <= end + SKEW_NS
        events.extend(((call.start, 1, i), (min(end, call.end), -1, i)))
    last = seq[0].start
    active = set()
    wall, solo = Counter(), Counter()
    for at, delta, i in sorted(events):
        elapsed = at - last
        wall[min(2, len(active))] += elapsed
        if len(active) == 1:
            solo[seq[next(iter(active))].name] += elapsed
        if delta == 1:
            active.add(i)
        else:
            active.remove(i)
        last = at
    assert not active
    wall[0] += end - last
    assert sum(wall.values()) == end - seq[0].start and sum(solo.values()) == wall[1]
    return {
        "no_kernel_us": wall[0] / 1000,
        "single_kernel_us": wall[1] / 1000,
        "multi_kernel_us": wall[2] / 1000,
        "native_fused_calls": sum(
            k.name == "gemv_native_mma_fused_kernel" for k in seq
        ),
        "draft_int4_g32_calls": sum(k.name == "int4_g32_gemv_bf16_kernel" for k in seq),
        "draft_q4_head_calls": sum(k.name == "q4_topk_mma_kernel" for k in seq),
        "target_q6_head_calls": sum(
            k.name == "s8tc_q6k_topk_b8_8w_kernel" for k in seq
        ),
        "up_solo_us": solo["moe_up_q8_multi_cpasync_kernel"] / 1000,
        "down_solo_us": solo["moe_down_q4k_bf16_mma_kernel"] / 1000,
        "topk_solo_us": solo["s8tc_q6k_topk_b8_8w_kernel"] / 1000,
        "shared_gate_us": sum(
            k.end - k.start for k in seq if k.name == "s8tc_swiglu_q8_kernel"
        )
        / 1000,
        "shared_gate_solo_us": solo["s8tc_swiglu_q8_kernel"] / 1000,
    }


def measure(
    path,
    cap,
    overlap,
    split=False,
    steady=False,
    *,
    sampled=False,
    anchor=None,
    hc_warps=0,
):
    calls = kernels(path)
    marks = [i for i, c in enumerate(calls) if c.name == "selector_tree_kernel"]
    if steady:
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            offset, fingerprint = matched_window(
                db, [calls[i].start for i in marks], sampled=sampled, anchor=anchor
            )
        finally:
            db.close()
        marks = marks[offset : offset + WINDOW + 1]
    else:
        marks = marks[3:]
    for i, j in itertools.pairwise(marks):
        seq = calls[i:j]
        up = [k for k in seq if k.name == "moe_up_q8_multi_cpasync_kernel"]
        down = [k for k in seq if k.name == "moe_down_q4k_bf16_mma_kernel"]
        if len(up) != 40 * (1 + split) or len(down) != 40:
            continue
        fills = [k for k in seq if k.name == "fill_kernel"]
        remaps = [k for k in seq if k.name == "remap_kernel"]
        dense = [k for k in seq if k.name == "s8tc_gemv_16r_sk_kernel"]
        silu = [k for k in seq if k.name == "s8tc_silu_q8_fused_kernel"]
        mix = [k for k in seq if k.name == "s8tc_gated_mix_kernel"]
        assert len(fills) == 40 * (cap + overlap)
        assert len(remaps) == 40 * cap
        assert len(dense) == 120
        assert len(silu) == len(mix) == 81
        if hc_warps:
            assert Counter((k.x, k.y) for k in silu) == {(9, 8): 80, (8, 8): 1}
            assert all(f"(bool)0, (int){hc_warps}," in k.full for k in silu)
        fixed = sum(bool(re.search(r"\(int\)(?:16|64|128)>", k.full)) for k in dense)
        hc = sum("(bool)1>" in k.full for k in silu + mix)
        concurrent = 0
        for layer, reduce in enumerate(down):
            gate = up[layer * (1 + split) + split]
            if gate.stream == reduce.stream:
                assert gate.start < reduce.start and gate.end < reduce.end
            else:
                assert gate.end <= reduce.start + SKEW_NS
            if not cap:
                continue
            first = fills[layer * (1 + overlap)]
            assert first.end <= gate.start + SKEW_NS
            if split:
                hit = up[layer * 2]
                assert remaps[layer].end <= hit.start + SKEW_NS
                assert hit.end <= gate.start + SKEW_NS
                concurrent += max(
                    0, min(first.end, hit.end) - max(first.start, hit.start)
                )
            transfer = fills[layer * (1 + overlap) + overlap]
            assert transfer.end <= reduce.start + SKEW_NS
            common = min(gate.end, transfer.end) - max(gate.start, transfer.start)
            if common > SKEW_NS:
                assert overlap
                concurrent += common

        def duration(group):
            return sum(k.end - k.start for k in group) / 1000

        yield {
            **({"commit_sha256": fingerprint} if steady else {}),
            **({"hc_warps_per_tile": hc_warps} if hc_warps else {}),
            **(node_overlap(seq, calls[j].start) if anchor is not None else {}),
            **(
                {
                    "topk_us": duration(
                        k for k in seq if k.name == "s8tc_q6k_topk_b8_8w_kernel"
                    )
                }
                if sampled
                else {}
            ),
            "fixed_calls": fixed,
            "hc_calls": hc,
            "silu_us": duration(silu),
            "mix_us": duration(mix),
            "q5k_us": duration(k for k in dense if k.y == 768),
            "q8_us": duration(k for k in dense if k.y != 768),
            "remap_us": duration(remaps),
            "fill_us": duration(fills),
            "up_us": duration(up),
            "down_us": duration(down),
            "fill_and_up_us": concurrent / 1000,
            "period_us": (calls[j].start - calls[i].start) / 1000,
        }


def sampled_profiles(folder, builds, suffix, *, ordered_depth=None, profile=None):
    """Compare the same 90 top-k verification rounds, anchored on committed tokens."""
    nodes, graphs = [], []
    speed = ["FIXED_EIGHT", "HC_EIGHT", "TREE_IO=direct"]
    anchor = None
    expected = SAMPLE_TEXT
    depth = ordered_depth or 32
    if ordered_depth:
        from fork_coding import study

        letter, revision, grouped = profile.letter, profile.revision, profile.grouped
        sparse = "ORDERED_SPARSE=grouped" if grouped else "ORDERED_SPARSE"
        arithmetic = ["GDN_SINGLE_STAGE", sparse]
        if profile.hc_warps == 4:
            arithmetic.append("HC_FOUR_WARPS")
        cases = [
            (f"{letter}c{depth}", revision, arithmetic),
            (f"{letter}f{depth}", revision, arithmetic + speed),
        ]
        refs = [
            t
            for trial in study("fork-s89-")
            if trial["tag"] in profile.tags and trial["revision"] == revision
            for t in trial["rows"]
            if t["depth"] == depth
        ]
        assert len(refs) == 2
        (expected,) = {t["sha256"] for t in refs}
        (rounds,) = {t["rounds"] for t in refs}
    else:
        cases = [("up", UPSTREAM_FP8, []), ("top", SAMPLED_IO, speed)]
    for label, rev, options in cases:
        direct = "TREE_IO=direct" in options
        case = "direct" if direct else "resident"
        for graph in (False, True):
            name = label + ("g1" if graph else "1") + suffix
            tag = f"fork-ns89-{name}"
            path = folder / f"{tag}.sqlite"
            if builds and not path.exists():
                capture(
                    folder,
                    builds / rev / "seppia.exe",
                    rev,
                    name,
                    False,
                    options,
                    True,
                    graph=graph,
                    sampled=True,
                    depth=depth,
                    expected_text=expected,
                )
            record = collect(tag)
            verify(record)
            assert record["trace"] and record["revision"] == rev
            assert record["sampling"] == thinking_sampling(42)
            (row,) = record["rows"]
            assert row["sha256"] == expected and row["cached"] == depth * 1024 + 22
            assert record.get("tree_io") == ("direct" if direct else None)
            if ordered_depth:
                assert record["gdn_single_stage"]
                assert record["ordered_grouped" if grouped else "ordered_sparse"]
                assert record.get("hc_four_warps", False) == (profile.hc_warps == 4)
                assert row["rounds"] == rounds
                if anchor is None:
                    starts = [
                        c.start
                        for c in kernels(path)
                        if c.name == "selector_tree_kernel"
                    ]
                    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
                    try:
                        anchor = commit_lengths(db, starts)[8:20]
                    finally:
                        db.close()
                    assert len(anchor) == 12 and min(anchor) > 0
            identity = {
                "revision": rev,
                "exe_sha256": record["exe_sha256"],
                "text_sha256": expected,
            }
            if ordered_depth:
                identity["depth_k"] = depth
            if graph:
                graphs.append(
                    {
                        **identity,
                        **graph_periods(path, case, sampled=True, anchor=anchor),
                    }
                )
                continue
            rows = list(
                measure(
                    path,
                    False,
                    False,
                    steady=True,
                    sampled=True,
                    anchor=anchor,
                    hc_warps=profile.hc_warps if profile else 0,
                )
            )
            assert len(rows) == WINDOW
            (digest,) = {r.pop("commit_sha256") for r in rows}
            assert all(r["topk_us"] > 0 for r in rows)
            assert all(r["fixed_calls"] == (120 if direct else 0) for r in rows)
            assert all(r["hc_calls"] == (160 if direct else 0) for r in rows)
            if ordered_depth:
                assert all(
                    r["draft_int4_g32_calls"] == 15
                    and r["draft_q4_head_calls"] == r["target_q6_head_calls"] == 1
                    for r in rows
                )
            values = {
                k: round(statistics.mean(r[k] for r in rows), 2)
                for k in rows[0]
                if k not in ("remap_us", "fill_us", "fill_and_up_us")
            }
            if ordered_depth and not grouped:
                assert values.pop("native_fused_calls") == 0
            nodes.append(
                {
                    **identity,
                    "case": case,
                    "rounds": WINDOW,
                    "commit_sha256": digest,
                    **values,
                }
            )
    assert len({r["commit_sha256"] for r in nodes + graphs}) == 1
    assert all(
        a["exe_sha256"] == b["exe_sha256"] for a, b in zip(nodes, graphs, strict=True)
    )
    if ordered_depth:
        assert len({r["exe_sha256"] for r in nodes}) == 1
    return nodes, graphs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--build", type=Path)
    p.add_argument("--ptxas", type=Path)
    p.add_argument("--cache-object", type=Path)
    p.add_argument("--cache-ptxas", type=Path)
    p.add_argument("--down-ptxas", type=Path)
    p.add_argument("--ncu", type=Path)
    p.add_argument("--ncu-hc", type=Path)
    p.add_argument("--capture", type=Path, help="Ordinary fork executable")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--sampled", action="store_true", help="Parse seed-42 graph and node captures"
    )
    for name, profile in PROFILES.items():
        modes.add_argument(
            "--" + name,
            action="store_const",
            const=profile,
            dest="profile",
            help=f"Compare decode switches on {profile.revision[:7]} at 32K and 64K",
        )
    p.add_argument(
        "--sampled-builds",
        type=Path,
        help="Capture missing --sampled traces from <commit>/seppia.exe",
    )
    p.add_argument(
        "--cache-report",
        action="store_true",
        help="Use a separate --cache-report replay build with --capture",
    )
    p.add_argument(
        "--staging",
        action="store_true",
        help="Trace split vs staged down projections at both slot counts",
    )
    p.add_argument(
        "--prefill",
        action="store_true",
        help="Trace staged expert transfers before decode",
    )
    p.add_argument("--revision", help="Full fork commit for --capture")
    p.add_argument("--suffix", default="", help="Use unique tags when recapturing")
    p.add_argument(
        "--steady",
        action="store_true",
        help="Start at chunk 448 and measure after chunk 700",
    )
    p.add_argument(
        "--graph",
        action="store_true",
        help="Trace graph boundaries instead of the individual nodes",
    )
    args = p.parse_args()
    if args.profile or args.sampled or args.sampled_builds:
        if (
            not args.folder
            or args.capture
            or args.staging
            or args.cache_report
            or args.prefill
        ):
            p.error("Supply a separate trace folder for --sampled")
        if args.profile:
            measurements = [
                sampled_profiles(
                    args.folder,
                    args.sampled_builds,
                    args.suffix,
                    ordered_depth=depth,
                    profile=args.profile,
                )
                for depth in (32, 64)
            ]
            prefix = "fork-4080-" + args.profile.report
        else:
            measurements = [
                sampled_profiles(args.folder, args.sampled_builds, args.suffix)
            ]
            prefix = "fork-4080"
        for field, rows in zip(
            ("nodes", "graphs"), zip(*measurements, strict=True), strict=True
        ):
            write(
                DOC / f"{prefix}-{field}.csv", list(itertools.chain.from_iterable(rows))
            )
        return
    if bool(args.ncu) != bool(args.ncu_hc):
        p.error("Supply both --ncu and --ncu-hc")
    if args.ncu:
        write(METRICS, ncu(args.ncu) + ncu(args.ncu_hc, hc=True))
    if args.build:
        if not args.ptxas:
            p.error("--build needs --ptxas")
        cache = args.cache_object
        if cache is None:
            (cache,) = (args.build / "CMakeFiles").rglob("*/moe/cache.cu.obj")
        audit(args.build, args.ptxas, cache, args.cache_ptxas or args.ptxas)
        if args.down_ptxas:
            audit_down(args.build, args.down_ptxas)
    if not args.folder:
        if (
            args.capture
            or args.cache_report
            or args.staging
            or args.prefill
            or not (args.build or args.ncu)
        ):
            p.error("Supply a trace folder or --build")
        return
    if args.capture and not args.revision:
        p.error("--capture needs --revision")
    if args.prefill:
        if args.cache_report or args.staging or args.steady or args.graph:
            p.error("Prefill requires its own node traces")
        profile_prefill(args.folder, args.capture, args.revision, args.suffix)
        return
    if args.cache_report:
        if args.steady or args.graph or args.staging:
            p.error("Read cache counters separately from Nsight traces")
        cache_counters(args.folder, args.capture, args.revision or STAGED, args.suffix)
        return
    if args.staging:
        if args.graph:
            p.error("Staging requires node traces")
        staging(args.folder, args.capture, args.revision, args.suffix)
        return
    if args.graph and not args.steady:
        p.error("--graph requires --steady")
    out = []
    cases = [
        ("resident", False, []),
        ("fixed", False, ["FIXED_EIGHT"]),
        ("lru", True, []),
        ("frequency", True, ["MOE_FREQUENCY"]),
        ("overlap", True, ["MOE_FREQUENCY", "MOE_OVERLAP"]),
        ("split", True, ["MOE_FREQUENCY", "MOE_OVERLAP=split"]),
    ]
    if args.steady:
        cases.insert(2, ("hc", False, ["FIXED_EIGHT", "HC_EIGHT"]))
    if args.graph:
        cases = [c for c in cases if c[0] in ("resident", "split")]
        cases[1:1] = [(opt, False, ["TREE_IO=" + opt]) for opt in ("direct", "packed")]
    for case, cap, options in cases:
        name = (
            case
            + ("-steady" if args.steady else "")
            + ("-graph" if args.graph else "")
            + args.suffix
        )
        path = args.folder / f"fork-cd-ns-{name}.sqlite"
        if args.capture and not path.exists():
            capture(
                args.folder,
                args.capture,
                args.revision,
                name,
                cap,
                options,
                args.steady,
                graph=args.graph,
            )
        if args.graph:
            row = graph_periods(path, case)
            print(row, flush=True)
            out.append(row)
            continue
        samples = list(
            measure(
                path, cap, case in ("overlap", "split"), case == "split", args.steady
            )
        )
        assert len(samples) >= 10, case
        row = {"case": case, "rounds": len(samples)}
        if args.steady:
            assert len(samples) == WINDOW, case
            (row["commit_sha256"],) = {s.pop("commit_sha256") for s in samples}
            assert not out or row["commit_sha256"] == out[0]["commit_sha256"]
            assert all(
                s["hc_calls"] == (160 if "HC_EIGHT" in options else 0) for s in samples
            )
            assert all(
                s["fixed_calls"] == (120 if "FIXED_EIGHT" in options else 0)
                for s in samples
            )
        assert all(
            bool(s["fixed_calls"]) == ("FIXED_EIGHT" in options) for s in samples
        )
        for k in samples[0]:
            row[k] = round(statistics.mean(s[k] for s in samples), 2)
        print(row, flush=True)
        out.append(row)
    if args.graph:
        assert len({r["commit_sha256"] for r in out}) == 1
        write(DOC / "fork-coding-graphs.csv", out)
    else:
        write(DOC / "fork-coding-steady.csv" if args.steady else OUTPUT, out)


if __name__ == "__main__":
    main()
