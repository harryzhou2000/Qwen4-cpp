"""Measure normal GPU work on the saved branch-order continuation."""

import argparse
import csv
import hashlib
import json
import os
import re
import struct
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from build_branch import GDN_CASES, MIX_CASES, PANEL_CASES, PREFAULT, SPLITS
from coding_bench import inputs, run, stream
from hybrid_bench import KEYS, metrics
from hybrid_copies import CopyStats
from hybrid_cross import ROOT
from prefill_bench import CTX, WORK
from prefill_bench import setup as q_setup
from profile_32k_export import DEST, write
from replay_django import WIDE, benchmark, original
from seppia_decode import check, setup

DRAFT_TRIALS = {"ready4": "int4", "ready16": "bf16"}


def reference():
    with (DEST / "hybrid-cross.csv").open(encoding="utf8") as f:
        (ref,) = [
            r
            for r in csv.DictReader(f)
            if r["tag"] == "capture" and r["source"] == "path"
        ]
    assert ref["text_sha256"] == original("path")
    return ref


def trial(case, tag, repeats, data):
    sep = case != "hybrid"
    worker = "ready" if case in DRAFT_TRIALS else case
    draft = DRAFT_TRIALS.get(case, "int8")
    profile = ("seppia" if sep else "qwen4_fast") + "-dflash2-7"
    folder = ROOT / f"{tag}-{case}_{profile}"
    ref = reference()
    if data is not None and tag != "capture":
        ids = list(map(int, (ROOT / "path.ids").read_text().split()))
        assert (
            hashlib.sha256(struct.pack("<4096i", *ids)).hexdigest() == ref["ids_sha256"]
        )
        warm = (
            patch.dict(os.environ, SEPPIA_PLE_PREFAULT="1")
            if worker in PREFAULT
            else nullcontext()
        )
        with warm:
            benchmark(
                case,
                tag,
                ["path"] * repeats,
                data,
                ROOT,
                seppia_variant=sep,
                seppia_binary=worker,
                seppia_draft=draft,
                check_copies=tag == "bmrepeat",
            )
    elif tag == "capture":
        if data is not None:
            benchmark("path", tag, ["path"], data, ROOT, seppia_variant=True)
        ids = list(map(int, (ROOT / "path.ids").read_text().split()))
        assert (
            hashlib.sha256(struct.pack("<4096i", *ids)).hexdigest() == ref["ids_sha256"]
        )
    rows = json.loads((folder / "rows.json").read_bytes())
    phase = tag.startswith(("bmphase", "bmtracephase"))
    if phase or worker in PREFAULT:
        log = (folder / "server.log").read_text(errors="replace")
    if sep and (phase or worker in PREFAULT):
        assert f"ring=2048, format={draft}," in log
        assert "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
        assert "spec_graph=ON" in log
    if worker in PREFAULT:
        assert "[ple-ready] 11520258048 11520258048 " in log
        if worker in GDN_CASES:
            assert "[gdn-packed] 30 519045120" in log
        if worker in SPLITS:
            assert "[q8-tiles] 40 356515840" in log
        if worker in PANEL_CASES:
            assert "[hc-packed] 80 189480960" in log
        if worker in MIX_CASES:
            assert "[mix-packed] 80 179568640" in log
    if phase:
        cmd = json.loads((folder / "settings.json").read_bytes())
        assert "RTX 4080" in log and "sm_89" in log
        assert cmd[cmd.index("--ctx" if sep else "--max-seq") + 1] == str(CTX)
    if phase and sep:
        assert cmd[0].endswith(f"{worker}-replay.exe")
        assert cmd[cmd.index("--quant") + 1] == f"dense=bf16,kv=fp8,draft={draft}"
        assert cmd[cmd.index("--draft-tokens") + 1] == "7"
        assert cmd[cmd.index("--drafter") + 1] == "dflash2"
        assert "UD-IQ4_XS-00001-of-00002.gguf" in cmd[2]
    elif phase:
        assert cmd[cmd.index("--mode") + 1] == "hybrid"
        assert cmd[cmd.index("--track") + 1] == "ud_iq4_xs"
        assert cmd[cmd.index("--kv") + 1] == "int8"
        assert "q-replay.exe" in cmd[cmd.index("--engine-cmd") + 1]
        assert all(
            key in log for key in ("10240/10240", "INT8 KV", "Lattice-DDTree ON")
        )
    assert len(rows) == repeats
    for r in rows:
        for key in ("source", "tokens", "text_sha256", "ids_sha256", "prompt"):
            assert str(r[key]) == ref[key]
        assert r["cached"] == (32790 if sep else 32768)
        assert r["engine"] == case and r["tag"] == tag
    return rows


def live(case, tag, data, *, prefault=False):
    sep = case != "hybrid"
    profile = ("seppia" if sep else "qwen4_fast") + "-dflash2-7"
    config = SimpleNamespace(root=WORK, tag=tag + "-" + case, ctx=CTX, stage="main")
    folder = WORK / f"{config.tag}_{profile}"
    path = folder / "natural.json"

    def request(base, model, out):
        prefix = [{"role": "user", "content": data["32"]}]
        prime = stream(base, model, prefix, 1, True)
        assert prime["prompt"] == 32790
        prompt = [
            *prefix,
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": data["swe"]},
        ]
        digest = CopyStats()
        opts = {} if sep else {"qwen4_mode": "hybrid"}
        r = stream(base, model, prompt, 4096, True, output_hash=digest, **opts)
        assert r["finish"] == "length"
        summary = dict(
            tag=tag,
            engine=case,
            ple_override=os.getenv("SEPPIA_PLE_PREFAULT", "") if sep else "",
            prompt=r["prompt"],
            cached=r["cached"],
            tokens=r["tokens"],
            prime_s=round(prime["elapsed"], 4),
            ttft_ms=round(1000 * r["ttft"], 3),
            tps=round(r["tps"], 3),
            reasoning_chunks=r["rchunks"],
            answer_chunks=r["chunks"],
            text_sha256=digest.hexdigest(),
            **digest.summarize(prompt),
        )
        path.write_text(json.dumps(summary), encoding="utf8")

    if data is not None and not path.exists():
        warm = (
            patch.dict(os.environ, SEPPIA_PLE_PREFAULT="1")
            if case in PREFAULT or (sep and prefault)
            else nullcontext()
        )
        with warm:
            run(
                config,
                profile,
                data,
                callback=request,
                configure=setup(case + "-int8") if sep else q_setup(WIDE),
            )
    row = json.loads(path.read_bytes())
    assert (row["prompt"], row["cached"], row["tokens"]) == (
        40995,
        32790 if sep else 32768,
        4096,
    )
    assert (row["engine"], row["tag"]) == (case, tag)
    # The first two switch tests predate override logging. They explicitly
    # set the same variable and recorded completed reads in the startup log.
    row.setdefault("ple_override", "1" if case == "ready" else "")
    if sep and prefault:
        assert row["ple_override"] == "1"
    log = (
        check(folder, case + "-int8")
        if sep
        else (folder / "server.log").read_text(errors="replace")
    )
    assert "replay.exe" not in log
    ready = re.findall(r"\[ple-ready\] (\d+) (\d+) ([\d.]+)", log)
    if case in PREFAULT:
        assert ready and ready[-1][0] == ready[-1][1]
    if case in GDN_CASES:
        assert "[gdn-packed] 30 519045120" in log
    if case in PANEL_CASES:
        assert "[hc-packed] 80 189480960" in log
    row["ple_prefault_bytes"] = ready[-1][0] if ready else ""
    row["ple_prefault_ms"] = ready[-1][2] if ready else ""
    launch = re.findall(r"ready in ([\d.]+) s", log)
    row["engine_ready_s"] = launch[-1] if launch else ""
    if not sep:
        assert all(
            x in log
            for x in (
                "INT8 KV",
                "10240/10240",
                "Lattice-DDTree ON",
                "qwen4_fast_iq_wide.exe",
            )
        )
    row["peak_mib"] = max(
        int(s.split(",")[1])
        for s in (folder / "gpu.csv").read_text().splitlines()
        if s.strip()
    )
    row.update(metrics(folder)[0] if sep else dict.fromkeys((*KEYS, "direct"), ""))
    print(
        tag,
        case,
        row["ttft_ms"],
        row["tps"],
        row["longest_nonoverlap"],
        row["text_sha256"][:12],
        flush=True,
    )
    return row


def export(phase=False):
    for root, file, dest in (
        (ROOT, "rows.json", "matched"),
        (WORK, "natural.json", "live"),
    ):
        records = []
        for path in sorted(root.glob(f"bm*-*_*-dflash2-7/{file}")):
            tag, case = path.parent.name.split("_")[0].split("-")
            if tag.startswith("bmtrace") or tag == "bmrepeat":
                continue
            if tag.startswith("bmphase") != phase:
                continue
            if file == "natural.json":
                records.append(live(case, tag, None))
                continue
            rows = trial(case, tag, len(json.loads(path.read_bytes())), None)
            counts = (
                metrics(path.parent)
                if case != "hybrid"
                else [dict.fromkeys((*KEYS, "direct"), "")] * len(rows)
            )
            for row, info in zip(rows, counts, strict=True):
                if case != "hybrid":
                    assert int(info["wide"]) == row["lookup_rounds"]
                records.append({**row, **info})
        if records:
            name = "phase" if phase else "match"
            write(f"branch-{name}-{dest}.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("cases", nargs="*")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--live", action="store_true")
    p.add_argument(
        "--prefault",
        action="store_true",
        help="Force the CPU page reader in live Seppia controls",
    )
    p.add_argument(
        "--pair",
        action="store_true",
        help="Fresh processes in forward and reverse order",
    )
    p.add_argument("--he", action="store_true")
    p.add_argument("--export-only", action="store_true")
    args = p.parse_args()
    if args.prefault and not args.live:
        p.error("--prefault requires --live")
    if not args.tag.isalnum() or not all(c.isalnum() for c in args.cases):
        p.error("Use alphanumeric tags and workers")
    if args.tag in ("export", "exportphase"):
        export(args.tag == "exportphase")
    elif args.tag == "repeat":
        write(
            "branch-match-copies.csv",
            trial("compact", "bmrepeat", 1, None if args.export_only else inputs()),
        )
    elif args.tag == "capture":
        ROOT.mkdir(exist_ok=True, parents=True)
        trial("path", "capture", 1, None if args.export_only else inputs())
    elif args.he and args.cases:
        from seppia_decode import accuracy, controls, tasks

        problems = tasks()
        if not args.export_only:
            controls(problems)
        write(
            "branch-phase-he.csv"
            if args.tag.startswith("phase")
            else "branch-match-he.csv",
            [
                r
                for case in args.cases
                for r in accuracy(case + "-int8", problems, args.export_only)
            ],
        )
    else:
        if (
            not args.cases
            or len(args.cases) != len(set(args.cases))
            or args.repeats < 1
            or (args.live and args.repeats != 1)
            or args.tag.startswith("trace")
        ):
            p.error("Choose distinct workers and a valid trial count and tag")
        data = None if args.export_only else inputs()
        orders = (
            (("a", args.cases), ("b", args.cases[::-1]))
            if args.pair
            else (("", args.cases),)
        )
        for suffix, order in orders:
            for name in order:
                tag = "bm" + args.tag + suffix
                if args.live:
                    live(name, tag, data, prefault=args.prefault)
                else:
                    trial(name, tag, args.repeats, data)
