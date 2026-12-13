"""Paired, cached Django replays for the experimental qwen4_fast worker."""

import argparse
import hashlib
import json
import re
import time
from contextlib import nullcontext
from types import SimpleNamespace

from coding_bench import ROOT, inputs, run, stream

WORK = ROOT / ".runtime/prefill"
CTX = 536576
COMBINED = ("256-5-0-2048-1-3-mix4-fp8", "256-5-0-2048-1-3-mix8-fp8")
LAUNCHERS = {
    "256-5-0-2048-1": "wide",
    "256-5-0-2048-1-3": "wide",
    "256-5-0-2048-1-fp8": "fp8",
    "256-5-0-2048-1-3-fp8": "fp8",
    "256-5-0-2048-1-ldsm": "ldsm",
    **dict.fromkeys(COMBINED, "mixed"),
}


def controls(case):
    if case == "reference":
        return -1, 0, None, 2048, 0, 0
    base = (
        case.removesuffix("-recurrent")
        .removesuffix("-resident")
        .removesuffix("-fp8")
        .removesuffix("-mix4")
        .removesuffix("-mix8")
        .removesuffix("-ldsm")
    )
    batch, moe, *options = map(int, base.split("-"))
    defaults = [None, 2048, 0, 0]
    if len(options) > len(defaults):
        raise ValueError(case)
    return (batch, moe, *options, *defaults[len(options) :])


def setup(case, *, launcher=False):
    batch, moe, decode, rows, packed, bf16 = controls(case)

    def configure(cmd, out):
        if (out / "results.json").exists():
            raise FileExistsError(f"Use a fresh --tag for {out}")
        ctx = cmd[cmd.index("--max-seq") + 1]
        if launcher:
            if case not in LAUNCHERS:
                raise ValueError(f"No PowerShell profile for {case}")
            port = cmd[cmd.index("--port") + 1]
            mode = cmd[cmd.index("--mode") + 1]
            cmd[:] = [
                "powershell.exe",
                "-NoProfile",
                "-File",
                "scripts/serve.ps1",
                "qwen4_fast",
                "-QwenBuild",
                LAUNCHERS[case],
                "-Method",
                mode,
                "-Context",
                ctx,
                "-Port",
                port,
            ]
            if bf16 == 3:
                cmd.append("-Bf16Gdn")
            if case == COMBINED[1]:
                cmd.append("-Q8Draft")
            return
        if decode is not None:
            cmd[cmd.index(".runtime/qwen4_cache/tools/serve.py")] = (
                "scripts/serve_tuned.py"
            )
        exe = "qwen4_fast_iq_tuned.exe"
        if bf16 > 1 or (decode is not None and decode & 8):
            exe = "qwen4_fast_iq_control.exe"
        if moe in (5, 6):
            exe = "qwen4_fast_iq_wide.exe"
        flags = f"--pf-rows {rows} --pf-queries {batch} --pf-moe {moe}"
        if decode is not None:
            flags += f" --decode-opt {decode} --pf-kv {packed} --pf-bf16 {bf16}"
        if batch == -1:
            exe, flags = "qwen4_fast_iq_pf2048.exe", ""
        if case.endswith("-recurrent"):
            if moe != 5:
                raise ValueError("Recurrent controls use the wide IQ4 profile")
            exe = "qwen4_fast_iq_recurrent.exe"
        if case.endswith("-resident"):
            if case != "256-5-0-2048-1-resident":
                raise ValueError("Resident controls use the wide FP16 profile")
            exe = "qwen4_fast_iq_resident.exe"
        if case.endswith("-fp8"):
            if case not in ("256-5-0-2048-1-fp8", "256-5-0-2048-1-3-fp8", *COMBINED):
                raise ValueError("Unknown experimental E4M3 profile")
            exe = "qwen4_fast_iq_fp8.exe"
        binary = f".runtime/qwen4_cache/{exe}"
        draft = "models/iq3_xxs/dflash2_q4.q4iq"
        if case in COMBINED:
            binary = ".runtime/prefill/attention/mixed.exe"
            if case == COMBINED[1]:
                draft = ".runtime/prefill/attention/dflash2_q8.q4iq"
        if case.endswith("-ldsm"):
            if case != "256-5-0-2048-1-ldsm":
                raise ValueError("LDSM uses wide IQ4 prefill")
            binary = ".runtime/prefill/attention/attention1.exe"
        worker = (
            f"{binary} --model models/ud_iq4_xs/qwen4_ud_iq4xs.q4iq "
            "--ple-gguf models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf "
            f"--dflash {draft} --max-seq {ctx} "
            f"--kv int8 --serve-stdin --allow-sampling {flags}"
        )
        cmd.extend(["--engine-cmd", worker])

    return configure


def benchmark(data, args, case):
    seppia = case in ("seppia", "seppia-curve")
    if not seppia:
        batch, moe, decode, rows, packed, bf16 = controls(case)
    tag = f"{args.tag}-{args.depth}-{case}"
    config = SimpleNamespace(root=WORK, tag=tag, ctx=CTX, stage="main")
    if args.trace:
        import nvtx

    def replay(base, model, out):
        prefix = [{"role": "user", "content": data[str(args.depth)]}]
        messages = prefix + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": data["swe"]},
        ]
        trials = []
        for i in range(1 if args.trace else args.repeats):
            # Re-enter the prefix so the longer checkpoint is invalidated.
            prime = stream(base, model, prefix, 1, True)
            n = 128 if args.trace or i else args.tokens
            digest = hashlib.sha256()
            with nvtx.annotate("capture32") if args.trace else nullcontext():
                if args.trace:
                    time.sleep(1)
                    nvtx.mark("request32")
                row = stream(
                    base,
                    model,
                    messages,
                    n,
                    True,
                    on_first=(lambda: nvtx.mark("first32")) if args.trace else None,
                    output_hash=digest,
                )
                if args.trace:
                    nvtx.mark("end32")
                    time.sleep(1)
            assert row["cached"] == args.depth * 1024 + (22 if seppia else 0)
            assert row["prompt"] == args.depth * 1024 + 8227
            assert row["tokens"] == n and row["finish"] == "length", row
            row.update(sha256=digest.hexdigest(), prime=prime)
            trials.append(row)
            print(
                tag,
                i,
                row["cached"],
                n,
                round(row["ttft"], 4),
                round(row["tps"], 1),
                digest.hexdigest()[:12],
                flush=True,
            )
        log = (out / "server.log").read_text(errors="replace")
        if seppia:
            assert "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
            assert "ring=2048, format=int8," in log
            records = re.findall(
                r"reused=(\d+) prefilled=8205 generated=(\d+) accept=([\d.]+)/rnd prefill=([\d.]+)s",
                log,
            )
            assert len(records) == len(trials), records
            for trial, (reused, tokens, accepted, seconds) in zip(trials, records):
                assert int(reused) == trial["cached"] and int(tokens) == trial["tokens"]
                trial["timings"] = {
                    "prefill_tokens_per_second": 8205 / float(seconds),
                    "spec_avg_accept": round(float(accepted) + 1, 2),
                }
            (out / "results.json").write_text(json.dumps(trials), encoding="utf8")
            return
        for text in ("10240/10240", "Lattice-DDTree ON", f"pf_chunk={rows}", "INT8 KV"):
            assert text in log, text
        assert ("qwen4_fast_iq_recurrent.exe" in log) == case.endswith("-recurrent")
        assert ("Resident FP16 projections:" in log) == case.endswith("-resident")
        assert ("Resident E4M3 projections:" in log) == case.endswith("-fp8")
        assert ("attention1.exe" in log) == case.endswith("-ldsm")
        assert ("mixed.exe" in log) == (case in COMBINED)
        assert ("dflash2_q8.q4iq" in log) == (case == COMBINED[1])
        if batch >= 0:
            assert f"Prefill settings: rows={rows} queries={batch} moe={moe}" in log
        if decode is not None:
            assert (
                f"Decode controls: {decode}" in log
                and "[token-cache] enabled=True" in log
            )
            assert (
                f"Packed KV conversion: {packed}" in log
                and f"BF16 prefill: {bf16}" in log
            )
            hits = list(map(int, re.findall(r"token-cache\] reused=(\d+)", log)))
            assert max(hits) >= args.depth * 1024
        (out / "results.json").write_text(json.dumps(trials), encoding="utf8")

    if seppia:
        if case == "seppia-curve" and not args.launcher:
            raise ValueError("Use --launcher to test the Seppia curve profile")

        def launch(cmd, out):
            if (out / "results.json").exists():
                raise FileExistsError(out)
            port = cmd[cmd.index("--port") + 1]
            cmd[:] = [
                "powershell.exe",
                "-NoProfile",
                "-File",
                "scripts/serve.ps1",
                "seppia",
                "-SeppiaBuild",
                "curve" if case == "seppia-curve" else "release",
                "-Method",
                "dflash2",
                "-Context",
                str(CTX),
                "-Port",
                port,
            ]

        run(
            config,
            "seppia-dflash2-7",
            data,
            callback=replay,
            configure=launch if args.launcher else None,
        )
    else:
        run(
            config,
            "qwen4_fast-hybrid-7" if args.hybrid else "qwen4_fast-dflash2-7",
            data,
            callback=replay,
            configure=setup(case, launcher=args.launcher),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "cases",
        nargs="+",
        help="reference, seppia, or queries-expert[-decode[-rows[-packed_kv[-precision]]]][-recurrent|-resident]",
    )
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument(
        "--launcher",
        action="store_true",
        help="Exercise the PowerShell serving profile",
    )
    opts = parser.parse_args()
    WORK.mkdir(exist_ok=True)
    data = inputs()
    for case in opts.cases:
        benchmark(data, opts, case)
