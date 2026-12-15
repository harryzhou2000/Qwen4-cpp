"""Run one upstream Seppia offload comparison on GPU 0 from the benchmark root."""

import argparse
import csv
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from coding_bench import ROOT, run
from fork_bench import PROFILE, configure, gate, live
from fork_results import TAPES, thinking_sampling, verified_inputs
from hybrid_cross import ROOT as RESPONSES
from main_replay import OFFLOAD_CURRENT, offload_pair
from replay_django import ACTION, benchmark

BUDGETS = {32: None, 16: 14848, 12: 10752, 8: 6656}
OFFLOAD = "SEPPIA_QWEN4_OFFLOAD"
WEIGHT = "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DATA = Path.home() / ".cache/llm-serving-bench-qwen4-pr-v3.3"
DATA_SHA = {
    "short": "b644ea4273eadc3658f851819f7373faa0e3a72df64a55daf273ce186abf412d",
    "code": "981f98d8cf35b9716b3e163887d0f96f3aeda7812425b62b5f202a82c8467b73",
    "agent": "cff74597ec702f245cbb09b4e98b3a6754a5a6731f712f1fafbac5b07f164360",
    "long": "f94127c127fc07db0b63a84e8ba312cbe02c62577804f0193d286c2edf79859b",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_data():
    DATA.mkdir(exist_ok=True, parents=True)
    for name, digest in DATA_SHA.items():
        path = DATA / (name + ".jsonl")
        if not path.is_file():
            url = "https://huggingface.co/datasets/Francesco/llm-serving-bench/resolve/v3.3/"
            with urllib.request.urlopen(url + path.name, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected dataset contents for {name}")
            path.write_bytes(data)
        if sha(path) != digest:
            raise ValueError(f"Incorrect dataset file {path}")


def public(a, target):
    cfg = SimpleNamespace(
        root=target.parent, stage="main", ctx=131072, tag=a.tag, sample_ms=100
    )

    def configure(cmd, out):
        cmd[0] = str(a.exe)
        cmd[cmd.index("--quant") + 1] = "kv=seal2"
        start = cmd.index("--draft-tokens")
        del cmd[start : start + 2]
        if a.budget:
            cmd[cmd.index("--vram-budget") + 1] = f"{a.budget}mb"
        cmd.append("--no-vision")
        (out / "settings.json").write_text(json.dumps(cmd), encoding="utf8")

    def measure(url, model, out):
        driver = a.source / "benchmark/bench.py"
        windows = {32: "32K", 16: "4K,8K,16K,32K", 12: "32K", 8: "4K,8K"}
        args = [
            sys.executable,
            "-u",
            str(driver),
            "--url",
            url,
            "--cache",
            str(DATA),
            "--windows",
            windows[a.cap],
            "--repeat",
            "3",
            "--temperature",
            "0",
            "--label",
            a.tag,
            "--limit",
            str(a.limit),
            "--out",
            str(out / "public.json"),
        ]
        subprocess.run(args, check=True)
        return json.loads((out / "public.json").read_bytes())

    result = run(cfg, PROFILE, {}, callback=measure, configure=configure)
    assert all(isinstance(v, dict) and v["runs"] == 3 for v in result["long"].values())
    return target, result


def validate(a, target):
    target.mkdir(exist_ok=False)
    code = [
        json.loads(x)["prompt"] for x in (DATA / "code.jsonl").read_bytes().splitlines()
    ]
    prompts = [
        {"name": "code", "prompt": code[0]},
        {"name": "long", "prompt": "\n".join(code)},
        {"name": "followup", "prompt": code[-1]},
    ]
    file = target / "prompts.json"
    file.write_text(json.dumps(prompts), encoding="utf8")
    cmd = [
        str(a.exe),
        "validate",
        WEIGHT,
        "--embed-host",
        "--no-vision",
        "--quant",
        "dense=bf16,kv=fp8,draft=int8",
        "--ctx",
        "8192",
        "--vram-budget",
        f"{a.budget}mb" if a.budget else "auto",
    ]
    logits = a.out / f"reference-{a.cap}.bin"
    if a.arm == "main" and not a.compare:
        if logits.exists():
            raise FileExistsError(logits)
        cmd += [
            "--record-logits",
            str(logits),
            "--prompts",
            str(file),
            "--decode-steps",
            "16",
        ]
    else:
        cmd += [
            "--compare-logits",
            str(logits),
            "--json",
            str(target / "compare.json"),
        ]
    (target / "settings.json").write_text(json.dumps(cmd), encoding="utf8")
    with (
        (target / "server.log").open("wb") as log,
        (target / "gpu.csv").open("w") as gpu,
    ):
        mon = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=timestamp,memory.used,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=gpu,
        )
        try:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            mon.terminate()
            mon.wait()
    return target, {"reference": sha(logits), "prompts": sha(file)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "source", type=Path, help="Path to the unmodified engine checkout for this arm"
    )
    p.add_argument("out", type=Path)
    p.add_argument(
        "arm", choices=("main", "off", "prefill", "overlap", "frequency", "adaptive")
    )
    p.add_argument(
        "test", choices=("public", "validate", "he", "replay32", "replay64", "live")
    )
    p.add_argument("cap", type=int, choices=BUDGETS)
    p.add_argument("block", type=int)
    p.add_argument("--exe", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--planner", type=int)
    p.add_argument(
        "--pin-mib",
        type=int,
        help="Bound total pinned host memory, identically in both arms",
    )
    p.add_argument("--ple", choices=("mmap", "ram"), default="mmap")
    p.add_argument("--compare", action="store_true", help="Self-compare main logits")
    p.add_argument(
        "--he-prime",
        action="store_true",
        help="Before HumanEval, send a separate public code prompt for cache calibration",
    )
    p.add_argument(
        "--he-generate-only",
        action="store_true",
        help="Save HumanEval responses, then rerun without this flag to grade in Docker",
    )
    p.add_argument(
        "--local-tape",
        choices=("record", "replay"),
        help="Use a new local Django continuation, separate from the archived study",
    )
    a = p.parse_args()
    if (a.he_prime or a.he_generate_only) and a.test != "he":
        p.error("HumanEval options require the he test")
    if a.limit < 0:
        p.error("--limit must be non-negative")
    a.source = a.source.resolve()
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    a.exe = (a.exe or a.source / "build/sm89/seppia.exe").resolve(strict=True)
    replay = a.test.startswith("replay")
    if replay != ("replay" in a.exe.stem.lower()):
        p.error("Supply a dedicated replay binary for matched continuations only")
    if a.local_tape:
        if not replay or (a.local_tape == "record" and a.arm != "main"):
            p.error("Record on main, then replay the same depth on either build")
        a.out = a.out / "local"
        a.out.mkdir(exist_ok=True)
    rev = subprocess.check_output(
        ["git", "-C", a.source, "rev-parse", "HEAD"], text=True
    ).strip()
    try:
        current = offload_pair(rev, a.arm) == OFFLOAD_CURRENT
    except ValueError as exc:
        p.error(str(exc))
    if subprocess.check_output(
        ["git", "-C", a.source, "status", "--porcelain", "--untracked-files=no"]
    ):
        p.error("Commit tracked engine changes before collecting evidence")
    a.budget = a.planner or BUDGETS[a.cap]
    a.tag = f"of-{a.cap}-{a.arm}-{a.test}-{a.block}"
    if a.local_tape:
        a.tag = f"local-{a.local_tape}-{a.tag}"
    dst = a.out / (a.tag + "_" + PROFILE)
    if dst.exists() or (a.out / (a.tag + ".json")).exists():
        raise FileExistsError(a.tag)
    if a.test in ("live", "he"):
        from he_collect import WORK

        prior = WORK / dst.name
        if prior.exists() and (
            a.test != "he"
            or (prior / "graded.json").exists()
            or not all((prior / f"{i}.json").is_file() for i in range(164))
            or Path(json.loads((prior / "settings.json").read_bytes())[0]) != a.exe
        ):
            raise FileExistsError(prior)
    flags = {
        "SEPPIA_PLE_IO": a.ple,
        "SEPPIA_PLE_PREFAULT": "1",
        "SEPPIA_KV_HOST_BUDGET": "off",
        "SEPPIA_VISION": "off",
    }
    if a.arm not in ("main", "off"):
        flags[OFFLOAD] = a.arm
    if current and a.test != "validate":
        # The new DFlash2 factory enables the suffix hybrid even for explicit dflash2.
        flags["SEPPIA_DFLASH2_SUFFIX"] = "0"
    if a.pin_mib:
        flags["SEPPIA_HOST_PIN_LIMIT_MB"] = str(a.pin_mib)
    if a.test in ("public", "validate") or a.he_prime:
        check_data()
    if a.cap != 32:
        flags["SEPPIA_PREFILL_CHUNK"] = "2048" if a.cap == 8 else "4096"
    for k in list(os.environ):
        if k.startswith(("SEPPIA_", "QWEN4_")):
            del os.environ[k]
    os.environ.update(
        flags, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUTF8="1"
    )
    assert Path.cwd().samefile(ROOT)
    a.ctx = 536576
    a.hybrid = a.limit_suffix = a.fixed = a.trace = False
    a.policy = "off"
    a.trace_chunks = None
    if a.test == "public":
        dst, result = public(a, dst)
    elif a.test == "validate":
        dst, result = validate(a, dst)
    elif a.test == "he":
        prime = None
        if a.he_prime:
            row = json.loads((DATA / "long.jsonl").read_bytes().splitlines()[0])
            prime = row["context"][:8192]
        if prior.exists() and (prior / "prime.json").exists() != a.he_prime:
            p.error("The completed generation used a different HumanEval warm-up")
        generation = prior / "generation.json"
        identity = {
            "revision": rev,
            "exe_sha256": sha(a.exe),
            "planner_mib": a.budget,
            "flags": flags,
        }
        if generation.exists() and json.loads(generation.read_bytes()) != identity:
            p.error("The saved HumanEval run used a different build or placement")
        if a.he_generate_only:
            from he_collect import collect, tasks

            if prior.exists():
                p.error("Use a new block to generate another HumanEval run")
            collect(PROFILE, tasks(), a.tag, configure(a), prime=prime)
            generation.write_text(json.dumps(identity), encoding="utf8")
            print(
                "Saved HumanEval responses. Rerun without --he-generate-only to grade."
            )
            return
        dst, result = gate(a, prime=prime)
    elif replay:
        ACTION.parent.mkdir(exist_ok=True, parents=True)
        tape = "path" if a.test == "replay32" else "main64"
        path = a.out / (tape + ".ids")
        reference = path.with_suffix(".json") if a.local_tape else None
        if a.local_tape == "record":
            if path.exists() or reference.exists():
                raise FileExistsError(f"Use a fresh output directory for {tape}")
        else:
            raw = (path if reference else RESPONSES / path.name).read_bytes()
            ids = struct.pack("<4096i", *map(int, raw.split()))
            expected = (
                json.loads(reference.read_bytes())["ids_sha256"]
                if reference
                else TAPES[tape][1]
            )
            if hashlib.sha256(ids).hexdigest() != expected:
                raise ValueError(f"Unexpected token IDs for {tape}")
            if not path.exists():
                path.write_bytes(raw)
            assert path.read_bytes() == raw
        dst = a.out / (a.tag + "-off_" + PROFILE)
        if dst.exists():
            raise FileExistsError(dst)
        benchmark(
            "off",
            a.tag,
            [tape],
            verified_inputs(),
            a.out,
            seppia_variant=True,
            # The new banner reports wproj[0] instead of the dense policy.
            seppia_dense_label="q5_k" if current else "bf16",
            seppia_executable=a.exe,
            seppia_budget=a.budget,
            capture_tape=a.local_tape == "record",
            local_reference=reference,
            ctx=a.ctx,
        )
        result = json.loads((dst / "rows.json").read_bytes())
        (row,) = result
        if not a.local_tape:
            assert (row["cached"], row["ids_sha256"], row["text_sha256"]) == TAPES[tape]
        assert row["tokens"] == 4096 and row["lookup_rounds"] == 0
        if a.ple == "ram":
            assert (
                row["verified_rows"] == 8 * row["rounds"] == 8 * row["branched_rounds"]
            )
        else:
            assert row["branched_rounds"] == 0
            assert 0 < row["rounds"] <= row["verified_rows"] <= 8 * row["rounds"]
    else:
        a.tokens = 4096
        a.thinking_budget = None
        a.sampling = thinking_sampling(a.seed)
        a.depth = [32, 64] if a.cap != 8 else [32]
        a.repeat = 1
        dst, result = live(a)
    log = (dst / "server.log").read_text(errors="replace")
    peak = max(
        int(row[1])
        for row in csv.reader((dst / "gpu.csv").read_text().splitlines())
        if len(row) == 4
    )
    meta = {
        "tag": a.tag,
        "arm": a.arm,
        "cap": a.cap,
        "planner_mib": a.budget,
        "block": a.block,
        "test": a.test,
        "flags": flags,
        "revision": rev,
        "exe_sha256": sha(a.exe),
        "peak_mib": peak,
        "seed": a.seed if a.test == "live" else None,
        "limit": a.limit if a.test == "public" else None,
        "rows": result,
    }
    if a.he_prime:
        meta["prime"] = json.loads((dst / "prime.json").read_bytes())
        assert (
            meta["prime"]["prompt_sha256"] == hashlib.sha256(prime.encode()).hexdigest()
        )
        assert meta["prime"]["prompt"] >= 512 and meta["prime"]["cached"] == 0
    assert peak <= 1024 * a.cap, "Software VRAM limit exceeded"
    if a.test != "validate":
        assert "spec_graph=ON" in log
    assert f"PLE io={a.ple}" in log
    if a.cap != 32:
        assert re.search(r"moe-cache \d+/\d+ slots x \d+ layers", log)
        assert ("pipelined expert prefill" in log) == (a.arm not in ("main", "off"))
    (a.out / (a.tag + ".json")).write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(a.tag, peak, "MiB", str(result)[:245])


if __name__ == "__main__":
    main()
