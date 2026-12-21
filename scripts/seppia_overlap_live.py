"""Measure Seppia on one cached Django coding request without storing responses."""

import argparse
import hashlib
import json
import os
import re
import secrets
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from coding_bench import stream
from fork_results import DOC, thinking_sampling, verified_inputs
from hybrid_copies import CopyStats
from seppia_checkpoint_slots import request
from seppia_kv_reuse import digest


def load_cases(path, pilot):
    cases = json.loads(path.read_bytes()) if path else verified_inputs()
    expected = json.loads(pilot.read_bytes())["input_sha256"]
    for name in ("32", "64", "swe"):
        if hashlib.sha256(cases[name].encode()).hexdigest() != expected[name]:
            raise ValueError(f"Django input mismatch for {name}")
    return cases


def measure(args, cases):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEPPIA_")}
    env.update(
        SEPPIA_API_KEY=key,
        SEPPIA_ADMIN_API_KEY=key,
        SEPPIA_PLE_PREFAULT="0",
        SEPPIA_DFLASH2_SUFFIX="0",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
    )
    flags = [
        "--max-batch",
        "1",
        "--ctx",
        "81920",
        "--prefill-chunk",
        "4096",
        "--embed-host",
        "--no-vision",
        "--kv-host-budget",
        "off",
        "--kv-disk",
        "off",
        "--kv-grow",
        "on",
        "--ple-io",
        args.ple_io,
        "--quant",
        "dense=bf16,kv=fp8,draft=int8",
        "--vram-budget",
        f"{args.budget_mib}mb",
        "--stats-history",
        "0",
        "--no-qcache",
        "--cache-isolation",
        "tenant",
        "--spill-mode",
        "gpu",
        "--drafter",
        "dflash2",
        "--draft-tokens",
        "7",
    ]
    cmd = [
        str(args.binary.resolve()),
        "serve",
        str(args.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--drafter-path",
        str(args.drafter.resolve()),
        *flags,
    ]
    prefix = [{"role": "user", "content": cases[str(args.depth)]}]
    prompt = [
        *prefix,
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": cases["swe"]},
    ]
    sampling = (
        thinking_sampling(args.seed)
        if args.sample
        else {"temperature": 0, "top_p": 1, "seed": args.seed}
    )
    stats = CopyStats()
    with tempfile.TemporaryFile() as log, tempfile.TemporaryDirectory() as wd:
        proc = subprocess.Popen(
            cmd,
            cwd=wd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 240
            while True:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Worker startup failed")
                try:
                    model = request(port, key, "load")
                    break
                except (OSError, RuntimeError, IndexError):
                    time.sleep(0.5)
            base = f"http://127.0.0.1:{port}/v1"
            prime = stream(base, model, prefix, 1, True, api_key=key)
            result = stream(
                base,
                model,
                prompt,
                4096,
                True,
                output_hash=stats,
                sampling=sampling,
                api_key=key,
            )
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log.seek(0)
        lines = log.read().decode(errors="replace").splitlines()
    perf = [s[s.index("[seppia:perf] ") :] for s in lines if "[seppia:perf] " in s]
    placement = [
        s.split("[info] ", 1)[-1]
        for s in lines
        if re.search(
            r"engine: batch pool slots=|qwen4: moe-cache (?:\d+\/|hit rate)|dflash2: loaded ",
            s,
        )
    ]
    if args.ple_io == "ram" and not any("PLE io=ram (UVA pinned" in s for s in lines):
        raise ValueError("Expected the GPU to read the pinned PLE table")
    if len(perf) != 2 or any(key in line for line in perf + placement):
        raise ValueError("Unexpected worker telemetry")
    if prime["cached"] or abs(prime["prompt"] - 1024 * args.depth) > 128:
        raise ValueError("Unexpected prime length or reuse")
    if (
        result["cached"] < prime["prompt"] - 128
        or not 8050 <= result["prompt"] - result["cached"] <= 8350
    ):
        raise ValueError(
            f"Unexpected reuse or prompt lengths {prime['prompt']}, {result['cached']}, {result['prompt']}"
        )
    return {
        "config": flags,
        "depth": args.depth,
        "sampling": sampling,
        "binary_sha256": digest(args.binary),
        "prime": prime,
        "result": result,
        "output_sha256": stats.hexdigest(),
        "repetition": stats.summarize(prompt),
        "perf": perf,
        "placement": placement,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input",
        type=Path,
        help="Optional export of the 32, 64 and swe fields of coding_inputs.inputs()",
    )
    p.add_argument("--pilot", type=Path, default=DOC / "pilot.json")
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--drafter", type=Path, required=True)
    p.add_argument("--depth", type=int, choices=(32, 64), required=True)
    p.add_argument("--budget-mib", type=int, required=True)
    p.add_argument("--ple-io", choices=("mmap", "ram"), default="mmap")
    p.add_argument("--sample", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(json.dumps(measure(args, load_cases(args.input, args.pilot)), indent=2))


if __name__ == "__main__":
    main()
