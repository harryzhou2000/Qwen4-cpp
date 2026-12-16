"""Time one cached Django extension in a fresh loopback Seppia process."""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

from coding_bench import stream
from fork_results import verified_inputs


def probe(args):
    data = verified_inputs()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"
    key = secrets.token_hex(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEPPIA_")}
    env.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(args.device),
        SEPPIA_API_KEY=key,
        SEPPIA_ADMIN_API_KEY=key,
        SEPPIA_PLE_PREFAULT="0",
        SEPPIA_DFLASH2_SUFFIX="0",
    )
    config = [
        str(args.binary.resolve()),
        "serve",
        str(args.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-banner",
        "--ctx",
        "81920",
        "--max-batch",
        str(args.max_batch),
        "--prefill-chunk",
        "4096",
        "--vram-budget",
        f"{args.budget_mib}mb",
        "--no-vision",
        "--embed-host",
        "--no-qcache",
        "--kv-host-budget",
        "off",
        "--kv-disk",
        "off",
        "--stats-history",
        "0",
        "--ple-io",
        "mmap",
    ]
    if args.dflash:
        config += [
            "--drafter",
            "dflash2",
            "--drafter-path",
            str(args.dflash.resolve()),
            "--draft-tokens",
            "7",
            "--quant",
            "dense=bf16,kv=fp8,draft=int8",
        ]
    else:
        config += ["--drafter", "none", "--quant", "dense=bf16,kv=fp8"]
    with tempfile.TemporaryDirectory() as tmp:
        server = subprocess.Popen(config, cwd=tmp, env=env, stdout=sys.stderr)
        try:
            lookup = Request(
                base + "/models", headers={"Authorization": "Bearer " + key}
            )
            deadline = time.monotonic() + 240
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(lookup, timeout=5) as response:
                        model = json.load(response)["data"][0]["id"]
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("Local server failed to start")
            messages = [{"role": "user", "content": data[str(args.depth)]}]
            prime = stream(base, model, messages, 1, True, api_key=key)
            messages += [
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": data["swe"]},
            ]
            follow = stream(base, model, messages, args.tokens, True, api_key=key)
            if prime["cached"] or not 0 < follow["cached"] <= prime["prompt"]:
                raise RuntimeError(
                    f"Unexpected reuse counts {prime['cached']}, {follow['cached']}"
                )
            return {"depth": args.depth, "prime": prime, "extension": follow}
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--dflash", type=Path, help="DFlash2 directory. Omit for target only."
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--max-batch", type=int, choices=[1, 2], default=2)
    parser.add_argument("--depth", type=int, choices=[32, 64], required=True)
    parser.add_argument("--budget-mib", type=int, required=True)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output.write_text(
        json.dumps(probe(options), indent=2) + "\n", encoding="utf-8"
    )
