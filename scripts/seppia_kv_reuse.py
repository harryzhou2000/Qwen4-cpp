"""Run Seppia #478's six-turn KV reuse check on an isolated local worker."""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import secrets
import socket
import subprocess
import tempfile
import time
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_check(gate, port, proc, key):
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 240
    while True:
        if proc.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError("Seppia worker failed to start")
        try:
            # discover_model() returns "default" even while the worker is down.
            models, _ = gate._http_json(f"{url}/v1/models", None, key, 5)
            model = models["data"][0]["id"]
            break
        except (OSError, RuntimeError, KeyError, IndexError):
            time.sleep(0.5)
    checks, failures = {}, []
    result = gate._run_kv_reuse_checks(
        url,
        model,
        target_tokens=4096,
        max_tokens=24,
        seed=42,
        api_key=key,
        timeout_s=180,
        checks=checks,
        failures=failures,
    )
    turns = {}
    for name, reply in (result["single"] | result["alternating"]).items():
        turns[name] = {
            k: reply[k]
            for k in (
                "prompt_tokens",
                "cached_tokens",
                "completion_tokens",
                "elapsed_s",
            )
        }
        turns[name]["reuse"] = reply.get("reuse", "")
        turns[name]["text_sha256"] = hashlib.sha256(reply["text"].encode()).hexdigest()
    return {
        "passed": result["passed"],
        "checks": checks,
        "failure_count": len(failures),
        "turns": turns,
    }


def probe(args):
    script = args.source / "scripts" / "check_serve_identity.py"
    spec = importlib.util.spec_from_file_location("seppia_identity", script)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEPPIA_")}
    key = secrets.token_urlsafe(32)
    env.update(
        CUDA_VISIBLE_DEVICES=str(args.device),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        SEPPIA_API_KEY=key,
        SEPPIA_ADMIN_API_KEY=key,
        SEPPIA_PLE_PREFAULT="0",
    )
    config = [
        "--no-banner",
        "--max-batch",
        "1",
        "--ctx",
        "16384",
        "--prefill-chunk",
        "2048",
        "--embed-host",
        "--no-vision",
        "--kv-host-budget",
        args.host_budget,
        "--kv-disk",
        "off",
        "--kv-grow",
        "on",
        "--drafter",
        "none",
        "--ple-io",
        "mmap",
        "--quant",
        "dense=bf16,kv=fp8",
        "--vram-budget",
        "8192mb",
        "--stats-history",
        "0",
        "--no-qcache",
        "--cache-isolation",
        "global",
        "--spill-mode",
        "gpu",
    ]
    if args.slots is not None:
        config.extend(["--checkpoint-slots", str(args.slots)])
    cmd = [
        str(args.binary.resolve()),
        "serve",
        str(args.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *config,
    ]
    with tempfile.TemporaryFile() as stream:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            result = run_check(gate, port, proc, key)
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        stream.seek(0)
        log = stream.read().decode(errors="replace")
    pool = re.search(r"batch pool slots=(\d+) ckpt=(\d+).*?kv_pages=(\d+)/(\d+)", log)
    if not pool:
        raise RuntimeError("Missing KV allocation report")
    result.update(
        gate_sha256=digest(script),
        binary_sha256=digest(args.binary),
        config=config,
        pool=dict(
            zip(
                ("active", "states", "mapped", "reserved"),
                map(int, pool.groups()),
                strict=True,
            )
        ),
        page_events=[
            [op, int(a), int(b)]
            for op, a, b in re.findall(r"kv-(grow|shrink) (\d+) -> (\d+) pages", log)
        ],
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Seppia #478 checkout"
    )
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--host-budget", choices=("off", "4G"), required=True)
    parser.add_argument("--slots", type=int, choices=(4,))
    result = probe(parser.parse_args())
    print(json.dumps(result, indent=2))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
