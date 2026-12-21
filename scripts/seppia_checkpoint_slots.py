"""Replay a single edit in a public Seppia code review against a private worker."""

import argparse
import hashlib
import http.client
import json
import os
import re
import secrets
import socket
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

from semantic_live import read_stream
from seppia_kv_reuse import digest

BASE = "6e69ee9e34d5673e378ffaa5eaa654f8dc678abc"
TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"


def create_input(repo, tokenizer):
    from tokenizers import Tokenizer

    if digest(tokenizer) != TOKENIZER:
        raise ValueError("Expected Qwen4 tokenizer-compat/tokenizer.json")
    text = sp.check_output(
        ["git", "-C", repo, "show", f"{BASE}:src/engine/kv_pool.cpp"]
    ).decode()
    line = "if (aligned > best_pages)"
    if text.count(line) != 1:
        raise ValueError("Unexpected upstream KV pool source")
    tok = Tokenizer.from_file(str(tokenizer))
    prefix = "Review this C++ implementation of a prefix cache.\n\n"
    query = "\n\nExplain how the matching logic handles equal-length prefixes. Point out any correctness risks.\n"
    return [
        tok.encode(prefix + s + query, add_special_tokens=False).ids
        for s in [text, text.replace(line, "if (aligned >= best_pages)")]
    ]


def request(port, key, namespace, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    headers = {
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "X-Seppia-Cache-Namespace": namespace,
    }
    try:
        start = time.perf_counter()
        if body is None:
            conn.request("GET", "/v1/models", headers=headers)
        else:
            conn.request("POST", "/v1/completions", json.dumps(body), headers)
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"HTTP {res.status}")
        if body is None:
            return json.load(res)["data"][0]["id"]
        return read_stream(res, start, False)
    finally:
        conn.close()


def run(args, prompts):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(32)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEPPIA_")}
    env.update(
        SEPPIA_API_KEY=key,
        SEPPIA_ADMIN_API_KEY=key,
        SEPPIA_PLE_PREFAULT="0",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(args.device),
    )
    if args.env_slots is not None:
        env["SEPPIA_CHECKPOINT_SLOTS"] = str(args.env_slots)
    flags = [
        "--no-banner",
        "--max-batch",
        "1",
        "--ctx",
        "32768",
        "--prefill-chunk",
        "2048",
        "--embed-host",
        "--no-vision",
        "--kv-host-budget",
        "off",
        "--kv-disk",
        "off",
        "--kv-grow",
        "on",
        "--drafter",
        "none",
        "--ple-io",
        "mmap",
        "--quant",
        f"dense=bf16,kv={args.kv}",
        "--vram-budget",
        f"{args.budget_mib}mb",
        "--stats-history",
        "0",
        "--no-qcache",
        "--cache-isolation",
        args.isolation,
        "--spill-mode",
        "gpu",
    ]
    if args.slots is not None:
        flags.extend(["--checkpoint-slots", args.slots])
    command = [
        str(args.binary.resolve()),
        "serve",
        str(args.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *flags,
    ]
    rows = []
    with tempfile.TemporaryFile() as log, tempfile.TemporaryDirectory() as wd:
        proc = sp.Popen(
            command, env=env, cwd=wd, stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT
        )
        try:
            deadline = time.monotonic() + 240
            while True:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Worker failed to start")
                try:
                    model = request(port, key, "load")
                    break
                except (OSError, RuntimeError, IndexError):
                    time.sleep(0.5)
            for trial in range(args.trials):
                for step, ids in zip(
                    ("original", "edit", "repeat"), [*prompts, prompts[1]], strict=True
                ):
                    row = request(
                        port,
                        key,
                        f"review-{trial}",
                        {
                            "model": model,
                            "prompt": ids,
                            "temperature": 0,
                            "seed": 1,
                            "stream": True,
                            "stream_options": {"include_usage": True},
                            "max_tokens": 24,
                        },
                    )
                    if row["prompt"] != len(ids) or (
                        step == "original" and row["reused"]
                    ):
                        raise RuntimeError(
                            "Unexpected prompt length or warm first request"
                        )
                    rows.append(dict(trial=trial, step=step, **row))
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=20)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log.seek(0)
        output = log.read().decode(errors="replace")
    pool = re.search(
        r"batch pool slots=(\d+) ckpt=(\d+).*?kv_pages=(\d+)/(\d+)", output
    )
    if not pool or pool[1] != "1":
        raise RuntimeError("Expected a single active slot")
    perf = [
        s[s.index("[seppia:perf] ") :]
        for s in output.splitlines()
        if "[seppia:perf] " in s
    ]
    if len(perf) != len(rows) or any(key in line for line in perf):
        raise RuntimeError("Missing or unsafe telemetry")
    return {
        "config": flags,
        "env_slots": args.env_slots,
        "binary_sha256": digest(args.binary),
        "probe_sha256": digest(Path(__file__)),
        "pool": dict(
            zip(
                ("active", "fitted", "mapped", "reserved"),
                map(int, pool.groups()),
                strict=True,
            )
        ),
        "clamp_notice": "checkpoint_slots_clamped" in output,
        "turns": rows,
        "perf": perf,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make-input", type=Path, metavar="SEPPIA_REPO")
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("models/tokenizer-compat/tokenizer.json")
    )
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--env-slots", type=int)
    parser.add_argument("--slots")
    parser.add_argument("--kv", choices=["fp8", "seal4"], default="fp8")
    parser.add_argument("--budget-mib", type=int, default=16384)
    parser.add_argument("--trials", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--isolation", choices=["tenant", "off"], default="tenant")
    args = parser.parse_args()
    if args.make_input:
        print(
            json.dumps(
                create_input(args.make_input, args.tokenizer), separators=(",", ":")
            )
        )
        return
    if not args.binary or not args.model:
        parser.error("Please provide --binary and --model, or --make-input")
    payload = sys.stdin.buffer.read().strip()
    original, edit = json.loads(payload)
    shared = next(n for n, (a, b) in enumerate(zip(original, edit)) if a != b)
    result = run(args, (original, edit))
    result["input_sha256"] = hashlib.sha256(payload).hexdigest()
    result["shared"] = shared
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
