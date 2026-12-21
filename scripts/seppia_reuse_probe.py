"""Repeat the B1/B2 requests from Seppia's GPU gate and record KV page events."""

import argparse
import hashlib
import importlib.util
import json
import re
import socket
import time
from pathlib import Path


def summarize(gate, log):
    """Keep launch settings and counters, excluding local paths and model output."""
    pool = re.search(r"batch pool slots=(\d+) ckpt=(\d+).*?kv_pages=(\d+)/(\d+)", log)
    if not pool:
        raise ValueError("missing batch pool record")
    slots, checkpoints, mapped, reserved = map(int, pool.groups())
    events = []
    turns = []
    for line in log.splitlines():
        move = re.search(r"kv-(grow|shrink) (\d+) -> (\d+) pages", line)
        if move:
            op, start, end = move.groups()
            events.append([op, int(start), int(end)])
        if line.startswith("[seppia:perf] "):
            (row,) = gate.parse_perf_lines(line)["records"]
            fields = (
                "reused",
                "prefilled",
                "generated",
                "reuse_mode",
                "ttft_ms",
                "prefill_s",
                "decode_s",
                "total_s",
                "decode_tok_s",
            )
            turns.append({key: row[key] for key in fields})
            events.append(["turn", len(turns)])
    if len(turns) != 2:
        raise ValueError(f"expected two timing records, found {len(turns)}")
    return {
        "active_slots": slots,
        "checkpoint_slots": checkpoints,
        "initial_pages": mapped,
        "reserved_pages": reserved,
        "events": events,
        "turns": turns,
        "engine": gate.parse_engine_telemetry(log),
    }


def read_gate(source):
    module = source / "scripts" / "release_gate_gpu.py"
    spec = importlib.util.spec_from_file_location("release_gate_gpu", module)
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Seppia checkout")
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--budget", type=int, choices=(12, 20), required=True)
    parser.add_argument("--checkpoint-slots", type=int)
    parser.add_argument("--pause-seconds", type=float, default=0)
    args = parser.parse_args()
    gate = read_gate(args.source.resolve())
    weights = gate.load_and_resolve_manifest(args.manifest)
    extra = [
        "--drafter",
        "dflash2",
        "--drafter-path",
        str(weights["qwen4_dflash2"]),
        "--vram-budget",
        f"{args.budget}gb",
        "--quant",
        "kv=int8",
        "--ctx",
        "65536",
        "--kv-grow",
        "on",
    ]
    if args.checkpoint_slots is not None:
        extra += ["--checkpoint-slots", str(args.checkpoint_slots)]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    prompt = gate.make_reuse_prompt(2048)
    with gate.managed_server(
        args.bin.resolve(), weights["qwen4_iq4xs"], extra, port
    ) as (url, path):
        first = gate._chat_completion(url, prompt, max_tokens=64)
        if args.pause_seconds:
            time.sleep(args.pause_seconds)
        second = gate._chat_completion(
            url, prompt + "\nConfirm again concisely.", max_tokens=64
        )
        gate._http_json(f"{url}/v1/stats", None, timeout_s=10.0)
        result = summarize(gate, path.read_text(errors="replace"))
    for turn, answer in zip(result["turns"], (first, second), strict=True):
        turn["answer_sha256"] = hashlib.sha256(answer.encode("utf-8")).hexdigest()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
