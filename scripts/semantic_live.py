"""Run a private, loopback-only Qwen4 cache correctness probe on Linux."""

import argparse
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time

from semantic_replay import private_cases


def free_mib(device):
    return int(subprocess.check_output([
        "nvidia-smi", "-i", str(device), "--query-gpu=memory.free",
        "--format=csv,noheader,nounits",
    ]))


def run(args):
    cases = private_cases(args.session, args.tokenizer)
    if max(len(ids) for _, ids, *_ in cases) > 8192 - 128:
        raise ValueError("Select a shorter conversation for this 8K probe")
    if free_mib(args.device) < args.budget_mib + 3000:
        raise RuntimeError("Insufficient VRAM headroom on the selected GPU")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(32)
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(args.device),
               SEPPIA_API_KEY=key, SEPPIA_ADMIN_API_KEY=key, SEPPIA_PLE_PREFAULT="0")
    env.pop("SEPPIA_CHECKPOINT_SLOTS", None)
    cmd = [str(args.binary.resolve()), "serve", str(args.model.resolve()), "--host", "127.0.0.1",
           "--port", str(port), "--no-banner", "--max-batch", str(args.max_batch), "--ctx", "8192",
           "--prefill-chunk", "512", "--embed-host", "--no-vision", "--kv-host-budget", "off",
           "--kv-disk", "off", "--drafter", "none", "--ple-io", "mmap", "--quant", "kv=fp8",
           "--vram-budget", f"{args.budget_mib}mb", "--stats-history", "0", "--no-qcache",
           "--cache-isolation", "tenant"]
    if args.slots:
        cmd.extend(["--checkpoint-slots", str(args.slots)])
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

    def request(path, body=None, disconnect=False, namespace="trace"):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        try:
            client.request("GET" if body is None else "POST", path,
                           None if body is None else json.dumps(body),
                           {**headers, "X-Seppia-Cache-Namespace": namespace})
            response = client.getresponse()
            if response.status != 200:
                raise RuntimeError(f"{path} returned HTTP {response.status}")
            if disconnect:
                seen = 0
                for line in response:
                    if line.startswith(b"data: ") and b"[DONE]" not in line:
                        seen += 1
                        if seen == 7:
                            response.close()
                            return seen
                raise RuntimeError("Response ended before disconnect")
            return json.load(response)
        finally:
            client.close()

    with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, cwd=temp, env=env, stdout=log, stderr=subprocess.STDOUT)
        stop = threading.Event()

        def monitor():
            while not stop.wait(0.5) and proc.poll() is None:
                if free_mib(args.device) < 2048:
                    proc.terminate()
                    return

        guard = threading.Thread(target=monitor, daemon=True)
        guard.start()
        try:
            deadline = time.monotonic() + 240
            while True:
                if proc.poll() is not None or time.monotonic() >= deadline:
                    log.seek(0)
                    for line in log.read().decode(errors="replace").splitlines()[-8:]:
                        if key not in line:
                            print(line[:300], file=sys.stderr)
                    raise RuntimeError("Server startup failed")
                try:
                    model = request("/v1/models")["data"][0]["id"]
                    break
                except (OSError, RuntimeError, IndexError):
                    time.sleep(1)
            report = []
            outputs = {}
            for label, ids, _, cancel, tenant in cases:
                body = dict(model=model, prompt=ids, temperature=0, max_tokens=128 if cancel else 12,
                            stream=bool(cancel), seed=1)
                value = request("/v1/completions", body, bool(cancel), f"trace-{tenant}")
                if cancel:
                    report.append(dict(step=label, disconnected_after_events=value))
                    continue
                usage = value["usage"]
                outputs[label] = value["choices"][0]["text"]
                report.append(dict(step=label, prompt=usage["prompt_tokens"],
                                   reused=usage["prompt_tokens_details"]["cached_tokens"],
                                   generated=usage["completion_tokens"]))
            parity = {}
            cold_outputs = {}
            for label, ids, _, _, _ in cases:
                if label not in ("retry_A", "return_A", "return_B"):
                    continue
                cold = request("/v1/completions", dict(model=model, prompt=ids, temperature=0,
                                                      max_tokens=12, seed=1), namespace=f"cold-{label}")
                if cold["usage"]["prompt_tokens_details"]["cached_tokens"]:
                    raise RuntimeError("Unexpected reuse across isolated namespaces")
                cold_outputs[label] = cold["choices"][0]["text"]
                parity[label] = cold_outputs[label] == outputs[label]
            controls = []
            ids = cases[2][1]
            for name, prefix in [("cold", []), ("aligned", ids[:3073]),
                                 ("original", cases[0][1]), ("original_repeat", cases[0][1])]:
                namespace = "control-" + name
                if prefix:
                    request("/v1/completions", dict(model=model, prompt=prefix, temperature=0,
                                                   max_tokens=12, seed=1), namespace=namespace)
                text = []
                hits = []
                for _ in range(2):
                    result = request("/v1/completions", dict(model=model, prompt=ids,
                                     temperature=0, max_tokens=12, seed=1), namespace=namespace)
                    text.append(result["choices"][0]["text"])
                    hits.append(result["usage"]["prompt_tokens_details"]["cached_tokens"])
                controls.append(dict(history=name, hits=hits, repeat_equal=text[0] == text[1],
                                     same_as_retry=text[1] == outputs["retry_A"],
                                     same_as_cold=text[1] == cold_outputs["retry_A"]))
            chat = []
            root = [{"role": "user", "content": "Summarize this function.\n" +
                     "def index(xs, i):\n    return xs[i]\n" * 12}]
            previous = root + [{"role": "assistant", "content": "It looks up a list element."}]
            for name, history in [("root", root), ("repeat", root),
                                  ("extend", previous + [{"role": "user", "content": "Show a test."}]),
                                  ("sibling", previous + [{"role": "user", "content": "Add typing."}])]:
                result = request("/v1/chat/completions", dict(model=model, messages=history,
                                 max_tokens=12, temperature=0, seed=1), namespace="chat")
                usage = result["usage"]
                chat.append(dict(step=name, prompt=usage["prompt_tokens"],
                                 reused=usage["prompt_tokens_details"]["cached_tokens"]))
            if report[-1]["reused"] or chat[0]["reused"]:
                raise RuntimeError("Cross-tenant reuse")
            if args.slots >= 2 and not all(r["reused"] for r in chat[1:]):
                raise RuntimeError("Chat did not restore the shared turn")
            log.seek(0)
            logs = log.read()
            match = re.search(rb"engine: batch pool slots=(\d+) ckpt=(\d+)", logs)
            if not match or int(match[1]) != args.max_batch:
                raise RuntimeError("Unexpected fitted batch size")
            if args.slots and int(match[2]) != args.slots:
                raise RuntimeError("Requested checkpoint count did not fit")
            result = dict(max_batch=args.max_batch, requested=args.slots, fitted=int(match[2]), steps=report,
                          same_as_cold=parity, retry_controls=controls, chat=chat)
            if args.audit:
                saved = logs.count(b"audit: captured prefix")
                verified = logs.count(b"audit: verified restore")
                expected = sum(bool(r.get("reused")) for r in report + chat)
                expected += sum(bool(h) for row in controls for h in row["hits"])
                if not saved or not expected or verified < expected:
                    raise RuntimeError("Incomplete restore audit")
                result["audit"] = dict(saved=saved, verified=verified, reported_hits=expected)
            return result
        finally:
            stop.set()
            guard.join()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model", "session", "tokenizer"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--max-batch", type=int, default=1)
    parser.add_argument("--audit", action="store_true", help="Require the diagnostic build")
    parser.add_argument("--budget-mib", type=int, default=5632)
    parser.add_argument("--slots", type=int, default=4, help="Use 0 for an unmodified stock server")
    print(json.dumps(run(parser.parse_args()), indent=2))
