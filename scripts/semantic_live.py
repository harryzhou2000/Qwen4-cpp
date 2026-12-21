"""Check Qwen4 cache correctness or time a coding trace over loopback."""

import argparse
import http.client
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from semantic_replay import fixture, private_cases


def free_mib(device):
    return int(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(device),
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ]
        )
    )


def wait_for_commit(mib):
    """Wait outside the timed region, including between paired server processes."""
    if not mib:
        return
    if sys.platform != "win32":
        raise ValueError("--min-commit-mib requires Windows")
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("total_physical", ctypes.c_uint64),
            ("free_physical", ctypes.c_uint64),
            ("commit_limit", ctypes.c_uint64),
            ("commit_available", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("free_virtual", ctypes.c_uint64),
            ("extended_virtual", ctypes.c_uint64),
        ]

    status = MemoryStatus(ctypes.sizeof(MemoryStatus))
    deadline = time.monotonic() + 480
    while True:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError()
        if status.commit_available >= mib * 2**20:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Less than {mib} MiB of free commit")
        time.sleep(2)


def gap(row):
    values = sorted(row.values(), reverse=True)
    return round(values[0] - values[1], 6) if len(values) >= 2 else None


def compare_choices(a, b):
    left, right = a["logprobs"], b["logprobs"]
    ta, tb = left["tokens"], right["tokens"]
    common = min(len(ta), len(tb))
    k = next(
        (i for i, (x, y) in enumerate(zip(ta, tb)) if x != y),
        common if ta != tb else None,
    )
    margins = (
        None
        if k is None or k >= common
        else [gap(lp["top_logprobs"][k]) for lp in (left, right)]
    )
    return {"equal": ta == tb, "first_changed_index": k, "top2_gaps": margins}


def branch_controls(request, model, cases, outputs, cold_outputs, responses):
    prompts = {label: ids for label, ids, *_ in cases}
    ids = prompts["return_B"]

    def ask(namespace, prompt):
        result = request(
            "/v1/completions",
            {
                "model": model,
                "prompt": prompt,
                "max_tokens": 12,
                "temperature": 0,
                "seed": 1,
                "logprobs": 5,
            },
            namespace=namespace,
        )
        return result["usage"]["prompt_tokens_details"]["cached_tokens"], result[
            "choices"
        ][0]

    hit, base = ask("b-isolated", ids)
    responses["isolated_B"] = base["text"]
    if hit:
        raise RuntimeError("Unexpected reuse for the isolated branch")
    histories = []
    for name, prefix in [("aligned", ids[:3073]), ("original", prompts["seed"])]:
        ns = "b-ctrl-" + name
        ask(ns, prefix)
        h1, first = ask(ns, ids)
        h2, second = ask(ns, ids)
        responses[f"{name}_first_B"] = first["text"]
        responses[f"{name}_repeat_B"] = second["text"]
        histories.append(
            {
                "history": name,
                "hits": [h1, h2],
                "cold_equal_original": base["text"] == cold_outputs["return_B"],
                "first_equal_branch": first["text"] == outputs["branch_B"],
                "repeat_equal_return": second["text"] == outputs["return_B"],
                "first_vs_cold": compare_choices(first, base),
                "repeat_vs_cold": compare_choices(second, base),
                "first_vs_repeat": compare_choices(first, second),
            }
        )
    independent = []
    for i in range(4):
        hit, other = ask(f"independent-{i}", ids)
        responses[f"independent_B_{i}"] = other["text"]
        if hit:
            raise RuntimeError("Unexpected reuse in isolated control")
        top = other["logprobs"]["top_logprobs"]
        independent.append(
            dict(
                reused=hit,
                gap_token_four=gap(top[3]) if len(top) >= 4 else None,
                **compare_choices(other, base),
            )
        )
    return histories, independent


def read_stream(response, start, cancel):
    """Time the first nonempty completion chunk. Never retain text from the stream."""
    events, first, usage, timings = 0, None, None, None
    for line in response:
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            break
        packet = json.loads(line[6:])
        if packet.get("usage"):
            usage = packet["usage"]
            timings = packet.get("timings")
        if not packet.get("choices"):
            continue
        events += 1
        if first is None and packet["choices"][0].get("text"):
            first = time.perf_counter()
        if events == cancel:
            response.close()
            return {"disconnected_after_events": events}
    if cancel or first is None or not usage:
        raise RuntimeError("Incomplete timed stream")
    result = {
        "prompt": usage["prompt_tokens"],
        "reused": usage["prompt_tokens_details"]["cached_tokens"],
        "generated": usage["completion_tokens"],
        "ttft_ms": round(1000 * (first - start), 3),
        "wall_ms": round(1000 * (time.perf_counter() - start), 3),
    }
    if timings:
        result["server_prefill_ms"] = round(timings["prompt_ms"], 3)
        result["server_decode_ms"] = round(timings["predicted_ms"], 3)
    return result


def timed_replays(request, model, cases, count):
    # Warm the runtime in a throwaway namespace, then start each replay cold.
    request(
        "/v1/completions",
        {
            "model": model,
            "prompt": cases[0][1],
            "temperature": 0,
            "seed": 1,
            "max_tokens": 12,
        },
        namespace="warm",
    )
    replays = []
    for trial in range(count):
        rows = []
        for label, ids, _, cancel, tenant in cases:
            value = request(
                "/v1/completions",
                {
                    "model": model,
                    "prompt": ids,
                    "max_tokens": 128 if cancel else 12,
                    "temperature": 0,
                    "seed": 1,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                namespace=f"trial-{trial}-tenant-{tenant}",
                timed=True,
                disconnect=cancel,
            )
            if not cancel and value["prompt"] != len(ids):
                raise RuntimeError("Prompt length changed")
            rows.append({"step": label, **value})
        if rows[0]["reused"] or rows[-1]["reused"]:
            raise RuntimeError("Unexpected reuse across namespaces")
        replays.append(rows)
    return replays


def fitted_checkpoints(logs, args):
    pool = re.search(rb"engine: batch pool slots=(\d+) ckpt=(\d+)", logs)
    if not pool or int(pool[1]) != args.max_batch:
        raise RuntimeError("Unexpected fitted batch size")
    if args.slots is not None and int(pool[2]) != args.slots:
        raise RuntimeError("Requested checkpoint count did not fit")
    return int(pool[2])


def packed_smoke(request, model):
    """Send two concurrent code prompts, then edit the last token of each."""
    ready = threading.Barrier(2, timeout=10)

    def send(i, suffix):
        code = "Which of these tests fails?\n\ndef double(x):\n    return x * 2\n\n"
        code += "".join(
            f"assert double({j}) == {2 * j + (j == i + 41)}\n"
            for j in range(74 + i * 3)
        )
        ready.wait()
        result = request(
            "/v1/completions",
            {
                "model": model,
                "prompt": code + "Explain the failure. Case " + suffix,
                "max_tokens": 4,
                "temperature": 0,
                "seed": 1,
            },
            namespace=f"packed-{i}",
        )
        usage = result["usage"]
        n = usage["prompt_tokens"]
        hits = usage["prompt_tokens_details"]["cached_tokens"]
        expected = 0 if suffix == "A" else (n - 1) // 16 * 16
        if n <= 512 or n % 16 == 0 or hits != expected:
            raise RuntimeError(f"Unexpected prefix for row {i}: {hits}/{n}")
        return {"prompt": n, "reused": hits, "generated": usage["completion_tokens"]}

    with ThreadPoolExecutor(max_workers=2) as pool:
        cold = list(pool.map(send, (0, 1), ("A", "A")))
        edited = list(pool.map(send, (0, 1), ("B", "B")))
    if any(a["prompt"] != b["prompt"] for a, b in zip(cold, edited)):
        raise RuntimeError("An edit changed the token count")
    return {"cold": cold, "edited": edited}


def run(args):
    if args.trace_stdin:
        cases = json.load(sys.stdin)
        if [(r[0], r[3], r[4]) for r in cases] != [
            (r[0], r[3], r[4]) for r in fixture()
        ]:
            raise ValueError("Expected nine semantic_replay.trajectory steps")
    else:
        cases = [] if args.smoke else private_cases(args.session, args.tokenizer)
    if cases and max(len(ids) for _, ids, *_ in cases) > 8192 - 128:
        raise ValueError("Select a shorter conversation for this 8K probe")
    if args.compare_with is None:
        return run_server(args, cases, {})

    # Keep both sets of completions in memory. Only counters and parity leave here.
    ref_args = argparse.Namespace(**vars(args))
    ref_args.binary = args.compare_with
    ref_args.slots = None
    ref_args.audit = False
    if args.replay_boundary is not None:
        ref_args.replay_boundary = 0
    before, after = {}, {}
    reference = run_server(ref_args, cases, before)
    result = run_server(args, cases, after)
    if not before or before.keys() != after.keys():
        raise RuntimeError("Missing completion in the paired replay")
    result["reference"] = reference
    result["same_as_reference"] = {k: before[k] == after[k] for k in before}
    return result


def run_server(args, cases, responses):
    wait_for_commit(args.min_commit_mib)
    if free_mib(args.device) < args.budget_mib + 3000:
        raise RuntimeError("Insufficient VRAM headroom on the selected GPU")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(32)
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(args.device),
        SEPPIA_API_KEY=key,
        SEPPIA_ADMIN_API_KEY=key,
        SEPPIA_PLE_PREFAULT="0",
    )
    env.pop("SEPPIA_CHECKPOINT_SLOTS", None)
    if args.replay_boundary is not None:
        target = next(len(t[1]) for t in cases if t[0] == "return_B")
        if not 0 <= args.replay_boundary < target or args.replay_boundary % 16:
            raise ValueError("B boundary must be page aligned and inside the prompt")
        env["SEPPIA_TEST_TARGET"] = str(target)
        env["SEPPIA_TEST_BOUNDARY"] = str(args.replay_boundary)
    chunk = args.prefill_chunk or (2048 if args.timed_replays else 512)
    quant = "kv=" + args.kv
    if args.timed_replays or args.bf16_dense:
        quant = "dense=bf16," + quant
    cmd = [
        str(args.binary.resolve()),
        "serve",
        str(args.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-banner",
        "--max-batch",
        str(args.max_batch),
        "--ctx",
        "8192",
        "--prefill-chunk",
        str(chunk),
        "--embed-host",
        "--no-vision",
        "--kv-host-budget",
        "off",
        "--kv-disk",
        "off",
        "--drafter",
        "none",
        "--ple-io",
        "mmap",
        "--quant",
        quant,
        "--vram-budget",
        f"{args.budget_mib}mb",
        "--stats-history",
        "0",
        "--no-qcache",
        "--cache-isolation",
        args.cache_isolation,
    ]
    if args.slots is not None:
        cmd.extend(["--checkpoint-slots", str(args.slots)])
    if args.spill_mode:
        cmd.extend(["--spill-mode", args.spill_mode])
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

    def request(path, body=None, disconnect=False, namespace="trace", timed=False):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        try:
            payload = None if body is None else json.dumps(body)
            start = time.perf_counter()
            client.request(
                "GET" if body is None else "POST",
                path,
                payload,
                {**headers, "X-Seppia-Cache-Namespace": namespace},
            )
            response = client.getresponse()
            if response.status != 200:
                raise RuntimeError(f"{path} returned HTTP {response.status}")
            if timed:
                return read_stream(response, start, disconnect)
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

    with tempfile.TemporaryDirectory() as temp:
        proc = subprocess.Popen(
            cmd, cwd=temp, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        # Keep even diagnostic logs off disk. Drain continuously to avoid blocking
        # the server on Windows as well as Linux.
        log = bytearray()

        def drain():
            with proc.stdout as pipe:
                while chunk := pipe.read1(65536):
                    log.extend(chunk)

        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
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
                    for line in bytes(log).decode(errors="replace").splitlines()[-8:]:
                        if key not in line:
                            print(line[:300], file=sys.stderr)
                    raise RuntimeError("Server startup failed")
                try:
                    model = request("/v1/models")["data"][0]["id"]
                    break
                except (OSError, RuntimeError, IndexError):
                    time.sleep(1)
            if args.packed_smoke:
                result = packed_smoke(request, model)
                logs = bytes(log)
                result["fitted"] = fitted_checkpoints(logs, args)
                if args.audit:
                    result["packed_calls"] = logs.count(b"audit: packed prefill")
                    result["verified"] = logs.count(b"audit: verified restore")
                    if not result["packed_calls"] or result["verified"] != 2:
                        raise RuntimeError("Missing packed prefill or restore evidence")
                return result
            if args.timed_replays:
                rows = timed_replays(request, model, cases, args.timed_replays)
                logs = bytes(log)
                experts = re.search(rb"moe-cache (\d+)/\d+ slots x (\d+) layers", logs)
                return {
                    "max_batch": args.max_batch,
                    "chunk": chunk,
                    "requested": args.slots,
                    "fitted": fitted_checkpoints(logs, args),
                    "expert_slots": int(experts[1]) if experts else None,
                    "backed_layers": int(experts[2]) if experts else None,
                    "budget_mib": args.budget_mib,
                    "replays": rows,
                }
            report = []
            outputs = {}
            for label, ids, _, cancel, tenant in cases:
                body = {
                    "model": model,
                    "prompt": ids,
                    "temperature": 0,
                    "max_tokens": 128 if cancel else 12,
                    "stream": bool(cancel),
                    "seed": 1,
                }
                value = request(
                    "/v1/completions", body, bool(cancel), f"trace-{tenant}"
                )
                if cancel:
                    report.append({"step": label, "disconnected_after_events": value})
                    continue
                usage = value["usage"]
                outputs[label] = value["choices"][0]["text"]
                report.append(
                    {
                        "step": label,
                        "prompt": usage["prompt_tokens"],
                        "reused": usage["prompt_tokens_details"]["cached_tokens"],
                        "generated": usage["completion_tokens"],
                    }
                )
            parity = {}
            cold_outputs = {}
            for label, ids, _, _, _ in cases:
                if label not in ("retry_A", "return_A", "return_B"):
                    continue
                cold = request(
                    "/v1/completions",
                    {
                        "model": model,
                        "prompt": ids,
                        "temperature": 0,
                        "max_tokens": 12,
                        "seed": 1,
                    },
                    namespace=f"cold-{label}",
                )
                if cold["usage"]["prompt_tokens_details"]["cached_tokens"]:
                    raise RuntimeError("Unexpected reuse across isolated namespaces")
                cold_outputs[label] = cold["choices"][0]["text"]
                parity[label] = cold_outputs[label] == outputs[label]
            responses.update(outputs)
            responses.update({f"cold_{k}": v for k, v in cold_outputs.items()})
            controls, independent = [], []
            if args.branch_controls and cases:
                controls, independent = branch_controls(
                    request, model, cases, outputs, cold_outputs, responses
                )
            chat = []
            root = [
                {
                    "role": "user",
                    "content": "Summarize this function.\n"
                    + "def index(xs, i):\n    return xs[i]\n" * 12,
                }
            ]
            previous = root + [
                {"role": "assistant", "content": "It looks up a list element."}
            ]
            for name, history in [
                ("root", root),
                ("repeat", root),
                ("extend", previous + [{"role": "user", "content": "Show a test."}]),
                ("sibling", previous + [{"role": "user", "content": "Add typing."}]),
            ]:
                result = request(
                    "/v1/chat/completions",
                    {
                        "model": model,
                        "messages": history,
                        "max_tokens": 12,
                        "temperature": 0,
                        "seed": 1,
                    },
                    namespace="chat",
                )
                usage = result["usage"]
                chat.append(
                    {
                        "step": name,
                        "prompt": usage["prompt_tokens"],
                        "reused": usage["prompt_tokens_details"]["cached_tokens"],
                    }
                )
            if (report and report[-1]["reused"]) or chat[0]["reused"]:
                raise RuntimeError("Cross-tenant reuse")
            if (args.slots or 0) >= 2 and not all(r["reused"] for r in chat[1:]):
                raise RuntimeError("Chat did not restore the shared turn")
            logs = bytes(log)
            result = {
                "max_batch": args.max_batch,
                "requested": args.slots,
                "fitted": fitted_checkpoints(logs, args),
                "steps": report,
                "same_as_cold": parity,
                "chat": chat,
                "return_B_controls": controls,
                "independent_B_controls": independent,
                "budget_mib": args.budget_mib,
            }
            if args.cache_isolation == "off":
                if any(s.get("reused") for s in report + chat) or any(
                    any(c["hits"]) for c in controls
                ):
                    raise RuntimeError("Unexpected cache hit with isolation off")
                result["cache_isolation"] = "off"
            if args.replay_boundary is not None:
                splits = [
                    {"reused": int(hit), "begin": int(start), "end": int(end)}
                    for hit, start, end in re.findall(
                        rb"test-split reused=(\d+) begin=(\d+) end=(\d+)", logs
                    )
                ]
                pages = re.findall(rb"test-pages end=(\d+) shared=(\d+)", logs)
                for split, (end, count) in zip(splits, pages, strict=True):
                    if split["end"] != int(end):
                        raise RuntimeError("Split and page diagnostics disagree")
                    split["deduplicated_pages"] = int(count)
                cold = {s["end"] for s in splits if s["reused"] == 0}
                if target not in cold or (
                    args.replay_boundary and args.replay_boundary not in cold
                ):
                    raise RuntimeError("Missing diagnostic split evidence")
                result["boundary"] = args.replay_boundary
                result["prefill_splits"] = splits
            if cases:
                result["branch_B_equal_return_B"] = (
                    outputs["branch_B"] == outputs["return_B"]
                )
                result["tenant_equal_cold_B"] = (
                    outputs["other_tenant"] == cold_outputs["return_B"]
                )
            if args.audit:
                saved = logs.count(b"audit: captured prefix")
                verified = logs.count(b"audit: verified restore")
                expected = sum(bool(r.get("reused")) for r in report + chat)
                expected += sum(bool(h) for row in controls for h in row["hits"])
                if not saved or not expected or verified < expected:
                    raise RuntimeError("Incomplete restore audit")
                result["audit"] = {
                    "saved": saved,
                    "verified": verified,
                    "reported_hits": expected,
                }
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
            reader.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("binary", "model"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument(
        "--compare-with",
        type=Path,
        help="Replay first on this automatic-budget reference and compare completion text in memory",
    )
    parser.add_argument("--session", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument(
        "--trace-stdin", action="store_true", help="Pipe nine tokenized cases as JSON"
    )
    parser.add_argument(
        "--timed-replays",
        type=int,
        default=0,
        help="Time streaming replays with BF16 dense and 2048-token chunks",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Only run the four public chat requests"
    )
    parser.add_argument(
        "--packed-smoke",
        action="store_true",
        help="Run two concurrent public prompts and their edits with --max-batch 2",
    )
    parser.add_argument(
        "--branch-controls",
        action="store_true",
        help="Compare B across histories and fresh tenants",
    )
    parser.add_argument(
        "--replay-boundary",
        type=int,
        help="Use the diagnostic build to force an explicit prefill boundary on B",
    )
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--max-batch", type=int, default=1)
    parser.add_argument(
        "--audit", action="store_true", help="Require the diagnostic build"
    )
    parser.add_argument("--budget-mib", type=int, default=5632)
    parser.add_argument(
        "--min-commit-mib",
        type=int,
        default=0,
        help="Wait for this much free Windows commit before each server launch",
    )
    parser.add_argument("--spill-mode", choices=("auto", "gpu", "hybrid"))
    parser.add_argument(
        "--cache-isolation",
        choices=("tenant", "off"),
        default="tenant",
        help="Use off for a control without radix page sharing or checkpoint restores",
    )
    parser.add_argument("--prefill-chunk", type=int)
    parser.add_argument(
        "--kv", choices=("fp8", "seal4", "seal42", "seal3", "seal2"), default="fp8"
    )
    parser.add_argument(
        "--bf16-dense",
        action="store_true",
        help="Match the timed replay's dense format",
    )
    parser.add_argument(
        "--slots",
        type=int,
        choices=range(33),
        metavar="N",
        help="Omit for auto on either build. Zero disables checkpoints on the fork.",
    )
    args = parser.parse_args()
    if args.min_commit_mib < 0:
        parser.error("--min-commit-mib must be nonnegative")
    if args.prefill_chunk is not None and args.prefill_chunk < 1:
        parser.error("--prefill-chunk must be positive")
    if args.packed_smoke:
        if args.max_batch != 2 or args.smoke or args.session or args.tokenizer:
            parser.error("--packed-smoke needs --max-batch 2 and no other input")
        args.smoke = True
    if args.timed_replays < 0 or (
        args.timed_replays and (args.branch_controls or args.smoke or args.audit)
    ):
        parser.error("Timed replays require a standalone trajectory")
    if args.trace_stdin and (args.session or args.tokenizer or args.smoke):
        parser.error(
            "--trace-stdin replaces --session and --tokenizer and needs a trajectory"
        )
    if (
        not args.smoke
        and not args.trace_stdin
        and (not args.session or not args.tokenizer)
    ):
        parser.error("Provide --session and --tokenizer, or use --smoke")
    if args.smoke and args.branch_controls:
        parser.error("--branch-controls needs a trajectory")
    if args.replay_boundary is not None and not args.branch_controls:
        parser.error("--replay-boundary requires --branch-controls")
    if args.compare_with is not None and (args.smoke or args.timed_replays):
        parser.error("--compare-with needs a non-timed trajectory")
    if args.cache_isolation == "off" and (
        args.slots or args.audit or args.packed_smoke or args.timed_replays
    ):
        parser.error(
            "The isolation-off control needs an untimed run and no positive slot request"
        )
    print(json.dumps(run(args), indent=2))
