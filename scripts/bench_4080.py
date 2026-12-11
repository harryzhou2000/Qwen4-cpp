"""Measure one resident server at a time on the local RTX 4080 (Windows)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import time
from urllib.request import Request, urlopen

from tokenizers import Tokenizer
from reading_tasks import reading_turns

ROOT = Path(__file__).resolve().parents[1]


def make_prompt(tok, length, trial):
    rng = random.Random(length + trial)
    code = rng.choice(("Cedar", "Alder", "Maple", "Birch", "Willow", "Aspen")) + " " + rng.choice(
        ("Finch", "Sparrow", "Heron", "Wren", "Robin", "Lark"))
    header = f"{code} is the name of the featured garden. Here is its spring planting diary.\n"
    records = []
    for _ in range(length // 12 + 10):
        plant = rng.choice(("lavender", "tulips", "roses", "mint", "daisies", "parsley"))
        action = rng.choice(("watered", "planted", "mulched", "pruned", "measured", "tended"))
        records.append(f"On day {rng.randrange(1, 90)} volunteers {action} the {plant} in bed {rng.randrange(100)}.")
    body = tok.encode(" ".join(records), add_special_tokens=False).ids
    tail = "\nStart with the featured garden's two-word name. Then write a detailed 250-word magazine article about its spring season."
    budget = length - len(tok.encode(header + tail, add_special_tokens=False).ids)
    return header + tok.decode(body[:budget]) + tail, code


def request(base, model, prompt, limit):
    messages = [dict(role="user", content=prompt)] if isinstance(prompt, str) else prompt
    payload = dict(model=model, messages=messages, stream=True,
                   max_tokens=limit, temperature=0, reasoning_effort="off",
                   chat_template_kwargs=dict(enable_thinking=False, reasoning_effort="off"),
                   stream_options=dict(include_usage=True))
    req = Request(base + "/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    times, pieces, usage = [], [], {}
    finish, timings = None, {}
    with urlopen(req, timeout=1200) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            usage = obj.get("usage") or usage
            timings = obj.get("timings") or timings
            for choice in obj.get("choices", []):
                part = choice.get("delta", {}).get("content")
                if part:
                    times.append(time.perf_counter())
                    pieces.append(part)
                finish = choice.get("finish_reason") or finish
    if not times:
        raise RuntimeError("No visible output")
    return dict(started_s=start, ttft_s=times[0]-start, visible_span_s=times[-1]-times[0],
                elapsed_s=time.perf_counter()-start, chunks=len(times), usage=usage,
                finish=finish, timings=timings, answer="".join(pieces))


def measure(args, name, engine, base, model, length, trial, prompt, code):
    row = request(base, model, prompt, args.output)
    n = row["usage"].get("completion_tokens")
    if n is None:
        raise RuntimeError(f"{name} omitted token usage")
    span = row["visible_span_s"]
    row.update(engine=engine, mode=name, target=length, trial=trial, code=code,
               concurrency=args.concurrency, retrieved=code.casefold() in row["answer"].casefold(),
               tps=(n-1)/span if span and n > 1 else None)
    return row


def bench(args, tok, engine, mode, folder):
    # Assign a fresh port so a prior listener cannot supply an unrelated response.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"
    name = f"{engine}-{mode}"
    cmd = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
           str(ROOT / "scripts/serve.ps1"), engine, "-Gpu", "0", "-Context", str(args.context),
           "-Port", str(port)]
    if mode == "spec":
        cmd.append("-Speculative")
    elif mode != "plain":
        cmd.extend(["-Method", mode])
    cmd.extend(["-Track", args.track])
    cmd.extend(["-QwenBuild", args.qwen_build])
    if args.unsloth_quant:
        cmd.extend(["-UnslothQuant", args.unsloth_quant])
    with (folder / f"{name}.log").open("wb") as log, (folder / f"{name}-gpu.csv").open("w") as gpu:
        mon = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.used,utilization.gpu,power.draw",
                                "--format=csv,noheader,nounits", "-lms", "500"], stdout=gpu,
                               creationflags=subprocess.CREATE_NO_WINDOW)
        proc = None
        try:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1"),
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{name} exited during startup")
                try:
                    with urlopen(base + "/models", timeout=3) as response:
                        model = json.load(response)["data"][0]["id"]
                    break
                except (OSError, ValueError, IndexError):
                    time.sleep(1)
            else:
                raise TimeoutError(f"{name} startup")
            request(base, model, "Name two colors.", 8)
            for length in args.lengths:
                if args.cached_prefix:
                    for trial in range(args.trials):
                        workload = args.workloads[trial % len(args.workloads)]
                        if workload == "garden":
                            prefix, _ = make_prompt(tok, length, trial)
                            suffix, code = make_prompt(tok, args.cached_prefix, trial)
                            expected = (code,)
                        else:
                            prefix, suffix, expected = reading_turns(tok, workload, length, args.cached_prefix)
                        prime = request(base, model, prefix, 1)
                        messages = [dict(role="user", content=prefix),
                                    dict(role="assistant", content=prime["answer"]),
                                    dict(role="user", content=suffix)]
                        row = measure(args, name, engine, base, model, length, trial, messages, expected[0])
                        row.update(prime_tokens=prime["usage"]["prompt_tokens"], suffix_target=args.cached_prefix,
                                   workload=workload, expected=expected,
                                   retrieved=all(term.casefold() in row["answer"].casefold() for term in expected))
                        if args.check_cold:
                            request(base, model, "Reply with the word reset.", 4)
                            cold = request(base, model, messages, args.output)
                            row.update(cold_ttft_s=cold["ttft_s"], cold_usage=cold["usage"],
                                       cold_answer=cold["answer"],
                                       cold_text_equal=cold["answer"] == row["answer"])
                        with (folder / "requests.jsonl").open("a", encoding="utf-8") as f:
                            f.write(json.dumps(row) + "\n")
                        print(name, length, row["usage"], round(row["ttft_s"], 3), round(row["tps"], 1), flush=True)
                    continue
                prompts = [make_prompt(tok, length, i) for i in range(args.trials)]
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    for start in range(0, args.trials, args.concurrency):
                        group = prompts[start:start + args.concurrency]
                        futures = [pool.submit(measure, args, name, engine, base, model, length,
                                               start+i, prompt, code) for i, (prompt, code) in enumerate(group)]
                        for future in futures:
                            row = future.result()
                            with (folder / "requests.jsonl").open("a", encoding="utf-8") as f:
                                f.write(json.dumps(row) + "\n")
                            print(name, length, row["trial"], row["usage"].get("prompt_tokens"),
                                  row["usage"]["completion_tokens"], round(row["ttft_s"], 3),
                                  round(row["tps"] or 0, 1), row["retrieved"], flush=True)
        finally:
            if proc and proc.poll() is None:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
                proc.wait(timeout=20)
            mon.terminate()
            mon.wait(timeout=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engines", nargs="+", choices=["seppia", "llama", "qwen4_fast"],
                        default=["seppia", "llama", "qwen4_fast"])
    parser.add_argument("--modes", nargs="+", choices=["plain", "spec", "mtp", "dflash2"], default=["plain", "spec"])
    parser.add_argument("--track", choices=["iq3_xxs", "ud_iq4_xs"], default="iq3_xxs")
    parser.add_argument("--qwen-build", choices=["stock", "cached", "auto"], default="stock")
    parser.add_argument("--unsloth-quant", choices=["iq3", "iq4"])
    parser.add_argument("--result-dir", help="Create a new results directory at this path")
    parser.add_argument("--check-cold", action="store_true",
                        help="After a primed request, switch sessions then replay it and compare visible text")
    parser.add_argument("--workloads", choices=["garden", "code", "books"], nargs="+", default=["garden"],
                        help="Cycle through these tasks on primed requests")
    parser.add_argument("--cached-prefix", type=int, default=0, metavar="SUFFIX_TOKENS",
                        help="Prime each length, then append a new user turn of this size")
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 8192])
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()
    if min(args.trials, args.concurrency, args.output) < 1 or min(args.lengths) < 128:
        parser.error("Use positive trials, concurrency and output, and prompts of at least 128 tokens")
    if args.cached_prefix and (args.cached_prefix < 128 or args.concurrency != 1):
        parser.error("Primed runs require a suffix of at least 128 tokens and one client")
    if args.workloads != ["garden"] and not args.cached_prefix:
        parser.error("The reading tasks require a primed conversation")
    if args.check_cold and not args.cached_prefix:
        parser.error("Cold replay comparison requires a primed conversation")
    if max(args.lengths) + args.cached_prefix + args.output + 64 > args.context:
        parser.error("Context needs room for the prompt, chat template and output")
    folder = Path(args.result_dir) if args.result_dir else ROOT / ".runtime" / time.strftime("bench-%Y%m%d-%H%M%S")
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(folder, flush=True)
    tok = Tokenizer.from_file(str(ROOT / "models/tokenizer-compat/tokenizer.json"))
    failures = []
    for engine in args.engines:
        for mode in args.modes:
            try:
                bench(args, tok, engine, mode, folder)
            except (OSError, RuntimeError, ValueError) as error:
                failures.append(f"{engine} {mode}: {error}")
                print(failures[-1], flush=True)
    if failures:
        raise SystemExit("\n".join(failures))
