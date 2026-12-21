"""Benchmark the pinned llama.cpp Glimmer build on the frozen Qwen4 coding tasks."""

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
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from coding_bench import cases, stream
from download_model import PACKS
from fork_results import DOC, thinking_sampling, verified_inputs
from hybrid_copies import CopyStats
from swe_pilot import ROOT

WORK = ROOT / ".runtime/glimmer"
SERVER = WORK / "llama/llama-server.exe"
MODEL = "muse-glimmer-1.5-30b"
PACK = "glimmer-1.5-int4"
CTX = 536576  # Same allocation as the original Qwen4 coding matrix.
DRAFT = 15  # Block size 16 includes the anchor.
DIRECT = (
    "You are solving a coding task without tools. Send no progress updates. "
    "Put the complete unified diff, regression test and explanation in your final reply to the user."
)


def load_inputs():
    data = verified_inputs()
    hashes = json.loads((DOC / "pilot.json").read_bytes())["input_sha256"]
    for task in ("he0", "he32", "he161"):
        if hashlib.sha256(data[task].encode()).hexdigest() != hashes[task]:
            raise ValueError(f"HumanEval input {task} differs from pilot.json")
    return data


def command(port, plain):
    directory, _, _, names = PACKS[PACK]
    target, draft, _ = [directory / name for name in names]
    for path in (SERVER, target) if plain else (SERVER, target, draft):
        if not path.is_file():
            raise FileNotFoundError(path)
    cmd = [
        str(SERVER),
        "-m",
        str(target),
        "--alias",
        MODEL,
        "--offline",
        "--no-ui",
        "--no-mmproj",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        "CUDA0",
        "-ngl",
        "all",
        "--fit",
        "off",
        "-fa",
        "on",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-np",
        "1",
        "-c",
        str(CTX),
        "--cache-ram",
        "0",
        "--no-context-shift",
        "-lv",
        "4",
    ]
    if not plain:
        cmd += [
            "--spec-type",
            "draft-dflash2",
            "--spec-draft-model",
            str(draft),
            "--spec-draft-device",
            "CUDA0",
            "-ngld",
            "all",
            "--spec-draft-n-max",
            str(DRAFT),
        ]
    return cmd


@contextmanager
def process(*args, **kwargs):
    proc = subprocess.Popen(*args, **kwargs)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def check_server(proc, base, key, log, plain):
    req = Request(base + "/models", headers={"Authorization": "Bearer " + key})
    deadline = time.monotonic() + 240
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            with urlopen(req, timeout=3) as r:
                if json.load(r)["data"][0]["id"] == MODEL:
                    break
        except (OSError, ValueError, IndexError):
            pass
        time.sleep(0.5)
    else:
        raise RuntimeError(f"Server startup failed. See {log}")

    startup = log.read_text(encoding="utf8", errors="replace")
    expected = [
        "offloaded 53/53 layers to GPU",
        f"n_ctx_slot = {CTX}",
        "K (q8_0)",
        "V (q8_0)",
    ]
    if not plain:
        expected += [
            "offloaded 6/6 layers to GPU",
            "implementation 'draft-dflash2'",
            f"n_max={DRAFT},",
            "block_size=16,",
        ]
    for marker in expected:
        if marker not in startup:
            raise RuntimeError(f"Missing {marker!r} in {log}")


@contextmanager
def worker(out, args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"
    key = secrets.token_urlsafe(32)
    cmd = command(port, args.plain)
    card = ["nvidia-smi", "-i", str(args.gpu)]
    gpu = subprocess.check_output(
        [
            *card,
            "--query-gpu=uuid,name,driver_version,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, device = gpu.split(", ", 1)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    env.update(
        LLAMA_API_KEY=key, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid
    )
    print(f"GPU {args.gpu}: {device}", flush=True)
    log = out / "server.log"
    monitor = [
        *card,
        "--query-gpu=timestamp,memory.used,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
        "-lms",
        "500",
    ]
    version = subprocess.check_output(
        [str(SERVER), "--version"], env=env, stderr=subprocess.STDOUT, text=True
    )
    if "build 13580, commit 5e6424ef9" not in version:
        raise RuntimeError(
            "Unexpected llama.cpp version. Run scripts/prepare-glimmer.ps1"
        )
    meta = {
        "version": version.strip(),
        "command": cmd,
        "gpu": device,
        "pack": PACK,
        "revision": PACKS[PACK][2],
        "options": vars(args),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    with (
        log.open("wb") as output,
        (out / "gpu.csv").open("w") as gpu_log,
        process(monitor, stdout=gpu_log),
        process(
            cmd,
            cwd=WORK,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
        ) as proc,
    ):
        check_server(proc, base, key, log, args.plain)
        yield base, key


def settings(effort, seed, sample=False):
    # Glimmer 1.5 only accepts low, medium, high and xhigh.
    params = (
        thinking_sampling(seed)
        if sample
        else {"temperature": 0, "top_p": 1, "seed": seed}
    )
    return dict(
        params,
        reasoning_effort=effort,
        chat_template_kwargs={"reasoning_effort": effort, "current_date": "2026-12-21"},
    )


def validate(row, prime, plain):
    timings = row["timings"]
    if (
        row["cached"] != timings["cache_n"]
        or row["prompt"] != row["cached"] + timings["prompt_n"]
    ):
        raise ValueError("Inconsistent cached and evaluated prompt counts")
    if prime:
        if (
            prime["cached"]
            or not prime["prompt"] - 128 <= row["cached"] <= prime["prompt"]
        ):
            raise ValueError(
                f"Prefix miss or non-cold prime: {prime['prompt']} -> {row['cached']}"
            )
    elif row["cached"]:
        raise ValueError("Unexpected reuse on a fresh request")
    if not row["tps"] or row["finish"] not in ("stop", "length"):
        raise ValueError("Incomplete stream")
    drafted = timings.get("draft_n", 0)
    accepted = timings.get("draft_n_accepted", 0)
    if (
        not 0 <= accepted <= drafted
        or (plain and drafted)
        or (not plain and not drafted)
    ):
        raise ValueError(f"Unexpected draft counters {accepted}/{drafted}")


def measure(args, data, out, base, key):
    def ask(messages, n, params, fresh, stats=None, capture=None):
        return stream(
            base,
            MODEL,
            messages,
            n,
            True,
            fresh=fresh,
            sampling=params,
            output_hash=stats,
            capture=capture,
            api_key=key,
        )

    ask(
        [{"role": "user", "content": "Name two colors."}],
        32,
        settings("low", args.seed),
        True,
    )
    for task, depth, trial, limit in cases(args):
        swe = task == "swe"
        if not swe and args.skip_he:
            continue
        params = settings("high" if swe else "low", args.seed, swe and not args.greedy)
        messages = []
        if swe and args.direct:
            messages.append({"role": "system", "content": DIRECT})
        if swe and args.budget:
            params["reasoning_budget_tokens"] = args.budget
        prime = None
        if depth:
            messages.append({"role": "user", "content": data[str(depth)]})
            prime = ask(messages, 1, params, True)
            print(
                f"primed {depth}K: {prime['prompt']} tokens in {prime['elapsed']:.2f}s",
                flush=True,
            )
            messages.append({"role": "assistant", "content": "OK"})
        messages.append({"role": "user", "content": data[task]})
        stats = CopyStats()
        content = []
        row = ask(messages, limit, params, not depth, stats, content)
        validate(row, prime, args.plain)
        # Glimmer can stream a progress update as content and then end its turn.
        # Count unified-diff hunks separately from the first visible message.
        visible_text = "".join(content)
        hunks = len(
            re.findall(r"(?m)^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", visible_text)
        )
        row.update(
            task=task,
            k=depth,
            trial=trial,
            limit=limit,
            direct=swe and args.direct,
            prime=prime,
            fresh=row["prompt"] - row["cached"],
            sampling=params,
            visible_chars=len(visible_text),
            diff_hunks=hunks,
            text_sha256=stats.hexdigest(),
            repetition=stats.summarize(messages),
        )
        with (out / "rows.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(row), file=f)
        visible = f"{row['visible']:.3f}s" if row["visible"] is not None else "none"
        print(
            f"{task} {depth}K #{trial}: {row['cached']} cached + {row['fresh']} new, "
            f"TTFT {row['ttft']:.3f}s, {row['tokens']} tokens, {row['tps']:.1f} tok/s, "
            f"first content {visible}, {len(visible_text)} chars, {hunks} hunks, {row['finish']}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0, help="Physical nvidia-smi index")
    p.add_argument(
        "--depths",
        nargs="*",
        type=int,
        choices=[0, 32, 64, 128, 256, 512],
        default=[32, 64],
        help="Qwen4 prefix labels in K, empty for HumanEval only",
    )
    p.add_argument("--skip-he", action="store_true", help="Run only the Django prompts")
    p.add_argument(
        "--direct",
        action="store_true",
        help="Separate Django diagnostic with a system instruction to skip progress updates",
    )
    p.add_argument(
        "--greedy",
        action="store_true",
        help="Use the original greedy Django matrix settings",
    )
    p.add_argument(
        "--budget",
        type=int,
        metavar="N",
        help="Django reasoning budget inside 4096 output tokens (default unrestricted)",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeat", type=int, default=1, help="Repetitions per Django depth")
    p.add_argument(
        "--plain", action="store_true", help="Control with speculation disabled"
    )
    p.set_defaults(stage="main")
    args = p.parse_args()
    if args.budget is not None and not 1 <= args.budget < 4096:
        p.error("Django reasoning budget must be between 1 and 4095")
    if (
        args.gpu < 0
        or args.repeat < 1
        or not 0 <= args.seed < 2**31
        or (args.skip_he and not args.depths)
    ):
        p.error("Invalid GPU, repeat, seed or empty workload")
    data = load_inputs()
    WORK.mkdir(parents=True, exist_ok=True)
    out = Path(
        tempfile.mkdtemp(prefix="plain-" if args.plain else "dflash2-", dir=WORK)
    )
    print(out, flush=True)
    with worker(out, args) as (base, key):
        measure(args, data, out, base, key)


if __name__ == "__main__":
    main()
