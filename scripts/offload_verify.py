"""Run PR 223 verification cases against a local Seppia executable.

Prepare inputs on the benchmark host. Run inference wherever the model is
available. Return the private run directory to the benchmark host for grading.
Only the existing sandboxed HumanEval grader executes generated programs.
"""

import argparse
import hashlib
import json
import os
import re
import secrets
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen

from coding_bench import stream


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


def prepare(path):
    from fork_results import verified_inputs
    from he_collect import tasks, user
    from offload_pr import DATA, check_data

    check_data()
    code = verified_inputs()
    first = json.loads((DATA / "long.jsonl").read_bytes().splitlines()[0])
    write(
        path,
        {
            "he": [user(x) for x in tasks()],
            "prime": first["context"][:8192],
            "django": {k: code[k] for k in ("32", "64", "swe")},
        },
    )


@contextmanager
def serve(a):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_urlsafe(32)
    keyfile = a.out / ".key"
    base = f"http://127.0.0.1:{port}/v1"
    flags = {
        "SEPPIA_PLE_IO": a.ple,
        "SEPPIA_PLE_PREFAULT": "1",
        "SEPPIA_VISION": "off",
        "SEPPIA_KV_HOST_BUDGET": "off",
        "SEPPIA_PREFILL_CHUNK": str(a.chunk),
        "SEPPIA_DFLASH2_SUFFIX": "0",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": a.gpu,
    }
    if a.mode != "main":
        flags["SEPPIA_QWEN4_OFFLOAD"] = a.mode
    model_dir = a.models / "UD-IQ4_XS"
    (weights,) = model_dir.glob("*00001*.gguf")
    cmd = [
        str(a.exe.resolve(strict=True)),
        "serve",
        str(weights),
        "--embed-host",
        "--no-vision",
        "--quant",
        f"dense=bf16,kv={a.kv},draft={a.draft}",
        "--ctx",
        "8192" if a.case == "he" else "131072",
        "--vram-budget",
        f"{a.budget}mb",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--api-key-file",
        str(keyfile),
        "--drafter",
        "dflash2",
        "--draft-tokens",
        "7",
        "--drafter-path",
        str(a.models / "dflash2"),
    ]
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("SEPPIA_", "QWEN4_"))
    }
    with a.exe.open("rb") as f:
        exe_hash = hashlib.file_digest(f, "sha256").hexdigest()
    write(
        a.out / "settings.json",
        {
            "args": cmd,
            "flags": flags,
            "case": a.case,
            "mode": a.mode,
            "exe_sha256": exe_hash,
            "input_sha256": hashlib.sha256(a.inputs.read_bytes()).hexdigest(),
        },
    )
    fd = os.open(keyfile, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(key)
        with (a.out / "server.log").open("wb") as log:
            p = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, env=env | flags
            )
            try:
                for _ in range(360):
                    if p.poll() is not None:
                        raise RuntimeError(
                            f"Startup failed ({p.returncode}), see {log.name}"
                        )
                    try:
                        req = Request(
                            base + "/models", headers={"Authorization": "Bearer " + key}
                        )
                        with urlopen(req, timeout=5) as r:
                            model = json.load(r)["data"][0]["id"]
                        break
                    except OSError:
                        time.sleep(1)
                else:
                    raise TimeoutError("No model lookup within startup window")
                yield base, model, key
            finally:
                p.terminate()
                try:
                    p.wait(15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    finally:
        keyfile.unlink(missing_ok=True)


def generate(a):
    data = json.loads(a.inputs.read_bytes())
    a.out.mkdir(exist_ok=False, parents=True)
    with serve(a) as (base, model, key):

        def ask(name, text, limit, task=None):
            chunks = []
            r = stream(
                base,
                model,
                [{"role": "user", "content": text}],
                limit,
                False,
                capture=chunks,
                api_key=key,
            )
            if not r["finish"] or r["rchunks"] or not 0 < r["tokens"] <= limit:
                raise ValueError(r)
            answer = "".join(chunks)
            r.update(
                answer=answer,
                task=task,
                sha256=digest(answer),
                prompt_sha256=digest(text),
            )
            write(a.out / f"{name}.json", r)
            print(name, r["prompt"], r["cached"], r["tokens"], r["finish"], flush=True)
            if r["cached"]:
                raise ValueError(
                    "Independent cases must start with an empty prompt cache"
                )

        ask("warmup", "Name two colors.", 8)
        ask("prime", data["prime"], 1)
        if a.case == "he":
            for i, prompt in enumerate(data["he"]):
                ask(str(i), prompt, 512, i)
        else:
            for turn, depth in enumerate(("32", "64", "32", "64")):
                task = (0, 32)[turn % 2]
                prompt = (
                    "Repository excerpt for reference only:\n"
                    + data["django"][depth]
                    + "\n\nSeparate task:\n"
                    + data["he"][task]
                )
                ask(f"long-{turn}", prompt, 512, task)
                ask(f"reset-{turn}", data["he"][161], 512, 161)
    log = (a.out / "server.log").read_text(errors="replace")
    if a.mode == "adaptive" and "adaptive cache " not in log:
        raise ValueError(
            "Calibration did not run. Inspect placement before using the result."
        )
    if a.mode == "main" and "pipelined expert prefill" in log:
        raise ValueError("Unexpected offload policy on main")
    if f"PLE io={a.ple} (" not in log:
        raise ValueError("PLE placement differed from request")


def grade(folder, inputs):
    from he_collect import tasks, user
    from he_grade import CACHE, extract, save

    settings = json.loads((folder / "settings.json").read_bytes())
    if hashlib.sha256(inputs.read_bytes()).hexdigest() != settings["input_sha256"]:
        raise ValueError("Mismatched workload")
    CACHE.mkdir(exist_ok=True, parents=True)
    problems = tasks()
    data = json.loads(inputs.read_bytes())
    he = settings["case"] == "he"
    names = (
        [str(i) for i in range(164)]
        if he
        else [f"{kind}-{i}" for i in range(4) for kind in ("long", "reset")]
    )
    rows = []
    for name in names:
        row = json.loads((folder / f"{name}.json").read_bytes())
        task = (
            int(name)
            if he
            else (161 if name.startswith("reset") else (0, 32)[int(name[-1]) % 2])
        )
        text = user(problems[task])
        if name.startswith("long"):
            depth = ("32", "64")[int(name[-1]) % 2]
            text = (
                "Repository excerpt for reference only:\n"
                + data["django"][depth]
                + "\n\nSeparate task:\n"
                + text
            )
        assert row["prompt_sha256"] == digest(text) and row["task"] == task
        assert row["sha256"] == digest(row["answer"]) and not row["cached"]
        program = extract(problems[task], row["answer"])
        key = digest(program)
        path = CACHE / (key + ".txt")
        if not path.exists():
            save(program)
        verdict = path.read_text().strip()
        assert verdict in ("pass", "syntax", "exception", "assertion", "timeout")
        fields = (
            "task",
            "prompt_sha256",
            "prompt",
            "cached",
            "sha256",
            "tokens",
            "finish",
        )
        rows.append(
            dict(
                {k: row[k] for k in fields},
                name=name,
                result=verdict,
                program_sha256=key,
            )
        )
    write(folder / "graded.json", rows)
    log = (folder / "server.log").read_text(errors="replace")
    events = re.findall(
        r"qwen4: kv-(?:grow|shrink) \d+ -> \d+ tokens, moe-cache \d+ -> \d+/\d+ slots",
        log,
    )
    print(
        folder.name,
        sum(r["result"] == "pass" for r in rows),
        "/",
        len(rows),
        "resize events",
        len(events),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare").add_argument("inputs", type=Path)
    g = sub.add_parser("generate")
    g.add_argument("exe", type=Path)
    g.add_argument("inputs", type=Path)
    g.add_argument("out", type=Path)
    g.add_argument("mode", choices=["main", "off", "frequency", "adaptive"])
    g.add_argument("case", choices=["he", "cycle"])
    g.add_argument("--models", type=Path, default=Path("models"))
    g.add_argument("--gpu", default="0")
    g.add_argument("--budget", default=10752, type=int)
    g.add_argument("--chunk", default=4096, type=int)
    g.add_argument("--kv", choices=["fp8", "int8", "bf16", "seal2"], default="fp8")
    g.add_argument("--draft", choices=["int8", "bf16"], default="int8")
    g.add_argument("--ple", choices=["mmap", "ram"], default="mmap")
    check = sub.add_parser("grade")
    check.add_argument("inputs", type=Path)
    check.add_argument("out", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.inputs)
    elif args.action == "generate":
        generate(args)
    else:
        grade(args.out, args.inputs)
