"""Performance-only HTTP matrix. One resident server at a time."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from coding_inputs import inputs
from swe_pilot import ROOT, D


def command(engine, method, cap, context, port):
    address = ["--host", "127.0.0.1", "--port", str(port)]
    model = str(next((ROOT / "models/UD-IQ4_XS").glob("*00001*.gguf")))
    if engine == "strata":
        terminal = D / "Strata-84b1e8307f54/terminal"
        trunk = str(D / "trunk40.gguf")
        ple = str(next((ROOT / "models/UD-IQ4_XS").glob("*00002-of*.gguf")))
        args = [
            "--pack",
            str(D / "pack"),
            "--native",
            trunk,
            "--native-dense-gguf",
            trunk,
            "--ple-gguf",
            ple,
            "--ple-io",
            "mmap",
            "--gpu",
            "0",
            "--expert-cache",
            "10240",
            "--mmap-experts",
            "--conversation-cache-mib",
            "0",
            "--prefill",
            "4096",
            "--vram-reserve-mib",
            "1536",
            "--kv",
            "int8",
            "--max-context",
            str(context),
            "--prompt-cache",
            "6",
            "--suffix-draft",
            "0",
            "--lookup-max-t",
            "0",
            "--spec",
            str(cap + 1 if cap else 2),
        ]
        if method == "mtp":
            args += ["--mtp", str(D / "mtp"), "--spec-min-p", "0.5"]
        if method == "dflash2":
            args += [
                "--draft",
                "dflash2",
                "--draft-model",
                str(D / "df.pack"),
                "--draft-tap",
                "block-input",
                "--mtp-draft-vocab",
                str(terminal / "data/draft_vocab_en.bin"),
                "--draft-fallback",
                "none",
                "--draft-conf",
                "0.35",
                "--draft-cap",
                str(cap + 1),
            ]
        config = D / f"strata-{method}-{cap}-{context}.json"
        config.write_text(
            json.dumps(
                {
                    "exe": str(D / "strata/strata.exe"),
                    "cwd": str(D),
                    "args": args,
                    "backend": "cuda",
                    "arch": "qwen4exp_q4_lite",
                    "model_name": "Qwen4-35B-A3B-UD-IQ4_XS",
                    "drafting": "manual",
                    "answer_room": False,
                    "tokenizer": str(D / "pack/tokenizer"),
                    "parallel": 1,
                    "log": str(D / f"strata-{port}.log"),
                    "max_context": context,
                }
            )
        )
        return [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            str(terminal / "serve/server.py"),
            "--engine",
            "strata",
            "--config",
            str(config),
            "--offline",
            "--no-api-key",
        ] + address
    if engine == "llama":
        cmd = [
            ".runtime/llama/llama-server.exe",
            "-m",
            model,
            "-c",
            str(context),
            "-np",
            "1",
            "--lazy-mode",
            "on",
            "--device",
            "CUDA0",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--reasoning",
            "auto",
            "-lv",
            "4",
        ] + address
        if method != "plain":
            cmd += ["--spec-type", "draft-" + method, "--spec-draft-n-max", str(cap)]
            if method == "dflash2":
                cmd += ["--spec-draft-model", "models/dflash2-gguf/dflash2.gguf"]
        return cmd
    if engine == "seppia":
        dense = os.environ.get("QWEN4_SEPPIA_DENSE", "bf16")
        if dense not in ("bf16", "fp8"):
            raise ValueError("QWEN4_SEPPIA_DENSE must be bf16 or fp8")
        cmd = [
            ".runtime/seppia/bin/seppia.exe",
            "serve",
            model,
            "--embed-host",
            "--quant",
            f"dense={dense},kv=fp8,draft=int8",
            "--ctx",
            str(context),
            "--vram-budget",
            "auto",
            "--drafter",
            "none" if method == "plain" else method,
        ] + address
        if method != "plain":
            cmd += ["--draft-tokens", str(cap)]
        if method == "dflash2":
            cmd += ["--drafter-path", "models/dflash2"]
        return cmd
    args = [
        ".runtime/qwen4_cache/tools/serve.py",
        "--models-dir",
        "models",
        "--track",
        "ud_iq4_xs",
        "--max-seq",
        str(context),
        "--kv",
        "int8",
        "--mode",
        "nospec" if method == "plain" else method,
        "--reasoning-effort",
        "off",
    ] + address
    if engine == "wsl":
        worker = (
            ".runtime/coding/qwen4_fast_iq135 --model models/ud_iq4_xs/qwen4_ud_iq4xs.q4iq --ple-gguf models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf --dflash models/iq3_xxs/dflash2_q4.q4iq --max-seq "
            + str(context)
            + " --kv int8 --serve-stdin --allow-sampling"
        )
        return (
            [
                "wsl.exe",
                "-d",
                "ubuntu",
                "--",
                "env",
                "CUDA_VISIBLE_DEVICES=0",
                "CUDA_DEVICE_ORDER=PCI_BUS_ID",
                "PYTHONPATH=.runtime/coding/pylibs",
                "LD_LIBRARY_PATH=.runtime/coding/toolkit/nvidia/cu13/lib:/usr/lib/wsl/lib",
                "python3",
                "-u",
            ]
            + args
            + ["--engine-cmd", worker]
        )
    return [sys.executable, "-X", "utf8", "-u"] + args


def stream(
    base,
    model,
    messages,
    n,
    thinking,
    fresh=False,
    capture=None,
    on_first=None,
    output_hash=None,
    qwen4_mode=None,
    on_chunk=None,
    send_barrier=None,
    request_trace=None,
    sampling=None,
    api_key=None,
):
    effort = "high" if thinking else "off"
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "top_p": 1,
        "seed": 42,
        "stream": True,
        "max_tokens": n,
        "reasoning_effort": effort,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            "reasoning_effort": effort,
            "preserve_thinking": True,
        },
    }
    if sampling is not None:
        body.update(sampling)
    if fresh:
        body["cache_prompt"] = False
    if qwen4_mode is not None:
        if qwen4_mode not in ("dflash2", "hybrid"):
            raise ValueError(qwen4_mode)
        body["qwen4_mode"] = qwen4_mode
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = Request(base + "/chat/completions", json.dumps(body).encode(), headers)
    usage, timings = {}, {}
    first = visible = nonspace = last = finish = None
    nr = nc = 0
    if send_barrier is not None:
        send_barrier.wait(timeout=30)
    start = time.perf_counter()
    if request_trace is not None:
        request_trace["sent"] = start
    try:
        response = urlopen(req, timeout=1800)
    except HTTPError as e:
        raise RuntimeError(e.read()[:500]) from e
    with response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            obj = json.loads(raw)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            if request_trace is not None and obj.get("id"):
                assert request_trace.setdefault("id", obj["id"]) == obj["id"]
            usage = obj.get("usage") or usage
            timings = obj.get("timings") or timings
            for choice in obj.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if c or r:
                    last = time.perf_counter() - start
                    if on_chunk is not None:
                        on_chunk(last)
                    if first is None and on_first:
                        on_first()
                    if output_hash is not None:
                        output_hash.update(((r or "") + (c or "")).encode("utf8"))
                    first = first or last
                    if c:
                        if capture is not None:
                            capture.append(c)
                        visible = visible or last
                        if nonspace is None and c.strip():
                            nonspace = last
                        nc += 1
                    if r:
                        nr += 1
    elapsed = time.perf_counter() - start
    tokens = usage.get("completion_tokens")
    if not tokens or (n > 1 and not first):
        raise ValueError((usage, finish, first))
    result = {
        "prompt": usage["prompt_tokens"],
        "cached": (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens", timings.get("cache_n", 0)
        ),
        "tokens": tokens,
        "ttft": first,
        "visible": visible,
        "elapsed": elapsed,
        "last": last,
        "tps": (tokens - 1) / (elapsed - first) if first and tokens > 1 else None,
        "rchunks": nr,
        "chunks": nc,
        "finish": finish,
        "timings": timings,
    }
    if "thinking_budget_tokens" in body:
        result["nonspace"] = nonspace
        result["reasoning_tokens"] = usage["completion_tokens_details"][
            "reasoning_tokens"
        ]
    return result


def cases(a):
    if a.stage in ("main", "match", "he", "check"):
        for trial in range(3):
            for i in (0, 32, 161):
                yield "he" + str(i), 0, trial, 512
    if a.stage == "he":
        return
    for k in (
        a.depths
        if a.depths is not None
        else {
            "main": [0, 32, 64, 128, 256, 512],
            "match": [0, 64],
            "cal": [64],
            "check": [0],
        }[a.stage]
    ):
        for t in range(a.repeat):
            yield "swe", k, t, 1024 if a.stage == "cal" else 4096


def run(a, profile, data, *, callback=None, configure=None):
    engine, method, cap = profile.split("-")
    context = a.ctx or (536576 if a.stage in ("main", "check") else 81920)
    out = getattr(a, "root", D) / (a.tag + "_" + profile)
    out.mkdir(exist_ok=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"
    cmd = command(engine, method, int(cap), context, port)
    if engine == "llama" and a.stage == "he":
        cmd += ["--cache-ram", "0"]
    if configure:
        configure(cmd, out)
    with (out / "server.log").open("ab") as log, (out / "gpu.csv").open("a") as gpu:
        mon = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=timestamp,memory.used,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
                "-lms",
                str(getattr(a, "sample_ms", 500)),
            ],
            stdout=gpu,
        )
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="0",
                    CUDA_DEVICE_ORDER="PCI_BUS_ID",
                    PYTHONUTF8="1",
                ),
            )
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError("startup failed " + str(proc.returncode))
                try:
                    with urlopen(base + "/models", timeout=3) as r:
                        model = json.load(r)["data"][0]["id"]
                    break
                except (OSError, ValueError, IndexError):
                    time.sleep(1)
            else:
                raise TimeoutError("startup")
            if (
                engine == "seppia"
                and "SEPPIA_PREFILL_CHUNK" in os.environ
                and "SEPPIA_QWEN4_WIDE_PREFILL" not in os.environ
            ):
                with urlopen(base + "/stats", timeout=5) as r:
                    cap = json.load(r)["prefill_chunk_tokens"]
                assert cap == int(os.environ["SEPPIA_PREFILL_CHUNK"])
                (out / "prefill-profile.json").write_text(
                    json.dumps({"prefill_chunk_tokens": cap}), encoding="utf8"
                )
            stream(
                base,
                model,
                [{"role": "user", "content": "Name two colors."}],
                getattr(a, "warmup_tokens", 8),
                False,
            )
            if callback:
                return callback(base, model, out)
            for task, k, trial, n in cases(a):
                prime = None
                messages = []
                if k:
                    messages = [{"role": "user", "content": data[str(k)]}]
                    prime = stream(base, model, messages, 1, True)
                    messages.append({"role": "assistant", "content": "OK"})
                messages.append({"role": "user", "content": data[task]})
                digest = hashlib.sha256() if getattr(a, "hash_output", False) else None
                row = stream(
                    base,
                    model,
                    messages,
                    n,
                    task == "swe",
                    fresh=a.stage == "he" and engine == "llama",
                    output_hash=digest,
                )
                if digest is not None:
                    row["text_sha256"] = digest.hexdigest()
                row.update(
                    engine=engine,
                    method=method,
                    cap=int(cap),
                    stage=a.stage,
                    task=task,
                    k=k,
                    trial=trial,
                    context=context,
                    limit=n,
                    prime_s=prime and prime["elapsed"],
                    time=time.time(),
                )
                with (out / "rows.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    profile,
                    task,
                    k,
                    trial,
                    row["prompt"],
                    row["cached"],
                    row["tokens"],
                    row["rchunks"],
                    round(row["ttft"], 3),
                    round(row["tps"] or 0, 1),
                    flush=True,
                )
                if k and row["cached"] < k * 1024 - 2100:
                    raise RuntimeError("cache miss")
        finally:
            if proc and proc.poll() is None:
                if engine == "wsl":
                    subprocess.run(
                        [
                            "wsl.exe",
                            "-d",
                            "ubuntu",
                            "--",
                            "pkill",
                            "-TERM",
                            "-f",
                            f"^python3 -u .runtime/qwen4_cache/tools/serve.py .*--port {port} ",
                        ],
                        check=False,
                    )
                    time.sleep(2)
                if proc.poll() is None:
                    subprocess.run(
                        ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                        capture_output=True,
                        check=False,
                    )
            mon.terminate()
            mon.wait()
            time.sleep(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("stage", choices=["cal", "main", "match", "he", "check"])
    p.add_argument("profiles", nargs="+")
    p.add_argument("--ctx", type=int)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--depths", nargs="*", type=int)
    a = p.parse_args()
    data = inputs()
    failed = False
    for name in a.profiles:
        print(time.ctime(), name, flush=True)
        try:
            run(a, name, data)
        except Exception:  # noqa: BLE001 - preserve other profiles and fail the batch at the end
            failed = True
            traceback.print_exc()
    if failed:
        sys.exit(1)
