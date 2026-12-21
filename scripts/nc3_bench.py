"""Run the native NC3 CLI without an HTTP server. Store all prompts and raw outputs locally."""

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.request
from collections import Counter
from pathlib import Path
from statistics import median

from download_model import PACKS

ROOT = Path(__file__).resolve().parents[1]
TARGET = PACKS["nc3-exl3"][0]
DOC = ROOT / "docs/benchmarks/coding"
WORK = ROOT / ".runtime/nc3-native"
TASK_SHA256 = "dbf0e963b71b00e7000f43786249e5007e091500c7e32703fb05f151f82e4af6"
PILOT = (0, 32, 161)
SHARD = 8
CACHE = ["--checkpoint-slots", "4", "--cache-isolation", "tenant", "--kv-disk", "off"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


def load(path):
    return json.loads(path.read_bytes())


def tasks():
    path = ROOT / ".runtime/iq3-replication/humaneval_164.json"
    if path.is_file():
        data = path.read_bytes()
    else:
        url = "https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz"
        with urllib.request.urlopen(url, timeout=60) as response:
            compressed = response.read()
        if (
            digest(compressed)
            != "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
        ):
            raise ValueError("Unexpected HumanEval archive")
        lines = gzip.decompress(compressed).decode().splitlines()
        data = json.dumps([json.loads(line) for line in lines if line.strip()]).encode()
    if digest(data) != TASK_SHA256:
        raise ValueError("HumanEval file differs from the original campaign")
    rows = json.loads(data)
    if [r["task_id"] for r in rows] != [f"HumanEval/{i}" for i in range(164)]:
        raise ValueError("Bad task indices")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return rows


def example(name, text, cap=512):
    return {"name": name, "prompt": text, "effort": "none", "max_tokens": cap}


def he_shards():
    from he_collect import user

    rows = tasks()
    inputs = [example(f"he{i}", user(r)) for i, r in enumerate(rows)]
    hashes = load(DOC / "pilot.json")["input_sha256"]
    for i in PILOT:
        if digest(inputs[i]["prompt"].encode()) != hashes[f"he{i}"]:
            raise ValueError(f"Changed pilot input {i}")
    for i in range(0, len(inputs), SHARD):
        yield f"all{i:03}", inputs[i : i + SHARD]


def reasoning(args):
    """Smoke-test the open thinking block separately from the scored campaign."""
    inputs = [p for _, shard in he_shards() for p in shard]
    prompts = [
        dict(inputs[i], name=f"think-he{i}", effort="high", max_tokens=3072)
        for i in PILOT
    ]
    run(args, "thinking", prompts, 8192, 128, [])
    doc, rows, binary = generation_rows(
        args.work, "thinking", prompts, 8192, *renderer(args.model)
    )
    for row, item in zip(rows, doc["items"], strict=True):
        row["reasoning_chars"] = len(item["reasoning"])
        row["answer_chars"] = len(item["content"])
        if not item["reasoning"] or (not row["cap_reached"] and not item["content"]):
            raise ValueError(f"Unexpected reasoning or answer at {row['name']}")
        print(row["name"], row["generated"], row["cap_reached"], row["answer_chars"])
    save(args.work / "reasoning.json", {"binary_sha256": binary, "rows": rows})


def proof():
    items = []
    contents = ("Return True in Python", "Return 3 in Python", "print(1+1)")
    for i, s in enumerate(contents, 15):
        items.append(
            {
                "name": f"page-{i}",
                "messages": [{"role": "system", "content": s}],
                "effort": "none",
            }
        )
    items.append(example("simple", "Answer in Python: 2+2"))
    items.append(
        example(
            "human",
            'Complete in Python. Give the missing function body only.\n\ndef multiply(a: int, b: int) -> int:\n    """Return the product of a and b."""\n',
        )
    )
    items.append(
        example(
            "real-code",
            "Write a Python function has_close_elements(numbers, threshold) to check if any two list elements are strictly closer than threshold. Include negative numbers and repeated values. Return only Python code.",
        )
    )
    return items


def verified_inputs():
    from coding_inputs import inputs

    data = inputs(humaneval=tasks())
    hashes = load(DOC / "pilot.json")["input_sha256"]
    for name, expected in hashes.items():
        if digest(data[name].encode()) != expected:
            raise ValueError(f"Mismatched pilot prompt {name}")
    return data


def coding():
    data = verified_inputs()
    warm = example("warm", "What is 2 + 2?", 16)
    items = [warm] + [example(f"he{i}", data[f"he{i}"]) for i in PILOT]
    yield "he", items, 4096, 128, []
    large = [dict(row) for row in items]
    large[2]["max_tokens"] = 1536
    yield "cap", large, 4096, 128, []
    yield (
        "equal",
        [warm, large[2], large[1], dict(large[2], name="he32-replay"), large[3]],
        4096,
        128,
        CACHE,
    )
    for depth in (0, 32, 64):
        p = [warm]
        messages = []
        if depth:
            messages.append({"role": "user", "content": data[str(depth)]})
            p.append(
                {
                    "name": "prime",
                    "messages": list(messages),
                    "max_tokens": 1,
                    "effort": "none",
                }
            )
            p.append(
                example("evict", "Write a Python function that squares its input.", 8)
            )
            messages.append({"role": "assistant", "content": "OK"})
        messages.append({"role": "user", "content": data["swe"]})
        p.append(
            {
                "name": f"django-{depth}",
                "messages": messages,
                "max_tokens": 1024,
                "effort": "none",
            }
        )
        yield (
            (f"branch{depth}" if depth else "swe0"),
            p,
            (81920 if depth else 16384),
            1024,
            (CACHE if depth else []),
        )


def edges(model):
    """Use real code prefixes at the grouped-routing and prefill chunk boundaries."""
    text = verified_inputs()["swe"]
    template, tokenizer = renderer(model)
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    items = []
    for size in (511, 512, 513, 1024, 2048):
        for end in range(size - 20, size):
            prefix = tokenizer.decode(tokens[:end], skip_special_tokens=False)
            rendered = template.render(
                messages=[{"role": "user", "content": prefix}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if len(tokenizer.encode(rendered, add_special_tokens=False).ids) == size:
                items.append(example(f"prefix-{size}", prefix))
                break
        else:
            raise ValueError(f"Could not construct a {size}-token prompt")
    return items


def windows_headroom():
    import ctypes

    class Memory(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("physical", ctypes.c_ulonglong),
            ("available", ctypes.c_ulonglong),
            ("limit", ctypes.c_ulonglong),
            ("commit", ctypes.c_ulonglong),
            ("virtual", ctypes.c_ulonglong),
            ("unused", ctypes.c_ulonglong),
            ("extended", ctypes.c_ulonglong),
        ]

    state = Memory()
    state.size = ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        raise ctypes.WinError()
    return state.commit / 2**30, state.available / 2**30


def launch(cmd, log, start_gib):
    # WDDM can charge fully resident GPU weights against Windows system commit.
    deadline = time.monotonic() + 3600
    for attempt in range(1, 13):
        while (
            start_gib and windows_headroom()[0] < start_gib + min(attempt - 1, 3) * 0.25
        ):
            if time.monotonic() >= deadline:
                raise TimeoutError("Waiting for Windows commit headroom")
            time.sleep(2)
        interrupted = False
        with (
            log.open("wb") as f,
            subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT) as proc,
        ):
            try:
                if start_gib:
                    while proc.poll() is None:
                        commit, ram = windows_headroom()
                        if commit < 2.5 or ram < 1.25:
                            interrupted = True
                            proc.terminate()
                            break
                        time.sleep(0.25)
                proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
        if not interrupted:
            if proc.returncode:
                raise RuntimeError(
                    log.read_text(encoding="utf8", errors="replace")[-1500:]
                )
            return
        print(f"Stopped {log.stem} attempt {attempt} for low memory", flush=True)
        time.sleep(min(10 * attempt, 60))
    raise RuntimeError(f"Headroom stayed low for {log.stem}. Use --resume later.")


def run(args, name, items, ctx, chunk, extra, *, kv="bf16", trace=False):
    work = args.work
    prompts = work / f"{name}.json"
    output = work / (f"{name}.bin" if trace else f"{name}-out.json")
    log = work / f"{name}.log"
    cmd = [
        args.bin.resolve(),
        "validate",
        args.model.resolve(),
        "--ctx",
        str(ctx),
        "--prefill-chunk",
        str(chunk),
        "--quant",
        f"kv={kv}",
        "--prompts",
        prompts,
    ]
    if trace:
        cmd += ["--record-logits", output, "--decode-steps", "8"]
    else:
        cmd += ["--gen-tokens", "512", "--json", output, "--temperature", "0"]
    cmd += extra
    spec = {
        "args": [str(x) for x in cmd[1:]],
        "binary_sha256": args.binary_sha256,
        "device": args.device,
        "inputs": digest(json.dumps(items).encode()),
    }
    stamp = work / f"{name}.run.json"
    if (
        args.resume
        and stamp.exists()
        and output.exists()
        and log.exists()
        and load(stamp) == {**spec, "output_sha256": digest(output.read_bytes())}
    ):
        print(f"Already complete {name}", flush=True)
        return
    save(prompts, items)
    stamp.unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    print(name, flush=True)
    launch(cmd, log, (22.8 if ctx > 8192 else 22.3) if args.windows_guard else 0)
    if not output.is_file() or not output.stat().st_size:
        raise RuntimeError(f"Missing {output}")
    save(stamp, {**spec, "output_sha256": digest(output.read_bytes())})


def renderer(model):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return (
        env.from_string((model / "chat_template.jinja").read_text(encoding="utf8")),
        Tokenizer.from_file(str(model / "tokenizer.json")),
    )


def check_input(prompt, item, jinja, tokenizer):
    messages = (
        prompt["messages"]
        if "messages" in prompt
        else [{"role": "user", "content": prompt["prompt"]}]
    )
    text = jinja.render(
        messages=messages,
        enable_thinking=prompt["effort"] != "none",
        add_generation_prompt=True,
    )
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if item["name"] != prompt["name"] or ids != item["prompt_ids"]:
        raise ValueError(f"Rendered prompt mismatch at {item['name']}")
    return ids


def check_prompt(prompt, item, jinja, tokenizer):
    ids = check_input(prompt, item, jinja, tokenizer)
    if (
        tokenizer.decode(item["token_ids"], skip_special_tokens=False)
        != item["raw_text"]
    ):
        raise ValueError(f"Output decoding mismatch at {item['name']}")
    return ids


def check_trace(model, path, prompts):
    from nc3_trace import read_trace

    jinja, tokenizer = renderer(model)
    for (case, y), prompt in zip(read_trace(path), prompts, strict=True):
        check_input(prompt, case, jinja, tokenizer)
        if len(y) != 9:
            raise ValueError(f"Expected prefill and eight decode rows in {path}")


def generation_rows(work, name, prompts, ctx, template, tok, checkpoints=0):
    raw = (work / f"{name}-out.json").read_bytes()
    doc = json.loads(raw)
    if (
        doc["max_ctx_tokens"] != ctx
        or doc["model_id"] != "Nemotron-Labs-Cascade-3-30B-A3B"
    ):
        raise ValueError(f"Unexpected model or context for {name}")
    logs = (work / f"{name}.log").read_text(encoding="utf8")
    fitted = re.findall(
        r"engine: batch pool slots=(\d+) ckpt=(\d+).*?kv_pages=(\d+)/(\d+)", logs
    )
    if fitted != [("1", str(checkpoints), str(ctx // 16), str(ctx // 16))]:
        raise ValueError(
            f"Unexpected runtime slots, checkpoints or KV pages for {name}: {fitted}"
        )
    stamp = load(work / f"{name}.run.json")
    if (
        digest(raw) != stamp["output_sha256"]
        or digest(json.dumps(prompts).encode()) != stamp["inputs"]
    ):
        raise ValueError(f"Stale inputs or outputs for {name}")
    perf = [
        dict(re.findall(r"(\w+)=(\S+)", s))
        for s in logs.splitlines()
        if s.startswith("[seppia:perf]")
    ]
    rows = [
        report_row(p, r, counters, template, tok)
        for p, r, counters in zip(prompts, doc["items"], perf, strict=True)
    ]
    requested = stamp["args"][stamp["args"].index("--quant") + 1]
    if any(f"kv={r['kv']}" != requested for r in rows):
        raise ValueError(f"Requested KV format changed at runtime for {name}")
    return doc, rows, stamp["binary_sha256"]


def report_row(prompt, item, perf, jinja, tokenizer):
    ids = check_prompt(prompt, item, jinja, tokenizer)
    n = item["generated_tokens"]
    first = item["ttft_s"]
    dt = item["decode_s"]
    cache = int(perf["reused"])
    fresh = int(perf["prefilled"])
    if (
        not 0 < n <= prompt["max_tokens"]
        or n != len(item["token_ids"])
        or n != int(perf["generated"])
        or len(ids) != item["prompt_tokens"]
        or cache + fresh != len(ids)
        or item["spec_rounds"]
        or (n > 2 and not perf["decode_graph"].startswith("ON"))
    ):
        raise ValueError(f"Invalid native counters at {item['name']}")
    answer = item["raw_text"]
    row = {
        "name": item["name"],
        "kv": perf["kv_format"],
        "prompt": len(ids),
        "reused": cache,
        "fresh": fresh,
        "reuse": perf["reuse"],
        "generated": n,
        "ttft_s": first,
        "decode_s": dt,
        "tps": (n - 1) / dt if dt and n > 1 else None,
        "cap_reached": n == prompt["max_tokens"]
        and item["token_ids"][-1] not in (2, 11),
        "sha256": digest(answer.encode()),
        "graph": perf["decode_graph"],
        "vram": perf["vram"],
    }
    if item["name"].startswith("django-"):
        from hybrid_copies import CopyStats

        copies = CopyStats()
        copies.update(answer.encode())
        row["copies"] = copies.summarize(prompt["messages"])
    return row


def summarize(args):
    tpl, tok = renderer(args.model)
    report = {}
    builds = set()
    for name, prompts, ctx, chunk, extra in coding():
        slots = int(CACHE[1]) if extra else 0
        doc, rows, binary = generation_rows(
            args.work, name, prompts, ctx, tpl, tok, slots
        )
        builds.add((binary, doc["gpu_name"], rows[0]["kv"]))
        if len(builds) != 1:
            raise ValueError("Mixed builds, devices or KV policies in coding results")
        if name.startswith("branch") and (
            rows[-1]["reuse"] != "checkpoint"
            or not 0 < rows[1]["prompt"] - rows[-1]["reused"] <= 16
        ):
            raise ValueError(f"Checkpoint miss for {name}")
        if name == "equal" and (
            rows[1]["reuse"] != "none"
            or rows[3]["reuse"] != "checkpoint"
            or doc["items"][1]["token_ids"] != doc["items"][3]["token_ids"]
        ):
            raise ValueError(
                "Checkpoint continuation differed from an identically split cold run"
            )
        report[name] = {
            "gpu": doc["gpu_name"],
            "ctx": ctx,
            "chunk": chunk,
            "binary_sha256": binary,
            "checkpoints": slots,
            "rows": rows,
        }
        print(
            name,
            [
                (r["name"], r["reused"], round(r["ttft_s"], 4), round(r["tps"] or 0, 1))
                for r in rows
            ],
        )
    save(args.work / "coding.json", report)


def full_grade(args):
    from concurrent.futures import ThreadPoolExecutor

    from he_grade import IMAGE, controls, extract, grade

    # Only generated programs with public tests go to disposable, isolated containers.
    reference = tasks()
    template, tok = renderer(args.model)
    output = args.work / "grades"
    output.mkdir(exist_ok=True)
    if args.controls:
        controls(reference)

    def grade_one(row):
        i = int(row["name"][2:])
        program = extract(reference[i], row["content"])
        key = digest(program.encode())
        path = output / f"{key}.json"
        if path.exists() and load(path)["image"] == IMAGE:
            result = load(path)["result"]
        else:
            result = grade(program)
            save(path, {"image": IMAGE, "result": result})
        tokens = row["generated_tokens"]
        return {
            "id": i,
            "result": result,
            "program": key,
            "n": tokens,
            "ttft_s": row["ttft_s"],
            "decode_s": row["decode_s"],
            "capped": tokens == 512 and row["token_ids"][-1] not in (2, 11),
        }

    rows = []
    builds = set()
    for name, inputs in he_shards():
        path = args.work / f"{name}-out.json"
        if args.partial and (
            not path.is_file() or not (args.work / f"{name}.run.json").is_file()
        ):
            continue
        doc, stats, binary = generation_rows(
            args.work, name, inputs, 8192, template, tok
        )
        builds.add((binary, doc["gpu_name"], stats[0]["kv"]))
        if len(builds) != 1:
            raise ValueError("Mixed builds, devices or KV formats in HumanEval results")
        if any(r["reuse"] != "none" for r in stats):
            raise ValueError(f"Unexpected cache policy for {name}")
        rows.extend(doc["items"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        tests = list(pool.map(grade_one, rows))
    if not tests:
        raise ValueError("No outputs found")
    binary, gpu, kv = builds.pop()
    report = {
        "binary_sha256": binary,
        "gpu": gpu,
        "kv": kv,
        "image": IMAGE,
        "source": TASK_SHA256,
        "results": Counter(t["result"] for t in tests),
        "capped": sum(t["capped"] for t in tests),
        "graded": len(tests),
        "median_ttft_s": median(t["ttft_s"] for t in tests),
        "weighted_tps": sum(t["n"] - 1 for t in tests)
        / sum(t["decode_s"] for t in tests),
    }
    print(report)
    save(args.work / "humaneval.json", dict(report, tasks=tests))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "proof",
            "edges",
            "coding",
            "humaneval",
            "reasoning",
            "summarize",
            "grade",
        ),
    )
    p.add_argument("--bin", type=Path, help="Full path to the NC3 build of Seppia")
    p.add_argument("--model", type=Path, default=TARGET)
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--kv",
        choices=("bf16", "int8", "fp8"),
        default="bf16",
        help="KV format for coding and humaneval. Use a separate --work directory for each.",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--windows-guard",
        action="store_true",
        help="Wait for free commit and stop only the benchmark child under memory pressure",
    )
    p.add_argument("--controls", action="store_true")
    p.add_argument("--partial", action="store_true", help="Grade completed shards only")
    args = p.parse_args()
    if args.windows_guard and os.name != "nt":
        p.error("--windows-guard requires Windows")
    if args.kv != "bf16" and args.stage not in ("coding", "humaneval"):
        p.error("--kv is only for coding and humaneval")
    args.work = args.work.resolve()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.stage == "grade":
        return full_grade(args)
    if args.stage == "summarize":
        return summarize(args)
    if args.bin is None:
        p.error("--bin is required for inference")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.device), CUDA_DEVICE_ORDER="PCI_BUS_ID"
    )
    with args.bin.open("rb") as f:
        args.binary_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    if args.stage == "proof":
        for name, chunk, kv, extra in [
            ("proof", 128, "bf16", []),
            ("eager", 128, "bf16", ["--no-cuda-graphs"]),
            ("split", 1, "bf16", []),
            ("int8", 128, "int8", []),
            ("fp8", 128, "fp8", []),
        ]:
            run(args, name, proof(), 4096, chunk, extra, kv=kv, trace=True)
            check_trace(args.model, args.work / f"{name}.bin", proof())
        if (args.work / "proof.bin").read_bytes() != (
            args.work / "eager.bin"
        ).read_bytes():
            raise ValueError("Graph/eager trace mismatch")
        print("Graph and eager full-vocabulary traces are byte-identical")
    elif args.stage == "edges":
        from nc3_trace import compare_edges

        items = edges(args.model)
        for chunk in (128, 2048):
            run(args, f"edge-{chunk}", items, 4096, chunk, [], trace=True)
            check_trace(args.model, args.work / f"edge-{chunk}.bin", items)
        metrics = compare_edges(args.work / "edge-128.bin", args.work / "edge-2048.bin")
        save(args.work / "edges.json", metrics)
        print(
            "Chunk top-1 matches:",
            sum(m["top1"] for m in metrics),
            "/",
            sum(m["rows"] for m in metrics),
        )
    elif args.stage == "reasoning":
        reasoning(args)
    elif args.stage == "coding":
        for job in coding():
            run(args, *job, kv=args.kv)
        summarize(args)
    else:
        for tag, items in he_shards():
            run(args, tag, items, 8192, 128, [], kv=args.kv)


if __name__ == "__main__":
    main()
