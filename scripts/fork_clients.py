"""Send simultaneous, independent 64K Django clients to one local Seppia worker."""

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

from coding_bench import ROOT, run, stream
from fork_bursts import DEPTH, OUTPUT, PROMPT, summarize
from fork_results import check_generation, thinking_sampling, verified_inputs
from he_collect import WORK, sha
from hybrid_copies import CopyStats
from seppia_decode import PROFILE, setup

LOG = re.compile(
    r"chat id=(\S+) prompt=(\d+) completion=(\d+) finish=(\w+) "
    r"queued_s=([\d.]+) ttft_s=([\d.]+)"
)
REUSE = re.compile(
    r"request id=(\S+) reuse=(\w+) reused=(\d+) prefilled=(\d+) generated=(\d+)"
)


def prefixes(data):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(ROOT / "models/tokenizer-compat/tokenizer.json"))

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    ids = encode(data["512"])
    assert len(ids) == 8 * DEPTH
    texts = [data["64"]]
    for i in range(1, 8):
        block = ids[i * DEPTH : (i + 1) * DEPTH]
        title = "Django repository snapshot for the following issue.\n"
        for offset in range(1, 12):
            excerpt = tok.decode(block[offset:], skip_special_tokens=False)
            if "\ufffd" in excerpt:
                continue
            start = len(block) - offset - len(encode(title))
            for delta in range(-4, 5):
                body = tok.decode(
                    block[offset : offset + start + delta], skip_special_tokens=False
                )
                text = title + body + "\n"
                if "\ufffd" not in text and len(encode(text)) == DEPTH:
                    texts.append(text)
                    break
            if len(texts) == i + 1:
                break
        if len(texts) != i + 1:
            raise ValueError(f"Cannot fit Django excerpt {i}")
    assert len({sha(v) for v in texts}) == 8
    assert all(len(encode(v)) == DEPTH for v in texts)
    assert len(encode(data["swe"])) == 8192
    return texts


def batch(base, model, messages, tokens, sample_seed):
    barrier = Barrier(len(messages))

    def client(i):
        trace = {}
        text = CopyStats()
        sampling = None if sample_seed is None else thinking_sampling(sample_seed + i)
        row = stream(
            base,
            model,
            messages[i],
            tokens,
            True,
            send_barrier=barrier,
            request_trace=trace,
            output_hash=text,
            sampling=sampling,
        )
        if sampling:
            row["sampling"] = sampling
        row.update(client=i, text_sha256=text.hexdigest(), **trace)
        print(
            "client",
            i,
            row["cached"],
            row["tokens"],
            round(row["ttft"], 3),
            round(row["tps"], 2),
            flush=True,
        )
        return row, text

    with ThreadPoolExecutor(len(messages)) as pool:
        observed = list(pool.map(client, range(len(messages))))
    start = min(r["sent"] for r, _ in observed)
    rows = []
    for r, text in observed:
        i = r["client"]
        r.update(start_s=r.pop("sent") - start, **text.summarize(messages[i]))
        r["prefix_sha256"] = sha(messages[i][0]["content"])
        r["fresh_sha256"] = sha(messages[i][-1]["content"])
        assert r["prompt"] == PROMPT
        check_generation(r, tokens)
        rows.append(r)
    return rows


def join_log(rows, log):
    assert len({r["id"] for r in rows}) == len(rows)
    chat = {m[1]: m for m in LOG.finditer(log)}
    reuse = {m[1]: m for m in REUSE.finditer(log)}
    for r in rows:
        key = r.pop("id")
        x = chat[key]
        y = reuse[key]
        assert (int(x[2]), int(x[3]), x[4]) == (PROMPT, r["tokens"], r["finish"])
        assert (int(y[3]), int(y[4]), int(y[5])) == (
            r["cached"],
            PROMPT - r["cached"],
            r["tokens"],
        )
        r.update(queued_s=float(x[5]), server_ttft_s=float(x[6]), reuse=y[2])
    rows.sort(key=lambda r: r["start_s"] + r["ttft"])
    for order, row in enumerate(rows):
        row["order"] = order + 1


def trial(args):
    if "replay" in args.exe.name.lower() or not re.fullmatch(r"[a-z0-9-]+", args.tag):
        raise ValueError("Use a live binary and a new lowercase trial tag")
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        raise ValueError("Supply the full lowercase commit ID of the server")
    if any(
        k.startswith("SEPPIA_")
        and not k.startswith(("SEPPIA_QWEN4_", "SEPPIA_DFLASH2_"))
        and k
        not in (
            "SEPPIA_PLE_PREFAULT",
            "SEPPIA_KV_HOST_BUDGET",
            "SEPPIA_KV_HOST_MIN_SLOT_MIB",
            "SEPPIA_PREFILL_CHUNK",
        )
        for k in os.environ
    ):
        raise ValueError("Use a clean environment with just the benchmark switches")
    data = verified_inputs()
    texts = prefixes(data)[: args.clients]
    if (
        args.cold
        and args.disk_dir
        or args.park_mib < 0
        or not (args.cold or args.park_mib or args.disk_dir)
    ):
        raise ValueError("Use a positive parking budget, a disk directory or --cold")
    if args.disk_dir:
        args.disk_dir.mkdir(parents=True, exist_ok=False)
    host = "off" if args.cold or not args.park_mib else f"{args.park_mib}mb"
    os.environ.update(SEPPIA_PLE_PREFAULT="1", SEPPIA_KV_HOST_BUDGET=host)
    opts = {k: v for k, v in os.environ.items() if k.startswith("SEPPIA_")}
    cfg = SimpleNamespace(
        root=WORK, tag=args.tag, ctx=args.ctx, stage="main", sample_ms=100
    )
    out = WORK / (args.tag + "_" + PROFILE)
    out.mkdir(exist_ok=False)
    primes = []

    def configure(cmd, folder):
        setup("stock-int8", hybrid=args.hybrid)(cmd, folder)
        cmd[0] = str(args.exe.resolve(strict=True))
        cmd.extend(["--max-queue", "8", "--kv-host-budget", host])
        if args.disk_dir:
            cmd.extend(
                ["--kv-disk", str(args.disk_dir.resolve()), "--kv-disk-budget", "16gb"]
            )
        if args.budget:
            cmd[cmd.index("--vram-budget") + 1] = f"{args.budget}mb"
        (folder / "settings.json").write_text(json.dumps(cmd), encoding="utf8")

    def request(base, model, folder):
        prompts = []
        for i, text in enumerate(texts):
            prefix = [{"role": "user", "content": text}]
            if not args.cold:
                prime = stream(base, model, prefix, 1, True)
                assert prime["prompt"] == DEPTH + 22 and prime["cached"] == 0
                primes.append(prime["elapsed"])
                print("prime", i, round(primes[-1], 2), flush=True)
            prompts.append(
                [
                    *prefix,
                    {"role": "assistant", "content": "OK"},
                    {"role": "user", "content": data["swe"]},
                ]
            )
        if not args.cold:
            # Park the last prefix too so every request starts from a different session.
            stream(
                base, model, [{"role": "user", "content": "Pick a color."}], 1, False
            )
        result = batch(base, model, prompts, args.tokens, args.sample_seed)
        (folder / "rows.json").write_text(json.dumps(result), encoding="utf8")
        return result

    rows = run(cfg, PROFILE, data, callback=request, configure=configure)
    log = (out / "server.log").read_text(errors="replace")
    join_log(rows, log)
    assert "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
    assert "spec_graph=ON" in log and "PLE io=ram" in log
    assert ("DFlash2 + Suffix drafter" in log) == args.hybrid
    peak = max(
        int(l.split(",")[1])
        for l in (out / "gpu.csv").read_text().splitlines()
        if l.count(",") == 3
    )
    trial = dict(
        tag=args.tag,
        revision=args.revision,
        binary_sha256=hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        budget=args.budget,
        ctx=args.ctx,
        host=host,
        disk=bool(args.disk_dir),
        options=opts,
        peak_mib=peak,
        primes_s=primes,
        hybrid=args.hybrid,
        max_tokens=args.tokens,
        rows=rows,
        **summarize(rows),
    )
    (out / "clients.json").write_text(
        json.dumps(trial, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(summarize(rows)), flush=True)
    if args.budget and peak > 16384:
        raise ValueError(f"Exceeded the board ceiling at {peak} MiB")
    if not args.cold and trial["hits"] != args.clients:
        raise ValueError("Re-prefill detected. Inspect parking limits and request log.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("exe", type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--clients", type=int, choices=[1, 2, 4, 8], required=True)
    p.add_argument("--tokens", type=int, default=OUTPUT)
    p.add_argument(
        "--sample-seed", type=int, help="Sample with this seed plus the client index"
    )
    p.add_argument("--ctx", type=int, default=536576)
    p.add_argument("--budget", type=int)
    p.add_argument("--park-mib", type=int, default=10240)
    p.add_argument(
        "--disk-dir", type=Path, help="New private cache directory for this run"
    )
    p.add_argument("--cold", action="store_true")
    p.add_argument("--hybrid", action="store_true")
    trial(p.parse_args())
