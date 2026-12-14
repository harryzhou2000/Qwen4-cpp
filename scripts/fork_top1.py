"""Exercise Qwen4 top-k=1 with and without proposals, including after a sampled reply."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from coding_bench import run, stream
from fork_results import RUNTIME, thinking_sampling
from seppia_decode import PROFILE, setup

PROMPT = (
    "Write Python code to calculate the first n Fibonacci numbers using a simple loop. "
    "Return only the Python code."
)
SETTINGS = ((0, 20), (0.8, 1), (1, 20), (0.8, 1), (0, 20))


def probe(exe, root, drafter):
    def configure(cmd, folder):
        setup("stock-int8")(cmd, folder)
        cmd[0] = str(exe)
        if drafter == "none":
            for option in ("--drafter-path", "--draft-tokens"):
                i = cmd.index(option)
                del cmd[i : i + 2]
            cmd[cmd.index("--drafter") + 1] = drafter

    def request(base, model, folder):
        replies = []
        for temp, k in SETTINGS:
            digest = hashlib.sha256()
            row = stream(
                base,
                model,
                [{"role": "user", "content": PROMPT}],
                64,
                False,
                fresh=True,
                output_hash=digest,
                sampling=dict(thinking_sampling(42), temperature=temp, top_k=k),
            )
            replies.append((digest.hexdigest(), row["tokens"], row["finish"]))
            print(drafter, temp, k, row["tokens"], digest.hexdigest()[:12], flush=True)
        return replies

    args = SimpleNamespace(root=root, tag=drafter, ctx=8192, stage="main")
    return run(args, PROFILE, None, callback=request, configure=configure)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exe", type=Path)
    p.add_argument(
        "--report", type=Path, help="Write a new CSV with full stream hashes"
    )
    p.add_argument(
        "--greedy-top1",
        action="store_true",
        help="Enable the fork's top-k=1 workaround. Omit to probe the default path.",
    )
    args = p.parse_args()
    exe = args.exe.resolve(strict=True)
    if "replay" in exe.name.lower():
        p.error("Supply an ordinary serving executable")
    for key in list(os.environ):
        if key.startswith("SEPPIA_"):
            del os.environ[key]
    if args.greedy_top1:
        os.environ["SEPPIA_QWEN4_GREEDY_TOP1"] = "1"
    os.environ.update(SEPPIA_KV_HOST_BUDGET="off", SEPPIA_PLE_PREFAULT="1")
    RUNTIME.mkdir(exist_ok=True)
    failed, rows = [], []
    binary = hashlib.sha256(exe.read_bytes()).hexdigest()
    with TemporaryDirectory(dir=RUNTIME) as folder:
        for mode in ("dflash2", "none"):
            replies = probe(exe, Path(folder), mode)
            log = (Path(folder) / (mode + "_" + PROFILE) / "server.log").read_text(
                encoding="utf8", errors="replace"
            )
            assert ("greedy head for top_k=1 enabled" in log) == args.greedy_top1
            if not replies[0] == replies[1] == replies[3] == replies[4]:
                failed.append(mode)
            for i, ((temp, k), reply) in enumerate(zip(SETTINGS, replies, strict=True)):
                digest, tokens, finish = reply
                rows.append(
                    {
                        "exe_sha256": binary,
                        "greedy_top1": int(args.greedy_top1),
                        "drafter": mode,
                        "step": i,
                        "temperature": temp,
                        "top_k": k,
                        "seed": 42,
                        "sha256": digest,
                        "tokens": tokens,
                        "finish": finish,
                        "matches_greedy": reply == replies[0],
                    }
                )
    if args.report:
        with args.report.open("x", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if failed:
        raise SystemExit(f"Top-1 diverged from greedy with {failed}")
    print("Top-1 matched greedy in both modes.")


if __name__ == "__main__":
    main()
