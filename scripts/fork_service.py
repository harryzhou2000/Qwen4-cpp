"""Time real concurrent streaming requests and disconnect/reuse with a local fork build."""

import argparse
import hashlib
import itertools
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import quantiles
from types import SimpleNamespace

from coding_bench import inputs, run, stream
from fork_bench import PROFILE, WORK, configure
from fork_results import telemetry


class Disconnect(Exception):
    pass


def user(text):
    return {"role": "user", "content": text}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("exe", type=Path)
    p.add_argument("revision")
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    args.exe = args.exe.resolve(strict=True)
    if (
        not re.fullmatch(r"fork-[a-z0-9-]+", args.tag)
        or not re.fullmatch("[a-f0-9]{40}", args.revision)
        or args.repeat < 2
    ):
        p.error(
            "Choose a fresh run tag, full source revision and at least two repetitions"
        )
    if "replay" in args.exe.stem.lower():
        p.error("Use an ordinary serving build")
    args.fixed = False
    args.budget = None
    os.environ.update(SEPPIA_QWEN4_TREE="fulltree", SEPPIA_PLE_PREFAULT="1")
    dest = WORK / (args.tag + "_" + PROFILE)
    if dest.exists():
        p.error("Choose a fresh run tag")
    data = inputs()
    prefix = [user(data["32"])]
    follow = [*prefix, {"role": "assistant", "content": "OK"}, user(data["swe"])]
    short = [[user(data["he" + str(i)])] for i in (0, 32, 161)]
    config = SimpleNamespace(
        root=WORK, tag=args.tag, ctx=49152, stage="main", sample_ms=200
    )
    results = {
        "tag": args.tag,
        "revision": args.revision,
        "sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        "options": {
            k: v for k, v in os.environ.items() if k.startswith("SEPPIA_TREE_")
        },
        "queue": [],
        "recovery": [],
    }

    def measure(base, model, out):
        def request(messages, n, thinking):
            h = hashlib.sha256()
            arrivals = []
            result = stream(
                base,
                model,
                messages,
                n,
                thinking,
                output_hash=h,
                on_chunk=arrivals.append,
            )
            gaps = [1000 * (v - u) for u, v in itertools.pairwise(arrivals)]
            result["chunk_p95_ms"] = (
                round(quantiles(gaps, n=20, method="inclusive")[-1], 4)
                if len(gaps) > 1
                else None
            )
            result["hash"] = h.hexdigest()
            return result

        def prime():
            r = stream(base, model, prefix, 1, True)
            assert r["prompt"] == 32790

        prime()
        control = request(follow, 256, True)
        assert control["cached"] == 32790
        results["control"] = control
        short_control = request(short[0], 64, False)
        results["short"] = short_control
        with ThreadPoolExecutor(max_workers=4) as executor:
            for clients in [2, 4]:
                for trial in range(args.repeat):
                    prime()
                    first = executor.submit(request, follow, 256, True)
                    time.sleep(0.05)
                    pending = [
                        executor.submit(request, x, 64, False)
                        for x in short[: clients - 1]
                    ]
                    group = [first.result(), *[t.result() for t in pending]]
                    assert (
                        group[0]["hash"] == control["hash"]
                        and group[0]["cached"] == 32790
                    )
                    assert group[1]["hash"] == short_control["hash"]
                    log = (out / "server.log").read_text(errors="replace")
                    chats = re.findall(
                        r"chat id=\S+ prompt=(\d+) completion=(\d+) finish=\S+ queued_s=([\d.]+)",
                        log,
                    )
                    for row in group:
                        key = (str(row["prompt"]), str(row["tokens"]))
                        matches = [c for c in chats[-clients:] if c[:2] == key]
                        if len(matches) == 1:
                            row["queued_ms"] = 1000 * float(matches[0][2])
                    results["queue"].append(
                        {"clients": clients, "trial": trial, "requests": group}
                    )
                    print(
                        "clients",
                        clients,
                        "trial",
                        trial,
                        "ttft_ms",
                        [round(x["ttft"] * 1000) for x in group],
                        flush=True,
                    )
        for chunks in (1, 4, 16):
            prime()
            count = 0

            def cut(_, stop=chunks):
                nonlocal count
                count += 1
                if count == stop:
                    raise Disconnect

            try:
                stream(base, model, follow, 4096, True, on_chunk=cut)
            except Disconnect:
                closed = time.perf_counter()
            else:
                raise ValueError("expected disconnect")
            probe = request(short[0], 64, False)
            resume = time.perf_counter() - closed
            assert probe["hash"] == short_control["hash"]
            prime()
            restored = request(follow, 256, True)
            assert restored["hash"] == control["hash"] and restored["cached"] == 32790
            results["recovery"].append(
                {
                    "chunks": chunks,
                    "probe_ttft_ms": 1000 * probe["ttft"],
                    "probe_done_ms": 1000 * resume,
                    "output_match": True,
                    "reused": restored["cached"],
                }
            )
            print("recovery", results["recovery"][-1], flush=True)

    run(config, PROFILE, data, callback=measure, configure=configure(args))
    results.update(
        telemetry((dest / "server.log").read_text(encoding="utf8", errors="replace"))
    )
    (dest / "service.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
