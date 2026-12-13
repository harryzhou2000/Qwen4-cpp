"""Measure DFlash2 scheduling changes on the BF16-dense Seppia reference."""

import argparse
import hashlib
import json
import re
from types import SimpleNamespace

from coding_bench import inputs, run, stream
from prefill_bench import CTX, WORK
from profile_32k_export import write

PROFILE = "seppia-dflash2-7"
CASES = ("default", "fixed", "hybrid", "hybrid-fixed")


def schedule(case):
    def configure(cmd, out):
        if "hybrid" in case:
            cmd[cmd.index("--drafter") + 1] = "hybrid"
        if "fixed" in case:
            cmd.extend(["--min-confidence", "0"])
        assert cmd[cmd.index("--quant") + 1] == "dense=bf16,kv=fp8,draft=int8"
        assert cmd[cmd.index("--draft-tokens") + 1] == "7"
        (out / "settings.json").write_text(json.dumps(cmd), encoding="utf8")

    return configure


def measure(case, data, tag):
    args = SimpleNamespace(
        root=WORK, tag=f"schedule-{tag}-{case}", ctx=CTX, stage="main"
    )
    folder = WORK / (args.tag + "_" + PROFILE)

    def callback(base, model, out):
        prefix = [{"role": "user", "content": data["32"]}]
        prime = stream(base, model, prefix, 1, True)
        messages = prefix + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": data["swe"]},
        ]
        digest = hashlib.sha256()
        r = stream(base, model, messages, 4096, True, output_hash=digest)
        r.update(prime_s=prime["elapsed"], sha256=digest.hexdigest())
        assert r["prompt"] == 40995 and r["cached"] == 32790 and r["tokens"] == 4096
        (out / "results.json").write_text(json.dumps(r), encoding="utf8")
        print(case, r["ttft"], r["tps"], r["sha256"][:12], flush=True)

    if not (folder / "results.json").exists():
        run(args, PROFILE, data, callback=callback, configure=schedule(case))


def records():
    for path in sorted(WORK.glob("schedule-*_" + PROFILE + "/results.json")):
        folder = path.parent
        _, tag, case = folder.name.split("_")[0].split("-", 2)
        rec = json.loads(path.read_bytes())
        log = (folder / "server.log").read_text(errors="replace")
        cmd = json.loads((folder / "settings.json").read_bytes())
        assert case in CASES and cmd[cmd.index("--draft-tokens") + 1] == "7"
        assert ("--min-confidence" in cmd) == ("fixed" in case)
        if "fixed" in case:
            assert cmd[cmd.index("--min-confidence") + 1] == "0"
        assert ("DFlash2 + Suffix drafter" in log) == ("hybrid" in case)
        assert (
            rec["prompt"] == 40995 and rec["cached"] == 32790 and rec["tokens"] == 4096
        )
        assert "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
        assert "ring=2048, format=int8," in log
        stats = re.findall(
            r"reused=32790 prefilled=8205 generated=4096 accept=([\d.]+)/rnd prefill=([\d.]+)s",
            log,
        )
        accept, sec = stats[-1]
        yield {
            "tag": tag,
            "case": case,
            "prompt": rec["prompt"],
            "cached": rec["cached"],
            "tokens": rec["tokens"],
            "prime_s": round(rec["prime_s"], 4),
            "prefill_ms": round(float(sec) * 1000, 2),
            "ttft_ms": round(rec["ttft"] * 1000, 2),
            "tps": round(rec["tps"], 2),
            "advance": round(float(accept) + 1, 2),
            "elapsed_s": round(rec["elapsed"], 4),
            "host_parking_disabled": int("tier_host_disabled" in log),
            "pageable_warning": int(
                "host_pin_pageable" in log or "unpinned_host" in log
            ),
            "text_sha256": rec["sha256"],
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="a")
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--export-only", action="store_true")
    args = p.parse_args()
    if not args.export_only:
        data = inputs()
        for case in args.cases:
            measure(case, data, args.tag)
    write("seppia-schedule.csv", list(records()))
