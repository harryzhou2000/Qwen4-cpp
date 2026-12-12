"""GSQ-RCO IQ3 on qwen4_fast, plus the IQ4 Seppia dense control."""

import argparse
import json
import shlex
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from coding_bench import run
from coding_inputs import inputs
from he_collect import ROOT, WORK, collect, sha, tasks, user
from he_grade import CACHE, extract, save

MODES = ("dflash2-7", "plain-0")
IQ4_TAG = "iq4-bf16"
PACKS = {"ista": "ista.q4iq", "ista-bf16": "ista-bf16.q4iq", IQ4_TAG: "iq4-bf16.q4iq"}
SEPP = {"seppia-bf16": (*MODES, "mtp-3"), "seppia-bf16-draft": ("dflash2-7",)}
TARGET = ROOT / "models/gsq-rco"


def command(tag):
    def configure(cmd, out):
        if tag in SEPP:
            draft = "bf16" if tag == "seppia-bf16-draft" else "int8"
            cmd[cmd.index("--quant") + 1] = f"dense=bf16,kv=fp8,draft={draft}"
            return
        cmd[cmd.index("--track") + 1] = "ud_iq4_xs" if tag == IQ4_TAG else "iq3_xxs"
        n = cmd[cmd.index("--max-seq") + 1]
        path = TARGET / PACKS[tag]
        assert path.is_file()
        cmd.extend(
            [
                "--engine-cmd",
                (
                    f".runtime/qwen4_cache/qwen4_fast_iq.exe --model {shlex.quote(path.as_posix())} "
                    "--ple-gguf models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf "
                    f"--dflash models/iq3_xxs/dflash2_q4.q4iq --max-seq {n} --kv int8 "
                    "--serve-stdin --allow-sampling"
                ),
            ]
        )

    return configure


def evidence(tag, mode, rows):
    folder = WORK / f"{tag}_qwen4_fast-{mode}"
    log = (folder / "server.log").read_text(errors="replace")
    assert Path(PACKS[tag]).name in log and "INT8 KV" in log and "10240/10240" in log
    for i, r in enumerate(rows):
        rec = json.loads((folder / f"{i}.json").read_text())
        assert rec["task"] == i and rec["prompt_sha256"] == sha(user(r))
        assert (
            rec["sha256"] == sha(rec["answer"])
            and not rec["cached"]
            and not rec["rchunks"]
        )
        yield rec, extract(r, rec["answer"])


def accuracy(tag, *, collect_only=False):
    rows = tasks()
    for mode in MODES:
        collect("qwen4_fast-" + mode, rows, tag, command(tag))
    if collect_only:
        print("Saved completions for later grading", flush=True)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {}
        for mode in MODES:
            for rec, code in evidence(tag, mode, rows):
                key = sha(code)
                if key not in pending and not (CACHE / (key + ".txt")).exists():
                    pending[key] = pool.submit(save, code)
        for job in pending.values():
            job.result()
    for mode in MODES:
        n = sum(
            (CACHE / (sha(code) + ".txt")).read_text() == "pass"
            for _, code in evidence(tag, mode, rows)
        )
        print(tag, mode, n, "/164", flush=True)


def timing(tag):
    data = inputs()
    a = SimpleNamespace(
        root=WORK, tag=tag + "-speed", stage="main", depths=None, ctx=536576, repeat=1
    )
    engine = "seppia" if tag in SEPP else "qwen4_fast"
    for mode in SEPP.get(tag, MODES):
        profile = engine + "-" + mode
        dest = WORK / (a.tag + "_" + profile) / "rows.jsonl"
        if dest.exists():
            if len(dest.read_text().splitlines()) == 15:
                continue
            raise RuntimeError(f"Preserve partial run before retrying {dest}")
        run(a, profile, data, configure=command(tag))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["accuracy", "timing", "iq4-control"])
    p.add_argument("tags", nargs="*")
    p.add_argument("--collect-only", action="store_true")
    args = p.parse_args()
    if args.stage == "iq4-control":
        from gsq_pack import pack

        if args.tags:
            p.error("iq4-control runs both phases for the IQ4 control only")
        with tempfile.TemporaryDirectory(prefix="q4-bf16-") as tmp:
            PACKS[IQ4_TAG] = pack(True, iq4_dir=Path(tmp))
            accuracy(IQ4_TAG, collect_only=args.collect_only)
            timing(IQ4_TAG)
    elif not args.tags:
        p.error("Specify at least one profile")
    for tag in args.tags:
        if tag not in PACKS and tag not in SEPP:
            p.error(f"Unknown profile {tag}")
        if args.stage == "accuracy":
            if tag not in PACKS:
                p.error("Seppia accuracy already measured by he_controls.py")
            accuracy(tag, collect_only=args.collect_only)
        else:
            timing(tag)
