"""Run paired source controls, or export all precision results without solution text."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor

from he_collect import ROOT, WORK, collect, sha, tasks
from he_grade import CACHE, CODES, controls, save
from he_precision import CONFIGS, MODES, directory, records

TESTS = (("stock", MODES), ("bf16prefill", MODES), ("snap32", MODES[1:]))
DEST = ROOT / "docs/benchmarks/followup/precision.csv"


def extra_cases():
    for d, k in CONFIGS:
        draft = "int8" if d == "bf16" else "bf16"
        yield f"fixed-{d}-{k}", "dflash2-7", d, k, draft
    for build, modes in TESTS:
        for mode in modes:
            yield build, mode, "fp8", "fp8", "int8"


def measure(rows, b, m, d, k, draft):
    def configure(cmd, out):
        if b.startswith("fixed-"):
            cmd[cmd.index("--quant") + 1] = f"dense={d},kv={k},draft={draft}"
        else:
            cmd[0] = str(ROOT / ".runtime/seppia-ab" / (b + ".exe"))

    print(b, m, flush=True)
    collect("seppia-" + m, rows, b, configure)


def validate(rows, b, m, d, k, draft):
    if m == "dflash2-7":
        folder = directory(m, d, k) if b == "release" else WORK / f"{b}_seppia-{m}"
        log = (folder / "server.log").read_text(errors="replace")
        assert f"ring=2048, format={draft}," in log, b
    return records(rows, m, d, k, b if b != "release" else None)


def run_controls(rows):
    controls(rows)
    pending = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for case in extra_cases():
            measure(rows, *case)
            for rec, code in validate(rows, *case):
                key = sha(code)
                if key not in pending and not (CACHE / (key + ".txt")).exists():
                    pending[key] = pool.submit(save, code)
        for job in pending.values():
            job.result()


def export(rows):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(
        str(ROOT / "models/tokenizer-compat/tokenizer.json")
    )
    anchors = {}
    out = []
    cases = [
        ("release", m, d, k, "int8" if d == "fp8" else "bf16")
        for m in MODES
        for d, k in CONFIGS
    ]
    cases += list(extra_cases())
    for b, m, d, k, draft in cases:
        data = validate(rows, b, m, d, k, draft)
        for rec, code in data:
            first = tokenizer.encode(rec["answer"], add_special_tokens=False).ids[:8]
            anchor = (
                "bf16prefill"
                if b == "bf16prefill"
                else "stock"
                if b in ("stock", "snap32")
                else "release",
                d,
                k,
                rec["task"],
            )
            if m == "plain-0":
                anchors[anchor] = first
            verdict = (CACHE / (sha(code) + ".txt")).read_text()
            assert verdict in CODES.values() and not rec["rchunks"]
            assert rec["profile"] == "seppia-" + m
            out.append(
                dict(
                    build="fixed" if b.startswith("fixed-") else b,
                    dflash_draft=draft if m == "dflash2-7" else "",
                    first8_diff_from_plain=int(first != anchors[anchor]),
                    mode=m,
                    dense=d,
                    kv=k,
                    result=verdict,
                    **{
                        f: rec[f]
                        for f in ("task", "prompt", "tokens", "finish", "sha256")
                    },
                )
            )
    with DEST.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    (export if parser.parse_args().export else run_controls)(tasks())
