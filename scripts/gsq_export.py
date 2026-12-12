"""Verify the new profiles and export counters and hashes without any answers."""

import csv

from coding_export import read
from gsq_bench import MODES, PACKS, SEPP, WORK, evidence
from he_collect import ROOT, sha, tasks
from he_grade import CACHE, CODES

BASE = ROOT / "docs/benchmarks"


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scores():
    results = []
    rows = tasks()
    for tag in PACKS:
        for mode in MODES:
            for rec, code in evidence(tag, mode, rows):
                grade = (CACHE / (sha(code) + ".txt")).read_text()
                assert grade in CODES.values()
                results.append(
                    dict(
                        profile=tag + "-" + mode,
                        result=grade,
                        **{
                            k: rec[k]
                            for k in (
                                "task",
                                "prompt",
                                "cached",
                                "tokens",
                                "finish",
                                "sha256",
                            )
                        },
                    )
                )
    save(BASE / "followup/gsq-accuracy.csv", results)


def measurements():
    rows = []
    for tag in [*PACKS, *SEPP]:
        engine = "seppia" if tag in SEPP else "qwen4_fast"
        for mode in SEPP.get(tag, MODES):
            folder = WORK / f"{tag}-speed_{engine}-{mode}"
            log = (folder / "server.log").read_text(errors="replace")
            if tag in SEPP:
                assert "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
                if mode.startswith("dflash"):
                    fmt = "bf16" if tag == "seppia-bf16-draft" else "int8"
                    assert f"ring=2048, format={fmt}," in log
            else:
                assert PACKS[tag] in log and "10240/10240" in log and "INT8 KV" in log
            run = list(read(folder))
            assert len(run) == 15
            rows.extend(dict(r, variant=tag) for r in run)
    save(BASE / "coding/precision-speed.csv", rows)


if __name__ == "__main__":
    scores()
    measurements()
