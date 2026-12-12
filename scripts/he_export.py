"""Verify local first completions and export only compact evidence."""

import csv
import json
from urllib.request import urlopen

from he_collect import PROFILES, ROOT, WORK, sha, tasks, user
from he_grade import CACHE, CODES, extract

DEST = ROOT / "docs/benchmarks/followup"
URL = "https://raw.githubusercontent.com/chenwainuo/qwen4_fast/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/benchmarks/a2a_rtx3090_longtasks/"


def write(name, rows):
    with (DEST / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def online():
    out = []
    for e in ("qwen4", "strata"):
        path = WORK / (e + ".json")
        if not path.exists():
            path.write_bytes(
                urlopen(URL + e + "_task3_humaneval164.json", timeout=30).read()
            )
        data = json.loads(path.read_bytes())
        assert data["passed"] == 151 and len(data["timeline"]) == 164
        for i, r in enumerate(data["timeline"]):
            assert r["task_id"] == f"HumanEval/{i}"
            out.append(
                {
                    "engine": e,
                    "task": i,
                    "passed": int(r["passed"]),
                    "tokens": r["tokens"],
                }
            )
    write("online.csv", out)


def export():
    rows = tasks()
    out = []
    for p in PROFILES:
        for i, r in enumerate(rows):
            rec = json.loads((WORK / ("he_" + p) / f"{i}.json").read_text())
            assert (
                rec["profile"] == p
                and rec["task"] == i
                and rec["prompt_sha256"] == sha(user(r))
            )
            assert rec["sha256"] == sha(rec["answer"]) and not rec["rchunks"]
            key = sha(extract(r, rec["answer"]))
            result = (CACHE / (key + ".txt")).read_text()
            assert result in CODES.values()
            out.append(
                {
                    "profile": p,
                    "task": i,
                    "result": result,
                    **{
                        k: rec[k]
                        for k in ("prompt", "cached", "tokens", "finish", "sha256")
                    },
                    "program_sha256": key,
                }
            )
    write("humaneval.csv", out)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    online()
    export()
