"""Paired Seppia dense/KV controls on the original IQ4 HumanEval protocol."""

import json
from concurrent.futures import ThreadPoolExecutor

from he_collect import WORK, collect, sha, tasks, user
from he_grade import CACHE, controls, extract, save

MODES = ("plain-0", "dflash2-7", "mtp-3")
CONFIGS = (("fp8", "fp8"), ("bf16", "fp8"), ("fp8", "bf16"), ("bf16", "bf16"))


def directory(mode, dense, kv):
    tag = "he" if dense == kv == "fp8" else f"precision-{dense}-{kv}"
    return WORK / f"{tag}_seppia-{mode}"


def records(rows, mode, dense, kv, build=None):
    folder = WORK / f"{build}_seppia-{mode}" if build else directory(mode, dense, kv)
    log = (folder / "server.log").read_text(errors="replace")
    assert f"dense={dense} expert=iq4_xs/q4_k | kv {kv}" in log, folder
    for i, row in enumerate(rows):
        rec = json.loads((folder / f"{i}.json").read_text())
        assert rec["task"] == i and rec["prompt_sha256"] == sha(user(row))
        assert not rec["cached"] and rec["sha256"] == sha(rec["answer"])
        yield rec, extract(row, rec["answer"])


def measure(rows, mode, dense, kv):
    def configure(cmd, out):
        cmd[cmd.index("--quant") + 1] = f"dense={dense},kv={kv}"

    collect(f"seppia-{mode}", rows, f"precision-{dense}-{kv}", configure)


if __name__ == "__main__":
    rows = tasks()
    CACHE.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {}
        for mode in MODES:
            for dense, kv in CONFIGS:
                print(mode, dense, kv, flush=True)
                if dense != "fp8" or kv != "fp8":
                    measure(rows, mode, dense, kv)
                for rec, code in records(rows, mode, dense, kv):
                    key = sha(code)
                    if key not in jobs and not (CACHE / (key + ".txt")).exists():
                        jobs[key] = pool.submit(save, code)
        for job in jobs.values():
            job.result()
    controls(rows)
