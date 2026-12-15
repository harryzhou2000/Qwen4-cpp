"""Collect first completions. No generated Python runs on the host."""

import argparse
import hashlib
import json
import sys
import time
from types import SimpleNamespace

from coding_bench import ROOT, run, stream

WORK = ROOT / ".runtime/followup"
PROFILES = [
    f"{e}-{mode}"
    for e in ("qwen4_fast", "seppia", "strata", "llama")
    for mode in ("dflash2-7", "plain-0", "mtp-3")
    if not (e == "qwen4_fast" and mode == "mtp-3")
]


def tasks():
    sys.path.insert(0, str(ROOT / ".runtime/qwen4_fast/tools"))
    import eval_accuracy

    eval_accuracy.DATA_CACHE = ROOT / ".runtime/iq3-replication"
    rows = eval_accuracy.load_humaneval()
    assert [r["task_id"] for r in rows] == [f"HumanEval/{i}" for i in range(164)]
    return rows


def user(r):
    return (
        "Complete the following Python function. Output ONLY valid Python code "
        "(either the full function or its body) inside a ```python code block, with no explanations.\n\n"
        f"```python\n{r['prompt']}```"
    )


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def collect(profile, rows, tag, configure=None, *, prime=None):
    args = SimpleNamespace(root=WORK, tag=tag, stage="he", ctx=8192)
    out = WORK / (tag + "_" + profile)

    def request(base, model, out):
        if prime is not None:
            stats = stream(base, model, [{"role": "user", "content": prime}], 1, False)
            meta = {k: stats[k] for k in ("prompt", "cached", "tokens")}
            meta["prompt_sha256"] = sha(prime)
            (out / "prime.json").write_text(json.dumps(meta), encoding="utf8")
        for i, r in enumerate(rows):
            dest = out / f"{i}.json"
            if dest.exists():
                continue
            chunks = []
            prompt = user(r)
            stats = stream(
                base,
                model,
                [{"role": "user", "content": prompt}],
                512,
                False,
                fresh=profile.startswith("llama-"),
                capture=chunks,
            )
            assert stats["finish"] and not stats["rchunks"], stats
            answer = "".join(chunks)
            stats.update(
                answer=answer,
                task=i,
                profile=profile,
                sha256=sha(answer),
                prompt_sha256=sha(prompt),
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(stats), encoding="utf8")
            tmp.replace(dest)
            print(
                profile,
                i,
                stats["cached"],
                stats["tokens"],
                stats["finish"],
                flush=True,
            )

    if not all((out / f"{i}.json").exists() for i in range(164)):
        run(args, profile, None, callback=request, configure=configure)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    rows = tasks()
    parser = argparse.ArgumentParser()
    parser.add_argument("profiles", nargs="*")
    opts = parser.parse_args()
    tag = "he"
    for profile in opts.profiles or PROFILES:
        assert profile in PROFILES
        print(time.ctime(), profile, flush=True)
        try:
            collect(profile, rows, tag)
        except (RuntimeError, OSError, ValueError, AssertionError) as exc:
            print(profile, repr(exc), file=sys.stderr, flush=True)
    if any(
        len(list((WORK / (tag + "_" + p)).glob("[0-9]*.json"))) != 164
        for p in opts.profiles or PROFILES
    ):
        sys.exit(1)
