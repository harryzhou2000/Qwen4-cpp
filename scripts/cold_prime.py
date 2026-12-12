"""Cold Django 512K priming. Start a new server, tiny warmup, no repository history."""

import json
import time
from types import SimpleNamespace

from budget_bench import CAP, FULL, WORK, setup, usage
from coding_bench import inputs, run, stream


def cold(engine, value, data, repeat=False):
    tag = "repeat" if repeat else "low" if value else "full"
    p = engine + "-plain-0"
    root = WORK / "cold"
    out = root / (tag + "_" + p)
    if (out / "result.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(root=root, tag=tag, stage="main", ctx=FULL, sample_ms=100)

    def configure(cmd, folder):
        if value:
            setup(cmd, folder, p, FULL, value, False)

    def prime(base, model, folder):
        row = stream(base, model, [{"role": "user", "content": data["512"]}], 1, True)
        assert row["cached"] <= 22 and row["prompt"] == 524310, row
        return row

    print(time.ctime(), tag, p, flush=True)
    row = run(args, p, None, callback=prime, configure=configure)
    peak = max(usage(out))
    print(tag, p, row["cached"], row["elapsed"], peak, flush=True)
    assert not value or peak <= CAP
    row.update(profile=p, budget=16 if value else 32, peak_mib=peak)
    (out / "result.json").write_text(json.dumps(row))


if __name__ == "__main__":
    data = inputs()
    for engine, value in [
        ("qwen4_fast", 16384),
        ("strata", 2304),
        ("seppia", 14848),
        ("seppia", 0),
        ("strata", 0),
        ("qwen4_fast", 0),
        ("llama", 0),
    ]:
        try:
            cold(engine, value, data)
        except (RuntimeError, AssertionError, OSError) as exc:
            print("failed", engine, value, repr(exc), flush=True)
