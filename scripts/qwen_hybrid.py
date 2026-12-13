"""Live output, no supplied IDs. Compare lookup scheduling within one worker."""

import argparse
import hashlib
import json
from types import SimpleNamespace

from coding_bench import inputs, run, stream
from prefill_bench import CTX, WORK, setup
from profile_32k_export import write

CASES = ("256-5-0-2048-1", "256-5-0-2048-1-3-fp8")
PROFILE = "qwen4_fast-dflash2-7"


def bench(case, data):
    args = SimpleNamespace(root=WORK, tag="live-" + case, ctx=CTX, stage="main")
    folder = WORK / (args.tag + "_" + PROFILE)
    path = folder / "results.json"

    def replay(base, model, out):
        prefix = [{"role": "user", "content": data["32"]}]
        messages = [
            *prefix,
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": data["swe"]},
        ]
        rows = []
        for i, mode in enumerate(("dflash2", "hybrid", "hybrid", "dflash2")):
            prime = stream(base, model, prefix, 1, True)
            assert prime["prompt"] == 32790
            buf = bytearray()

            r = stream(
                base,
                model,
                messages,
                4096,
                True,
                output_hash=SimpleNamespace(update=buf.extend),
                qwen4_mode=mode,
            )
            assert (r["prompt"], r["cached"], r["tokens"], r["finish"]) == (
                40995,
                32768,
                4096,
                "length",
            )
            text = buf.decode("utf8")
            t = r["timings"]
            row = {
                "case": case,
                "mode": mode,
                "trial": i,
                "cached": r["cached"],
                "prompt": r["prompt"],
                "tokens": r["tokens"],
                "ttft_ms": round(1000 * r["ttft"], 2),
                "tps": round(r["tps"], 2),
                "advance": t["spec_avg_accept"],
                "total_s": round(r["elapsed"], 5),
                "distinct_512_pct": round(
                    100
                    * len({text[j : j + 512] for j in range(len(text) - 511)})
                    / (len(text) - 511),
                    2,
                ),
                "text_sha256": hashlib.sha256(buf).hexdigest(),
            }
            print(case, mode, i, row, flush=True)
            rows.append(row)
        path.write_text(json.dumps(rows), encoding="utf8")

    if not path.exists() and data is not None:
        run(args, PROFILE, data, callback=replay, configure=setup(case))
    log = (folder / "server.log").read_text(errors="replace")
    assert "replay.exe" not in log
    assert all(
        s in log
        for s in (
            "10240/10240",
            "Lattice-DDTree ON",
            "INT8 KV",
            "pf_chunk=2048",
            "Prefill settings: rows=2048 queries=256 moe=5",
        )
    )
    assert ("Resident E4M3 projections:" in log) == case.endswith("-fp8")
    return json.loads(path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", action="store_true")
    data = None if parser.parse_args().export_only else inputs()
    write("qwen-hybrid.csv", [r for case in CASES for r in bench(case, data)])
