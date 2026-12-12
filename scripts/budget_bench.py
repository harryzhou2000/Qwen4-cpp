"""Single-board budget trials. Reuse the coding campaign's exact request path."""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

from coding_bench import ROOT, inputs, run, stream
from he_collect import PROFILES, WORK

CAP = 16384
FULL = 536576


def usage(out):
    samples = []
    for line in (out / "gpu.csv").read_text().splitlines():
        fields = line.split(",")
        if len(fields) == 4 and fields[1].strip().isdigit():
            samples.append(int(fields[1]))
    return samples


def setup(cmd, out, profile, ctx, value, grow):
    e = profile.split("-")[0]
    if e == "qwen4_fast":
        worker = (
            ".runtime/qwen4_cache/qwen4_fast_iq.exe --model models/ud_iq4_xs/qwen4_ud_iq4xs.q4iq "
            "--ple-gguf models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf --dflash models/iq3_xxs/dflash2_q4.q4iq "
            f"--max-seq {ctx} --kv int8 --serve-stdin --allow-sampling --force-vram-mb {value} --vram-reserve-mb 768"
        )
        cmd.extend(["--engine-cmd", worker])
    elif e == "seppia":
        cmd[cmd.index("--vram-budget") + 1] = f"{value}mb"
        if not grow:
            cmd.append("--no-kv-grow")
    elif e == "llama":
        cmd.extend(["--n-cpu-moe", str(value), "--cache-ram", "0", "--fit", "off"])
    elif e == "strata":
        path = Path(cmd[cmd.index("--config") + 1])
        conf = json.loads(path.read_text())
        args = conf["args"]
        args[args.index("--expert-cache") + 1] = str(value)
        args.extend(
            [
                "--expert-profile",
                str(ROOT / ".runtime/followup/qwen4-neutral.bin"),
            ]
        )
        conf["log"] = str(out / "backend.log")
        local = out / "config.json"
        local.write_text(json.dumps(conf))
        cmd[cmd.index("--config") + 1] = str(local)


def trial(a, p, data):
    e, mode, _ = p.split("-")
    params = {
        "qwen4_fast": 16384,
        "seppia": 14848,
        "strata": {"plain": 2304, "dflash2": 1920, "mtp": 1536}[mode],
        "llama": {"plain": 30, "dflash2": 34, "mtp": 36}[mode],
    }
    value = a.value if a.value is not None else params[e]
    out = a.root / (a.tag + "_" + p)
    out.mkdir(parents=True)
    begin = time.time()
    meta = {
        "profile": p,
        "value": value,
        "ctx": a.ctx,
        "start": begin,
        "depths": a.depths,
        "probe": a.probe,
        "grow": a.grow,
        "status": "starting",
    }

    def check():
        s = usage(out)
        if not s or max(s) > CAP:
            raise RuntimeError("missing telemetry or over budget")
        return max(s)

    def request(base, model, out):
        meta["ready_s"] = time.time() - begin
        print("ready", p, round(meta["ready_s"], 2), check(), flush=True)

        def measure(task, k, t, n):
            msg = []
            prime = None
            if k:
                msg = [{"role": "user", "content": data[str(k)]}]
                print("priming", p, k, flush=True)
                prime = stream(base, model, msg, 1, True)["elapsed"]
                print("primed", p, k, round(prime, 2), check(), flush=True)
                msg.append({"role": "assistant", "content": "OK"})
            msg.append({"role": "user", "content": data[task]})
            row = stream(
                base, model, msg, n, task == "swe", fresh=e == "llama" and task != "swe"
            )
            row.update(
                task=task, k=k, trial=t, limit=n, prime_s=prime, time=time.time()
            )
            with (out / "rows.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(
                p,
                task,
                k,
                t,
                row["cached"],
                row["tokens"],
                round(row["ttft"], 3),
                round(row["tps"] or 0, 1),
                check(),
                flush=True,
            )
            if k and row["cached"] - 1024 * k not in (0, 22):
                raise RuntimeError("prefix miss")
            if task != "swe" and row["cached"]:
                raise RuntimeError("unexpected HE reuse")
            if task == "swe" and not row["rchunks"]:
                raise RuntimeError("no reasoning")
            return row

        for t in range(1 if a.probe else 3):
            for i in [0] if a.probe else [0, 32, 161]:
                measure("he" + str(i), 0, t, 512)
        for k in a.depths:
            row = measure("swe", k, 0, 128 if a.probe else 4096)
            if (
                not a.probe
                and k >= 64
                and k < max(a.depths)
                and (row["prime_s"] > 300 or row["elapsed"] > 300)
            ):
                meta["status"] = "runtime limit"
                return
        meta["status"] = "ok"

    args = SimpleNamespace(
        root=a.root, tag=a.tag, stage="main", ctx=a.ctx, sample_ms=100
    )
    try:
        run(
            args,
            p,
            None,
            callback=request,
            configure=lambda cmd, o: setup(cmd, o, p, a.ctx, value, a.grow),
        )
    except Exception as exc:  # noqa: BLE001 - retain failed trial evidence before next configuration
        meta["status"] = str(exc)[:200]
        traceback.print_exc()
    finally:
        samples = usage(out)
        meta.update(peak=max(samples, default=0), samples=len(samples), end=time.time())
        if not samples or meta["peak"] > CAP:
            meta["status"] = "over budget" if samples else "no telemetry"
        (out / "summary.json").write_text(json.dumps(meta, indent=2))
        print(meta, flush=True)
    return meta["status"] == "ok"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("profiles", nargs="+", choices=PROFILES)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument(
        "--grow", action="store_true", help="Allow Seppia KV growth for diagnostics"
    )
    parser.add_argument("--ctx", type=int, default=FULL)
    parser.add_argument("--value", type=int)
    parser.add_argument(
        "--depths", type=int, nargs="*", default=[0, 32, 64, 128, 256, 512]
    )
    a = parser.parse_args()
    a.root = WORK / "budget"
    data = inputs()
    results = [trial(a, p, data) for p in a.profiles]
    sys.exit(not all(results))
