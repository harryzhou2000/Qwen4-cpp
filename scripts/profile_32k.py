"""Replay the cached Django request, with optional Nsight Systems markers."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from types import SimpleNamespace

from coding_bench import ROOT, inputs, run, stream


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["seppia", "qwen4_fast"])
    p.add_argument("--trace", action="store_true")
    p.add_argument("--tokens", type=int, default=4096)
    p.add_argument("--ctx", type=int, default=536576)
    p.add_argument("--chunk2048", action="store_true")
    p.add_argument("--linear", action="store_true")
    p.add_argument(
        "--seppia-build",
        choices=[
            "stock",
            "bf16prefill",
            "tailcurve",
            "tailfork",
            "tree",
            "treecost",
            "path",
            "batch",
            "lattice",
            "resident",
            "packed",
            "ordered",
            "orderline",
        ],
    )
    p.add_argument("--tag", default="profile32")
    args = p.parse_args()
    if (args.chunk2048 or args.linear) and args.engine != "qwen4_fast":
        p.error("Chunk and tree controls require qwen4_fast")
    if args.seppia_build and args.engine != "seppia":
        p.error("The matched prefill controls require Seppia")
    if args.trace:
        import nvtx

    data = inputs()
    root = ROOT / ".runtime/profile32"
    root.mkdir(exist_ok=True)
    config = SimpleNamespace(root=root, tag=args.tag, ctx=args.ctx, stage="main")

    def configure(cmd, out):
        if args.engine == "seppia":
            cmd[cmd.index("--quant") + 1] = "dense=bf16,kv=fp8,draft=int8"
            if args.seppia_build:
                cmd[0] = str(ROOT / ".runtime/seppia-ab" / (args.seppia_build + ".exe"))
        if args.chunk2048 or args.linear:
            exe = "qwen4_fast_iq_pf2048.exe" if args.chunk2048 else "qwen4_fast_iq.exe"
            worker = (
                f".runtime/qwen4_cache/{exe} --model models/ud_iq4_xs/qwen4_ud_iq4xs.q4iq "
                "--ple-gguf models/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf "
                f"--dflash models/iq3_xxs/dflash2_q4.q4iq --max-seq {args.ctx} "
                "--kv int8 --serve-stdin --allow-sampling"
            )
            if args.linear:
                worker += " --no-tree --df-conf 0"
            cmd.extend(["--engine-cmd", worker])

    def request(base, model, out):
        messages = [{"role": "user", "content": data["32"]}]
        prime = stream(base, model, messages, 1, True)
        messages += [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": data["swe"]},
        ]
        digest = hashlib.sha256()
        with nvtx.annotate("capture32") if args.trace else nullcontext():
            if args.trace:
                time.sleep(1)
                nvtx.mark("request32")
            row = stream(
                base,
                model,
                messages,
                args.tokens,
                True,
                output_hash=digest,
                on_first=(lambda: nvtx.mark("first32")) if args.trace else None,
            )
            if args.trace:
                nvtx.mark("end32")
                time.sleep(1)
        assert row["prompt"] == 40995 and row["cached"] >= 32768, row
        result = json.dumps(
            dict(prime=prime, request=row, sha256=digest.hexdigest(), **vars(args))
        )
        (out / "request.json").write_text(result, encoding="utf8")
        print(result, flush=True)

    run(config, args.engine + "-dflash2-7", data, callback=request, configure=configure)


if __name__ == "__main__":
    main()
