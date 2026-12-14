"""Check disk checkpoint isolation across Qwen4 prefill modes and server restarts."""

import argparse
import csv
import hashlib
import os
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

from fork_bursts import SINGLE
from fork_coding import study
from fork_draft_profile import write
from fork_results import DOC, ORDERED_SPARSE, SINGLE_STAGE_GDN, verified_inputs

REPORT = DOC / "fork-4080-cache.csv"
MODE = "SEPPIA_QWEN4_GDN_SINGLE_STAGE"
SPARSE = "SEPPIA_QWEN4_ORDERED_SPARSE"
SPEED = {
    "SEPPIA_QWEN4_FIXED_EIGHT": "1",
    "SEPPIA_QWEN4_HC_EIGHT": "1",
    "SEPPIA_QWEN4_TREE_IO": "direct",
}


def launches(ordered):
    keys = [(False, False), (True, False)]
    if ordered:
        keys.extend(((False, True), (True, True)))
    return [(a, b, False) for a, b in keys] + [(a, b, True) for a, b in reversed(keys)]


def measure(exe, root, ordered):
    from coding_bench import run, stream
    from seppia_decode import PROFILE, setup

    if any(k.startswith("SEPPIA_") for k in os.environ):
        raise ValueError("Use a fresh shell without SEPPIA_* overrides")
    data = verified_inputs()
    prompt = data["32"][:16384]
    cache = root / "kv"
    cache.mkdir()
    binary = hashlib.sha256(exe.read_bytes()).hexdigest()

    def configure(cmd, folder):
        setup("stock-int8")(cmd, folder)
        cmd[0] = str(exe)
        cmd.extend(
            [
                "--kv-host-budget",
                "off",
                "--kv-disk",
                str(cache),
                "--kv-disk-budget",
                "1gb",
            ]
        )

    def request(base, model, folder):
        digest = hashlib.sha256()
        result = stream(
            base,
            model,
            [{"role": "user", "content": prompt}],
            64,
            True,
            output_hash=digest,
        )
        stream(base, model, [{"role": "user", "content": "Pick a color."}], 1, False)
        return result, digest.hexdigest()

    os.environ["SEPPIA_PLE_PREFAULT"] = "1"
    for i, (single, sparse, fast) in enumerate(launches(ordered)):
        for name, enabled in ((MODE, single), (SPARSE, sparse)):
            os.environ.pop(name, None)
            if enabled:
                os.environ[name] = "1"
        if fast:
            os.environ.update(SPEED)
        cfg = SimpleNamespace(root=root, tag=f"test-{i}", ctx=16384, stage="main")
        r, output = run(cfg, PROFILE, data, callback=request, configure=configure)
        log = (root / f"{cfg.tag}_{PROFILE}" / "server.log").read_text(errors="replace")
        assert ("single-stage GDN prefill enabled" in log) == single
        assert ("ordered sparse prefill enabled" in log) == sparse
        assert ("fixed eight-row S8TC enabled" in log) == fast
        assert ("fixed eight-row HC enabled" in log) == fast
        assert ("tree I/O=direct" in log) == fast
        reuse = "parked" if r["cached"] else "none"
        assert (
            f"reuse={reuse} reused={r['cached']} prefilled={r['prompt'] - r['cached']} generated={r['tokens']}"
            in log
        )
        row = {
            "revision": ORDERED_SPARSE if ordered else SINGLE_STAGE_GDN,
            "exe_sha256": binary,
            "launch": i + 1,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "single_stage": int(single),
            "ordered_sparse": int(sparse),
            "speed": int(fast),
            "prompt": r["prompt"],
            "cached": r["cached"],
            "tokens": r["tokens"],
            "reuse": reuse,
            "namespaces": len({p.name.split("_")[0] for p in cache.glob("*.kv")}),
            "output_sha256": output,
        }
        print(row, flush=True)
        yield row


def check(rows, published, ordered):
    order = launches(ordered)
    revision = ORDERED_SPARSE if ordered else SINGLE_STAGE_GDN
    assert len(rows) == len(order)
    for field in ("revision", "exe_sha256", "prompt_sha256", "prompt"):
        assert len({r[field] for r in rows}) == 1
    if published:
        assert rows[0]["exe_sha256"] in {
            r["exe_sha256"]
            for r in study(SINGLE)
            if r["revision"] == revision and r["test"] == "he"
        }
    for i, ((single, sparse, fast), r) in enumerate(zip(order, rows, strict=True)):
        assert r["revision"] == revision and int(r["launch"]) == i + 1
        assert int(r["ordered_sparse"]) == sparse
        assert (int(r["single_stage"]), int(r["speed"])) == (single, fast)
        assert int(r["namespaces"]) == min(len(order) // 2, i + 1)
        assert int(r["prompt"]) > 2048 and int(r["tokens"]) == 64
        assert int(r["cached"]) == (int(r["prompt"]) - 4 if fast else 0)
        assert r["reuse"] == ("parked" if fast else "none")
        for field in ("exe_sha256", "prompt_sha256", "output_sha256"):
            assert re.fullmatch("[0-9a-f]{64}", r[field])
        assert (
            r["output_sha256"] == rows[int(single) + 2 * int(sparse)]["output_sha256"]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", type=Path, metavar="EXE")
    action.add_argument("--check", action="store_true")
    parser.add_argument(
        "--scratch", type=Path, help="Parent of a private temporary directory"
    )
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--ordered",
        action="store_true",
        help="Check both sparse policies as well as GDN",
    )
    args = parser.parse_args()
    if not args.report:
        args.report = DOC / "fork-4080-cache-ordered.csv" if args.ordered else REPORT
    if args.run:
        exe = args.run.resolve(strict=True)
        if "replay" in exe.stem.lower():
            parser.error("Use the ordinary server binary")
        with tempfile.TemporaryDirectory(dir=args.scratch) as root:
            rows = list(measure(exe, Path(root), args.ordered))
        check(rows, False, args.ordered)
        write(args.report, rows)
    else:
        with args.report.open(encoding="ascii") as f:
            check(list(csv.DictReader(f)), True, args.ordered)
    print(
        f"Verified {len(launches(args.ordered)) // 2} separate disk namespaces and cross-process reuse."
    )


if __name__ == "__main__":
    main()
