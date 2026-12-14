"""Repeat published FullTree and Seppia main comparisons from pinned builds."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from fork_results import (
    BELOW_GATE,
    CODING_REFERENCES,
    OUTPUT,
    ROOT,
    RUNTIME,
    collect,
    verify,
)


def repeat(row, builds, suffix, *, execute=False):
    verify(row)
    if (
        not row["tag"].startswith(("fork-y", "fork-z", "fork-cd-"))
        or row.get("record")
        or row.get("trace")
    ):
        raise ValueError("Select an unprofiled draft study run")
    tag = row["tag"] + "-" + suffix
    folder = builds.resolve() / row["revision"]
    binary = "test-replay.exe" if row["test"] == "replay" else "seppia.exe"
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEPPIA_")}
    env.update(row["options"])
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    args = [
        sys.executable,
        "-X",
        "utf8",
        str(ROOT / "scripts/fork_bench.py"),
        row["test"],
        row["policy"],
        tag,
        str(folder / binary),
        "--revision",
        row["revision"],
    ]
    if row["fixed"]:
        args.append("--fixed")
    if row.get("drafter") == "hybrid":
        args.append("--hybrid")
        if row["limit_suffix"]:
            args.append("--limit-suffix")
    if row.get("budget"):
        args.extend(["--budget", str(row["budget"])])
    if row["test"] == "he":
        if row["revision"] in CODING_REFERENCES:
            args.append("--upstream-reference")
        elif row["changes"] or "min_pass" in row:
            args.append("--experiment")
            if "min_pass" in row:
                args.extend(["--min-pass", str(row["min_pass"])])
    if row["test"] == "live":
        args.extend(
            [
                "--depth",
                *map(str, row["depths"]),
                "--tokens",
                str(row["request_tokens"]),
            ]
        )
        args.extend(["--repeat", str(row["repeat"]), "--ctx", str(row["ctx"])])
    if row["test"] == "replay":
        args.extend(["--tape", row.get("tape", "path")])
        if row["ctx"] != 536576:
            args.extend(["--ctx", str(row["ctx"])])
    print(json.dumps({"options": row["options"], "argv": args}), flush=True)
    if not execute:
        return
    if any((RUNTIME / "followup").glob(tag + "_*")) or any(
        (RUNTIME / "prefill/replay/response").glob(tag + "-*_seppia-*")
    ):
        raise FileExistsError(f"Choose a new --suffix for {tag}")
    result = subprocess.run(args, cwd=ROOT, env=env, check=False)
    expected_failure = (
        result.returncode == BELOW_GATE
        and row["test"] == "he"
        and "--experiment" in args
        and row["rows"][0]["passed"] < row.get("min_pass", 157)
    )
    if not expected_failure:
        result.check_returncode()
    measured = collect(tag)
    verify(measured)
    if any(
        measured.get(k) != row.get(k)
        for k in (
            "options",
            "ctx",
            "fixed",
            "vram",
            "drafter",
            "limit_suffix",
            "draft_packing",
            "copy_mode",
            "branch_order",
            "frequency",
            "fixed_eight",
            "hc_eight",
            "overlap_down",
            "split_up",
            "stage_down",
            "slot_range",
            "tree_io",
            "cache_limit",
            "prefill_chunk",
            "prefill_pipeline",
            "prefill_scratch_bytes",
        )
    ):
        raise ValueError(f"Different run configuration for {tag}")
    if expected_failure:
        if measured["digest"] != row["digest"]:
            result.check_returncode()
        print(f"{tag} reproduced the recorded below-gate control")
    if row["test"] == "he":
        if measured["rows"][0]["passed"] < row["rows"][0]["passed"]:
            raise ValueError(f"{tag} scored below its recorded reference")
        if measured["digest"] != row["digest"]:
            print(f"{tag} HumanEval responses or verdicts changed")
    elif row["test"] == "live":
        for new, old in zip(measured["rows"], row["rows"], strict=True):
            print(
                tag,
                new["depth"],
                "same stream",
                new["sha256"] == old["sha256"],
                "longest repeated passage",
                new["longest_nonoverlap"],
            )
    elif row["test"] == "replay":
        for new, old in zip(measured["rows"], row["rows"], strict=True):
            for field in ("source", "ids_sha256", "prompt", "cached", "tokens"):
                if new[field] != old[field]:
                    raise ValueError(f"{tag} changed replay field {field}")
            print(
                tag,
                new["source"],
                "same speculative work",
                all(
                    new[k] == old[k]
                    for k in ("rounds", "verified_rows", "lookup_rounds")
                ),
                "tokens/s",
                new["tps"],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "builds",
        type=Path,
        help="Directory containing <full commit>/seppia.exe and test-replay.exe",
    )
    p.add_argument("tags", nargs="+", help="Run tags in fork-runs.json")
    p.add_argument(
        "--suffix", default="repeat", help="Use a fresh suffix on each repetition"
    )
    p.add_argument(
        "--execute",
        action="store_true",
        help="Run sequentially on the GPU. Default prints the commands only",
    )
    a = p.parse_args()
    if not re.fullmatch("[a-z0-9-]+", a.suffix) or len(set(a.tags)) != len(a.tags):
        p.error("Use distinct tags and a lowercase suffix")
    runs = {r["tag"]: r for r in json.loads(OUTPUT.read_bytes())}
    for tag in a.tags:
        repeat(runs[tag], a.builds, a.suffix, execute=a.execute)


if __name__ == "__main__":
    main()
