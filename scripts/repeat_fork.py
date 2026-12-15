"""Repeat published FullTree and Seppia main comparisons from pinned builds."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import fork_bursts
from fork_results import (
    BELOW_GATE,
    CODING_REFERENCES,
    OUTPUT,
    PREFILL_CONTROLS,
    ROOT,
    RUNTIME,
    collect,
    verify,
)


def environment(options):
    if not all(k.startswith("SEPPIA_") for k in options):
        raise ValueError("Unexpected engine environment variable")
    env = {k: v for k, v in os.environ.items() if not k.startswith("SEPPIA_")}
    env.update(options)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return env


def repeat_clients(row, builds, suffix, *, execute=False, disk_root=None):
    """Send the same independent prompts, allowing a different arrival order."""
    (summary,), _ = fork_bursts.tables([row])
    prefix, count = row["tag"].rsplit("-n", 1)
    tag = f"{prefix}-{suffix}-n{count}"
    folder = builds.resolve() / row["revision"]
    host = row["host"]
    if host != "off" and not re.fullmatch(r"[1-9][0-9]*mb", host):
        raise ValueError(host)
    argv = [
        sys.executable,
        "-X",
        "utf8",
        str(ROOT / "scripts/fork_clients.py"),
        tag,
        str(folder / "seppia.exe"),
        "--revision",
        row["revision"],
        "--clients",
        count,
        "--tokens",
        str(row["max_tokens"]),
        "--ctx",
        str(row["ctx"]),
        "--park-mib",
        host[:-2] if host != "off" else "0",
    ]
    if row["budget"]:
        argv.extend(["--budget", str(row["budget"])])
    if row["hybrid"]:
        argv.append("--hybrid")
    if row["disk"]:
        if execute and disk_root is None:
            raise ValueError("Supply --disk-root on an SSD with room for the KV cache")
        argv.extend(["--disk-dir", str((disk_root or Path("DISK_ROOT")) / tag)])
    if summary["base_seed"] is not None:
        argv.extend(["--sample-seed", str(summary["base_seed"])])
    env = environment(row["options"])
    print(json.dumps({"options": row["options"], "argv": argv}), flush=True)
    if not execute:
        return
    subprocess.run(argv, cwd=ROOT, env=env, check=True)
    actual = fork_bursts.collect(tag)
    if any(
        actual[k] != row[k]
        for k in (
            "revision",
            "options",
            "host",
            "disk",
            "ctx",
            "clients",
            "budget",
            "max_tokens",
            "hybrid",
        )
    ):
        raise ValueError(f"Different service configuration for {tag}")
    by_client = {item["client"]: item for item in row["rows"]}
    for item in actual["rows"]:
        fork_bursts.check_row(item)
        original = by_client[item["client"]]
        for key in ("prefix_sha256", "fresh_sha256", "sampling", "cached"):
            if original.get(key) != item.get(key):
                raise ValueError(f"Different {key} for {tag}, client {item['client']}")
        print(
            tag,
            "client",
            item["client"],
            "same response",
            item["text_sha256"] == original["text_sha256"],
        )


def repeat(row, builds, suffix, *, execute=False):
    verify(row)
    if (
        not row["tag"].startswith(
            (
                "fork-y",
                "fork-z",
                "fork-cd-",
                "fork-r89-",
                "fork-m89-",
                "fork-s89-",
                "fork-t89-",
                "fork-b89-",
                "fork-rank125-",
                "fork-rank160-",
                *(f"fork-{key}-" for key in PREFILL_CONTROLS),
            )
        )
        or row.get("record")
        or row.get("trace")
    ):
        raise ValueError("Select an unprofiled draft study run")
    tag = row["tag"] + "-" + suffix
    folder = builds.resolve() / row["revision"]
    binary = "test-replay.exe" if row["test"] == "replay" else "seppia.exe"
    if "prefill_control" in row:
        binary = row["prefill_control"] + ".exe"
    if "sampled_rank" in row:
        binary = "rank125.exe"
    env = environment(row["options"])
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
    if "prefill_control" in row:
        args.append("--" + row["prefill_control"])
    if row["fixed"]:
        args.append("--fixed")
    if row.get("drafter") == "hybrid":
        args.append("--hybrid")
        if row["limit_suffix"]:
            args.append("--limit-suffix")
    if row.get("budget"):
        args.extend(["--budget", str(row["budget"])])
    if row["test"] == "he":
        if row["revision"] in CODING_REFERENCES and "prefill_control" not in row:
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
        if "sampling" in row:
            args.extend(["--sample-seed", str(row["sampling"]["seed"])])
            if budget := row["sampling"].get("thinking_budget_tokens"):
                args.extend(["--thinking-budget", str(budget)])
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
            "sampling",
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
            "hc_four_warps",
            "overlap_down",
            "split_up",
            "stage_down",
            "slot_range",
            "tree_io",
            "cache_limit",
            "prefill_chunk",
            "native_prefill_chunk",
            "prefill_pipeline",
            "gdn_single_stage",
            "ordered_sparse",
            "ordered_grouped",
            "prefill_scratch_bytes",
            "prefill_control",
            "sampled_rank",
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
    p.add_argument("tags", nargs="+", help="Single-run or concurrent client tags")
    p.add_argument(
        "--disk-root", type=Path, help="Parent folder for new disk KV caches"
    )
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
    bursts = {r["tag"]: r for r in json.loads(fork_bursts.MANIFEST.read_bytes())}
    unknown = set(a.tags) - runs.keys() - bursts.keys()
    if unknown:
        p.error(f"Unknown run tags {sorted(unknown)}")
    for tag in a.tags:
        if tag in bursts:
            repeat_clients(
                bursts[tag],
                a.builds,
                a.suffix,
                execute=a.execute,
                disk_root=a.disk_root,
            )
        else:
            repeat(runs[tag], a.builds, a.suffix, execute=a.execute)


if __name__ == "__main__":
    main()
