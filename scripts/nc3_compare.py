"""Validate matched native NC3 runs, preserve hashes and timings and omit generated text."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

import nc3_bench as bench
from he_grade import CODES, IMAGE, extract


def first_diff(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        None if len(a) == len(b) else min(len(a), len(b)),
    )


def write_csv(path, rows):
    if rows:
        with path.open("w", encoding="utf8", newline="") as f:
            cols = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def sha_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def spec_proof(path):
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    if text.count("model_spec_nemotronh: PASS") != 1:
        raise ValueError("Expected one successful native speculative test")

    def counters(prefix):
        line = next((line for line in text.splitlines() if line.startswith(prefix)), "")
        return {
            key: float(value) if "." in value else int(value)
            for key, value in re.findall(r"(\w+)=(-?\d+(?:\.\d+)?)", line)
        }

    spec = counters("rounds=")
    warm = counters("warm verifier ")
    parked = counters("parked prefix=")
    reopened = counters("disk reopen ")
    shapes = counters("verify_mask=")
    placement = re.search(
        r"gpu_expert_slots=(\d+) spilled_layers=(\d+) min_live=(\d+)", text
    )
    draft = re.search(
        r"dflash2: loaded 5 layers, block=8, ring=2048, format=(\w+).*?codebooks=(\w+)",
        text,
    )
    if (
        not placement
        or not draft
        or spec.get("rounds", 0) <= 0
        or spec["rounds"] != sum(spec[k] for k in ("zero", "partial", "full"))
        or not 0 < spec["accepted"] <= spec["proposed"] <= 7 * spec["rounds"]
        or warm.get("captures") != 0
        or warm["replays"] < spec["rounds"]
        or parked.get("matched") != 32
        or parked["branch"] - parked["prefix"] != 24
        or (
            reopened
            and (reopened["prefix"] != parked["prefix"] or reopened["matched"] != 32)
        )
        or (shapes and (shapes["verify_mask"] != 255 or shapes["rollback_mask"] != 127))
    ):
        raise ValueError("Inconsistent native speculative proof")
    return {
        "draft": draft[1],
        "codebooks": draft[2],
        "gpu_slots": int(placement[1]),
        "spill_layers": int(placement[2]),
        "min_live": int(placement[3]),
        "spec": spec,
        "warm": warm,
        "parked": parked,
        "disk": reopened,
        "shapes": shapes,
    }


def proof_summary(paths, replays, spec_logs=(), *, oracle=None, pilot=None):
    """Check complete native logit blobs against the independent reference's input."""
    expected = bench.load(oracle or bench.ROOT / "docs/benchmarks/nc3/ref-int8.json")[0]
    if not (
        expected["kv"] == "int8"
        and expected["pass"]
        and expected["rows"] == 54
        and expected["cos"] > 0.99
        and 0 <= expected["kl"] < 0.1
    ):
        raise ValueError("Expected a passing independent INT8-KV replay of all 54 rows")
    result = {"traces": {}, "verify": {}}
    for label, filename in (arg.split("=", 1) for arg in paths):
        digest = sha_file(Path(filename))
        if label in result["traces"] or digest != expected["sha256"]:
            raise ValueError(f"Duplicate or changed full-logit trace at {label}")
        result["traces"][label] = {"rows": expected["rows"], "sha256": digest}
    for label, filename in (arg.split("=", 1) for arg in replays):
        record = bench.load(Path(filename))
        if not pilot:
            raise ValueError("Zero-margin replay needs a validated target-only pilot")
        counts = [(item["name"], len(item["token_ids"])) for item in pilot["items"]]
        if (
            label in result["verify"]
            or not record["pass"]
            or record["tie_margin"] != 0
            or record["max_gap"] != 0
            or record["non_argmax"] != 0
            or record["tokens"] != sum(n for _, n in counts)
            or [(r["name"], r["tokens"]) for r in record["cases"]] != counts
            or any(
                r["non_argmax"] or r["max_gap"] or r["first_diff"] != -1
                for r in record["cases"]
            )
        ):
            raise ValueError(
                f"Duplicate or failed zero-margin greedy replay at {label}"
            )
        result["verify"][label] = record
    for label, filename in (arg.split("=", 1) for arg in spec_logs):
        if label in result.setdefault("speculative", {}):
            raise ValueError(f"Duplicate speculative proof at {label}")
        result["speculative"][label] = spec_proof(filename)
    return result


def read_job(work, template, tok, job):
    name, prompts, ctx, chunk, options = job
    stamp = bench.load(work / f"{name}.run.json")
    args = stamp["args"]
    for flag, expected in [
        ("--ctx", str(ctx)),
        ("--prefill-chunk", str(chunk)),
        ("--temperature", "0"),
        ("--quant", "kv=int8"),
    ]:
        if flag not in args or args[args.index(flag) + 1] != expected:
            raise ValueError(f"Different {flag} at {name}")
    cp = int(bench.CACHE[1]) if options else 0
    if options and not any(
        args[i : i + len(options)] == options for i in range(len(args))
    ):
        raise ValueError(f"Missing reuse policy for {name}")
    doc, rows, binary = bench.generation_rows(
        work, name, prompts, ctx, template, tok, cp
    )
    if name.startswith("branch"):
        r = rows[-1]
        if r["reuse"] != "checkpoint" or not 0 < rows[1]["prompt"] - r["reused"] <= 16:
            raise ValueError(f"Missing expected checkpoint for {name}")
        if rows[2]["name"] != "evict" or any(row["reused"] for row in rows[:3]):
            raise ValueError(f"Unexpected intervening request for {name}")
    elif name == "equal":
        if (
            rows[1]["reused"]
            or rows[3]["reuse"] != "checkpoint"
            or rows[3]["token_sha256"] != rows[1]["token_sha256"]
        ):
            raise ValueError("Replay differed from its matched cold request")
    elif any(r["reused"] for r in rows):
        raise ValueError(f"Unexpected hit for {name}")
    if (
        doc["runtime"].get("drafter") in ("dflash2", "hybrid")
        and args[args.index("--draft-tokens") + 1] != "7"
    ):
        raise ValueError("Expected at most seven draft tokens")
    return doc, rows, binary


def compare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    arms = {}
    for spec in args.arm:
        label, raw = spec.split("=", 1)
        if label in arms or not label.replace("-", "").isalnum():
            raise ValueError(f"Invalid or duplicate trial {label}")
        arms[label] = Path(raw)
    if not set(args.full) <= set(arms):
        raise ValueError("Unknown full trial")
    template, tok = bench.renderer(args.model)
    reference = bench.tasks()
    ids_to_ref = {}
    code_rows, he_rows, placements = [], [], []
    runs = {}
    jobs = list(bench.coding()) + [
        (name, items, 8192, 128, []) for name, items in bench.he_shards()
    ]
    gpu_set = set()
    reference_runs = {}
    reference_binary = None
    for label, work in arms.items():
        complete = label in args.full
        gradefile = work / "humaneval.json"
        grades = {}
        if gradefile.exists():
            report = bench.load(gradefile)
            if report["image"] != IMAGE or report["source"] != bench.TASK_SHA256:
                raise ValueError("Unexpected test runner or dataset")
            grades = {t["id"]: t for t in report["tasks"]}
            if len(grades) != len(report["tasks"]) or any(
                t["result"] not in CODES.values() for t in grades.values()
            ):
                raise ValueError("Duplicate or invalid task grade")
        if complete and set(grades) != set(range(164)):
            raise ValueError(f"Full trials need all 164 grades at {label}")
        signatures = set()
        completed = []
        n_equal = 0
        n_total = 0
        outputs = []
        humaneval = []
        for job in jobs:
            name = job[0]
            if not (work / f"{name}.run.json").exists():
                if complete:
                    raise ValueError(f"Missing {label} {name}")
                continue
            if name.startswith("all") and not grades:
                continue
            doc, rows, binary = read_job(work, template, tok, job)
            gpu_set.add(doc["gpu_name"])
            cfg = doc["runtime"]
            if not cfg:
                raise ValueError(f"Missing placement for {label}/{name}")
            sig = (
                binary,
                cfg["drafter"],
                cfg["vram_budget"],
                cfg["host_budget"],
                cfg["min_confidence"],
                cfg["draft_format"],
                cfg["codebooks"],
            )
            signatures.add(sig)
            completed.append(name)
            placements.append(
                dict(arm=label, job=name, ctx=job[2], chunk=job[3], **cfg)
            )
            if name not in reference_runs:
                gold, _, golden_binary = read_job(args.reference, template, tok, job)
                if reference_binary is None:
                    reference_binary = golden_binary
                ref_cfg = gold["runtime"]
                if (
                    golden_binary != reference_binary
                    or ref_cfg.get("drafter", "none") != "none"
                    or ref_cfg.get("spilled_layers", 0)
                ):
                    raise ValueError(f"Mixed or nonresident reference at {name}")
                gpu_set.add(gold["gpu_name"])
                reference_runs[name] = gold
            gold = reference_runs[name]
            for row, native, base in zip(
                rows, doc["items"], gold["items"], strict=True
            ):
                if (
                    native["prompt_ids"] != base["prompt_ids"]
                    or native["name"] != base["name"]
                ):
                    raise ValueError(f"Unmatched prompt at {label}/{name}")
                mismatch = first_diff(native["token_ids"], base["token_ids"])
                prompt_key = bench.digest(json.dumps(native["prompt_ids"]).encode())
                out = {
                    "arm": label,
                    "job": name,
                    "name": row["name"],
                    "prompt_sha256": prompt_key,
                    "reference_sha256": bench.digest(
                        json.dumps(base["token_ids"]).encode()
                    ),
                    "identical": mismatch is None,
                    "first_difference": mismatch,
                }
                n_total += 1
                n_equal += int(mismatch is None)
                copies = row.pop("copies", {})
                out.update(row)
                if name.startswith("all"):
                    task = int(native["name"][2:])
                    tested = grades[task]
                    if (
                        tested["output_sha256"] != out["sha256"]
                        or tested["token_sha256"] != out["token_sha256"]
                        or tested["program"]
                        != bench.digest(
                            extract(reference[task], native["content"]).encode()
                        )
                        or tested["n"] != out["generated"]
                        or tested["rounds"] != out["rounds"]
                        or tested["accepted"] != out["accepted"]
                        or tested["capped"] != out["cap_reached"]
                        or tested["ttft_s"] != out["ttft_s"]
                        or tested["decode_s"] != out["decode_s"]
                    ):
                        raise ValueError(f"Grade mismatch at {label}/{task}")
                    key = (task, out["token_sha256"])
                    pair = (tested["program"], tested["result"])
                    if ids_to_ref.setdefault(key, pair) != pair:
                        raise ValueError(
                            f"Same tokens with inconsistent grades for {task}"
                        )
                    out.update(result=tested["result"], program=tested["program"])
                    he_rows.append(out)
                    humaneval.append(out)
                else:
                    out.update(copies)
                    code_rows.append(out)
                    if row["name"].startswith("django"):
                        outputs.append(
                            {
                                "case": name,
                                "restore": row["reused"],
                                "fresh": row["fresh"],
                                "n": row["generated"],
                                "token_sha256": row["token_sha256"],
                                "prime_s": rows[1]["ttft_s"]
                                if name.startswith("branch")
                                else None,
                                "ttft_s": row["ttft_s"],
                                "tps": row["tps"],
                                "rounds": row["rounds"],
                                "accepted": row["accepted"],
                                "repeat": copies["longest_nonoverlap"],
                                "matched": mismatch is None,
                                "vram": row["vram"],
                            }
                        )
        if len(signatures) != 1:
            raise ValueError(f"Empty or mixed trial {label}")
        binary, draft, cap, host, confidence, fmt, cb = signatures.pop()
        trial = {
            "binary": binary,
            "draft": draft,
            "precision": fmt,
            "codebooks": cb,
            "cap": cap,
            "pinned_limit": host,
            "confidence": confidence,
            "complete_jobs": completed,
            "token_identical": n_equal,
            "requests": n_total,
            "django": outputs,
        }
        if humaneval:
            if binary != report["binary_sha256"] or report["graded"] != len(humaneval):
                raise ValueError(f"Stale grade summary at {label}")
            trial["humaneval"] = {
                "results": Counter(x["result"] for x in humaneval),
                "n": len(humaneval),
                "median_ttft_s": median(x["ttft_s"] for x in humaneval),
                "tps": sum(x["generated"] - 1 for x in humaneval)
                / sum(x["decode_s"] for x in humaneval),
                "identical": sum(x["identical"] for x in humaneval),
                "capped": sum(x["cap_reached"] for x in humaneval),
                "rounds": sum(x["rounds"] for x in humaneval),
                "accepted": sum(x["accepted"] for x in humaneval),
            }
        runs[label] = trial
        print(
            label,
            f"{n_equal}/{n_total} matched",
            [(r["case"], round(r["ttft_s"], 2), round(r["tps"], 1)) for r in outputs],
            trial.get("humaneval", {}).get("results", ""),
        )
    if len(gpu_set) != 1:
        raise ValueError("Mixed GPUs")
    if len({runs[a]["binary"] for a in args.full}) > 1:
        raise ValueError("Full matrix needs a single build")
    weights = {}
    for tag, path in [("nc3-exl3", args.model), ("nc3-dflash2", args.drafter)]:
        _, repo, rev, files = bench.PACKS[tag]
        weights[tag] = {
            "repo": repo,
            "revision": rev,
            "sha256": {name: sha_file(path / name) for name in files},
        }
    bench.save(
        args.output / "summary.json",
        {
            "gpu": gpu_set.pop(),
            "checks": proof_summary(
                args.trace,
                args.verify,
                args.l1,
                oracle=args.oracle_report,
                pilot=reference_runs.get("he"),
            ),
            "reference_binary": reference_binary,
            "weights": weights,
            "humaneval_source": bench.TASK_SHA256,
            "image": IMAGE,
            "trials": runs,
        },
    )
    write_csv(args.output / "coding.csv", code_rows)
    write_csv(args.output / "tasks.csv", he_rows)
    write_csv(args.output / "placement.csv", placements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Matched target-only INT8 KV raw runs",
    )
    parser.add_argument("--model", type=Path, default=bench.TARGET)
    parser.add_argument("--drafter", type=Path, default=bench.DRAFT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--oracle-report",
        type=Path,
        help="Independent NC3 INT8 replay JSON for this build's --trace files",
    )
    parser.add_argument("--arm", action="append", required=True, metavar="LABEL=DIR")
    parser.add_argument("--l1", action="append", default=[], metavar="LABEL=SPEC.LOG")
    parser.add_argument(
        "--trace", action="append", default=[], metavar="LABEL=INT8.BIN"
    )
    parser.add_argument(
        "--verify", action="append", default=[], metavar="LABEL=VERIFY.JSON"
    )
    parser.add_argument(
        "--full",
        nargs="*",
        default=[],
        help="Require full HumanEval, all coding cases and one common binary",
    )
    compare(parser.parse_args())
