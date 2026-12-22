"""Check the direct ExLlamaV3 comparison and score HumanEval without publishing model text."""

import argparse
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import nc3_bench as bench
import nc3_compare as match
from he_grade import IMAGE, extract
from hybrid_copies import CopyStats
from nc3_exllama import RECIPE, VERSION, key, weight_files


def check_result(row, request, speculative):
    ids, cap = request["prompt_ids"], request["max_tokens"]
    tokens = row["token_ids"]
    n, first = row["generated"], row["first_chunk"]
    dt = row["decode_s"]
    if (
        row["name"] != request["name"]
        or len(ids) != row["prompt"]
        or key(ids) != row["prompt_sha256"]
        or not 0 <= row["cached"] <= len(ids)
        or row["fresh"] != len(ids) - row["cached"]
        or not 1 <= first <= n <= cap
        or n != len(tokens)
        or any(x in (2, 11) for x in tokens[:-1])
        or not (
            (row["eos"] == "stop_token" and tokens[-1] in (2, 11))
            or (
                row["eos"] == "max_new_tokens"
                and n == cap
                and tokens[-1] not in (2, 11)
            )
        )
        or not 0 <= row["accepted"] <= n
        or row["rejected"] < 0
        or (not speculative and (row["accepted"] or row["rejected"] or first != 1))
        or not row["ttft_s"] > 0
        or not math.isclose(row["total_s"], row["ttft_s"] + dt)
        or not math.isfinite(row["total_s"])
        or dt < 0
        or (dt == 0) != (first == n)
    ):
        raise ValueError(
            f"Bad request, cache, stop or timing counters at {request['name']}"
        )
    return (n - first) / dt if dt else None


def summarize(rows):
    accepted = sum(x["accepted"] for x in rows)
    rejected = sum(x["rejected"] for x in rows)
    return {
        "n": len(rows),
        "identical_seppia": sum(x["identical_seppia"] for x in rows),
        "identical_exl_plain": sum(x["identical_exl_plain"] for x in rows),
        "results": Counter(x["result"] for x in rows),
        "capped": sum(x["eos"] == "max_new_tokens" for x in rows),
        "median_ttft_s": median(x["ttft_s"] for x in rows),
        "generated": sum(x["generated"] for x in rows),
        "tps": sum(x["generated"] - x["first_chunk"] for x in rows)
        / sum(x["decode_s"] for x in rows),
        "accepted": accepted,
        "rejected": rejected,
        "acceptance": accepted / (accepted + rejected) if accepted else None,
    }


def collect(args):
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.grade_cache or args.plain.parent / "grades"
    cache.mkdir(exist_ok=True)
    template, tok = bench.renderer(args.model)
    tasks = bench.tasks()
    jobs = [j for j in bench.coding() if j[0] in ("swe0", "branch32", "branch64", "he")]
    if args.humaneval:
        jobs.extend((k, prompts, 8192, 128, []) for k, prompts in bench.he_shards())
    target = weight_files(args.model, "nc3-exl3")
    draft = weight_files(args.drafter, "nc3-dflash2")
    pairs = [(args.plain, args.dflash), *getattr(args, "repeat", [])]
    if len({p.resolve() for pair in pairs for p in pair}) != 2 * len(pairs):
        raise ValueError("Each measured trial requires its own output directory")
    runs = {}
    requested = [
        (job, pair, "" if i == 1 else f"-{i}")
        for i, pair in enumerate(pairs, 1)
        for job in jobs
        if i == 1 or job[0] in ("branch32", "branch64", "he")
    ]
    graded, coding = [], []
    software = None
    reference = None
    for job, pair, suffix in requested:
        label, prompts, size, chunk, reuse = job
        paths = [directory / (label + ".json") for directory in pair]
        if args.partial and not all(p.exists() for p in paths):
            continue
        gold, _, binary = match.read_job(args.reference, template, tok, job)
        reference = reference or binary
        if (
            reference != binary
            or gold["runtime"].get("drafter", "none") != "none"
            or gold["runtime"].get("spilled_layers", 0)
        ):
            raise ValueError("Mixed or nonresident Seppia reference")
        requests = [
            {
                "name": p["name"],
                "prompt_ids": g["prompt_ids"],
                "max_tokens": p["max_tokens"],
            }
            for p, g in zip(prompts, gold["items"], strict=True)
        ]
        inputs = key(requests)
        plain = None
        for mode, path in zip(("plain", "dflash"), paths, strict=True):
            arm = mode + suffix
            runs.setdefault(arm, {"django": []})
            spec = mode == "dflash"
            data = bench.load(path)
            cfg, rows = data["params"], data["items"]
            common = {
                k: cfg[k] for k in ("version", "device", "torch", "triton_windows")
            }
            software = software or common
            if (
                software != common
                or cfg["version"].split("+")[0] != VERSION
                or cfg["device"] != gold["gpu_name"]
                or cfg["engine"] != "ExLlamaV3"
                or cfg["batch"] != 1
                or cfg["sampler"] != "ArgmaxSampler"
                or cfg["kv"] != "Q8"
                or cfg["cache"] != bool(reuse)
                or cfg["ctx"] != size
                or cfg["chunk"] != max(256, chunk)
                or cfg["target_files"] != target
                or cfg["draft_files"] != (draft if spec else None)
                or cfg["draft"] != (RECIPE if spec else None)
                or cfg["input_sha256"] != inputs
                or data["output_sha256"] != key(rows)
                or (spec and not sum(r["accepted"] for r in rows))
            ):
                raise ValueError(f"Engine or input mismatch at {path.name}")
            if reuse:
                saved = rows[-1]["cached"]
                if (
                    any(r["cached"] for r in rows[:-1])
                    or not 0 < saved <= rows[1]["prompt"]
                    or rows[2]["name"] != "evict"
                    or saved % 256
                ):
                    raise ValueError(f"Invalid cross-request hit at {path.name}")
            elif any(r["cached"] for r in rows):
                raise ValueError(f"Unexpected cache hit at {path.name}")
            if not spec:
                plain = rows
            for row, base, original, prompt, req in zip(
                rows, plain, gold["items"], prompts, requests, strict=True
            ):
                tps = check_result(row, req, spec)
                ids = row["token_ids"]
                seppia_diff = match.first_diff(ids, original["token_ids"])
                exl_diff = match.first_diff(ids, base["token_ids"])
                raw = tok.decode(ids, skip_special_tokens=False)
                record = {
                    "arm": arm,
                    "job": label,
                    **{k: v for k, v in row.items() if k != "token_ids"},
                    "tps": tps,
                    "token_sha256": key(ids),
                    "output_sha256": bench.digest(raw.encode()),
                    "identical_seppia": seppia_diff is None,
                    "seppia_first_difference": seppia_diff,
                    "identical_exl_plain": exl_diff is None,
                    "exl_first_difference": exl_diff,
                }
                if label.startswith("all"):
                    i = int(row["name"][2:])
                    answer = tok.decode(
                        ids[:-1] if ids[-1] in (2, 11) else ids,
                        skip_special_tokens=False,
                    )
                    graded.append((record, extract(tasks[i], answer)))
                else:
                    if row["name"].startswith("django"):
                        copies = CopyStats()
                        copies.update(raw.encode())
                        record.update(copies.summarize(prompt["messages"]))
                        record["prime_s"] = rows[1]["ttft_s"] if reuse else None
                        runs[arm]["django"].append(
                            {
                                k: record[k]
                                for k in (
                                    "job",
                                    "cached",
                                    "fresh",
                                    "prime_s",
                                    "ttft_s",
                                    "generated",
                                    "first_chunk",
                                    "tps",
                                    "accepted",
                                    "rejected",
                                    "identical_seppia",
                                    "identical_exl_plain",
                                    "longest_nonoverlap",
                                    "device_mib",
                                )
                            }
                        )
                    coding.append(record)
    if not coding and not graded:
        raise ValueError("No complete pairs")

    programs = {bench.digest(program.encode()): program for _, program in graded}
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = dict(
            pool.map(lambda p: bench.grade_program(p, cache), programs.values())
        )
    for row, program in graded:
        row["program"] = bench.digest(program.encode())
        row["result"] = results[row["program"]]
    for arm, outcome in runs.items():
        tests = [row for row, _ in graded if row["arm"] == arm]
        if tests:
            outcome["humaneval"] = summarize(tests)
    report = {
        "software": software,
        "target": target["revision"],
        "draft": draft["revision"],
        "recipe": RECIPE,
        "reference_binary": reference,
        "image": IMAGE,
        "humaneval_source": bench.TASK_SHA256,
        "trials": runs,
    }
    bench.save(args.output / "exllama.json", report)
    match.write_csv(args.output / "exllama-coding.csv", coding)
    match.write_csv(args.output / "exllama-tasks.csv", [t for t, _ in graded])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("plain", "dflash", "reference", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--model", type=Path, default=bench.TARGET)
    parser.add_argument("--drafter", type=Path, default=bench.DRAFT)
    parser.add_argument("--grade-cache", type=Path)
    parser.add_argument(
        "--repeat",
        type=Path,
        nargs=2,
        action="append",
        default=[],
        metavar=("PLAIN", "DFLASH"),
        help="Additional independent pilot and cached Django pair",
    )
    parser.add_argument(
        "--humaneval",
        action="store_true",
        help="Grade both sets in disposable Docker containers",
    )
    parser.add_argument(
        "--partial", action="store_true", help="Summarize only matched pairs"
    )
    for name, result in collect(parser.parse_args())["trials"].items():
        print(name, result)
