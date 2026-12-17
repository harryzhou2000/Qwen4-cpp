"""Summarize the published RTX 4080 runs and check comparisons against engine logs."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = (
    Path(__file__).resolve().parents[1] / "docs/benchmarks/coding/semantic-checkpoints"
)


def rows(prefix, name):
    with (ROOT / f"{prefix}-{name}.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def perf_blocks(prefix, revisions):
    blocks = {}
    for line in (ROOT / f"{prefix}-perf.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            _, label, revision = line.split()
            assert revision == revisions[label.rsplit("-", 1)[1]]
            if label in blocks:
                raise ValueError(f"Duplicate log block {label}")
            blocks[label] = []
        if line.startswith("[seppia:perf]"):
            blocks[label].append(dict(re.findall(r"\b(\w+)=(\S+)", line)))
    return blocks


def public(prefix, blocks, *, start_block=1):
    results = defaultdict(list)
    for r in rows(prefix, "bench"):
        if int(r["block"]) < start_block:
            continue
        label = "b-" + "-".join(
            r[k] for k in ("budget_mib", "chunk", "window", "block", "arm")
        )
        records = blocks[label][2:]  # Discard the two built-in warm-ups.
        first, follow = records[::2], records[1::2]
        assert len(first) == len(follow) == int(r["runs"])
        assert all(x["generated"] == "48" and x["kv_format"] == "fp8" for x in records)
        tokens = int(r["prompt_tokens"])
        assert all(x["reused"] == "0" and int(x["prefilled"]) == tokens for x in first)
        assert all(x["reused"] == r["followup_reused"] for x in follow)
        assert all(
            int(x["prefilled"]) + int(x["reused"]) == tokens + 68 for x in follow
        )
        for group, field in ((first, "ttft_ms"), (follow, "followup_ttft_ms")):
            assert (
                abs(mean(1000 * float(x["ttft"][:-1]) for x in group) - float(r[field]))
                < 0.6
            )
        key = (r["budget_mib"], r["window"], r["chunk"], r["arm"])
        for a, b in zip(first, follow):
            results[key].append(
                (
                    tokens / float(a["prefill"][:-1]),
                    1000 * float(a["ttft"][:-1]),
                    1000 * float(b["ttft"][:-1]),
                    int(r["expert_slots"]),
                    float(r["peak_vram_mib"]),
                    float(r["decode_at_depth_tok_s"]),
                    float(r["prefill_tok_s"]),
                    float(a["decode"][:-1]) * 1000,
                    float(b["decode"][:-1]) * 1000,
                    float(a["total"][:-1]) + float(b["total"][:-1]),
                )
            )
    print(
        "placement MiB, window, chunk, build, n, median prefill tok/s, first and follow-up ms, "
        "expert slots, peak MiB, mean follow-up decode tok/s, mean prefill tok/s, "
        "median first and follow-up decode ms and median pair seconds"
    )
    for key, trials in sorted(results.items()):
        columns = list(zip(*trials))
        rate, first, follow, experts, peak, decode, average, d1, d2, pair = columns
        base = results[(*key[:-1], "main")]
        assert len(trials) == len(base) and set(experts) == {x[3] for x in base}
        print(
            *key,
            len(rate),
            f"{median(rate):.1f} {median(first):.1f} {median(follow):.1f}",
            min(experts),
            max(peak),
            f"{mean(decode):.2f} {mean(average):.1f}",
            f"{median(d1):.1f} {median(d2):.1f} {median(pair):.4f}",
        )


def trace(prefix):
    replays = defaultdict(list)
    for r in rows(prefix, "trace"):
        replays[
            (r["arm"], r["max_batch"], r["checkpoints"], r["block"], r["trial"])
        ].append(r)
    pooled = defaultdict(list)
    for key, steps in replays.items():
        assert len(steps) == 9 and steps[1]["disconnected_after_events"] == "7"
        done = [s for s in steps if s["generated"]]
        assert len(done) == 8 and all(s["generated"] == "12" for s in done)
        assert sum(int(s["prompt"]) for s in done) == 31834
        assert done[0]["reused"] == done[-1]["reused"] == "0"
        pooled[key[:3]].append(
            (
                sum(int(s["reused"]) for s in done),
                sum(float(s["ttft_ms"]) for s in done),
                sum(float(s["ttft_ms"]) for s in done[1:-1]),
                sum(float(s["wall_ms"]) for s in done),
                max(int(s["peak_device_mib"]) for s in done),
            )
        )
    print(
        "build, batch, checkpoints, n, reused, sum TTFT ms, six follow-ups ms, sum wall ms, peak MiB"
    )
    for key, samples in sorted(pooled.items()):
        hits, first, follow, elapsed, peaks = zip(*samples)
        assert len(set(hits)) == 1
        print(
            *key,
            len(samples),
            hits[0],
            *(round(median(z), 1) for z in [first, follow, elapsed]),
            max(peaks),
        )


def django(prefix, blocks):
    groups = defaultdict(list)
    placements = {}
    runs = rows(prefix, "django")
    pairs = defaultdict(set)
    for r in runs:
        key = (r["budget_mib"], r["depth_k"], r["dflash2"], r["block"])
        assert r["arm"] not in pairs[key]
        pairs[key].add(r["arm"])
    for r in runs:
        label = "d-" + "-".join(
            r[k] for k in ("budget_mib", "depth_k", "dflash2", "block", "arm")
        )
        first, follow = blocks[label]
        assert first["reused"] == "0" and follow["reused"] == r["reused"]
        assert int(first["prefilled"]) == int(r["prime_tokens"]) == int(r["reused"])
        assert int(follow["prefilled"]) == 8205
        rate = int(follow["prefilled"]) / float(follow["prefill"][:-1])
        assert abs(rate - float(r["prefill_tok_s"])) < 0.001
        assert int(follow["prefilled"]) + int(r["reused"]) == int(r["prompt"])
        assert follow["generated"] == r["generated"]
        k = (r["budget_mib"], r["depth_k"], r["dflash2"])
        same = tuple(
            r[f]
            for f in ("prime_tokens", "prompt", "reused", "expert_slots", "checkpoints")
        )
        assert placements.setdefault(k, same) == same
        if pairs[k + (r["block"],)] != {"main", "prefill"}:
            print("Unpaired run excluded", label)
            continue
        groups[k + (r["arm"],)].append(
            [
                float(r[f])
                for f in ("prime_ms", "ttft_ms", "prefill_tok_s", "decode_tok_s")
            ]
        )
    print(
        "placement MiB, depth, DFlash2, build, n, median prime ms, extension TTFT ms, prefill and decode tok/s"
    )
    for key, trials in sorted(groups.items()):
        print(*key, len(trials), *(round(median(z), 2) for z in zip(*trials)))


def linux_smoke(checks):
    print("A5000 build, peak MiB, M=1 top-1, mean KL, graph ms/round, identity checks")
    for arm, mem in checks["profile_mem"].items():
        assert mem["passed"] and len(mem["runs"]) == 2
        assert all(r["exit_code"] == r["vram_leak_mb"] == 0 for r in mem["runs"])
        profile = checks["nsys"][arm]
        assert profile["passed"] and not profile["violations"]
        assert profile["rounds"] == profile["api"]["graph_launch"] == 32
        if arm != "main":
            assert profile["baseline_diff"]["passed"]
        logits = checks["offload_m1"][arm]
        assert logits["top1_matches"] == logits["stages"] == 27
        serve = checks["serve_identity"][arm]
        assert serve["batch_responses"] == serve["concurrency"] == 4
        assert all(serve["solo_matches_main_solo"].values())
        assert (serve["checks"]["batch"] == "PASS") == all(
            serve["solo_matches_own_concurrent"].values()
        )
        print(
            arm,
            max(r["peak_vram_mb"] for r in mem["runs"]),
            logits["top1_matches"],
            f"{logits['mean_kl']:.6f}",
            profile["gpu_ms_per_round"],
            serve["checks"],
        )
    print("Concurrent responses matching main by prompt")
    for arm, serve in checks["serve_identity"].items():
        print(arm, serve["concurrent_matches_main_concurrent"])


def parity(checks):
    print("build, revision, shape, top-1 matches, steps, mean KL, max KL, gate")
    for arm, rev in checks["revisions"].items():
        result = checks["validation"][arm]
        assert sum(c["stages"] for c in result["cases"]) == result["stages"]
        assert sum(c["top1_matches"] for c in result["cases"]) == result["top1_matches"]
        shapes = result.get("shapes", {"m1": result})
        assert result["pass"] == all(s["pass"] for s in shapes.values())
        if "shapes" not in result:
            assert result["pass"]
        for key in ("stages", "top1_matches", "mean_kl", "max_kl"):
            assert shapes["m1"][key] == result[key]
        for name, shape in shapes.items():
            if "shapes" in result:
                assert shape["pass"] == (
                    shape["stages"] > 0
                    and shape["top1_matches"] / shape["stages"] >= 0.99
                    and shape["mean_kl"] <= 0.02
                    and shape["max_kl"] <= 0.15
                )
            print(
                arm,
                rev[:7],
                name,
                shape["top1_matches"],
                shape["stages"],
                f"{shape['mean_kl']:.6f} {shape['max_kl']:.6f}",
                "PASS" if shape["pass"] else "FAIL",
            )
    for run in checks.get("controls", []):
        if audit := run.get("audit"):
            assert audit["verified"] >= audit["reported_hits"] > 0
            print(run["label"], "verified restores", audit["verified"])
        print(run["label"], "text matches cold", run["same_as_cold"])
        if probes := run["independent_B_controls"]:
            assert all(p["reused"] == 0 for p in probes)
            print("Fresh B matches", sum(p["equal"] for p in probes), "of", len(probes))
    if packed := checks.get("packed_smoke"):
        assert packed["packed_calls"] > 0 and packed["verified"] == 2
        assert len(packed["cold"]) == len(packed["edited"]) == 2
        for cold, edit in zip(packed["cold"], packed["edited"]):
            assert cold["prompt"] == edit["prompt"] and cold["reused"] == 0
            assert edit["reused"] == (edit["prompt"] - 1) // 16 * 16
        print("Packed prefill calls", packed["packed_calls"], "verified restores", 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument(
        "--after-282", action="store_true", help="Use the post-#282 comparison."
    )
    versions.add_argument(
        "--after-284", action="store_true", help="Use the post-#284 prefill comparison."
    )
    versions.add_argument(
        "--after-289", action="store_true", help="Use the post-#289 comparison."
    )
    versions.add_argument(
        "--after-307", action="store_true", help="Use the post-#307 comparison."
    )
    args = parser.parse_args()
    prefix = "rtx4080"
    if args.after_282:
        prefix += "-282"
    if args.after_284:
        prefix += "-284"
    if args.after_289:
        prefix += "-289"
    if args.after_307:
        prefix += "-307"
    checks = json.loads((ROOT / f"{prefix}-checks.json").read_bytes())
    logs = perf_blocks(prefix, checks["revisions"])
    public(prefix, logs)
    if args.after_284:
        print("Sensitivity check using just the two pairs after the spill audit")
        public(prefix, logs, start_block=2)
    else:
        if args.after_307:
            print("Sensitivity check using just the reversed process order")
            public(prefix, logs, start_block=2)
        trace(prefix)
    if not (args.after_289 or args.after_307):
        django(prefix, logs)
    parity(checks)
    if args.after_307:
        linux_smoke(checks["a5000"])
