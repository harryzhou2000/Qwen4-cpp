"""Check published Seppia comparisons against engine logs and summarize the runs."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from seppia_build_checks import (
    ROOT,
    check_builds_and_profiles,
    check_integration,
    check_model_blas,
    check_tier_reuse,
    compare_identity_repeats,
)

# Merge order. Wave B (#448) landed after the 0.8.2 release.
REFRESH_BASES = (428, 431, 439, 442, 446, 451, 448, 457)


# These intermediate snapshots have a narrower test plan than the three
# complete native comparisons. Pin the expected blocks so missing files or
# trials fail verification, even if the coverage metadata was edited too.
FOCUSED_PAIRS = {
    442: {"8K": [1]},
    446: {},
    451: {},
    448: {"8K": [1, 2]},
    457: {"8K": [1], "32K": [1]},
}
PUBLIC_REPLAY = (428, 431, 439)
# Only completed two-launch WSL profiles count. The A100 runs live separately.
WSL_BUDGETS = {}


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


def bench_label(row):
    keys = ("budget_mib", "chunk", "window", "block", "arm")
    return "b-" + "-".join(str(row[k]) for k in keys)


def public(prefix, blocks, *, start_block=1, window=None):
    results = defaultdict(list)
    for r in rows(prefix, "bench"):
        if int(r["block"]) < start_block or (window and window != r["window"]):
            continue
        label = bench_label(r)
        records = blocks[label][2:]  # Discard the two built-in warm-ups.
        first, follow = records[::2], records[1::2]
        assert len(first) == len(follow) == int(r["runs"])
        assert all(x["generated"] == "48" and x["kv_format"] == "fp8" for x in records)
        tokens = int(r["prompt_tokens"])
        assert all(x["reused"] == "0" and int(x["prefilled"]) == tokens for x in first)
        assert all(x["reused"] == r["followup_reused"] for x in follow)
        lengths = [int(x["prefilled"]) + int(x["reused"]) for x in follow]
        reference = blocks[label.rsplit("-", 1)[0] + "-main"][3::2]
        assert lengths == [int(x["prefilled"]) + int(x["reused"]) for x in reference]
        assert lengths == [tokens + 68] * len(follow)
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


def trace(prefix, *, per_step=False):
    replays = defaultdict(list)
    for r in rows(prefix, "trace"):
        replays[
            (r["arm"], r["max_batch"], r["checkpoints"], r["block"], r["trial"])
        ].append(r)
    pooled = defaultdict(list)
    latencies = defaultdict(list)
    for key, steps in replays.items():
        assert len(steps) == 9 and steps[1]["disconnected_after_events"] == "7"
        done = [s for s in steps if s["generated"]]
        assert len(done) == 8 and all(s["generated"] == "12" for s in done)
        assert sum(int(s["prompt"]) for s in done) == 31834
        assert done[0]["reused"] == done[-1]["reused"] == "0"
        if per_step:
            for row in done:
                latencies[key[:3], row["step"]].append(float(row["ttft_ms"]))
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
    for (key, step), times in latencies.items():
        assert len(times) == len(pooled[key])
        print(*key, step, "median TTFT ms", round(median(times), 1))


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


def replay_history(checks, prefix):
    data = (ROOT / "cpu-428.json").read_bytes()
    assert (
        hashlib.sha256(data).hexdigest()
        == checks["linux_gates"]["public_fixture_sha256"]
    )
    synthetic = json.loads(data)
    assert synthetic["stock"] == synthetic["auto"] == synthetic["semantic_1"]
    assert synthetic["stock_batch_2"] == synthetic["auto_batch_2"]
    assert synthetic["off"] == synthetic["off_batch_2"]
    for label, case in synthetic.items():
        assert len(case["steps"]) == 9 and case["steps"][-1]["reused"] == 0
        print(
            "Synthetic",
            label,
            case["capacity"],
            sum(s["reused"] for s in case["steps"]),
        )
    print(
        "Public code, build, requested, fitted, experts, reused, sum TTFT, six follow-ups, return B, sum wall (ms)"
    )
    for key, samples in public_history(prefix).items():
        hits, *times = zip(*samples)
        print(*key, sum(hits[0]), *(round(median(t), 1) for t in times), hits[0])


def a100_reuse_pattern(version, parking, states, trial):
    """Expected cached tokens for each completed step in the public trace."""
    # Retry and extension always hit. No run may reuse the other tenant's copy.
    if states >= 4:
        middle = (4064, 4864, 4064, 4832)
    elif not parking:
        middle = (4064,) * 4 if states == 2 else (0,) * 4
    else:
        # Series order here is branch B, return A, redirect C and return B.
        branch = 4064 if states == 2 else 0
        redirect = 4064 if (version, states, trial) == (478, 2, "2") else 0
        middle = (branch, 4864, redirect, 4832 if version == 478 else 0)
    return (0, 4800, 4800, *middle, 0)


def public_history(prefix, *, expert_slots=62):
    """Validate the replay order before summing time across completed requests."""
    groups = defaultdict(list)
    for row in rows(prefix, "public-time"):
        key = row["arm"], row["requested"], int(row["fitted"]), int(row["expert_slots"])
        groups[key, row["block"], row["trial"]].append(row)
    series = defaultdict(list)
    for (key, block, trial), trace_rows in groups.items():
        assert block in {"1", "2"} and trial in {"1", "2"}
        assert [s["step"] for s in trace_rows] == [
            "seed",
            "interrupt_A",
            "retry_A",
            "extend_A",
            "branch_B",
            "return_A",
            "redirect_C",
            "return_B",
            "other_tenant",
        ]
        assert trace_rows[1]["disconnected_after_events"] == "7"
        assert not trace_rows[1]["ttft_ms"] and not trace_rows[1]["generated"]
        good = [s for s in trace_rows if s["generated"]]
        assert len(good) == 8 and all(s["generated"] == "12" for s in good)
        assert sum(int(s["prompt"]) for s in good) == 37993
        assert good[0]["reused"] == good[-1]["reused"] == "0"
        hits = tuple(int(s["reused"]) for s in good)
        if prefix.startswith("a100-"):
            version = int(prefix.split("-")[1])
            assert hits == a100_reuse_pattern(
                version, prefix.endswith("-host"), key[2], trial
            )
        ttft = [float(s["ttft_ms"]) for s in good]
        wall = sum(float(s["wall_ms"]) for s in good)
        series[key].append((hits, sum(ttft), sum(ttft[1:-1]), ttft[-2], wall))
    assert set(series) == {
        ("main", "auto", 1, expert_slots),
        ("checkpoints", "auto", 1, expert_slots),
        ("checkpoints", "2", 2, expert_slots),
        ("checkpoints", "4", 4, expert_slots),
    }
    for samples in series.values():
        assert len(samples) == 4
        if not prefix.startswith("a100-"):
            assert len({sample[0] for sample in samples}) == 1
    return series


def prefill_process_pairs(prefix, blocks):
    pairs = defaultdict(dict)
    for row in rows(prefix, "bench"):
        if row["window"] != "32K":
            continue
        label = bench_label(row)
        records = blocks[label][2:]
        total = sum(float(r["total"][:-1]) for r in records)
        key = int(row["budget_mib"]), int(row["block"])
        assert row["arm"] not in pairs[key]
        pairs[key][row["arm"]] = (
            float(row["prefill_tok_s"]),
            float(row["ttft_ms"]),
            total,
            row["expert_slots"],
            row["followup_reused"],
            row["runs"],
        )
    for arms in pairs.values():
        assert set(arms) == {"main", "prefill"}
        assert arms["main"][3:] == arms["prefill"][3:]
    return pairs


def paired_prefill(prefix, blocks, *, block_range=None):
    """Keep repetitions from the same server process together."""
    pairs = prefill_process_pairs(prefix, blocks)
    if block_range is not None:
        pairs = {k: v for k, v in pairs.items() if k[1] in block_range}
        assert pairs
    print(
        "Paired changes (%), placement MiB, block, prefill rate, first TTFT, total time"
    )
    deltas = defaultdict(list)
    for (mib, block), arms in sorted(pairs.items()):
        ref, exp = arms["main"], arms["prefill"]
        diff = tuple(100 * (b / a - 1) for a, b in zip(ref[:3], exp[:3], strict=True))
        deltas[mib].append(diff)
        print(mib, block, *(round(x, 2) for x in diff))
    for mib, samples in deltas.items():
        totals = {
            name: sum(
                block[name][2] for (size, _), block in pairs.items() if size == mib
            )
            for name in ("main", "prefill")
        }
        print(
            mib,
            "all measured requests, seconds",
            {name: round(total, 3) for name, total in totals.items()},
            "change %",
            round(100 * (totals["prefill"] / totals["main"] - 1), 2),
        )
        print(mib, "paired medians", *(round(median(t), 2) for t in zip(*samples)))
        print(
            mib,
            "faster whole blocks",
            sum(t[2] < 0 for t in samples),
            "of",
            len(samples),
        )
        by_run = defaultdict(list)
        for (size, block), arms in pairs.items():
            if size != mib:
                continue
            for arm in ("main", "prefill"):
                key = f"b-{size}-4096-32K-{block}-{arm}"
                measured = blocks[key][2:]
                assert len(measured) == 2 * int(arms[arm][-1])
                for i, record in enumerate(measured):
                    by_run[arm, 1 + i // 2].append(float(record["total"][:-1]))
        for arm, total in totals.items():
            combined = sum(
                sum(times) for (name, _), times in by_run.items() if name == arm
            )
            assert abs(combined - total) < 1e-6
        for index in sorted({i for _, i in by_run}):
            main, fork = (by_run[arm, index] for arm in ("main", "prefill"))
            assert len(main) == len(fork) == 2 * len(samples)
            print(
                mib,
                "measured pair",
                index,
                "in each process, total seconds, main and prefill",
                f"{sum(main):.3f} {sum(fork):.3f}",
                "change %",
                round(100 * (sum(fork) / sum(main) - 1), 2),
            )


def refresh_data():
    """Return public replay medians and complete 32K process pairs in merge order."""
    totals = defaultdict(list)
    history = {}
    for base in PUBLIC_REPLAY:
        prefix = f"rtx4080-{base}"
        history[base] = {
            "main" if arm == "main" else requested: median(r[1] for r in samples)
            for (arm, requested, _, _), samples in public_history(prefix).items()
        }
        checks = json.loads((ROOT / f"{prefix}-checks.json").read_bytes())
        logs = perf_blocks(prefix, checks["revisions"])
        check_coverage(prefix, logs, checks)
        for (mib, _), arms in prefill_process_pairs(prefix, logs).items():
            assert arms["main"][-1] == "2"
            pair = tuple(arms[name][2] for name in ("main", "prefill"))
            totals[mib, str(base)].append(pair)
            totals[mib, "all"].append(pair)
    return history, totals


def across_refresh():
    """Summarize the public branch replay and matched prefill process blocks."""
    history, totals = refresh_data()
    print(
        "Public median total TTFT (ms), base, main, fork auto, 2, 4, change vs main (%)"
    )
    for base, times in history.items():
        ordered = [times[k] for k in ("main", "auto", "2", "4")]
        print(
            base,
            *(round(t, 1) for t in ordered),
            *(round(100 * (t / times["main"] - 1), 2) for t in ordered[1:]),
        )
    print("MiB, base, faster blocks, blocks, main s, fork s, total %, median block %")
    for (mib, base), times in sorted(totals.items()):
        main, fork = map(sum, zip(*times))
        deltas = [100 * (b / a - 1) for a, b in times]
        print(
            mib,
            base,
            sum(x < 0 for x in deltas),
            len(times),
            f"{main:.3f} {fork:.3f} {100 * (fork / main - 1):+.2f} {median(deltas):+.2f}",
        )


def check_coverage(prefix, blocks, checks):
    """Keep partial process blocks visible, outside the paired estimates."""

    timed = rows(prefix, "bench")
    published = {bench_label(row) for row in timed}
    assert len(published) == len(timed)
    if extra := checks.get("unpaired_process"):
        key = bench_label(extra)
        assert key not in published
        assert len(blocks[key][2:]) == 2 * extra["runs"]
        print("Excluded unpaired process", key, "prefill tok/s", extra["prefill_tok_s"])
        published.add(key)
    assert set(blocks) == published


def compare_boundaries(checks):
    """A zero-hit request can still split its prefill at a checkpoint boundary."""
    for name, pair in checks["boundary_control"].items():
        ref = pair["reference"]
        target = next(s["prompt"] for s in pair["steps"] if s["step"] == "return_B")
        assert ref["boundary"] == 0 < pair["boundary"] < target
        assert ref["fitted"] == pair["fitted"] and ref["max_batch"] == pair["max_batch"]
        for run in (ref, pair):
            paths = set()
            current = []
            fresh = 0
            for chunk in run["prefill_splits"]:
                if chunk["reused"]:
                    continue
                assert chunk["deduplicated_pages"] == 0
                assert chunk["begin"] == (current[-1] if current else 0)
                assert chunk["begin"] < chunk["end"] <= target
                current.append(chunk["end"])
                if chunk["end"] == target:
                    fresh += 1
                    paths.add(tuple(current))
                    current = []
            assert not current and paths and fresh == 7
            assert not run["boundary"] or all(run["boundary"] in p for p in paths)
            original = next(
                c for c in run["return_B_controls"] if c["history"] == "original"
            )
            # The two ordinary cold calls and the five logprob calls can disagree.
            assert run["tenant_equal_cold_B"]
            assert len(run["independent_B_controls"]) == 4
            assert all(
                c["equal"] and not c["reused"] for c in run["independent_B_controls"]
            )
            print(
                name,
                fresh,
                "cold boundaries",
                sorted(paths),
                "B hits",
                original["hits"],
                "seeded matches isolated with logprobs",
                original["repeat_vs_cold"]["equal"],
                "ordinary cold matches isolated",
                original["cold_equal_original"],
            )
        changed = [k for k, v in pair["same_as_reference"].items() if not v]
        print(name, "changed by explicit split", changed)
    for name, run in checks["no_snapshots"].items():
        assert run["fitted"] == 0
        assert not any(step.get("reused") for step in run["steps"])
        cold = [c["repeat_vs_cold"]["equal"] for c in run["return_B_controls"]]
        print(name, "return B vs cold", run["same_as_cold"]["return_B"], cold)
    assert set(checks["page_dedup"]) == {"tenant", "off"}
    for mode, run in checks["page_dedup"].items():
        assert run["boundary"] == run["requested"] == run["fitted"] == 0
        assert run["max_batch"] == 2 and run.get("cache_isolation", "tenant") == mode
        assert not any(step.get("reused") for step in run["steps"])
        counts = []
        for chunk in run["prefill_splits"]:
            assert chunk["reused"] == 0 and chunk["begin"] < chunk["end"]
            assert chunk["deduplicated_pages"] >= 0
            counts.append(chunk["deduplicated_pages"])
        assert counts and (mode != "off" or not any(counts))
        print(
            "512, zero snapshots,",
            mode,
            "page deduplications",
            sum(counts),
            "max per chunk",
            max(counts),
            "chunks with dedup",
            sum(x > 0 for x in counts),
            "of",
            len(counts),
            "return B vs cold",
            run["same_as_cold"]["return_B"],
        )


def check_reclamation(record, budget, hit, *, draft=True):
    """Check the actual event order as well as the prompt accounting."""
    assert ("dflash2_draft_ws_mib" in record["engine"]) == draft
    fitted = {
        True: {20: (15, 1, 236), 12: (8, 4, 112)},
        False: {20: (15, 2, 248), 12: (8, 4, 124)},
    }
    slots, checkpoints, experts = fitted[draft][budget]
    assert record["active_slots"] == slots
    assert record["checkpoint_slots"] == checkpoints
    assert record["engine"]["moe_resident_slots"] == experts
    assert (record["initial_pages"], record["reserved_pages"]) == (128, 4096)
    # The engine logs grow/shrink only when expert residency changes.
    expected = [["grow", 128, 640]] if draft or budget == 20 else []
    expected.append(["turn", 1])
    if not hit:
        expected.extend([["shrink", 640, 128], ["grow", 128, 640]])
    assert record["events"] == [*expected, ["turn", 2]]
    first, follow = record["turns"]
    assert first["reused"] == 0 and first["prefilled"] == 3905
    assert follow["reused"] + follow["prefilled"] == 3912
    assert follow["reused"] == (3888 if hit else 0)
    assert follow["reuse_mode"] == ("checkpoint" if hit else "none")
    for turn in record["turns"]:
        assert turn["ttft_ms"] > 0 and 0 < turn["generated"] <= 64


def check_a100_runs(prefix, data, revisions):
    """Check eight 32K blocks and the two 8K append blocks where measured."""
    arms = set(revisions)
    assert set(data["profiles"]) == arms
    blocks = perf_blocks(prefix, revisions)
    check_coverage(prefix, blocks, data)
    short_order = "" if prefix == "a100-478" else "mccm"
    order = short_order + "pmmpmppm" + "mppmpmmp"
    assert len(blocks) == len(data["timed_runs"]) == len(order)
    timed_rows = rows(prefix, "bench")
    assert [r["arm"][0] for r in timed_rows] == list(order)
    for i, (receipt, row) in enumerate(
        zip(data["timed_runs"], timed_rows, strict=True)
    ):
        short = i < len(short_order)
        assert int(row["order"]) == i + 1
        assert int(row["block"]) == 1 + (i if short else i - len(short_order)) // 2
        assert row["window"] == ("8K" if short else "32K")
        assert row["runs"] == ("3" if short else "2")
        assert row["budget_mib"] == "8192"
        assert row["chunk"] == ("2048" if short else "4096")
        assert row["prompt_tokens"] == ("6168" if short else "29380")
        assert row["followup_reused"] == ("6160" if short else "29376")
        assert receipt["key"] == "-".join(
            row[key] for key in ("window", "block", "arm")
        )
        assert row["checkpoints"] == ("4" if row["arm"] == "checkpoints" else "1")
    public(prefix, blocks)
    for label, positions in [
        ("planned", range(1, 5)),
        ("reverse order repeat", range(5, 9)),
        ("combined", range(1, 9)),
        ("omit the opening block of each series", (2, 3, 4, 6, 7, 8)),
    ]:
        print("A100", label)
        paired_prefill(prefix, blocks, block_range=positions)
    for name in arms:
        profiles = data["profiles"][name]
        assert set(profiles) == {"8192", "27648"}
        for target, case in profiles.items():
            runs = case["runs"]
            assert [r["label"] for r in runs] == ["cold", "warm-1"]
            assert case["passed"] == all(
                r["exit_code"] == r["orphan_count"] == 0
                and not r["oom_killed"]
                and r["vram_leak_mb"] <= 0
                for r in runs
            )
            assert all(r["peak_gpu_delta_mb"] > 0 for r in runs)
            print(
                name,
                "A100 memory",
                target,
                case["passed"],
                "max delta MiB",
                max(r["peak_gpu_delta_mb"] for r in runs),
            )


def check_a100_branch(data, version=470, *, parking=False):
    """Compare explicit history with stock auto after editing a prior turn."""
    prefix = f"a100-{version}" + ("-host" if parking else "")
    print(prefix, "public coding replay")
    branch = json.loads((ROOT / (prefix + "-branch.json")).read_bytes())
    assert (
        branch["trace_sha256"]
        == "be7c26b62d646b77cd88e0ea0e2a4065d1cc49e5f0e91e05f9a95b99c2128b8b"
    )
    assert set(branch["scripts"]) == {"semantic_live.py", "semantic_replay.py"}
    for name, digest in branch["scripts"].items():
        code = Path(__file__).with_name(name).read_text(encoding="utf-8")
        if parking and name == "semantic_live.py":
            original = '        "--kv-host-budget",\n        "off",'
            assert code.count(original) == 1
            code = code.replace(original, original.replace('"off"', '"4G"'))
        assert hashlib.sha256(code.encode()).hexdigest() == digest
    for arm in ("main", "checkpoints"):
        assert branch["binaries"][arm] == data["builds"][arm]["binary_sha256"]
    assert (
        branch["timing_sha256"]
        == hashlib.sha256(
            (ROOT / (prefix + "-public-time.csv")).read_bytes()
        ).hexdigest()
    )
    settings = {"parity-2-auto": (2, None), "parity-2-4": (2, 4), "parity-1-4": (1, 4)}
    assert set(branch["parity"]) == set(settings)
    expected = [
        "seed",
        "interrupt_A",
        "retry_A",
        "extend_A",
        "branch_B",
        "return_A",
        "redirect_C",
        "return_B",
        "other_tenant",
    ]
    for trial, (batch, slots) in settings.items():
        test = branch["parity"][trial]
        ref = test["reference"]
        assert ref["requested"] is None and test["requested"] == slots
        assert test["max_batch"] == ref["max_batch"] == batch
        assert slots is None or test["fitted"] == slots
        for result in (ref, test):
            steps = result["steps"]
            assert [s["step"] for s in steps] == expected
            assert steps[1]["disconnected_after_events"] == 7
            good = [s for s in steps if "generated" in s]
            assert len(good) == 8 and all(s["generated"] == 12 for s in good)
            assert sum(s["prompt"] for s in good) == 37993
            assert good[0]["reused"] == good[-1]["reused"] == 0
            assert tuple(s["reused"] for s in good) == a100_reuse_pattern(
                version, parking, result["fitted"], "1"
            )
            assert result["same_as_cold"] == {
                "retry_A": True,
                "return_A": parking or result["fitted"] >= 4,
                "return_B": result["fitted"] == 1,
            }
        matches = test["same_as_reference"]
        assert all(isinstance(x, bool) for x in matches.values())
        assert len(matches) == (20 if batch == 2 else 11)
        differences = {"branch_B", "return_B"}
        if not parking:
            differences.add("return_A")
        assert {name for name, same in matches.items() if not same} == (
            set() if batch == 2 else differences
        )
        assert ref["fitted"] == (5 if batch == 2 else 1)
        assert test["fitted"] == (slots or 5)
        print(
            trial,
            "same text",
            sum(matches.values()),
            "/",
            len(matches),
            "return B hits and cold agreement",
            [
                (item["steps"][-2]["reused"], item["same_as_cold"]["return_B"])
                for item in (ref, test)
            ],
        )
    if version == 470 and not parking:
        check_a100_boundary(branch)
    for key, samples in public_history(prefix, expert_slots=64).items():
        print(
            "A100 public branch",
            key,
            "reused",
            [sum(item[0]) for item in samples],
            "median wait ms",
            round(median(item[1] for item in samples), 2),
            "return B ms",
            round(median(item[3] for item in samples), 2),
        )


def check_immediate_retries(data):
    """Reproduce the three alternatives immediately following an interruption."""
    record = json.loads((ROOT / "a100-478-cancel.json").read_bytes())
    script = Path(__file__).with_name("seppia_cancel_probe.py")
    assert record["script_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert set(record["runs"]) == {
        f"immediate-{host}-{arm}"
        for arm in ("main", "checkpoints")
        for host in ("off", "4G")
    }
    for label, run in record["runs"].items():
        _, host, arm = label.split("-")
        prefix = "a100-478" + ("-host" if host == "4G" else "")
        control = json.loads((ROOT / (prefix + "-branch.json")).read_bytes())
        assert record["binaries"][arm] == data["builds"][arm]["binary_sha256"]
        assert run["trace_sha256"] == control["trace_sha256"]
        assert run["client_sha256"] == control["scripts"]["semantic_live.py"]
        assert run["max_batch"] == 1 and run["expert_slots"] == 64
        assert run["budget_mib"] == 8192 and run["chunk"] == 2048
        assert run["requested"] == (None if arm == "main" else 4)
        assert run["fitted"] == (1 if arm == "main" else 4)
        assert len(run["replays"]) == 2
        for trial in run["replays"]:
            assert len(trial) == 10 and trial[-1]["step"] == "other_tenant"
            assert trial[-1]["reused"] == 0
            assert trial[-1]["prompt"] == 4847 and trial[-1]["generated"] == 12
        extra = 0 if arm == "main" else 4064
        for offset, name, tokens, hit in (
            (0, "retry", 4815, 4800),
            (3, "edit", 4847, extra),
            (6, "back", 4078, extra),
        ):
            times = []
            for trial in run["replays"]:
                seed, cancel, turn = trial[offset : offset + 3]
                assert seed["step"] == name + "_seed" and seed["reused"] == 0
                assert seed["prompt"] == 4078 and seed["generated"] == 12
                assert cancel == {
                    "step": name + "_interrupt",
                    "disconnected_after_events": 7,
                }
                assert turn["step"] == name + "_next" and turn["generated"] == 12
                assert turn["prompt"] == tokens and turn["reused"] == hit
                times.append(turn["ttft_ms"])
            print(label, name, "cached", hit, "mean TTFT ms", round(mean(times), 2))


def check_a100_boundary(branch):
    """Compare the seven cold B prompts at each forced prefill split."""
    data = json.loads((ROOT / "a100-470-split.json").read_bytes())
    hashes = data["hashes"]
    assert hashes["original_binary"] == branch["binaries"]["main"]
    patch = Path(__file__).with_name("seppia_boundary_451.patch")
    assert hashes["patch"] == hashlib.sha256(patch.read_bytes()).hexdigest()
    assert (
        hashes["probe_binary"]
        == "9cbd31bb9622225f0d9f9e832eb9230db948f6309f2f50784db3ffff08d5e296"
    )
    assert (
        hashes["source"]
        == "fe51830205dd0cb37369d50b92e117a661131ca23a68020950837aa35a7408c6"
    )
    assert (
        hashes["modified"]
        == "ce4eb6d0b1bd21a596ebb46509d5c9026d79fc9691f58afda35ef9a1abcfb346"
    )
    assert data["trace_sha256"] == branch["trace_sha256"]
    assert set(data["tests"]) == {"3072", "4064"}
    main = branch["parity"]["parity-2-auto"]["reference"]
    cold_b = {"other_tenant", "cold_return_B", "isolated_B"} | {
        f"independent_B_{i}" for i in range(4)
    }
    for boundary, test in data["tests"].items():
        ref = test["reference"]
        assert all(ref[k] == v for k, v in main.items())
        assert ref["boundary"] == 0 and test["boundary"] == int(boundary)
        for case in (ref, test):
            split = case["boundary"] or 4096
            cold = [
                (s["begin"], s["end"])
                for s in case["prefill_splits"]
                if s["reused"] == 0
            ]
            assert cold == [(0, 2048), (2048, split), (split, 4832), (4832, 4847)] * 7
            assert case["steps"] == main["steps"]
            assert case["same_as_cold"]["return_B"] == (split == 4064)
            aligned, original = case["return_B_controls"]
            assert aligned["hits"] == [3074, 4832] and original["hits"] == [4064, 4832]
            for control, equal in ((aligned, split != 4064), (original, split == 4064)):
                assert control["first_vs_repeat"]["equal"]
                row = control["repeat_vs_cold"]
                assert row["equal"] == equal
                assert row["first_changed_index"] == (None if equal else 5)
        matches = test["same_as_reference"]
        assert (
            matches.keys()
            == branch["parity"]["parity-2-auto"]["same_as_reference"].keys()
        )
        changed = {k for k, value in matches.items() if not value}
        assert changed == (cold_b if boundary == "4064" else set())
        print("A100 split", boundary, "changed", len(changed), "cold B replies")


def check_a100(version):
    """Keep the SM80 DFlash2 tests separate from the Windows timing blocks."""
    data = json.loads((ROOT / f"a100-{version}-checks.json").read_bytes())
    assert data["hardware"]["cc"] == "sm_80"
    assert data["toolchain"] == {"cuda": "13.4", "arch": 80}
    arms = {"main", "prefill", "checkpoints"}
    assert set(data["builds"]) == arms
    if version == 457:
        previous = json.loads((ROOT / "a100-448-checks.json").read_bytes())
        for key in ("inputs", "gate_sha256"):
            assert previous[key] == data[key]
        revisions = {k: v["revision"] for k, v in data["builds"].items()}
        report = (ROOT / "after-457.md").read_text(encoding="utf-8")
        assert all("/commit/" + rev + ")" in report for rev in revisions.values())
        assert data["dataset_sha256"] in (ROOT / "reproduce-428.md").read_text(
            encoding="utf-8"
        )
        assert data["probe_sha256"] == previous["probe_sha256"]
        probe = Path(__file__).with_name("seppia_reuse_probe.py")
        assert hashlib.sha256(probe.read_bytes()).hexdigest() == data["probe_sha256"]
        a3, c1 = (data["stock_recheck"][k] for k in ("a3", "c1"))
        assert a3["resident_layers"] == a3["total_layers"] == 40
        assert a3["active_slots"] == a3["checkpoint_slots"] == 32
        assert not a3["slot_telemetry"]
        assert c1["failed_case"] == "prose" and c1["first_different_character"] == 305
        assert c1["mega_graph"] == "partial=constraint"
        assert {k for k, v in c1["checks"].items() if v == "FAIL"} == {
            "batch",
            "strict_perf",
        }
        assert set(data["profiles"]) == arms
        assert set(data["reuse_trials"]) == {"main", "checkpoints"}
        for name, probes in data["reuse_trials"].items():
            assert set(probes) == {"12", "20"}
            for budget, record in probes.items():
                check_reclamation(record, int(budget), False)
                print(
                    name,
                    budget,
                    "active",
                    record["active_slots"],
                    "checkpoints",
                    record["checkpoint_slots"],
                    "events",
                    record["events"],
                    "reused",
                    record["turns"][-1]["reused"],
                )
        prefix = f"a100-{version}"
        for budget in ("12", "20"):
            a, b = (
                data["reuse_trials"][name][budget] for name in ("main", "checkpoints")
            )
            for field in ("active_slots", "checkpoint_slots", "events"):
                assert a[field] == b[field]
            assert a["turns"][1]["answer_sha256"] == b["turns"][1]["answer_sha256"]
        check_a100_runs(prefix, data, revisions)
        for name in arms:
            assert set(data["gates"][name]) == {"quick", "extra"}
    elif version == 470:
        older = json.loads((ROOT / "a100-457-checks.json").read_bytes())
        assert data["inputs"] == {
            key: val for key, val in older["inputs"].items() if key.endswith(".gguf")
        }
        for field in ("profiler_sha256", "dataset_sha256"):
            assert data[field] == older[field]
        builds = json.loads((ROOT / "integration-470.json").read_bytes())["470"][
            "builds"
        ]
        revisions = {k: builds[k]["revision"] for k in arms}
        assert {k: b["revision"] for k, b in data["builds"].items()} == revisions
        check_a100_runs("a100-470", data, revisions)
        check_a100_branch(data)
        check_a100_branch(data, parking=True)
        retry = data["first_attempt"]
        assert not retry["passed"] and len(retry["runs"]) == 2
        first, second = retry["runs"]
        assert (
            first["timed_out"] and first["exit_code"] == 143 and first["wall_s"] >= 400
        )
        assert not second["timed_out"] and second["exit_code"] == 0
        print(
            "Initial A100 8192 MiB profile, timeout at",
            first["wall_s"],
            "s, repeated on local CPUs",
        )
        view = dict(data, revisions=revisions)
        check_validation(view, repeats=0)
        parity(view)
    else:
        arms.add("hit")
    for name, binary in data["builds"].items():
        scan = binary["sm80_scan"]
        assert scan["hot_spill_count"] == len(data["sm80_spills"])
        if version == 448:
            assert scan["hot_spill_count"] == 28
        assert scan["verified_strict_hot_rc"] == int(bool(scan["hot_spill_count"]))
        print(name, "SM80 spill check", scan)
    if version == 470:
        return
    assert set(data["gates"]) == arms
    for arm, gates in data["gates"].items():
        for key, expected in (("quick", 5), ("extra", 1)):
            report = gates[key]
            assert len(report["cases"]) == expected
            assert report["status"] == (not report["floors"] and not report["vs_stock"])
            assert all(x["status"] == "RUN" for x in report["cases"].values())
            print(arm, key, "floors", report["floors"], "vs stock", report["vs_stock"])
    if version == 457:
        return
    wrapper = (ROOT / "reproduce-428.md").read_text(encoding="utf-8")
    wrapper = wrapper.split("cat >\"$OUT/no-draft.py\" <<'PY'\n")[1].split("\nPY\n")[0]
    digest = hashlib.sha256((wrapper + "\n").encode("utf-8")).hexdigest()
    assert digest == data["no_draft_wrapper_sha256"]
    controls = data["diagnostic_builds"]
    for name, digest in {
        "seppia_reuse_probe.py": data["probe_sha256"],
        "seppia_reclaim_448.patch": controls["grace"]["patch_sha256"],
        "seppia_reuse_first_448.patch": controls["hit"]["first_sha256"],
        "seppia_reuse_regression_448.patch": controls["hit"]["regression_sha256"],
    }.items():
        assert (
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            == digest
        ), name
    for trial in controls.values():
        assert trial["seppia"]["stock"] == data["builds"]["main"]["binary_sha256"]
    outcomes = {
        "stock": "pass",
        "stock_plus_regression": "missed_sibling",
        "grace": "unrelated_did_not_shrink",
        "selective": "pass",
        "selective_original": "pass",
    }
    assert data["cpu"].keys() == outcomes.keys()
    for name, cpu in data["cpu"].items():
        assert cpu["outcomes"] == {outcomes[name]: 30} and cpu["runs"] == 30
        print("CPU", name, cpu["outcomes"])
    assert len(data["diagnostics"]) == 10
    for name, d in data["diagnostics"].items():
        budget = {"B1": 20, "B2": 12}[name[:2]]
        check_reclamation(d, budget, name.endswith(("-grace", "-hit")))
        row = d["turns"][1]
        print(name, d["events"], "reused", row["reused"], "TTFT ms", row["ttft_ms"])

    for label, count in (("pairs", 4), ("no_draft", 2)):
        print("A100 diagnostic", label)
        summarize_reclamation(data[label], count, draft=label == "pairs")


def summarize_reclamation(rows, count, *, draft):
    pairs, placements = {}, {}
    for p in rows:
        index = p["budget"], p["block"], p["arm"]
        assert index not in pairs
        # With no drafter at 12 GiB, stock already retained the prefix.
        hit = p["arm"] == "hit" or (not draft and p["budget"] == 12)
        check_reclamation(p, p["budget"], hit, draft=draft)
        placement = (
            p["active_slots"],
            p["checkpoint_slots"],
            p["engine"]["moe_resident_slots"],
        )
        assert placements.setdefault(p["budget"], placement) == placement
        for turn in p["turns"]:
            assert re.fullmatch("[a-f0-9]{64}", turn["answer_sha256"])
        pairs[index] = p["turns"]
    assert len(pairs) == 4 * count
    for budget in (20, 12):
        print(budget, "GiB, active slots, checkpoints, experts", placements[budget])
        blocks = range(1, count + 1)
        stock = [pairs[budget, i, "main"] for i in blocks]
        test = [pairs[budget, i, "hit"] for i in blocks]
        for turn in (0, 1):
            a, b = ([r[turn]["ttft_ms"] for r in arm] for arm in (stock, test))
            same = sum(
                x[turn]["answer_sha256"] == y[turn]["answer_sha256"]
                for x, y in zip(stock, test, strict=True)
            )
            print(
                budget,
                "GiB, turn",
                turn + 1,
                "TTFT ms",
                a,
                b,
                "medians",
                median(a),
                median(b),
                "change %",
                round(100 * (median(b) / median(a) - 1), 2),
                "matching answers",
                same,
                "/",
                count,
            )
        for arm in (stock, test):
            print(
                "Reused",
                [b["reused"] for _, b in arm],
                "generated",
                [b["generated"] for _, b in arm],
            )


def check_recent(checks, prefix, version):
    """Check the same full model against the measured build of each revision."""
    builds = json.loads((ROOT / f"integration-{version}.json").read_bytes())[
        str(version)
    ]["builds"]
    older = json.loads((ROOT / "rtx4080-457-checks.json").read_bytes())
    for key in (
        "dataset_sha256",
        "weights",
        "validation_prompts_sha256",
        "identity_prompts_sha256",
    ):
        assert checks[key] == older[key], key
    assert checks["revisions"] == {
        name: b["revision"] for name, b in builds.items() if name != "rollback"
    }
    for arm, result in checks["windows_focused"].items():
        assert result["tests"] == [
            *(["elastic_vmm_invariants"] if version == 478 else []),
            "engine_loop",
            "engine_options",
            "gpu_memory_plan",
            "models_kv_pool",
            "models_qwen4",
        ]
        assert re.fullmatch("[0-9a-f]{64}", checks["executables_sha256"][arm])
        print(arm, "Windows CTest", len(result["tests"]), "passed")
    assert set(checks["windows_focused"]) == set(checks["revisions"])
    assert checks["windows_focused"]["prefill"]["gpu"]["message"].startswith(
        "nn_moe_prefill: PASS"
    )
    images = checks["cubin_images"]
    assert len(images) == 114 and all(re.fullmatch("[0-9a-f]{64}", h) for h in images)
    scan = checks["cuda135_windows_spills"]
    assert scan["hot_spill_count"] == len(scan["hot_kernels"])
    assert scan["gate_exit_code"] == int(bool(scan["hot_spill_count"]))
    print("Windows 13.5 strict spills", scan["gate_exit_code"], scan["hot_kernels"])
    check_validation(checks, repeats=0)
    parity(checks)
    for test in ("validation_sha256", "public_validation_sha256"):
        print(test, "matches #457", checks[test] == older[test])
    check_guest_profiles(checks, version)
    for label, run in checks["profile_mem"].items():
        arm = label.split("-")[-2]
        assert run["binary_sha256"] == builds[arm]["cuda"]["cli_sha256"]
    print(
        "Stopped native and WSL attempts excluded",
        len(checks["guarded_attempts"]),
        len(checks["wsl_aborts"]),
    )
    if version == 470:
        check_model_blas(checks, older)
    for name in ("validation", "public_validation"):
        result = checks[name] if name == "public_validation" else checks[name]["main"]
        assert result["pass"]
        expected = (
            ((144, 144), (127, 128), (508, 512))
            if name == "public_validation"
            else ((27, 27), (24, 24), (96, 96))
        )
        shapes = result["shapes"]
        assert [
            (shapes[key]["top1_matches"], shapes[key]["stages"])
            for key in ("m1", "m8", "r20")
        ] == list(expected)
    check_direct(checks)
    blocks = perf_blocks(prefix, checks["revisions"])
    check_coverage(prefix, blocks, checks)
    processes = []
    for block, order in enumerate(
        (("main", "checkpoints"), ("checkpoints", "main")), 1
    ):
        processes.extend(f"b-27648-2048-8K-{block}-{arm}" for arm in order)
    budget, count = (5120, 2) if version == 470 else (8192, 4)
    for block, order in enumerate(("pm", "mp", "mp", "pm")[:count], 1):
        for arm in order:
            label = "main" if arm == "m" else "prefill"
            processes.append(f"b-{budget}-4096-32K-{block}-{label}")
    assert (
        [bench_label(row) for row in rows(prefix, "bench")] == list(blocks) == processes
    )
    for row in rows(prefix, "bench"):
        short = row["window"] == "8K"
        assert int(row["runs"]) == (3 if short else 2)
        assert int(row["checkpoints"]) == (4 if row["arm"] == "checkpoints" else 1)
        assert int(row["prompt_tokens"]) == (6168 if short else 29380)
        assert int(row["followup_reused"]) == (6160 if short else 29376)
    public(prefix, blocks)
    paired_prefill(prefix, blocks)


def check_validation(checks, *, repeats):
    arms = set(checks["revisions"])
    assert (
        arms == {"main", "prefill", "checkpoints"} == set(checks["validation_sha256"])
    )
    hashes = checks["public_validation_sha256"]
    assert set(hashes) == arms and len(set(hashes.values())) == 1
    assert len(set(checks["validation_sha256"].values())) == 1
    public_result = checks["public_validation"]
    assert len(public_result["cases"]) == 16
    print("16 public prompts, identical validator output on all three builds")
    parity(
        {
            "revisions": {"main": checks["revisions"]["main"]},
            "validation": {"main": public_result},
        }
    )
    assert len(checks.get("r20_repeat", {})) == repeats * len(arms)
    for label, repeat in sorted(checks.get("r20_repeat", {}).items()):
        shape = repeat["shapes"]["r20"]
        errors = shape["stages"] - shape["top1_matches"]
        assert errors == len(repeat["mismatches"])
        ties = sum("ref_gap=0 " in line for line in repeat["mismatches"])
        print(label, "R20 errors", errors, "tied at reference", ties)


def check_direct(checks):
    digests = checks["offload_m1_record_sha256"]
    assert set(digests) == {"logits", *checks["revisions"]}
    print("Distinct offloaded recording digests", len(set(digests.values())))
    for arm in checks["revisions"]:
        direct = checks["offload_m1"][arm]
        assert direct["stages"] == direct["top1_matches"] == 27
        assert direct["exact_elements"] == direct["elements"] == 6_704_640
        assert direct["mean_kl"] <= 0.02 and direct["max_kl"] <= 0.15
        print(
            "Offloaded M=1",
            arm,
            direct["top1_matches"],
            "mean KL",
            direct["mean_kl"],
            "equal logits",
            direct["exact_elements"],
            "/",
            direct["elements"],
        )


def check_focused(checks, prefix, base):
    """Verify each available comparison without inferring absent trials."""
    scope = checks["coverage"]
    expected = FOCUSED_PAIRS[base]
    assert scope["pairs"] == expected and scope["kind"] == "intermediate"
    assert scope["direct_offload"] == ("offload_m1" in checks) == (base != 451)
    repeats = 2 if base in (448, 457) else 0
    assert scope["r20_repeats_per_build"] == repeats
    check_validation(checks, repeats=repeats)
    if scope["direct_offload"]:
        check_direct(checks)
    check_builds_and_profiles(checks)
    singles = ["b-8192-2048-8K-1-main"] if base == 446 else []
    assert scope["unpaired_processes"] == singles
    published = set(singles)
    for window, blocks in expected.items():
        other, chunk = ("checkpoints", 2048) if window == "8K" else ("prefill", 4096)
        for index in blocks:
            for arm in ("main", other):
                published.add(f"b-8192-{chunk}-{window}-{index}-{arm}")
    if published:
        logs = perf_blocks(prefix, checks["revisions"])
        assert set(logs) == published
        check_coverage(prefix, logs, checks)
        public(prefix, logs)
        if singles:
            print("Unpaired, no comparison", *singles)
        if "32K" in expected:
            paired_prefill(prefix, logs)
    private_rows = 72 if base == 448 else 0
    assert scope["private_branch_rows"] == private_rows
    if private_rows:
        assert len(rows(prefix, "trace")) == private_rows
        trace(prefix, per_step=True)
    if base in PUBLIC_REPLAY:
        public_history(prefix)


def check_refresh(checks, prefix):
    """Recompute the hardware checks that are specific to the post-#417 builds."""
    from seppia_branch_trace import TRACE

    check_validation(checks, repeats=2)
    restored = checks["packed_smoke"]["verified"]
    formats = set()
    for control in checks["controls"]:
        steps = {r["step"]: r for r in control["steps"]}
        assert steps["other_tenant"]["reused"] == steps["seed"]["reused"] == 0
        if audit := control.get("audit"):
            restored += audit["verified"]
            formats.add(control["label"].split("-")[-3])
    assert formats == {"fp8", "seal4", "seal42", "seal3", "seal2"}
    print("Private trace and packed prefill, verified restores", restored)
    matched = checks["matched_branches"]
    print("Build-to-build text comparison, including cold controls")
    for key, run in sorted(matched.items()):
        ref = run["reference"]
        assert run["max_batch"] == ref["max_batch"]
        for a, b in zip(ref["steps"], run["steps"], strict=True):
            assert (a["step"], a.get("prompt")) == (b["step"], b.get("prompt"))
        equal = run["same_as_reference"]
        assert len(equal) == (20 if run["return_B_controls"] else 11)
        assert all(
            x["steps"][-1]["reused"] == x["steps"][0]["reused"] == 0 for x in (ref, run)
        )
        print(
            key,
            sum(equal.values()),
            "/",
            len(equal),
            "different",
            [k for k, v in equal.items() if not v],
            "B vs cold on main / fork",
            ref["same_as_cold"]["return_B"],
            run["same_as_cold"]["return_B"],
        )
    code = checks["public_branches"]
    assert code["revision"] == checks["revisions"]["main"]
    assert code["trace_sha256"] == TRACE
    print(
        "Public code, build, batch, fitted checkpoints, B reuse, agreement with cold B"
    )
    for run in code["runs"]:
        steps = {r["step"]: r for r in run["steps"]}
        assert (
            len(steps) == 9 and steps["interrupt_A"]["disconnected_after_events"] == 7
        )
        assert steps["other_tenant"]["reused"] == steps["seed"]["reused"] == 0
        assert all(p["reused"] == 0 for p in run["independent_B_controls"])
        if audit := run.get("audit"):
            assert audit["verified"] >= audit["reported_hits"] > 0
            restored += audit["verified"]
        if same := run.get("same_as_reference"):
            print(
                "Public completions matching main", sum(same.values()), "/", len(same)
            )
        print(
            run["arm"],
            run["max_batch"],
            run["fitted"],
            steps["return_B"]["reused"],
            run["same_as_cold"]["return_B"],
        )
    print("Total byte-verified restores", restored)
    compare_boundaries(checks)
    check_builds_and_profiles(checks)
    if "identity_repeats" in checks:
        compare_identity_repeats(checks["identity_repeats"])
    for arm, identity in checks["identity"].items():
        print(arm, "server checks", identity["checks"])
        if "accepted_near_ties" in identity:
            near = identity["accepted_near_ties"]
            assert len(near) == identity["wave"]["near_tie_flips"]
            assert all(0 <= chosen["gap_nats"] <= 0.15 for chosen in near)
            print(arm, "accepted batch margins (nats)", [c["gap_nats"] for c in near])
        print(arm, "batch vs solo", identity["batch_vs_solo"])
        print(arm, "solo vs main", identity["solo_vs_main"])
        print(arm, "batch vs main", identity["batch_vs_main"])
    check_direct(checks)
    previous = checks["before_sparse_fix"]["repeat"]
    print(
        "Before #349, main vs main, equal logits",
        previous["exact_elements"],
        "/",
        previous["elements"],
    )
    for mib in (6144, 8192):
        pair = [checks["scratch"][f"scratch-{mib}-1-{a}"] for a in ("main", "prefill")]
        assert all(p["rows"] == 4096 and p["need"] <= p["budget"] for p in pair)
        assert len({(p["need"], p["expert_slots"]) for p in pair}) == 1
        print("4096-row scratch", mib, "MiB placement", pair[0]["need"], "bytes")
    assert all(
        p["is_feasible"]
        and p["has_spilled_experts"]
        and p["resolved_spill_mode"] == "gpu"
        for p in checks["auto"].values()
    )
    for name, run in checks["overlap"].items():
        shared = run["overlap_ns"]
        assert 0 <= shared <= min(run["fill_ns"], run["gemm_ns"])
        for kind in ("fill", "gemm"):
            pct = round(100 * shared / run[f"{kind}_ns"], 3)
            assert pct == run[f"pct_of_{kind}"]
        print(
            name,
            "overlap ms",
            shared / 1e6,
            "% fill",
            run["pct_of_fill"],
            "% expert GEMM",
            run["pct_of_gemm"],
            "union ms",
            (run["fill_ns"] + run["gemm_ns"] - shared) / 1e6,
        )
    by_suite = defaultdict(dict)
    for label, result in sorted(checks["extra_shapes"].items()):
        _, budget, suite, arm = label.split("-")
        by_suite[budget, suite][arm] = result
        if result["remap_guard"]:
            assert not result["compare_logits"]
            print(label, "remap limit", result["expert_slots"], "experts")
        else:
            assert result["compare_logits"]
            print(
                label,
                "passed",
                result["passed"],
                {
                    k: (q["top1_matches"], q["stages"])
                    for k, q in result["shapes"].items()
                },
            )
    placements = {r["budget_mib"] for r in rows(prefix, "bench")}
    assert set(by_suite) == {
        (size, prompts) for size in placements for prompts in ("review", "public")
    }
    for key, results in by_suite.items():
        assert set(results) == set(checks["revisions"])
        assert len({r["reference_sha256"] for r in results.values()}) == 1
        for result in results.values():
            if result["compare_logits"]:
                assert result["passed"] == all(
                    shape["top1_matches"] / shape["stages"] >= 0.99
                    and shape["mean_kl"] <= 0.02
                    and shape["max_kl"] <= 0.15
                    for shape in result["shapes"].values()
                )
        print(
            key,
            "distinct validator outputs",
            len({r.get("result_sha256") for r in results.values()}),
        )


def check_guest_profiles(checks, base):
    """Compare completed guest process checks with the published scope."""
    expected_profiles = {
        (budget, arm)
        for budget in WSL_BUDGETS.get(base, ())
        for arm in checks["revisions"]
    }
    if not expected_profiles:
        print("No completed WSL2 process profiles for this revision")
    observed_profiles = set()
    for name, run in checks["profile_mem"].items():
        cell = re.fullmatch(r"mem-(\d+)-2048-8192-(\w+)-[1-9]\d*", name)
        assert cell, name
        observed_profiles.add(cell.groups())
        assert run["gpu_available"] and len(run["runs"]) == 2
        assert run["passed"] == all(
            r["exit_code"] == 0
            and not r["failures"]
            and not r["orphan_count"]
            and not r["oom_killed"]
            and r["vram_leak_mb"] == 0
            for r in run["runs"]
        )
        print(
            name,
            "memory pass",
            run["passed"],
            "residual MiB",
            [r["vram_leak_mb"] for r in run["runs"]],
            "peak device delta MiB",
            [r["peak_gpu_delta_mb"] for r in run["runs"]],
        )
    assert observed_profiles == expected_profiles, observed_profiles ^ expected_profiles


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
    if not __debug__:
        raise SystemExit("Run without -O to enable the evidence checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    versions = parser.add_mutually_exclusive_group()
    for version in (282, 284, 289, 307, *REFRESH_BASES, 470, 478):
        versions.add_argument(
            f"--after-{version}",
            action="store_const",
            const=version,
            dest="base",
            help=f"Use the comparison after upstream #{version}.",
        )
    versions.add_argument(
        "--across-refresh",
        action="store_true",
        help="Compare public code replays and matched 32K blocks on the repeated comparisons.",
    )
    versions.add_argument(
        "--integration",
        action="store_true",
        help="Check Linux builds and 4080 fixtures from #460 through #478.",
    )
    for version in (448, 457, 470, 478):
        versions.add_argument(
            f"--a100-{version}",
            action="store_const",
            const=version,
            dest="a100",
            help=f"Check the separate A100 Qwen4 trials after #{version}.",
        )
    args = parser.parse_args()
    if args.integration:
        check_integration(ROOT)
        raise SystemExit(0)
    if args.a100 == 478:
        data = check_tier_reuse(ROOT)
        revisions = {name: entry["revision"] for name, entry in data["builds"].items()}
        check_a100_runs("a100-478", data, revisions)
        check_a100_branch(data, version=478)
        check_a100_branch(data, version=478, parking=True)
        check_immediate_retries(data)
        raise SystemExit(0)
    if args.a100:
        check_a100(args.a100)
        raise SystemExit(0)
    if args.across_refresh:
        across_refresh()
        raise SystemExit(0)
    prefix = f"rtx4080-{args.base}" if args.base else "rtx4080"
    refresh = args.base in REFRESH_BASES
    checks = json.loads((ROOT / f"{prefix}-checks.json").read_bytes())
    if args.base in (470, 478):
        check_recent(checks, prefix, args.base)
        raise SystemExit(0)
    if args.base == 457:
        a100 = json.loads((ROOT / "a100-457-checks.json").read_bytes())
        assert checks["dataset_sha256"] == a100["dataset_sha256"]
        assert checks["revisions"] == {
            k: v["revision"] for k, v in a100["builds"].items()
        }
    if refresh:
        check_guest_profiles(checks, args.base)
    if args.base in FOCUSED_PAIRS:
        check_focused(checks, prefix, args.base)
        parity(checks)
        raise SystemExit(0)
    logs = perf_blocks(prefix, checks["revisions"])
    public(prefix, logs)
    if refresh:
        check_coverage(prefix, logs, checks)
        print("32K with the first process pair excluded from both arms")
        public(prefix, logs, start_block=2, window="32K")
        paired_prefill(prefix, logs)
        replay_history(checks, prefix)
        check_refresh(checks, prefix)
    if args.base == 284:
        print("Sensitivity check using just the two pairs after the spill audit")
        public(prefix, logs, start_block=2)
    else:
        if args.base == 307:
            print("Sensitivity check using just the reversed process order")
            public(prefix, logs, start_block=2)
        trace(prefix, per_step=refresh)
    if args.base not in (289, 307) and not refresh:
        django(prefix, logs)
    parity(checks)
    if args.base == 307:
        linux_smoke(checks["a5000"])
