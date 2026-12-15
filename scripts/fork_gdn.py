"""Separate prefill arithmetic from decode and offload changes on SM89."""

import argparse
import math
import statistics
import tempfile
from dataclasses import replace
from pathlib import Path

from fork_4080 import task_changes, verify_profiles
from fork_bursts import SINGLE, rounded
from fork_coding import GATE, WORK, Config, block_order, groups, hashes, study
from fork_draft_profile import write
from fork_results import (
    DOC,
    HC_REDUCTION,
    MERGED_NATIVE,
    MERGED_STACKED,
    MERGED_WY,
    ORDERED_SPARSE,
    SINGLE_STAGE_GDN,
    STACKED_HC,
    UPSTREAM_GDN,
    UPSTREAM_NATIVE,
    UPSTREAM_STACKED,
    UPSTREAM_WY,
    thinking_sampling,
)
from fork_samples import check_row, gather

BLOCKS = DOC / "fork-4080-current-blocks.csv"
SUMMARY = DOC / "fork-4080-current.csv"
UPDATE_BLOCKS = DOC / "fork-4080-update-blocks.csv"
UPDATE_SUMMARY = DOC / "fork-4080-update.csv"
NATIVE_BLOCKS = DOC / "fork-4080-native-blocks.csv"
NATIVE_SUMMARY = DOC / "fork-4080-native.csv"
BUDGETED = DOC / "fork-4080-answers.csv"
STACKED_BLOCKS = DOC / "fork-4080-stacked-blocks.csv"
STACKED_SUMMARY = DOC / "fork-4080-stacked.csv"
STACKED_ANSWERS = DOC / "fork-4080-stacked-answers.csv"
ANSWER_SUMMARY = DOC / "fork-4080-answer-summary.csv"
REDUCTION = DOC / "fork-4080-hc-accuracy.csv"
LABELS = ("main", "control", "fast")
POLICIES = {"r": "resident", "e": "elastic", "f": "fixed"}
SEED_ORDER = (42, 97, 1234, 123, 4096, 17, 79, 101)
SHORT_LIST = set(SEED_ORDER[:3])
SEEDS = {4096: set(SEED_ORDER), 32768: SHORT_LIST}
BASES = {
    "g": (UPSTREAM_GDN, ORDERED_SPARSE),
    "w": (UPSTREAM_WY, MERGED_WY),
    "m": (UPSTREAM_NATIVE, MERGED_NATIVE),
    "c": (UPSTREAM_STACKED, HC_REDUCTION),
}
PLACEMENTS = {"g": ("r",), "w": ("r",), "m": ("r",), "c": tuple(POLICIES)}


def order(code, series="g"):
    for row in block_order(SINGLE + series + code + "-", ("stock", "gdn", "fast")):
        if code != "f" or row[0] == 1:
            yield row


def configurations(tests, code, series="g"):
    """Keep the control's numerical settings while switching on decode optimizations."""
    by_tag = {
        trial["tag"]: cfg
        for (cfg, _, _), records in tests.items()
        for trial, _ in records
    }
    upstream, fork = BASES[series]
    _, _, tags, _ = next(order(code, series))
    stock, single, fast = [by_tag[t] for t in tags]
    cap = code != "r"
    profile = {"SEPPIA_PREFILL_CHUNK": "4096"} if cap else {}
    assert stock == Config(
        upstream, 14848 if cap else 0, code == "f", False, tuple(profile.items())
    )
    assert single.control(upstream) == fast.control(upstream) == stock
    assert single.revision == fast.revision == fork
    assert fast.placement() == POLICIES[code]
    profile["SEPPIA_QWEN4_GDN_SINGLE_STAGE"] = "1"
    profile["SEPPIA_QWEN4_ORDERED_SPARSE"] = "grouped" if series in ("m", "c") else "1"
    if series == "c":
        profile["SEPPIA_QWEN4_HC_FOUR_WARPS"] = "1"
    assert dict(single.switches) == profile
    profile.update(
        SEPPIA_QWEN4_FIXED_EIGHT="1",
        SEPPIA_QWEN4_HC_EIGHT="1",
        SEPPIA_QWEN4_TREE_IO="direct",
    )
    if cap:
        profile.update(
            SEPPIA_QWEN4_MOE_FREQUENCY="1",
            SEPPIA_QWEN4_MOE_OVERLAP="stage",
            SEPPIA_QWEN4_PREFILL_PIPELINE="1",
        )
        profile["SEPPIA_QWEN4_MOE_BIAS"] = dict(fast.switches)["SEPPIA_QWEN4_MOE_BIAS"]
    if code == "e":
        profile["SEPPIA_QWEN4_MOE_ELASTIC"] = "1"
    assert dict(fast.switches) == profile
    return stock, single, fast


def gate(tests, configs):
    stock, single, fast = [tests[cfg, 8192, "he"] for cfg in configs]
    assert len(hashes(single, "he")) == 1
    assert hashes(single, "he") == hashes(fast, "he")
    assert min(t["passed"] for _, t in single + fast) >= GATE
    assert len({r["exe_sha256"] for r, _ in single + fast}) == 1
    return [min(t["passed"] for _, t in arm) for arm in (stock, single, fast)]


def detail(policy, test, configs, trials, scores):
    assert [Config.of(run) for run, _ in trials] == list(configs)
    (a, x), (b, y), (c, z) = trials
    assert b["exe_sha256"] == c["exe_sha256"]
    assert a["ctx"] == b["ctx"] == c["ctx"] == 536576
    assert a.get("sampling") == b.get("sampling") == c.get("sampling")
    assert a.get("request_tokens") == b.get("request_tokens") == c.get("request_tokens")
    assert x["cached"] == y["cached"] == z["cached"]
    assert all(t["prompt"] - t["cached"] == 8205 for _, t in trials)
    live = test.startswith("live")
    text_key = "sha256" if live else "ids_sha256"
    if not live:
        assert x[text_key] == y[text_key] == z[text_key]
    assert y["tokens"] == z["tokens"]
    assert hashes([(b, y)], test) == hashes([(c, z)], test)
    result = {"placement": policy, "test": test}
    for key, score, (run, t) in zip(LABELS, scores, trials, strict=True):
        result.update(
            {
                key + "_tag": run["tag"],
                key + "_he": score,
                key + "_tps": t["tps"],
                key + "_ttft_ms": 1000 * t["ttft"] if live else t["ttft_ms"],
                key + "_rounds": t["rounds"],
                key + "_target_graph_replays": t.get("spec_graph_replays"),
                key + "_verified_rows": t.get("verified_rows"),
                key + "_lookup_rounds": t.get("lookup_rounds"),
                key + "_tokens": t["tokens"],
                key + "_tokens_per_round": (t["tokens"] - 1) / t["rounds"],
                key + "_ms_per_round": 1000
                * (t["tokens"] - 1)
                / (t["tps"] * t["rounds"]),
                key + "_finished": t.get("finish") == "stop" if live else None,
                key + "_tool_calls": t.get("finish") == "tool_calls" if live else None,
                key + "_visible": t.get("visible") is not None if live else None,
                key + "_first_content_s": t.get("visible"),
                # Replay records round TTFT and TPS, so this duration is approximate.
                key + "_elapsed_s": t["elapsed"]
                if live
                else t["ttft_ms"] / 1000 + (t["tokens"] - 1) / t["tps"],
                key + "_repeated": t["duplicate_windows"] > 0 if live else None,
                key + "_repeat_chars": t.get("longest_nonoverlap"),
                key + "_peak_mib": run["peak_mib"],
            }
        )
        if key != "fast":
            result[key + "_same_text"] = t[text_key] == z[text_key]
            result[key + "_same_work"] = hashes([(run, t)], test) == hashes(
                [(c, z)], test
            )
            result["fast_vs_" + key + "_pct"] = 100 * (z["tps"] / t["tps"] - 1)
    for key in ("main", "control"):
        period = result[key + "_ms_per_round"] / result["fast_ms_per_round"]
        yield_ratio = (
            result["fast_tokens_per_round"] / result[key + "_tokens_per_round"]
        )
        assert math.isclose(
            period * yield_ratio, result["fast_tps"] / result[key + "_tps"]
        )
        result["fast_vs_" + key + "_round_rate_pct"] = 100 * (period - 1)
        result["fast_vs_" + key + "_tokens_per_round_pct"] = 100 * (yield_ratio - 1)
        result["fast_vs_" + key + "_seconds_saved"] = (
            result[key + "_elapsed_s"] - result["fast_elapsed_s"]
        )
    return result


def rows(tests, samples, code, series="g"):
    configs = configurations(tests, code, series)
    scores = gate(tests, configs)
    by_tag = {
        (run["tag"], key): (run, t)
        for (_, _, key), records in tests.items()
        for run, t in records
    }
    for block, k, tags, launches in order(code, series):
        for key in (WORK[:2], ("path",), ("main64",))[k]:
            trials = [by_tag[tag, key] for tag in tags]
            row = detail(POLICIES[code], key, configs, trials, scores)
            yield {
                **row,
                "mode": "greedy" if k == 0 else "replay",
                "block": block,
                "seed": None,
                "launch_order": " ".join(launches),
            }
    planned = (
        SEEDS
        if series == "g"
        else {4096: {"r": SEEDS[4096], "e": SHORT_LIST, "f": {42}}[code]}
    )
    for cap, seeds in planned.items():
        for depth in (32, 64):
            arms = [samples[cfg, cap, depth] for cfg in configs]
            assert arms[0].keys() == arms[1].keys() == arms[2].keys()
            assert arms[0].keys() == seeds
            for seed in sorted(arms[0]):
                trials = [arm[seed][:2] for arm in arms]
                row = detail(POLICIES[code], f"live{depth}", configs, trials, scores)
                yield {
                    **row,
                    "mode": f"sample-{cap}",
                    "block": None,
                    "seed": seed,
                    "launch_order": "",
                }


def answer_rows(tests, series):
    """Check the forced close separately from high-effort unconstrained generation."""
    placement = "r"
    configs = configurations(tests, placement, series)
    planned = SEEDS[4096] if series == "w" else SHORT_LIST
    scores = gate(tests, configs)
    records = {}
    for run in study(f"fork-b89-{series}{placement}-"):
        cfg = Config.of(run)
        assert cfg in configs and run["request_tokens"] == 4096
        he = tests[cfg, 8192, "he"]
        assert any(r["exe_sha256"] == run["exe_sha256"] for r, _ in he)
        seed = run["sampling"]["seed"]
        assert run["sampling"] == thinking_sampling(seed, 2048)
        for t in run["rows"]:
            check_row(t, 4096)
            key = (seed, t["depth"], cfg)
            assert key not in records
            records[key] = run, t
    assert len(records) == 2 * len(planned) * len(configs)
    for depth in (32, 64):
        for seed in sorted(planned):
            trials = [records[seed, depth, cfg] for cfg in configs]
            pair = detail(POLICIES[placement], f"live{depth}", configs, trials, scores)
            assert pair["control_same_work"]
            assert trials[1][1]["answer_stats"] == trials[2][1]["answer_stats"]
            for role, score, (run, t) in zip(LABELS, scores, trials, strict=True):
                answer = t["answer_stats"]
                assert len(bytes.fromhex(answer["sha256"])) == 32
                assert 0 <= answer["chars"] <= t["chars"]
                assert (answer["chars"] > 0) == (t["visible"] is not None)
                assert 0 <= answer["longest_nonoverlap"] <= answer["chars"] // 2
                assert 0 <= answer["duplicate_windows"] <= max(0, answer["chars"] - 511)
                if t["nonspace"] is not None:
                    assert t["visible"] <= t["nonspace"] <= t["last"]
                yield rounded(
                    {
                        "placement": POLICIES[placement],
                        "depth_k": depth,
                        "seed": seed,
                        "role": role,
                        "tag": run["tag"],
                        "he_pass": score,
                        "peak_mib": run["peak_mib"],
                        "cached": t["cached"],
                        "fresh": t["prompt"] - t["cached"],
                        "thinking_budget": run["sampling"]["thinking_budget_tokens"],
                        "output_cap": run["request_tokens"],
                        "reasoning_tokens": t["reasoning_tokens"],
                        "total_tokens": t["tokens"],
                        "finish": t["finish"],
                        "ttft_ms": 1000 * t["ttft"],
                        "first_content_s": t["visible"],
                        "first_nonspace_s": t["nonspace"],
                        "elapsed_s": t["elapsed"],
                        "decode_tps": t["tps"],
                        "rounds": t["rounds"],
                        "answer_chars": answer["chars"],
                        "answer_max_repeat": answer["longest_nonoverlap"],
                        "answer_duplicate_windows": answer["duplicate_windows"],
                        "answer_sha256": answer["sha256"],
                        "full_max_repeat": t["longest_nonoverlap"],
                        "full_duplicate_windows": t["duplicate_windows"],
                        "full_sha256": t["sha256"],
                    }
                )


def answer_summary(series, records):
    """Separate a first streamed token from a visible answer or tool call."""
    for placement, depth in dict.fromkeys(
        (r["placement"], r["depth_k"]) for r in records
    ):
        group = {
            (r["role"], r["seed"]): r
            for r in records
            if (r["placement"], r["depth_k"]) == (placement, depth)
        }
        seeds = SEED_ORDER if series == "w" else SEED_ORDER[:3]
        assert len(group) == len(seeds) * len(LABELS)
        for role in LABELS:
            rows = [group[role, seed] for seed in seeds]
            visible = [
                r["first_nonspace_s"] for r in rows if r["first_nonspace_s"] is not None
            ]
            fast = [group["fast", seed] for seed in seeds]
            gains = [
                100 * (f["decode_tps"] / r["decode_tps"] - 1)
                for r, f in zip(rows, fast, strict=True)
            ]
            finish = [r["finish"] for r in rows]
            assert set(finish) <= {"tool_calls", "stop", "length"}
            yield rounded(
                {
                    "upstream": BASES[series][0][:7],
                    "fork": BASES[series][1][:7],
                    "placement": placement,
                    "depth_k": depth,
                    "role": role,
                    "samples": len(rows),
                    "visible": len(visible),
                    "stop": finish.count("stop"),
                    "tool_calls": finish.count("tool_calls"),
                    "length": finish.count("length"),
                    "full_repeated": sum(r["full_duplicate_windows"] > 0 for r in rows),
                    "answer_repeated": sum(
                        r["answer_duplicate_windows"] > 0 for r in rows
                    ),
                    "answer_max_repeat": max(r["answer_max_repeat"] for r in rows),
                    "first_nonspace_s": statistics.median(visible) if visible else None,
                    **{
                        field: statistics.median(r[field] for r in rows)
                        for field in (
                            "ttft_ms",
                            "elapsed_s",
                            "decode_tps",
                            "total_tokens",
                            "reasoning_tokens",
                        )
                    },
                    "fast_gain_pct": statistics.median(gains)
                    if role != "fast"
                    else None,
                    "fast_wins": sum(g > 0 for g in gains) if role != "fast" else None,
                }
            )


def summarize(records):
    for key in dict.fromkeys((r["placement"], r["mode"], r["test"]) for r in records):
        batch = [r for r in records if (r["placement"], r["mode"], r["test"]) == key]
        report = dict(zip(("placement", "mode", "test"), key, strict=True))
        report["n"] = len(batch)
        for name in LABELS:
            # Each arm has one gate result shared by every timing and seed.
            (score,) = {r[name + "_he"] for r in batch}
            report[name + "_he"] = score
            for suffix in (
                "_tps",
                "_ttft_ms",
                "_rounds",
                "_ms_per_round",
                "_tokens_per_round",
                "_tokens",
            ):
                field = name + suffix
                report[field] = statistics.median(r[field] for r in batch)
            report[name + "_peak_mib"] = max(r[name + "_peak_mib"] for r in batch)
            for suffix in ("_first_content_s", "_elapsed_s"):
                values = [
                    r[name + suffix] for r in batch if r[name + suffix] is not None
                ]
                report[name + suffix] = statistics.median(values) if values else None
            for metric in ("_repeated", "_finished", "_visible", "_tool_calls"):
                report[name + metric] = (
                    sum(int(r[name + metric]) for r in batch)
                    if key[-1].startswith("live")
                    else None
                )
            report[name + "_max_repeat_chars"] = (
                max(r[name + "_repeat_chars"] for r in batch)
                if key[-1].startswith("live")
                else None
            )
            if name != "fast":
                for suffix in ("_same_text", "_same_work"):
                    report[name + suffix] = sum(r[name + suffix] for r in batch)
                field = "fast_vs_" + name + "_pct"
                report[field] = statistics.median(r[field] for r in batch)
                report[field + "_min"] = min(r[field] for r in batch)
                report[field + "_max"] = max(r[field] for r in batch)
                for suffix in (
                    "_round_rate_pct",
                    "_tokens_per_round_pct",
                    "_seconds_saved",
                ):
                    component = "fast_vs_" + name + suffix
                    report[component] = statistics.median(r[component] for r in batch)
                report[name + "_beaten"] = sum(r[field] > 0 for r in batch)
                # This sensitivity check never removes outputs from the main result.
                clean = [
                    r[field]
                    for r in batch
                    if r[name + "_repeated"] is False and r["fast_repeated"] is False
                ]
                report[name + "_no_repeat_n"] = (
                    len(clean) if key[-1].startswith("live") else None
                )
                report[name + "_no_repeat_gain_pct"] = (
                    statistics.median(clean) if clean else None
                )
        yield rounded(report)


def reduction_rows(tests):
    """Isolate the HC reduction width from dispatch specialization and prefill."""
    suites = {
        run["tag"]: run
        for (_, ctx, key), trials in tests.items()
        if key == "he" and ctx == 8192
        for run, _ in trials
    }
    stock, single, fast = configurations(tests, "r", "m")
    width = ("SEPPIA_QWEN4_HC_FOUR_WARPS", "1")

    def get(name, cfg):
        run = suites[f"{SINGLE}{name}-h"]
        assert Config.of(run) == cfg
        return run

    def four_warps(cfg):
        return replace(cfg, switches=tuple(sorted((*cfg.switches, width))))

    def compare(run, ref, test, *, identical=False):
        same_binary = run["exe_sha256"] == ref["exe_sha256"]
        changes = task_changes(run, ref)
        if identical:
            assert changes["same_digest"] and changes["changed_programs"] == 0
        if test == "width":
            assert same_binary
            before, after = Config.of(ref), Config.of(run)
            assert after == four_warps(before)
        return {"test": test, "same_binary": same_binary, **changes}

    for original, old, default, four in (
        (stock, "stock", "off", "four"),
        (single, "gdn", "eight", "gdn"),
        (fast, "fast", "eightfast", "fast"),
    ):
        mode = "off" if old == "stock" else old
        x = get("xr-" + mode, replace(original, revision=MERGED_STACKED))
        z = get("zr-" + mode, replace(original, revision=STACKED_HC))
        auto = replace(original, revision=HC_REDUCTION)
        current = get("cr-" + default, auto)
        restored = get("cr-" + four, four_warps(auto))
        if old == "stock":
            upstream = get("xr-stock", replace(stock, revision=UPSTREAM_STACKED))
            yield compare(x, upstream, "defaults", identical=True)
        yield compare(z, x, "retarget", identical=True)
        yield compare(current, z, "new_flag_off", identical=True)
        yield compare(restored, current, "width")
        yield compare(
            restored, get("mr-" + old, original), "previous_base", identical=True
        )
    for a, b in (("eightfast", "eight"), ("fast", "gdn")):
        run, ref = (suites[f"{SINGLE}cr-{tag}-h"] for tag in (a, b))
        assert run["exe_sha256"] == ref["exe_sha256"]
        yield compare(run, ref, "speed_switches", identical=True)
    hybrid = four_warps(replace(fast, revision=HC_REDUCTION, hybrid=True))
    yield compare(
        get("cr-hyfast", hybrid),
        get("mr-hyfast", replace(fast, hybrid=True)),
        "previous_hybrid",
        identical=True,
    )


def check_controls(tests):
    """Default behavior, arithmetic isolation and repeated matched work."""
    stock, control, _ = configurations(tests, "r")
    sparse_only = Config(
        ORDERED_SPARSE, 0, False, False, (("SEPPIA_QWEN4_ORDERED_SPARSE", "1"),)
    )
    gdn_only = Config(
        SINGLE_STAGE_GDN, 0, False, False, (("SEPPIA_QWEN4_GDN_SINGLE_STAGE", "1"),)
    )
    diagnostic = groups("fork-chunk32-")

    def he(cfg):
        return hashes(tests[cfg, 8192, "he"], "he")

    assert len(he(stock)) == 1 and he(stock) == he(sparse_only)
    assert len(he(control)) == 1 and he(control) == he(gdn_only)
    assert he(control) == hashes(diagnostic[stock, 8192, "he"], "he")
    stock, single, fast = configurations(tests, "r", "m")
    native_sparse = replace(
        stock,
        revision=MERGED_NATIVE,
        switches=(("SEPPIA_QWEN4_ORDERED_SPARSE", "grouped"),),
    )
    assert len(he(stock)) == 1 and he(stock) == he(native_sparse)
    assert he(single) == he(fast) == he(control)
    switches = dict(fast.switches)
    assert switches.pop("SEPPIA_QWEN4_ORDERED_SPARSE") == "grouped"
    for sparse in (None, "1"):
        if sparse:
            switches["SEPPIA_QWEN4_ORDERED_SPARSE"] = sparse
        assert he(replace(fast, switches=tuple(sorted(switches.items())))) == he(fast)
    for cfg in (stock, fast):
        hybrid = tests[replace(cfg, hybrid=True), 8192, "he"]
        assert hybrid and all(t["passed"] < GATE for _, t in hybrid)

    def check_work(main, ref, fast, disabled, blocks):
        for key in WORK:
            upstream = tests[main, 536576, key]
            ordinary = tests[disabled, 536576, key]
            assert len(upstream) >= blocks and (main.capped or ordinary)
            arms = [tests[cfg, 536576, key] for cfg in (ref, fast)]
            assert all(len(group) >= blocks for group in arms)
            assert len(hashes(arms[0] + arms[1], key)) == 1
            ordered = tests[sparse_only, 536576, key]
            if key.startswith("live"):
                assert len(ordered) >= 2 and len(hashes(ordered, key)) == 1
            else:
                trials = upstream + ordinary + ordered + arms[0] + arms[1]
                assert len({t["ids_sha256"] for _, t in trials}) == 1

    for series, (_, fork) in BASES.items():
        resident, baseline, _ = configurations(tests, "r", series)
        for code in PLACEMENTS[series]:
            main, ref, fast = configurations(tests, code, series)
            disabled = replace(main, revision=fork)
            assert he(main) == he(resident)
            if not main.capped:
                assert he(main) == he(disabled)
            assert he(ref) == he(baseline) == he(fast)
            check_work(main, ref, fast, disabled, 1 if code == "f" else 3)


def check_placement_work(tests, samples):
    """Compare the fork's outputs and verification counts across memory policies."""
    fast = [configurations(tests, policy, "c")[2] for policy in PLACEMENTS["c"]]
    for key in WORK:
        trials = [trial for cfg in fast for trial in tests[cfg, 536576, key]]
        assert len(trials) == 7 and len(hashes(trials, key)) == 1
    for depth in (32, 64):
        for seed in SHORT_LIST:
            trials = [
                samples[cfg, 4096, depth][seed][:2]
                for cfg in fast
                if seed in samples[cfg, 4096, depth]
            ]
            assert len(trials) == (3 if seed == 42 else 2)
            assert len(hashes(trials, f"live{depth}")) == 1


def check_target_graphs(records):
    """Count target verification graph launches on the primary plain DFlash2 builds."""
    total = 0
    for row in records:
        for name in LABELS:
            rounds = row[name + "_rounds"]
            assert row[name + "_target_graph_replays"] == rounds
            if row["mode"] == "replay":
                assert row[name + "_verified_rows"] == 8 * rounds
                assert row[name + "_lookup_rounds"] == 0
            total += rounds
    print(
        f"Verified {total:,} target graph replays in {len(records) * len(LABELS)} requests."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--blocks", action="store_true")
    args = p.parse_args()
    if args.blocks:
        for series in BASES:
            for code in PLACEMENTS[series]:
                for _, _, _, launches in order(code, series):
                    print(" ".join(launches))
        return
    tests, samples = groups(SINGLE), gather()
    for generation in ("ordered", "grouped", "stacked"):
        verify_profiles(tests, generation)
    check_controls(tests)
    check_placement_work(tests, samples)
    records = list(rows(tests, samples, "r"))
    update = list(rows(tests, samples, "r", "w"))
    native = [r for code in PLACEMENTS["m"] for r in rows(tests, samples, code, "m")]
    stacked = [r for code in PLACEMENTS["c"] for r in rows(tests, samples, code, "c")]
    check_target_graphs(stacked)
    answers = {s: list(answer_rows(tests, s)) for s in ("w", "c")}
    with tempfile.TemporaryDirectory() as tmp:
        for path, data in (
            (BLOCKS, list(map(rounded, records))),
            (SUMMARY, list(summarize(records))),
            (UPDATE_BLOCKS, list(map(rounded, update))),
            (UPDATE_SUMMARY, list(summarize(update))),
            (NATIVE_BLOCKS, list(map(rounded, native))),
            (NATIVE_SUMMARY, list(summarize(native))),
            (STACKED_BLOCKS, list(map(rounded, stacked))),
            (STACKED_SUMMARY, list(summarize(stacked))),
            (REDUCTION, list(reduction_rows(tests))),
            (STACKED_ANSWERS, answers["c"]),
            (BUDGETED, answers["w"]),
            (
                ANSWER_SUMMARY,
                [r for s, trials in answers.items() for r in answer_summary(s, trials)],
            ),
        ):
            out = Path(tmp) / path.name
            write(out, data)
            if args.check:
                if out.read_bytes() != path.read_bytes():
                    raise ValueError(f"Stale {path.name}")
            else:
                path.write_bytes(out.read_bytes())
    print(
        f"Verified {len(records)} initial, {len(update)} pipelined, {len(native)} native, {len(stacked)} stacked comparisons."
    )


if __name__ == "__main__":
    main()
