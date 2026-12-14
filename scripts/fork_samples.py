"""Compare live Qwen4 thinking samples with the same seed, prompt and output cap."""

import argparse
import statistics as stats
import tempfile
from collections import defaultdict
from pathlib import Path

from fork_4080 import base_revision
from fork_bursts import SINGLE, rounded
from fork_coding import GATE, Config, study
from fork_draft_profile import write
from fork_results import DOC, thinking_sampling

PREFIX = "fork-s89-"
DETAIL = DOC / "fork-4080-seeds.csv"
SUMMARY = DOC / "fork-4080-sampling.csv"


def check_row(row, cap):
    assert row["depth"] in (32, 64) and row["prime_cached"] == 0
    assert row["cached"] == row["depth"] * 1024 + 22
    assert row["prompt"] == row["cached"] + 8205
    assert row["finish"] in ("length", "stop") and 1 < row["tokens"] <= cap
    assert row["tokens"] == cap or row["finish"] == "stop"
    assert row["rchunks"] > 0 and row["rounds"] > 0
    assert bool(row["chunks"]) == (row["visible"] is not None)
    if row["visible"] is not None:
        assert row["ttft"] <= row["visible"] <= row["last"]
    assert 0 < row["ttft"] <= row["last"] <= row["elapsed"]
    assert 0 <= row["duplicates_in_input"] <= row["duplicate_windows"] <= row["windows"]
    assert row["windows"] == max(0, row["chars"] - 511)
    assert 0 <= row["longest_nonoverlap"] <= row["chars"] // 2


def gather():
    suites = defaultdict(list)
    for r in study(SINGLE):
        if r["test"] == "he":
            suites[Config.of(r), r["exe_sha256"]].append(r)
    groups = defaultdict(dict)
    for r in study(PREFIX):
        cfg = Config.of(r)
        seed = r["sampling"]["seed"]
        assert r["sampling"] == thinking_sampling(seed)
        assert r["depths"] == [32, 64] and r["ctx"] == 536576
        assert r["tag"].endswith(f"-{seed}")
        he = suites[cfg, r["exe_sha256"]]
        if not he:
            raise ValueError(f"Missing matching HumanEval run for {r['tag']}")
        cap = r["request_tokens"]
        for row in r["rows"]:
            check_row(row, cap)
            group = groups[cfg, cap, row["depth"]]
            assert seed not in group
            group[seed] = r, row, he
    return groups


def tables(groups):
    detail, summary = [], []
    for (cfg, cap, depth), trials in sorted(groups.items()):
        baseline = base_revision(cfg.revision)
        control = groups[cfg.control(baseline), cap, depth]
        if trials.keys() - control.keys():
            raise ValueError(f"Missing upstream seeds for {cfg.revision} at {depth}K")
        info = {
            "revision": cfg.revision,
            "upstream": baseline,
            "mode": "hybrid" if cfg.hybrid else "plain",
            "placement": cfg.placement(),
            "budget_mib": cfg.budget or "auto",
            "switches": " ".join(f"{k}={v}" for k, v in cfg.switches),
            "depth_k": depth,
            "cap": cap,
        }
        rows = []
        for seed, (r, t, he) in sorted(trials.items()):
            ref, raw, _ = control[seed]
            assert t["prompt"] == raw["prompt"] and r["sampling"] == ref["sampling"]
            assert (t["cached"], t["depth"]) == (raw["cached"], raw["depth"])
            same_text = t["sha256"] == raw["sha256"]
            same_work = same_text and all(
                t[k] == raw[k] for k in ("tokens", "rounds", "accepted", "finish")
            )
            passed = min(g["rows"][0]["passed"] for g in he)
            rows.append(
                dict(
                    **info,
                    **r["sampling"],
                    tag=r["tag"],
                    upstream_tag=ref["tag"],
                    he_tag=" ".join(g["tag"] for g in he),
                    he_pass=passed,
                    he_gate=passed >= GATE,
                    cached=t["cached"],
                    fresh=t["prompt"] - t["cached"],
                    peak_mib=r["peak_mib"],
                    tokens=t["tokens"],
                    finish=t["finish"],
                    prime_s=t["prime_s"],
                    ttft_ms=t["ttft"] * 1000,
                    first_content_s=t["visible"],
                    elapsed_s=t["elapsed"],
                    tps=t["tps"],
                    upstream_tps=raw["tps"],
                    gain_pct=100 * (t["tps"] / raw["tps"] - 1),
                    ttft_delta_ms=1000 * (t["ttft"] - raw["ttft"]),
                    rounds=t["rounds"],
                    accepted_per_round=t["accepted"] / t["rounds"],
                    ms_per_round=1000 * (t["elapsed"] - t["ttft"]) / t["rounds"],
                    max_repeat_chars=t["longest_nonoverlap"],
                    duplicate_windows=t["duplicate_windows"],
                    novel_duplicates=t["duplicate_windows"] - t["duplicates_in_input"],
                    same_text=same_text,
                    same_work=same_work,
                    sha256=t["sha256"],
                )
            )
        detail.extend(rounded(v) for v in rows)
        summary.append(rounded(reduce_group(info, rows)))
    return detail, summary


def reduce_group(info, rows):
    def values(key):
        return [r[key] for r in rows]

    visible = [x for x in values("first_content_s") if x is not None]
    return dict(
        **info,
        n=len(rows),
        seeds=" ".join(map(str, values("seed"))),
        he_pass=min(values("he_pass")),
        he_gate=all(values("he_gate")),
        same_text=sum(values("same_text")),
        same_work=sum(values("same_work")),
        unique_streams=len(set(values("sha256"))),
        min_tokens=min(values("tokens")),
        max_tokens=max(values("tokens")),
        stops=values("finish").count("stop"),
        visible_answers=len(visible),
        median_first_content_s=stats.median(visible) if visible else None,
        median_tps=stats.median(values("tps")),
        min_tps=min(values("tps")),
        max_tps=max(values("tps")),
        upstream_median_tps=stats.median(values("upstream_tps")),
        median_paired_gain_pct=stats.median(values("gain_pct")),
        wins=sum(x > 0 for x in values("gain_pct")),
        median_ttft_ms=stats.median(values("ttft_ms")),
        median_paired_ttft_delta_ms=stats.median(values("ttft_delta_ms")),
        median_prime_s=stats.median(values("prime_s")),
        median_elapsed_s=stats.median(values("elapsed_s")),
        median_accepted_per_round=stats.median(values("accepted_per_round")),
        median_ms_per_round=stats.median(values("ms_per_round")),
        max_repeat_chars=max(values("max_repeat_chars")),
        repeated=sum(x > 0 for x in values("duplicate_windows")),
        max_novel_duplicates=max(values("novel_duplicates")),
        peak_mib=max(values("peak_mib")),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    opt = p.add_mutually_exclusive_group()
    opt.add_argument("--check", action="store_true")
    opt.add_argument("--tags", action="store_true")
    args = p.parse_args()
    detail, summary = tables(gather())
    if args.tags:
        print("\n".join(sorted({r["tag"] for r in detail})))
        return
    with tempfile.TemporaryDirectory() as tmp:
        for path, rows in ((DETAIL, detail), (SUMMARY, summary)):
            output = Path(tmp) / path.name
            write(output, rows)
            data = output.read_bytes()
            if args.check:
                if path.read_bytes() != data:
                    raise ValueError(f"Stale {path.name}")
            else:
                path.write_bytes(data)
    print(f"Verified {len(detail)} sampled requests in {len(summary)} groups.")


if __name__ == "__main__":
    main()
