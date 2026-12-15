"""Regenerate the SM89 coding comparisons from verified, redacted run records."""

import argparse
import csv
import re
import tempfile
from dataclasses import replace
from pathlib import Path

from fork_bursts import SINGLE
from fork_coding import (
    GATE,
    WORK,
    Config,
    accuracy,
    aggregate,
    block_order,
    groups,
    hashes,
    paired,
    suite_answers,
)
from fork_coding_profile import SAMPLE_TEXT, WINDOW
from fork_draft_profile import write
from fork_results import (
    DOC,
    HOST_SLOTS,
    MERGED_FP8,
    MERGED_GDN,
    MERGED_NATIVE,
    MERGED_OCCUPANCY,
    MERGED_PREFILL,
    MERGED_STACKED,
    MERGED_WY,
    ORDERED_SPARSE,
    PREFILL_CONTROLS,
    SAMPLED_IO,
    SINGLE_STAGE_GDN,
    STACKED_HC,
    UPSTREAM_FP8,
    UPSTREAM_GDN,
    UPSTREAM_NATIVE,
    UPSTREAM_OCCUPANCY,
    UPSTREAM_PREFILL,
    UPSTREAM_STACKED,
    UPSTREAM_WY,
)

TABLE = DOC / "fork-4080.csv"
SCORES = DOC / "fork-4080-accuracy.csv"
VERDICTS = DOC / "fork-4080-verdicts.csv"
PAIRED = DOC / "fork-4080-paired.csv"
CAPPED = DOC / "fork-4080-16g.csv"
CONVERSION = DOC / "fork-4080-prefill-controls.csv"
CONTROLS = tuple(f"fork-{key}-" for key in PREFILL_CONTROLS)
BLOCK_NAMES = ("ref", "off", "on")


BASES = {
    UPSTREAM_FP8: (MERGED_FP8, SAMPLED_IO),
    UPSTREAM_OCCUPANCY: (MERGED_OCCUPANCY,),
    UPSTREAM_PREFILL: (MERGED_PREFILL,),
    UPSTREAM_GDN: (MERGED_GDN, SINGLE_STAGE_GDN, ORDERED_SPARSE),
    UPSTREAM_WY: (MERGED_WY,),
    UPSTREAM_NATIVE: (MERGED_NATIVE, HOST_SLOTS),
    UPSTREAM_STACKED: (MERGED_STACKED, STACKED_HC),
}


def base_revision(revision):
    for ref, builds in BASES.items():
        if revision == ref or revision in builds:
            return ref
    raise ValueError(f"No pinned baseline for {revision}")


def comparison(tests):
    results = {}
    for rev in BASES:
        subset = {k: v for k, v in tests.items() if base_revision(k[0].revision) == rev}
        for key, row in aggregate(subset, rev).items():
            cfg, ctx, test = key
            runs = subset[key]
            control = subset.get((cfg.control(rev), ctx, test), [])
            variants = hashes(runs, test)
            results[key] = {
                **row,
                "upstream_revision": rev,
                "text_variants": len(variants)
                if test == "he"
                else len({v[0] for v in variants}),
                "work_variants": len(variants),
                "upstream_work_variants": len(hashes(control, test)),
            }
    return results


def task_changes(run, control):
    """Compare the same 164 prompts, including failures that changed programs."""
    actual = suite_answers(run)
    reference = suite_answers(control)
    assert len(actual) == len(reference) == 164
    changed, programs, won, lost = [], [], [], []
    for i, (a, b) in enumerate(zip(actual, reference, strict=True)):
        assert int(a["task"]) == int(b["task"]) == i
        assert a["prompt_sha256"] == b["prompt_sha256"]
        if a["sha256"] != b["sha256"]:
            changed.append(i)
        if a["program_sha256"] != b["program_sha256"]:
            programs.append(i)
        if (a["result"] == "pass") != (b["result"] == "pass"):
            (won if a["result"] == "pass" else lost).append(i)
    score = run["rows"][0]["passed"]
    base_score = control["rows"][0]["passed"]
    assert score - base_score == len(won) - len(lost)
    return {
        "tag": run["tag"],
        "control_tag": control["tag"],
        "passed": score,
        "control_passed": base_score,
        "gate": score >= GATE,
        "changed_responses": len(changed),
        "changed_programs": len(programs),
        "gained": " ".join(map(str, won)),
        "lost": " ".join(map(str, lost)),
        "program_ids": " ".join(map(str, programs)),
        "same_digest": run["digest"] == control["digest"],
    }


def verdicts(tests):
    """Compare each fork to its own base and each stock build to its predecessor."""
    prior = dict(zip(BASES, (UPSTREAM_FP8, *list(BASES)[:-1]), strict=True))
    for (cfg, ctx, test), trials in sorted(tests.items()):
        if test != "he":
            continue
        base = base_revision(cfg.revision)
        peer = cfg.control(base)
        if cfg == peer:
            peer = (
                replace(cfg, budget=0, fixed=False, switches=())
                if cfg.capped or cfg.switches
                else replace(cfg, revision=prior[base])
            )
        controls = tests[peer, ctx, test]
        control = controls[0][0]
        assert all(r["digest"] == control["digest"] for r, _ in controls)
        for run, _ in trials:
            yield {
                "revision": cfg.revision,
                "mode": "hybrid" if cfg.hybrid else "plain",
                "placement": cfg.placement(),
                "control_revision": peer.revision,
                "control_mode": "hybrid" if peer.hybrid else "plain",
                "control_placement": peer.placement(),
                **task_changes(run, control),
            }


def blocks():
    return block_order(SINGLE, BLOCK_NAMES)


def balanced(tests, results):
    """Keep the counterbalanced observations separate from the initial screens."""
    by_tag = {r["tag"]: cfg for (cfg, _, _), runs in tests.items() for r, _ in runs}
    _, _, first, _ = next(blocks())
    upstream, off, on = [by_tag[tag] for tag in first]
    assert on.revision in BASES[upstream.revision] and off.revision == on.revision
    for cfg in (upstream, off, on):
        assert results[cfg, 8192, "he"]["he_gate"] == "pass"
    for row in paired(
        tests, results, blocks=blocks(), upstream=upstream.revision, fork=on.revision
    ):
        yield {"upstream": upstream.revision, "fork": on.revision, **row}


def capped_order():
    """Each build runs first twice for each workload and allocation policy."""
    for policy in ("e", "f"):
        for i in range(4):
            for j in range(3):
                k = (i + j) % 3
                pair = [
                    f"{SINGLE}low{policy}4{mode}{i + 1}-{'lpm'[k]}"
                    for mode in ("ref", "on")
                ]
                yield i + 1, k, pair, pair[::-1] if (i + k) % 2 else pair


def capped(tests, results):
    by_tag = {
        (r["tag"], key): (cfg, r, row)
        for (cfg, _, key), trials in tests.items()
        for r, row in trials
    }
    for block, kind, pair, order in capped_order():
        for key in (WORK[:2], ("path",), ("main64",))[kind]:
            (ref, a, x), (opt, b, y) = [by_tag[tag, key] for tag in pair]
            assert ref == opt.control(base_revision(opt.revision))
            assert ref.budget == 14848 and not ref.hybrid
            assert opt.revision in BASES[ref.revision]
            assert a["ctx"] == b["ctx"] == 536576
            assert a["native_prefill_chunk"] == b["native_prefill_chunk"] == 4096
            assert b["prefill_pipeline"] and b["frequency"] and b["stage_down"]
            for cfg in (ref, opt):
                assert results[cfg, 8192, "he"]["he_gate"] == "pass"
            live = key.startswith("live")
            ttft_ref = 1000 * x["ttft"] if live else x["ttft_ms"]
            ttft_opt = 1000 * y["ttft"] if live else y["ttft_ms"]
            yield {
                "upstream": ref.revision,
                "fork": opt.revision,
                "placement": opt.placement(),
                "block": block,
                "test": key,
                "upstream_tps": round(x["tps"], 3),
                "on_tps": round(y["tps"], 3),
                "on_vs_upstream_pct": round(100 * (y["tps"] / x["tps"] - 1), 3),
                "upstream_ttft_ms": round(ttft_ref, 2),
                "on_ttft_ms": round(ttft_opt, 2),
                "upstream_peak_mib": a["peak_mib"],
                "on_peak_mib": b["peak_mib"],
                "same_text": (x["sha256"] == y["sha256"])
                if live
                else (x["ids_sha256"] == y["ids_sha256"]),
                "same_work": hashes([(a, x)], key) == hashes([(b, y)], key),
                "launch_order": " ".join(order),
            }


def conversion(tests, diagnostics):
    """Compare isolated prefill changes to both earlier and contemporary stock."""
    for (cfg, ctx, test), trials in sorted(diagnostics.items()):
        if test != "he":
            continue
        assert cfg == Config(cfg.revision, 0, False, cfg.hybrid, ())
        ((run, _),) = trials
        baseline = (
            UPSTREAM_OCCUPANCY
            if run["prefill_control"] in ("onepart", "rounded", "selective")
            else (UPSTREAM_GDN if cfg.revision == UPSTREAM_WY else UPSTREAM_PREFILL)
        )
        for revision in (baseline, cfg.revision):
            ref = replace(cfg, revision=revision)
            control = tests[ref, ctx, "he"][0][0]
            assert run["exe_sha256"] != control["exe_sha256"]
            result = {
                "revision": cfg.revision,
                "change": run["prefill_control"],
                "mode": "hybrid" if cfg.hybrid else "plain",
                "control_revision": revision,
                **task_changes(run, control),
            }
            for live in WORK[:2]:
                a = diagnostics[cfg, 536576, live]
                b = tests[ref, 536576, live]
                ((experiment, row),) = a
                assert experiment["exe_sha256"] == run["exe_sha256"]
                if revision not in (UPSTREAM_GDN, UPSTREAM_WY):
                    assert len(hashes(b, live)) == 1
                result[live + "_tag"] = experiment["tag"]
                result[live + "_control_tag"] = " ".join(r["tag"] for r, _ in b)
                result[live + "_same_text"] = {row["sha256"]} == {
                    t["sha256"] for _, t in b
                }
                result[live + "_same_work"] = hashes(a, live) == hashes(b, live)
                result[live + "_ttft_ms"] = round(row["ttft"] * 1000, 2)
                result[live + "_prime_s"] = round(row["prime_s"], 3)
                result[live + "_tps"] = round(row["tps"], 2)
                result[live + "_max_repeat"] = row["longest_nonoverlap"]
            if cfg.revision == UPSTREAM_PREFILL and (
                (result["change"] == "onepart" and revision == baseline)
                or (result["change"] == "selective" and revision == cfg.revision)
            ):
                assert result["same_digest"] and all(
                    result[k + "_same_work"] for k in WORK[:2]
                )
            yield result


def verify_baselines(tests, results):
    references = set()
    for (cfg, ctx, test), trials in tests.items():
        row = results[cfg, ctx, test]
        assert ctx == (8192 if test == "he" else 536576)
        if cfg.revision == row["upstream_revision"]:
            assert cfg == cfg.control(cfg.revision)
            assert row["matches_upstream"]
            references.add((cfg.revision, cfg.placement(), cfg.hybrid, test))
        for run, t in trials:
            assert run["tag"].startswith(SINGLE)
            if test != "he":
                assert t["tokens"] == 4096
                assert t["cached"] in (32790, 65558)
                assert t["prompt"] == t["cached"] + 8205
            if test.startswith("live"):
                assert t["cached"] == 1024 * t["depth"] + 22
            if row["he_gate"] == "pass" and test.startswith("live"):
                suites = tests[cfg, 8192, "he"]
                assert any(g["exe_sha256"] == run["exe_sha256"] for g, _ in suites)
    for rev in {base_revision(k[0].revision) for k in tests}:
        for mode in (False, True):
            for test in ("he", *WORK):
                assert (rev, "resident", mode, test) in references


def verify_profiles(tests, current=False, *, grouped=False):
    """Cross-check trace manifests with the binaries used for the accuracy gate."""
    from fork_coding import study

    assert not grouped or current
    sample_tags = (
        {"fork-s89-mr-gdn-42", "fork-s89-mr-fast-42"}
        if grouped
        else {"fork-s89-qsbase-42", "fork-s89-qsfast-42"}
    )
    samples = {
        (r["revision"], r["exe_sha256"], r.get("tree_io"), t["depth"]): t
        for r in study("fork-s89-")
        if r["sampling"]["seed"] == 42
        and (not current or r["tag"] in sample_tags)
        and not r.get("drafter")
        and not r.get("budget")
        and r["request_tokens"] == 4096
        and "SEPPIA_PREFILL_CHUNK" not in r["options"]
        for t in r["rows"]
    }
    depths = (32, 64) if current else (32,)
    prefix = "fork-4080-current" if current else "fork-4080"
    revisions = (
        (ORDERED_SPARSE, ORDERED_SPARSE) if current else (UPSTREAM_FP8, SAMPLED_IO)
    )
    if grouped:
        prefix = "fork-4080-native"
        revisions = (MERGED_NATIVE, MERGED_NATIVE)
    fingerprints = {}
    for name in ("nodes", "graphs"):
        with (DOC / f"{prefix}-{name}.csv").open(encoding="ascii") as f:
            rows = list(csv.DictReader(f))
        assert [r["case"] for r in rows] == ["resident", "direct"] * len(depths)
        for index, row in enumerate(rows):
            i = index % 2
            depth = depths[index // 2]
            assert int(row.get("depth_k", 32)) == depth
            rev = revisions[i]
            assert row["revision"] == rev and int(row["rounds"]) == WINDOW
            sample = samples[rev, row["exe_sha256"], "direct" if i else None, depth]
            assert sample["sha256"] == row["text_sha256"]
            if not current:
                assert row["text_sha256"] == SAMPLE_TEXT
            assert any(
                cfg.revision == rev and trial["exe_sha256"] == row["exe_sha256"]
                for (cfg, _, test), records in tests.items()
                if test == "he"
                for trial, _ in records
            )
            assert re.fullmatch("[0-9a-f]{64}", row["commit_sha256"])
            fingerprint = row["text_sha256"], row["commit_sha256"]
            assert fingerprints.setdefault(depth, fingerprint) == fingerprint
            assert all(
                0 < float(v) <= float(row["period_us"])
                for k, v in row.items()
                if k.endswith("_us")
            )
            if name == "nodes":
                assert float(row["fixed_calls"]) == i * 120
                assert float(row["hc_calls"]) == i * 160
                if current:
                    if grouped:
                        assert float(row["native_fused_calls"]) == 0
                    assert float(row["draft_int4_g32_calls"]) == 15
                    assert float(row["draft_q4_head_calls"]) == 1
                    assert float(row["target_q6_head_calls"]) == 1
                    wall = sum(
                        float(row[field + "_kernel_us"])
                        for field in ("no", "single", "multi")
                    )
                    assert abs(wall - float(row["period_us"])) <= 0.021
                    for op in ("up", "down", "topk", "shared_gate"):
                        assert float(row[op + "_solo_us"]) <= float(row[op + "_us"])
            else:
                assert float(row["h2d_calls"]) == 2
                assert float(row["d2h_calls"]) == 2 - i * 2
                assert int(row["later_h2d_bytes_total"]) % 2048 == 0
    assert len(set(fingerprints.values())) == len(depths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opt = parser.add_mutually_exclusive_group()
    opt.add_argument("--check", action="store_true")
    opt.add_argument(
        "--tags", action="store_true", help="Print tags for repeat_fork.py"
    )
    opt.add_argument(
        "--blocks", action="store_true", help="Print the balanced replay order"
    )
    opt.add_argument(
        "--capped", action="store_true", help="Print the 16 GiB paired test order"
    )
    args = parser.parse_args()
    if args.blocks or args.capped:
        plan = blocks() if args.blocks else capped_order()
        print("\n".join(" ".join(order) for _, _, _, order in plan))
        return
    tests = groups(SINGLE)
    diagnostics = [groups(prefix) for prefix in CONTROLS]
    results = comparison(tests)
    verify_baselines(tests, results)
    verify_profiles(tests)
    if args.tags:
        print(
            "\n".join(
                sorted(
                    {
                        r["tag"]
                        for study in (tests, *diagnostics)
                        for rows in study.values()
                        for r, _ in rows
                    }
                )
            )
        )
        return
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        outputs = {
            TABLE: list(results.values()),
            SCORES: list(accuracy(tests)),
            VERDICTS: list(verdicts(tests)),
        }
        if any(diagnostics):
            outputs[CONVERSION] = [
                row for variant in diagnostics for row in conversion(tests, variant)
            ]
        if any(
            r["tag"] == SINGLE + "reflbb1" for rows in tests.values() for r, _ in rows
        ):
            outputs[PAIRED] = list(balanced(tests, results))
        if any(
            r["tag"].startswith(SINGLE + "lowe4ref1-l")
            for rows in tests.values()
            for r, _ in rows
        ):
            outputs[CAPPED] = list(capped(tests, results))
        for path, rows in outputs.items():
            write(out / path.name, rows)
            content = (out / path.name).read_bytes()
            if args.check:
                if not path.exists() or path.read_bytes() != content:
                    raise ValueError(f"Stale {path.name}")
            else:
                path.write_bytes(content)
    print(f"Verified {len(results)} workload groups on SM89.")


if __name__ == "__main__":
    main()
