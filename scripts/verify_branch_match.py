"""Verify the public IQ4 comparison without weights, CUDA or any private output."""

import csv
import math
import re
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / "docs/benchmarks/coding"
SHA = "856eb046c552c52f68286fb446e1a69ff2128df5a83750a42048e29b671e9f46"
IDS = "5743919fdeda4ad166a8bd9e5feafce98a3ab0f0775d5c14d29fe022b6327597"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows and all(None not in r and None not in r.values() for r in rows)
    return rows


def group(rows, name):
    groups = defaultdict(list)
    for row in rows:
        groups[row[name]].append(row)
    return groups


def parents():
    """Exercise the register, shared and global lookup indices for all ordered trees."""
    checked = spills = 0
    for width in range(1, 9):
        for edges in product(*(range(i) for i in range(1, width))):
            needed = {p for n, p in enumerate(edges, 1) if p != n - 1}
            for capacity in (1, 2):
                mask = 0
                fast = {}
                slow = {}
                previous = None
                reference = []
                for n in range(width):
                    if n == 0:
                        current = ()
                    else:
                        p = edges[n - 1]
                        if p == n - 1:
                            current = previous
                        else:
                            assert mask & (1 << p)
                            slot = (mask & ((1 << p) - 1)).bit_count()
                            current = fast[slot] if slot < capacity else slow[p]
                            spills += slot >= capacity
                        assert current == reference[p]
                    previous = (*current, n)
                    reference.append(previous)
                    if n in needed:
                        slot = mask.bit_count()
                        mask |= 1 << n
                        if slot < capacity:
                            fast[slot] = previous
                        else:
                            slow[n] = previous
                checked += 1
    assert checked == 11828 and spills > 0
    print(
        checked, "GDN tree and storage combinations,", spills, "global fallback reads"
    )


def conv_history():
    """Compare path-indexed input rows with serial snapshots for every ordered tree."""
    checked = 0
    for edges in product(*(range(i) for i in range(1, 8))):
        # Columns 0..2 are the incoming history. Columns 3..10 are the eight inputs.
        paths = [1 << 31]
        snapshots = []
        for t, parent in enumerate((-1, *edges)):
            if t:
                depth = ((paths[parent] >> 24) & 7) + 1
                paths.append(
                    (paths[parent] & 0xFFFFFF)
                    | (t << (3 * depth))
                    | (depth << 24)
                    | (parent << 27)
                )
                if parent != t - 1:
                    paths[parent] |= 1 << 30
            head = (0, 1, 2) if t == 0 else snapshots[parent]
            snapshots.append((*head[1:], 3 + t))
        for t, path in enumerate(paths):
            depth = (path >> 24) & 7
            history = tuple(
                3 + (d if d < 0 else (path >> (3 * d)) & 7)
                for d in range(depth - 3, depth)
            )
            ref = (0, 1, 2) if t == 0 else snapshots[edges[t - 1]]
            assert history == ref and (*history[1:], t + 3) == snapshots[t]
        checked += 1
    assert checked == math.factorial(7)
    print(checked, "eight-row convolution trees match serial snapshots")


def checks(r):
    assert (r["prompt"], r["tokens"]) == ("40995", "4096")
    assert r["cached"] == ("32768" if r["engine"] == "hybrid" else "32790")
    assert float(r["tps"]) > 0 and float(r["ttft_ms"]) > 0
    if r["engine"] == "hybrid":
        assert not r["wide"] and not r["accepted"]
        return
    wide, proposed, accepted, repairs, retained = (
        int(r[k]) for k in ("wide", "proposed", "accepted", "repairs", "retained")
    )
    assert 0 <= int(r["first_hits"]) <= int(r["grafts"])
    assert 0 <= repairs <= wide and 0 <= accepted <= proposed
    assert 16 * wide <= proposed + wide <= 64 * wide and (proposed + wide) % 16 == 0
    assert repairs <= retained <= repairs * 63
    full = accepted + wide - retained
    assert 16 * (wide - repairs) <= full <= 64 * (wide - repairs) and full % 16 == 0
    assert accepted + wide <= 4095 and int(r["direct"]) >= 0


def checked_replays(name):
    (capture,) = [
        r
        for r in read("hybrid-cross")
        if (r["tag"], r["engine"]) == ("capture", "path")
    ]
    assert (capture["ids_sha256"], capture["text_sha256"]) == (IDS, SHA)
    (repeat,) = read("branch-match-copies")
    assert (repeat["ids_sha256"], repeat["text_sha256"]) == (IDS, SHA)
    assert int(repeat["windows"]) == int(repeat["chars"]) - 511
    assert int(repeat["duplicate_windows"]) == 0
    assert 0 < int(repeat["longest_nonoverlap"]) < 512
    all_rows = read(name)
    keys = set()
    for r in all_rows:
        key = r["tag"], r["engine"], r["trial"]
        assert key not in keys and not key[0].startswith("bmtrace")
        keys.add(key)
        checks(r)
        assert (r["source"], r["ids_sha256"], r["text_sha256"]) == ("path", IDS, SHA)
        n = int(r["rounds"])
        assert math.isclose(float(r["advance"]), 4095 / n, abs_tol=0.000006)
        assert math.isclose(
            float(r["ms_per_round"]) * float(r["tps"]), 4095000 / n, abs_tol=0.012
        )
        assert 0 <= int(r["branched_rounds"]) <= n - int(r["lookup_rounds"])
        if r["engine"] != "hybrid":
            assert r["lookup_rounds"] == r["wide"]
            narrow = n - int(r["wide"])
            rows = int(r["verified_rows"]) - int(r["wide"]) - int(r["proposed"])
            assert narrow <= rows <= 8 * narrow
    print(len(all_rows), "hash-matched runs")
    return all_rows


def matched():
    all_rows = checked_replays("branch-match-matched")
    compare(all_rows, "bmpaired", "compact")
    compare(all_rows, "bmfollow", "handoff")
    compare(all_rows, "bmsteady", "ready")
    compare(all_rows, "bmequal", "handoff", "ready")
    breakdown(all_rows)
    for tag, engines in (
        ("bmupstage", {"ready", "pairedload", "aheadup"}),
        ("bmprecision", {"ready", "ready4", "ready16"}),
    ):
        rows = [r for r in all_rows if r["tag"] == tag]
        assert {(r["engine"], r["trial"]) for r in rows} == {
            (e, t) for e in engines for t in "01"
        }
        for case, trials in group(rows, "engine").items():
            print(tag, case, round(mean(float(r["tps"]) for r in trials), 2), "tok/s")


def compare(all_rows, prefix, *candidates):
    paired = group([r for r in all_rows if r["tag"].startswith(prefix)], "engine")
    assert set(paired) == {"lattice", "hybrid", *candidates}
    for case in ("lattice", *candidates, "hybrid"):
        rows = paired[case]
        assert [(r["tag"], r["trial"]) for r in rows] == [
            (prefix + s, t) for s in "ab" for t in "01"
        ]
        vals = [float(r["tps"]) for r in rows]
        print(
            case,
            vals,
            "mean / median",
            round(mean(vals), 2),
            round(median(vals), 2),
            "mean ms/round",
            round(mean(float(r["ms_per_round"]) for r in rows), 3),
        )
    for candidate, other in product(candidates, ("lattice", "hybrid")):
        diffs = [
            100 * (float(a["tps"]) / float(b["tps"]) - 1)
            for a, b in zip(paired[candidate], paired[other], strict=True)
        ]
        print(
            candidate,
            "vs",
            other,
            "paired differences (%)",
            [round(x, 2) for x in diffs],
        )
        ratio = mean(float(r["tps"]) for r in paired[candidate]) / mean(
            float(r["tps"]) for r in paired[other]
        )
        print("difference of means (%)", round(100 * (ratio - 1), 2))


def breakdown(all_rows):
    """Price the gap on equal reader settings without timing any new GPU work."""
    paired = group([r for r in all_rows if r["tag"].startswith("bmequal")], "engine")
    reference_ms = mean(4095000 / float(r["tps"]) for r in paired["hybrid"])
    for case in ("lattice", "handoff", "ready"):
        trials = paired[case]
        work = {
            tuple(int(r[k]) for k in ("rounds", "wide", "verified_rows", "accepted"))
            for r in trials
        }
        ((n, wide, _, _),) = work
        elapsed = mean(4095000 / float(r["tps"]) for r in trials)
        wide_ms = mean(float(r["wide_ms"]) for r in trials)
        gap = elapsed - reference_ms
        print(
            case,
            "mean decode / wide / gap (ms)",
            *(round(x, 2) for x in (elapsed, wide_ms, gap)),
            "gap per narrow round (ms)",
            round(gap / (n - wide), 3),
            "target ms/round",
            round(reference_ms / n, 3),
        )


def checked_live(name):
    rows = read(name)
    for r in rows:
        checks(r)
        assert int(r["reasoning_chunks"]) > 0 and r["answer_chunks"] == "0"
        assert (
            re.fullmatch("[a-f0-9]{64}", r["text_sha256"]) and r["text_sha256"] != SHA
        )
        assert int(r["windows"]) == int(r["chars"]) - 511 > 0
        assert 0 <= int(r["duplicate_windows"]) < int(r["windows"])
        assert (
            0
            <= int(r["duplicates_in_input"])
            <= int(r["in_input"])
            <= int(r["windows"])
        )
        assert 0 < int(r["longest_nonoverlap"]) <= int(r["chars"]) // 2
    return rows


def live():
    rows = checked_live("branch-match-live")
    for prefix, candidate in (("bmnatural", "compact"), ("bmvalidate", "handoff")):
        live_pair(rows, prefix, candidate)
        trials = [r for r in rows if r["engine"] == candidate and not r["ple_override"]]
        assert len(trials) == 3
        print(
            candidate,
            "live trials within 800 ms",
            sum(float(r["ttft_ms"]) <= 800 for r in trials),
            "/",
            len(trials),
        )
    ready = [r for r in rows if r["engine"] == "ready"]
    assert [r["tag"] for r in ready] == ["bmswitcha", "bmswitchb"]
    forced = [r for r in rows if r["engine"] == "handoff" and r["ple_override"]]
    assert [r["tag"] for r in forced] == ["bmasynca", "bmasyncb"]
    for r in ready + forced:
        assert r["ple_override"] == "1"
        assert any(w["tag"] == r["tag"] and w["engine"] == "hybrid" for w in rows)
    for r in ready:
        assert r["ple_prefault_bytes"] == "11520258048"
        assert 0 < float(r["ple_prefault_ms"]) < float(r["engine_ready_s"]) * 1000
        assert float(r["ttft_ms"]) <= 800 and r["duplicate_windows"] == "0"
    assert (
        len(
            {
                r["text_sha256"]
                for r in rows
                if r["engine"] in ("compact", "handoff", "ready")
            }
        )
        == 1
    )
    print(
        "ready live TTFT ms / tok/s",
        *(round(mean(float(r[k]) for r in ready), 2) for k in ("ttft_ms", "tps")),
    )


def live_pair(rows, prefix, candidate):
    natural = group([r for r in rows if r["tag"].startswith(prefix)], "engine")
    assert set(natural) == {"hybrid", candidate, "lattice"}
    for case in ("lattice", candidate, "hybrid"):
        pair = natural[case]
        assert [r["tag"] for r in pair] == [prefix + "a", prefix + "b"]
        assert (
            len(
                {
                    (
                        r["text_sha256"],
                        r["longest_nonoverlap"],
                        r["windows"],
                        r["duplicate_windows"],
                    )
                    for r in pair
                }
            )
            == 1
        )
        print(
            case,
            "live TTFT ms / tok/s",
            *(round(mean(float(r[k]) for r in pair), 2) for k in ("ttft_ms", "tps")),
            "longest repeat",
            pair[0]["longest_nonoverlap"],
        )


def gate(name="branch-match-he", candidates=("compact", "handoff", "ready")):
    base = [r for r in read("hybrid-he") if r["case"] == "lattice-int8"]
    assert len(base) == 164
    suites = group(read(name), "case")
    assert set(suites) == {case + "-int8" for case in candidates}
    for case, rows in suites.items():
        same = 0
        for i, (row, ref) in enumerate(zip(rows, base, strict=True)):
            assert (
                int(row["task"]) == i
                and row["cached"] == "0"
                and 0 < int(row["tokens"]) <= 512
            )
            assert row["finish"] in ("stop", "length")
            assert row["result"] in (
                "pass",
                "syntax",
                "exception",
                "timeout",
                "assertion",
            )
            for key in ("prompt", "prompt_sha256"):
                assert row[key] == ref[key]
            for key in ("sha256", "program_sha256", "prompt_sha256"):
                assert re.fullmatch("[a-f0-9]{64}", row[key])
            if row["sha256"] == ref["sha256"]:
                same += 1
                assert (
                    row["result"] == ref["result"]
                    and row["program_sha256"] == ref["program_sha256"]
                )
        score = sum(r["result"] == "pass" for r in rows)
        print(case, score, "/164,", same, "identical to Lattice")
        assert score >= 155
        assert same == 164


def confirmed(rows, worker, second):
    prefixes = ("bmphase" + worker + "pair", "bmphaseconfirm" + second)
    for prefix in prefixes:
        compare(rows, prefix, worker)
    pooled = group(
        [r for r in rows if r["tag"].startswith(prefixes)],
        "engine",
    )
    rates = {case: [float(r["tps"]) for r in trials] for case, trials in pooled.items()}
    for case, vals in rates.items():
        assert len(vals) == 8
        print(
            worker,
            "combined",
            case,
            "mean / median / mean decode ms",
            round(mean(vals), 3),
            round(median(vals), 3),
            round(mean(4095000 / v for v in vals), 2),
        )
    for case in ("lattice", "hybrid"):
        wins = sum(a > b for a, b in zip(rates[worker], rates[case], strict=True))
        print(
            worker,
            "vs",
            case,
            wins,
            "/8 wins, difference of means (%)",
            round(100 * (mean(rates[worker]) / mean(rates[case]) - 1), 2),
        )
    print(
        worker, "vs historical (%)", round(100 * (mean(rates[worker]) / 382.2 - 1), 2)
    )


def phase():
    rows = checked_replays("branch-phase-matched")
    compare(rows, "bmphasepair", "strided")
    compare(rows, "bmphasedeltapair", "delta")
    compare(rows, "bmphasecarrypair", "carry")
    confirmed(rows, "treeconv", "tree")
    confirmed(rows, "fulltree", "full")
    screens = {
        "index": {"ready", "index"},
        "gdn": {"index", "contiguous", "strided"},
        "policy": {"strided", "patient", "confirm", "short16", "short32"},
        "hc": {"groups", "strided"},
        "split": {"duo", "strided", "split4", "split8"},
        "draft": {"duo", "rank32", "window", "root", "depth"},
        "updates": {"strided", "duo", "delta"},
        "panel": {"delta", "panel"},
        "mix": {"delta", "mix", "dual"},
        "static": {"panel", "unroll", "four", "eight"},
        "held": {"panel", "held", "roll"},
        "schedule": {"carry", "route2", "route1", "warps16", "warps24"},
        "boundary": {"carry", "conv", "inlineple", "fixed"},
        "serial": {"carry", "serialhc"},
        "graph": {"treeconv", "graphin", "graphio", "graphseven", "fulltree"},
    }
    by_tag = group(rows, "tag")
    audits = {
        "audit": "deltaaudit",
        **{
            n + "audit": n + "audit"
            for n in ("panel", "mix", "roll", "carry", "treeconv", "fulltree")
        },
    }
    pairs = {
        "pair",
        "deltapair",
        "carrypair",
        "treeconvpair",
        "confirmtree",
        "fulltreepair",
        "confirmfull",
    }
    assert set(by_tag) == {
        "bmphase" + t
        for t in (*screens, *audits, *(p + s for p in pairs for s in "ab"))
    }
    for tag, engine in audits.items():
        (audit,) = by_tag["bmphase" + tag]
        assert audit["engine"] == engine and audit["trial"] == "0"
    counts = (
        "rounds",
        "verified_rows",
        "branched_rounds",
        "grafts",
        "first_hits",
        "wide",
        "proposed",
        "accepted",
        "repairs",
        "retained",
        "direct",
    )
    fixed = {"fixed", "fulltree", "fulltreeaudit", "graphseven"}
    equivalent = {"duo", "strided", "carry", "treeconv", *audits.values()} - fixed
    for name in (
        "updates",
        "panel",
        "mix",
        "static",
        "held",
        "schedule",
        "boundary",
        "serial",
        "graph",
    ):
        equivalent.update(screens[name] - fixed)
    for label, workers in (("adaptive", equivalent), ("fixed", fixed)):
        work = {tuple(r[key] for key in counts) for r in rows if r["engine"] in workers}
        assert len(work) == 1
        print(
            label,
            "state audit and timed workers agree on",
            dict(zip(counts, work.pop(), strict=True)),
        )
    for tag, cases in screens.items():
        trials = by_tag["bmphase" + tag]
        assert {(r["engine"], r["trial"]) for r in trials} == set(product(cases, "01"))
        for case, measurements in group(trials, "engine").items():
            print(
                tag,
                case,
                round(mean(float(r["tps"]) for r in measurements), 2),
                "tok/s",
            )
    for worker in ("strided", "delta", "carry", "treeconv", "fulltree"):
        prefix = "bmphase" + ("" if worker == "strided" else worker) + "pair"
        paired = group([r for r in rows if r["tag"].startswith(prefix)], "engine")
        candidate = paired[worker]
        duration = mean(4095000 / float(r["tps"]) for r in candidate)
        for name, ref in (
            ("paired", mean(4095000 / float(r["tps"]) for r in paired["hybrid"])),
            ("historical", 4095000 / 382.2),
        ):
            print(
                worker,
                name,
                "gap ms",
                round(duration - ref, 2),
                "target ms/round",
                round(ref / mean(int(r["rounds"]) for r in candidate), 4),
            )
    live_rows = checked_live("branch-phase-live")
    live_pair(live_rows, "bmphasenatural", "strided")
    live_pair(live_rows, "bmphasedeltalive", "delta")
    live_pair(live_rows, "bmphasecarrylive", "carry")
    live_pair(live_rows, "bmphasetreeconvlive", "treeconv")
    live_pair(live_rows, "bmphasefulltreelive", "fulltree")
    assert len(live_rows) == 32
    qualified = ("index", "strided", "delta", "carry", "treeconv", "fulltree")
    for row in live_rows:
        if row["engine"] != "hybrid":
            assert row["ple_override"] == "1"
        if row["engine"] in qualified:
            assert row["ple_prefault_bytes"] == "11520258048"
            assert float(row["ttft_ms"]) <= 800
            if row["engine"] == "fulltree":
                assert (
                    row["longest_nonoverlap"],
                    row["duplicate_windows"],
                    row["windows"],
                ) == ("544", "57", "14738")
            else:
                assert row["duplicate_windows"] == "0"
    assert len({r["text_sha256"] for r in live_rows}) == 4
    gate("branch-phase-he", qualified)
    shapes = group(read("branch-phase-kernels"), "case")
    stages = read("branch-phase-profile")
    assert (
        {r["case"] for r in stages}
        == set(shapes)
        >= {"ready", "hybrid", "duo", *qualified}
    )
    expected = {
        "branch_eight_kernel",
        "panel_silu_kernel",
        "rollback_recurrent_batched_kernel",
        "moe_down_q4k_bf16_mma_kernel",
        "branch_index_kernel",
    }
    assert {r["kernel"] for r in shapes["carry"]} >= expected | {"branch_hc_kernel"}
    for worker in ("treeconv", "fulltree"):
        assert {r["kernel"] for r in shapes[worker]} >= expected | {
            "branch_conv_kernel",
            "gemv_gated_mix_mma_q6k_16col_kernel",
        }
    for row in stages:
        active = float(row["active"])
        assert int(row["cycles"]) >= 10 and 0 < active <= float(row["period"])
        assert 0 <= float(row["after_selector"]) <= float(row["period"]) - active
        if row["case"] == "hybrid":
            assert not row["ple_on_target"] and not row["expert_overlap"]
        else:
            assert row["ple_on_target"] == (
                row["cycles"] if row["case"] in ("treeconv", "fulltree") else "0"
            )
            assert 0 < float(row["expert_overlap"]) < float(row["moe"])
        work = sum(
            float(row[name])
            for name in ("embed_ple", "hc", "gdn", "moe", "qsa", "head", "commit_draft")
        )
        assert math.isclose(work, active, abs_tol=0.0005)
        assert sum(float(k["us"]) for k in shapes[row["case"]]) >= active - 0.01


def profile():
    ncu = read("branch-match-ncu")
    assert len(ncu) == 5
    assert {r["metric"].split("__")[0] for r in ncu} == {"dram", "sm", "gpu"}
    for r in ncu:
        assert r["kernel"] == "moe_down_q4k_bf16_mma_kernel" and r["case"] == "compact"
        assert float(r["value"]) > 0
        if r["units"] == "%":
            assert float(r["value"]) <= 100
    kernels = group(read("branch-match-kernels"), "case")
    profiles = read("branch-match-profile")
    assert (
        {r["case"] for r in profiles}
        == set(kernels)
        >= {"lattice", "hybrid", "warp", "compact", "shared"}
    )
    for r in profiles:
        workers = kernels[r["case"]]
        assert all(k["cycles"] == r["cycles"] for k in workers)
        assert (
            int(r["cycles"]) >= 10
            and float(r["period_us"]) >= float(r["active_us"]) > 0
        )
        assert sum(float(k["mean_us"]) for k in workers) >= float(r["active_us"]) - 0.01


if __name__ == "__main__":
    parents()
    conv_history()
    matched()
    live()
    gate()
    profile()
    phase()
