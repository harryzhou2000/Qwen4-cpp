"""Check the coding throughput study and regenerate its tables without a GPU."""

import argparse
import csv
import json
import statistics
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from fork_draft_profile import write
from fork_results import (
    CODING_REFERENCES,
    DOC,
    OUTPUT,
    PREFILL_PIPELINE,
    STAGED,
    TAPES,
    UPSTREAM_GDN,
    UPSTREAM_LOGPROBS,
    UPSTREAM_NATIVE,
    UPSTREAM_PREFILL,
    UPSTREAM_SHORTLIST,
    UPSTREAM_STACKED,
    UPSTREAM_WY,
    WIDE_PREFILL,
    native_chunk,
    reference,
    verify,
)
from route_cache import read_bias

PREFIX = "fork-cd-"
TABLE = DOC / "fork-coding.csv"
ACCURACY = DOC / "fork-coding-accuracy.csv"
PAIRED = DOC / "fork-coding-paired.csv"
SVG = DOC / "fork-coding.svg"
DEPTH_SVG = DOC / "fork-coding-depth.svg"
PREFILL_SVG = DOC / "fork-coding-prefill.svg"
SLOTS = {8192: 172, 81920: 161, 536576: 90}
GATE = 154
UPSTREAM_ANSWERS = {
    False: "586eebbc8530ecd9217b949b92dd62d2d0e97d4d4e5b719cd14c67ba31b6eb01",
    True: "ebf6a5248d0b81196e0c62b3978be597b21333d71d67631494e0b7b7ea58ea81",
}
PIPELINED_ANSWERS = {
    False: "f95ab9dd379f25fe41550b1c336916703b42eaf4584f2f3327d8f3bc9d0b5d9f",
    True: "05dfced352ca9839d251fd01f06c1c9fb3de9a3c81783cea3a980552d7ce542c",
}
REVISION_ANSWERS = {
    UPSTREAM_PREFILL: {
        False: "359217d7a6970fdae60b75ccfcae1682b5ab1dae2eedfd55dc8c41817b5281a0",
        True: "56af2f04fc50408104473bb9b588e34f6ae54e13bfca26646ae0e7ec122ef0cd",
    },
    UPSTREAM_GDN: {
        False: "7bcddc6df79c8f53b155dce404e19389b077dd315be968aaea18a1c0f149f544",
        True: "9e09b0bc5878d9cca60c1f6cb80b22b274dc81bab7ba2780fb8aeccb2a053c3e",
    },
    UPSTREAM_WY: PIPELINED_ANSWERS,
    UPSTREAM_NATIVE: PIPELINED_ANSWERS,
    UPSTREAM_STACKED: {
        False: "a0523ac2865dc3092c507eb00fa03195e509d3684131cc6198d17b15014e8acb",
        True: "e6ec0a5f63507052df9ad4ff37a98f4a9facf406199906d786ba4dc1f4a306c3",
    },
}
WORK = ("live32", "live64", "path", "main64")
GROUPS = (
    ("Resident experts · 536,576 context", "up1", "hp1", "jrzp1"),
    ("16 GiB ceiling · 536,576 fixed", "upc1", "hpc1", "swzpc1"),
    ("16 GiB ceiling · 81,920 fixed", "ups1", "hps1", "swzps1"),
    ("16 GiB ceiling · 536,576 growing", "upe1", "hpe1", "edzpe1"),
)


@dataclass(frozen=True, order=True)
class Config:
    revision: str
    budget: int
    fixed: bool
    hybrid: bool
    switches: tuple

    @classmethod
    def of(cls, r):
        switches = dict(r["options"])
        assert switches.pop("SEPPIA_KV_HOST_BUDGET") == "off"
        assert switches.pop("SEPPIA_QWEN4_TREE") == "off"
        return cls(
            r["revision"],
            r.get("budget") or 0,
            r["fixed"],
            r.get("drafter") == "hybrid",
            tuple(sorted(switches.items())),
        )

    def control(self, revision=UPSTREAM_SHORTLIST):
        chunk = tuple((k, v) for k, v in self.switches if k == "SEPPIA_PREFILL_CHUNK")
        keep = chunk if native_chunk(revision, dict(chunk)) else ()
        return Config(revision, self.budget, self.fixed, self.hybrid, keep)

    @property
    def capped(self):
        return self.budget > 0

    def placement(self):
        if self.fixed:
            return "fixed"
        if not self.capped:
            return "resident"
        return (
            "elastic" if "SEPPIA_QWEN4_MOE_ELASTIC" in dict(self.switches) else "grow"
        )


def align(n, page=2 << 20):
    return (n + page - 1) // page * page


def mapped_kv_bytes(tokens):
    """Reconstruct FP8 K, V and sparse index allocations on the measured 4080."""
    per_plane = tokens * 2 * 256
    index = ((tokens + 3) // 4) * 128
    return 10 * (2 * align(per_plane) + align(index))


def mapped_expert_bytes(initial, current, offsets):
    """The initial allocation may end in a half-size 4 MiB VMM chunk."""
    return sum(
        min(
            align((initial + shift) * stride),
            align((current + shift) * stride, 4 << 20),
        )
        for shift in offsets
        for stride in (1114112, 589824)
    )


def study(prefix=PREFIX):
    executables = {}
    tags = set()
    expected_bias = ",".join(map(str, read_bias(DOC / "fork-coding-costs.csv")))
    for run in json.loads(OUTPUT.read_bytes()):
        if not run["tag"].startswith(prefix):
            continue
        verify(run)
        assert run["tag"] not in tags
        tags.add(run["tag"])
        key = run["revision"], run["test"] == "replay"
        assert executables.setdefault(key, run["exe_sha256"]) == run["exe_sha256"]
        assert not run["diagnostics"]
        bias = run["options"].get("SEPPIA_QWEN4_MOE_BIAS")
        if bias:
            assert bias == expected_bias
        if (
            run["revision"] in CODING_REFERENCES
            and run["test"] == "he"
            and "prefill_control" not in run
        ):
            expected = REVISION_ANSWERS.get(run["revision"], UPSTREAM_ANSWERS)
            assert run["digest"] == expected[run.get("drafter") == "hybrid"]
        assert (
            not run.get("trace")
            and not run.get("record")
            and not run.get("limit_suffix")
        )
        assert (
            run["ple_uva"] and run["ple_io"] == "ram" and run["ple_pinned_gib"] == 10.73
        )
        assert run["codebooks"] == ["host", 123.1]
        offsets = list(map(int, bias.split(","))) if bias else [0] * 40
        for tokens, slots, kv, combined in run.get("cache_maps", ()):
            assert kv == mapped_kv_bytes(tokens)
            initial = run["expert_slots"][0]
            assert combined == kv + mapped_expert_bytes(initial, slots, offsets)
        if run.get("budget"):
            assert run["budget"] in (14848, 15498)
            assert run["vram"] == f"{run['budget']}mb"
            extra = (run["budget"] - 14848) // 65
            if run["fixed"] or run["test"] == "he":
                assert run["expert_slots"] == [SLOTS[run["ctx"]] + extra, 256, 40]
            else:
                assert run["ctx"] == 536576
                assert run["expert_slots"] == [171 + extra, 256, 40]
            assert run["peak_mib"] <= 16384
        else:
            assert run["vram"] == "auto" and "expert_slots" not in run
        if run["test"] == "live":
            assert run["depths"] in ([32, 64], [128, 256, 512])
            limits = (4096, 32768) if run.get("sampling") else (4096,)
            assert run["repeat"] == 1 and run["request_tokens"] in limits
            assert [row["depth"] for row in run["rows"]] == run["depths"]
        else:
            assert len(run["rows"]) == 1
        yield run


def groups(prefix=PREFIX):
    tests = defaultdict(list)
    for r in study(prefix):
        config = Config.of(r)
        for row in r["rows"]:
            if r["test"] == "he":
                key = "he"
            else:
                assert row["prompt"] - row["cached"] == 8205
                assert row["tokens"] == (4053 if row.get("depth") == 512 else 4096)
                if r["test"] == "live":
                    assert row["finish"] == "length" and row["prime_cached"] == 0
                    assert row["rchunks"] > 0 and row["chunks"] == 0
                    key = "live" + str(row["depth"])
                else:
                    key = row["source"]
            tests[config, r["ctx"], key].append((r, row))
    return tests


def hashes(trials, key):
    if key == "he":
        return {r["digest"] for r, _ in trials}
    if key.startswith("live"):
        return {
            (
                t["sha256"],
                t["rounds"],
                t["accepted"],
                t["longest_nonoverlap"],
                t["duplicate_windows"],
            )
            for _, t in trials
        }
    return {
        (t["ids_sha256"], t["rounds"], t["verified_rows"], t["lookup_rounds"])
        for _, t in trials
    }


def suite_answers(run):
    rows = reference("off")
    for change in run["changes"]:
        rows[change["task"]].update(change)
    return rows


def accuracy(tests):
    """Compare every distinct suite to this study's plain upstream responses."""
    suites = defaultdict(list)
    for (_, _, key), trials in tests.items():
        if key == "he":
            for trial, _ in trials:
                suites[trial["digest"]].append(trial)

    plain = suite_answers(suites[UPSTREAM_ANSWERS[False]][0])
    passed = {i for i, row in enumerate(plain) if row["result"] == "pass"}
    assert len(passed) == GATE
    for digest, group in sorted(suites.items()):
        rows = suite_answers(group[0])
        scores = {i for i, row in enumerate(rows) if row["result"] == "pass"}
        assert all(r["rows"][0]["passed"] == len(scores) for r in group)
        yield {
            "digest": digest,
            "suites": len(group),
            "passed": len(scores),
            "responses_changed_vs_plain": sum(
                a["sha256"] != b["sha256"] for a, b in zip(plain, rows, strict=True)
            ),
            "programs_changed_vs_plain": sum(
                a["program_sha256"] != b["program_sha256"]
                for a, b in zip(plain, rows, strict=True)
            ),
            "gained_vs_plain": " ".join(map(str, sorted(scores - passed))),
            "lost_vs_plain": " ".join(map(str, sorted(passed - scores))),
            "tags": " ".join(sorted(r["tag"] for r in group)),
        }


def aggregate(tests, control=UPSTREAM_SHORTLIST):
    results = {}
    for (cfg, ctx, key), trials in sorted(tests.items()):
        he = key == "he"
        live = key.startswith("live")
        he_trials = tests.get((cfg, 8192, "he"), [])
        he_pass = min((t["passed"] for _, t in he_trials), default=None)
        reference = tests.get((cfg.control(control), ctx, key))
        tps = [t["tps"] for _, t in trials]
        median = statistics.median(tps)
        ttft = [
            t["median_ttft_ms"] if he else (1000 * t["ttft"] if live else t["ttft_ms"])
            for _, t in trials
        ]
        repeats = [t["longest_nonoverlap"] for _, t in trials] if live else []
        windows = [t["duplicate_windows"] for _, t in trials] if live else []
        slots = set()
        mapped_ctx = set()
        kv_mib = set()
        for run, row in trials:
            if "cache_maps" in run:
                mapped, count, kv, _ = run["cache_maps"][row.get("cache_index", 0)]
                slots.add(count)
                mapped_ctx.add(mapped)
                kv_mib.add(kv / 2**20)
            else:
                slots.add(run.get("expert_slots", [256])[0])

        timings = {
            field: round(statistics.median(t[field] for _, t in trials), 3)
            if live
            else None
            for field in ("prime_s", "elapsed", "chunk_p95_ms")
        }

        result = {
            "revision": cfg.revision,
            "budget_mib": cfg.budget or "auto",
            "ctx": ctx,
            "placement": cfg.placement(),
            "slots": " ".join(map(str, sorted(slots))),
            "elastic_ctx": " ".join(map(str, sorted(mapped_ctx))),
            "elastic_kv_mib": " ".join(f"{n:g}" for n in sorted(kv_mib)),
            "mode": "hybrid" if cfg.hybrid else "plain",
            "options": " ".join(f"{k}={v}" for k, v in cfg.switches),
            "test": key,
            "n": len(trials),
            "output_tokens": " ".join(
                map(str, sorted({t["tokens"] for _, t in trials}))
            ),
            "median_tps": round(median, 3),
            "min_tps": round(min(tps), 3),
            "max_tps": round(max(tps), 3),
            "median_ttft_ms": round(statistics.median(ttft), 3),
            "min_ttft_ms": round(min(ttft), 3),
            "max_ttft_ms": round(max(ttft), 3),
            "median_prime_s": timings["prime_s"],
            "median_request_s": timings["elapsed"],
            "median_chunk_p95_ms": timings["chunk_p95_ms"],
            "accepted_per_round": None
            if he
            else round(
                statistics.median(t["accepted_per_round"] for _, t in trials), 3
            ),
            "median_verified_rows": statistics.median(
                t["verified_rows"] for _, t in trials
            )
            if not he and not live
            else None,
            "median_ms_per_round": None
            if he
            else round(
                statistics.median(
                    1000 * (t["tokens"] - 1) / (t["tps"] * t["rounds"])
                    for _, t in trials
                ),
                4,
            ),
            "rounds": ""
            if he
            else " ".join(map(str, sorted({t["rounds"] for _, t in trials}))),
            "peak_mib": max(r["peak_mib"] for r, _ in trials),
            "prefill_chunk_override": dict(cfg.switches).get(
                "SEPPIA_PREFILL_CHUNK", ""
            ),
            "prefill_scratch_mib": round(
                max(r.get("prefill_scratch_bytes", 0) for r, _ in trials) / 2**20, 2
            )
            or None,
            "max_repeat_chars": max(repeats, default=""),
            "max_duplicate_windows": max(windows, default=""),
            "max_novel_duplicate_windows": max(
                (t["duplicate_windows"] - t["duplicates_in_input"] for _, t in trials),
                default=0,
            )
            if live
            else None,
            "he_pass": he_pass,
            "he_tags": " ".join(r["tag"] for r, _ in he_trials),
            "he_gate": "untested"
            if he_pass is None
            else ("pass" if he_pass >= GATE else "fail"),
            "vs_upstream_pct": None,
            "matches_upstream": None,
            "tags": " ".join(r["tag"] for r, _ in trials),
        }
        if reference:
            upstream = statistics.median(t["tps"] for _, t in reference)
            result["vs_upstream_pct"] = round(100 * (median / upstream - 1), 2)
            expected = hashes(reference, key)
            if he or control not in (
                UPSTREAM_GDN,
                UPSTREAM_WY,
                UPSTREAM_NATIVE,
                UPSTREAM_STACKED,
            ):
                assert len(expected) == 1
            result["matches_upstream"] = expected == hashes(trials, key)
        results[cfg, ctx, key] = result
    return results


def check_resources():
    with (DOC / "fork-coding-resources.csv").open(encoding="ascii") as f:
        records = list(csv.DictReader(f))
    assert len(records) == 17
    assert len({(r["kernel"], r["mode"]) for r in records}) == len(records)
    for row in records:
        assert all(row[k] == "0" for k in ("stack", "local", "local_ops"))
        assert (int(row["imma"]) > 0) == row["kernel"].startswith("s8tc_")
        assert 0 < int(row["registers"]) <= 48


def check_prefill(traces):
    assert len(traces) == 8
    keys = {(int(t["chunk"]), int(t["pipeline"])): t for t in traces}
    for chunk in (2048, 4096, 8192, 8320):
        plain, piped = (keys[chunk, mode] for mode in (0, 1))
        for k in ("chunk_rows", "layers", "gemm_calls", "fill_calls"):
            assert plain[k] == piped[k]
        for row in (plain, piped):
            assert row["revision"] == PREFILL_PIPELINE
            parts = list(map(int, row["chunk_rows"].split()))
            assert sum(parts) == 8205 and parts[-1] == 4
            assert max(parts) <= chunk and len(parts) == 1 + (8200 + chunk) // chunk
            layers = int(row["layers"])
            assert layers == len(parts) * 40
            assert int(row["gemm_calls"]) == int(row["fill_calls"]) + 2 * layers
            fill, gemm = float(row["fill_ms"]), float(row["gemm_ms"])
            overlap = float(row["concurrent_ms"])
            assert 0 <= overlap <= min(fill, gemm)
            assert (overlap > 0) == bool(int(row["pipeline"]))
            assert float(row["split_to_combine_ms"]) >= fill + gemm - overlap - 0.01
            tail, prompt = float(row["tail_9_ms"]), float(row["prompt_4_ms"])
            assert (tail > 0) == (9 in parts)
            assert 0 < prompt <= prompt + tail < float(row["split_to_combine_ms"])


def validate_profiles():
    def load(name):
        with (DOC / f"fork-coding-{name}.csv").open(encoding="ascii") as f:
            return list(csv.DictReader(f))

    check_prefill(load("prefill"))
    counters = load("ncu")
    assert len(counters) == 6
    for r in counters:
        assert 0 < float(r["tensor_pct"]) < float(r["dram_pct"]) <= 100
    down = load("down")
    assert len(down) == 10
    assert {(r["mode"], int(r["tree_conv"]), int(r["evict"])) for r in down} == {
        (mode, conv, evict)
        for mode in ("batch", "branch", "stage", "merge")
        for conv in ((0, 1) if mode == "batch" else (0,))
        for evict in (0, 1)
    }
    for r in down:
        assert all(r[k] == "0" for k in ("stack", "local", "local_ops"))
        assert int(r["bf16_hmma"]) == 32
    steady = {r["case"]: r for r in load("steady")}
    assert set(steady) == {
        "resident",
        "fixed",
        "hc",
        "lru",
        "frequency",
        "overlap",
        "split",
    }
    assert len({r["commit_sha256"] for r in steady.values()}) == 1
    graphs = {r["case"]: r for r in load("graphs")}
    assert set(graphs) == {"resident", "direct", "packed", "split"}
    for case, r in graphs.items():
        assert int(r["rounds"]) == 90
        assert r["commit_sha256"] == steady["resident"]["commit_sha256"]
        assert float(r["h2d_calls"]) == (1 if case == "packed" else 2)
        assert float(r["d2h_calls"]) == (0 if case in ("direct", "packed") else 2)
        assert int(r["later_h2d_bytes_total"]) % 2048 == 0
        assert 0 < float(r["after_accept_us"]) < float(r["until_draft_graphs_us"])
        assert 0 < float(r["target_us"]) < float(r["period_us"])
    for name, r in steady.items():
        assert int(r["rounds"]) == 90
        assert int(r["fixed_calls"]) == (120 if name in {"fixed", "hc"} else 0)
        assert int(r["hc_calls"]) == (160 if name == "hc" else 0)
        assert (float(r["fill_and_up_us"]) > 0) == (name in {"overlap", "split"})
        assert (
            0
            <= float(r["fill_and_up_us"])
            <= min(float(r["fill_us"]), float(r["up_us"]))
        )
    routes = load("routes")
    for r in routes:
        assert 0 <= int(r["uniform_minimum"]) <= int(r["frequency_misses"])
        assert 0 <= int(r["adjusted_minimum"]) <= int(r["adjusted_misses"])
        assert (
            int(r["adjusted_misses"])
            < int(r["frequency_misses"])
            < int(r["lru_misses"])
            < int(r["requests"])
        )
    assert {(int(r["rounds"]), int(r["slots"])) for r in routes} == {
        (n, s) for n in (1141, 1103) for s in (90, 161)
    }
    observed = load("cache")
    assert len(observed) == 12
    assert {r["revision"] for r in observed} == {STAGED}
    assert len({r["exe_sha256"] for r in observed}) == 1
    for tr in routes:
        sample = {
            item["policy"]: item
            for item in observed
            if (item["slots"], item["rounds"]) == (tr["slots"], tr["rounds"])
        }
        assert set(sample) == {"lru", "frequency", "adjusted"}
        for item in sample.values():
            source = "path" if tr["rounds"] == "1141" else "main64"
            assert item["source"] == source and item["ids_sha256"] == TAPES[source][1]
            assert int(item["hits"]) + int(item["misses"]) == int(tr["requests"])
            assert int(item["requested_bytes"]) == int(item["misses"]) * 1703936
            simulated = int(tr[item["policy"] + "_misses"])
            assert abs(simulated - int(item["misses"])) <= 334
        assert (
            int(sample["lru"]["misses"])
            > int(sample["frequency"]["misses"])
            > int(sample["adjusted"]["misses"])
        )
    stage = load("staging")
    assert len(stage) == 4 and {(int(r["slots"]), r["case"]) for r in stage} == {
        (n, mode) for n in (90, 161) for mode in ("stage", "split")
    }
    for r in stage:
        assert (
            r["rounds"] == "90"
            and r["commit_sha256"] == steady["resident"]["commit_sha256"]
        )
        assert 0 < float(r["remap_to_down_us"]) < float(r["period_us"])
        assert (
            0
            <= float(r["staged_and_fill_us"])
            <= min(float(r["staged_us"]), float(r["fill_us"]))
        )
        assert (r["case"] == "stage") == (float(r["staged_and_fill_us"]) > 0)
    bands = load("fill")
    assert len(bands) == 6
    for slots in ("90", "161"):
        paired = [r for r in bands if r["slots"] == slots]
        assert [int(r["fill_min_us"]) for r in paired] == [0, 20, 95]
        assert sum(int(r["layers"]) for r in paired) == 3600
        split, staged = [
            float(r["remap_to_down_us"]) for r in stage if r["slots"] == slots
        ]
        mean = sum(int(r["layers"]) * float(r["mean_saved_us"]) for r in paired)
        assert abs(mean / 90 - (split - staged)) < 0.05


def replay_index(tests):
    return {
        r["tag"][len(PREFIX) :]: (cfg, ctx, key)
        for (cfg, ctx, key), items in tests.items()
        for r, _ in items
        if key == "path"
    }


def block_order(prefix=PREFIX, names=("vu", "aq", "jrq")):
    """Rotate launch order so each build runs first, second and third once."""
    assert len(set(names)) == len(names) == 3
    kinds = ("l", "p", "m")
    for block in range(3):
        for j in range(3):
            kind = (block + j) % 3
            tags = [prefix + f"{name}{kinds[kind]}bb{block + 1}" for name in names]
            offset = (block + kind) % 3
            yield block + 1, kind, tags, tags[offset:] + tags[:offset]


def paired(
    tests, results, *, blocks=None, upstream=UPSTREAM_LOGPROBS, fork=PREFILL_PIPELINE
):
    """Check each short group separately before calculating relative speed."""
    index = {
        (r["tag"], key): (cfg, ctx, r, t)
        for (cfg, ctx, key), trials in tests.items()
        for r, t in trials
    }
    for block, kind, tags, order in block_order() if blocks is None else blocks:
        for key in (WORK[:2], ("path",), ("main64",))[kind]:
            trials = [index[tag, key] for tag in tags]
            new, off, on = [cfg for cfg, *_ in trials]
            assert new.revision == upstream and not new.switches
            assert off.revision == on.revision == fork and not off.switches
            assert trials[1][2]["exe_sha256"] == trials[2][2]["exe_sha256"]
            assert dict(on.switches) == {
                "SEPPIA_QWEN4_FIXED_EIGHT": "1",
                "SEPPIA_QWEN4_HC_EIGHT": "1",
                "SEPPIA_QWEN4_TREE_IO": "direct",
            }
            for cfg, ctx, _, _ in trials:
                assert (
                    not cfg.hybrid and cfg.placement() == "resident" and ctx == 536576
                )
                assert results[cfg, 8192, "he"]["matches_upstream"]
                assert results[cfg, ctx, key]["matches_upstream"]
            a, b, c = (t["tps"] for *_, t in trials)
            yield {
                "block": block,
                "test": key,
                "upstream_tps": round(a, 3),
                "off_tps": round(b, 3),
                "on_tps": round(c, 3),
                "on_vs_upstream_pct": round(100 * (c / a - 1), 3),
                "on_vs_off_pct": round(100 * (c / b - 1), 3),
                "launch_order": " ".join(order),
            }


def check_controls(tests, results):
    """Pin all-off checks to the same drafter and placement on the fork base."""
    for rev in (UPSTREAM_LOGPROBS, WIDE_PREFILL, PREFILL_PIPELINE):
        for placement in (0, 14848):
            for hybrid in (False, True):
                cfg = Config(rev, placement, bool(placement), hybrid, ())
                assert results[cfg, 8192, "he"]["matches_upstream"]
                work = WORK[:2] if hybrid and rev != UPSTREAM_LOGPROBS else WORK
                for key in work:
                    assert results[cfg, 536576, key]["matches_upstream"]

    index = replay_index(tests)
    plain, ctx, _ = index["up1"]
    for tag in ("upj1", "swz4pj1", "upk1", "swz4pk1", "edz4pf1"):
        cfg, n, _ = index[tag]
        assert cfg.budget == 15498 and not cfg.hybrid
        for key in (*WORK, "he"):
            target = tests[cfg, 8192 if key == "he" else n, key]
            baseline = tests[plain, 8192 if key == "he" else ctx, key]
            assert hashes(target, key) == hashes(baseline, key)
    for key in ("guard64", "tree64"):
        for tag in ("jrzp1", "upc1", "swzpc1", "eczpe1", "edzpe1"):
            cfg, n, _ = index[tag]
            assert hashes(tests[cfg, n, key], key) == hashes(
                tests[plain, ctx, key], key
            )
    for key in ("live128", "live256", "live512"):
        for tag in ("jrzp1", "pwq8pc1", "peq8pe1"):
            cfg, n, _ = index[tag]
            assert hashes(tests[cfg, n, key], key) == hashes(
                tests[plain, ctx, key], key
            )
            assert results[cfg, n, key]["he_gate"] == "pass"


def selected(tests, results):
    index = replay_index(tests)
    for title, *tags in GROUPS:
        rows = []
        for i, tag in enumerate(tags):
            cfg, ctx, _ = index[tag]
            assert cfg.hybrid == (i == 1)
            assert cfg.revision == (UPSTREAM_SHORTLIST if i < 2 else WIDE_PREFILL)
            assert cfg.capped == title.startswith("16")
            assert cfg.budget == (14848 if cfg.capped else 0)
            if "growing" in title:
                assert cfg.placement() == ("elastic" if i == 2 else "grow")
            else:
                assert cfg.placement() == ("fixed" if cfg.capped else "resident")
            assert "SEPPIA_PREFILL_CHUNK" not in dict(cfg.switches)
            assert ctx == (81920 if "81,920" in title else 536576)
            suite = results[cfg, 8192, "he"]
            assert suite["he_gate"] == "pass" and suite["matches_upstream"]
            assert suite["he_pass"] >= GATE
            trials = [results[cfg, ctx, key] for key in WORK]
            for t in trials:
                assert t["matches_upstream"] and t["he_gate"] == "pass"
                assert t["n"] >= (2 if t["test"].startswith("live") else 3)
                if not cfg.hybrid and t["test"].startswith("live"):
                    assert t["max_duplicate_windows"] == 0
            rows.append(trials)
        yield title, rows


def chart(panels, path=SVG):
    colors = ("#607896", "#9783b6", "#007869")
    data = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 970 660" font-family="Arial,sans-serif" font-size="16" fill="#17283c">',
        "<title>RTX 4080 · Qwen4 IQ4 coding decode throughput in tokens per second</title>",
        '<rect width="970" height="660" fill="white"/>',
        '<text x="20" y="31" font-weight="bold" font-size="22">Qwen4 IQ4 · Django decode on RTX 4080</text>',
        '<text x="20" y="56" fill="#465770">Median tokens/s · 8K new input · 4,096 generated tokens · greedy DFlash2</text>',
    ]
    for col, label in enumerate(("Live 32K", "Live 64K", "Matched 32K", "Matched 64K")):
        data.append(
            f'<text x="{200 + col * 192}" y="91" font-weight="bold">{label}</text>'
        )
    for group, (title, rows) in enumerate(panels):
        y = 103 + group * 129
        data.append(
            f'<path fill="#edf2f6" d="M12 {y}h946v26H12z"/><text x="20" y="{y + 19}" font-weight="bold">{title}</text>'
        )
        for i, (label, series) in enumerate(
            zip(("Upstream plain", "Upstream hybrid", "Fork plain"), rows, strict=True)
        ):
            y0 = y + 45 + i * 29
            data.append(f'<text x="21" y="{y0 + 5}">{label}</text>')
            bars = []
            for col, cell in enumerate(series):
                x = 200 + col * 192
                tps = cell["median_tps"]
                width = round(tps / 3)
                assert width <= 141
                bars.append(f"M{x} {y0}h{width}")
                data.append(f'<text x="{x + width + 5}" y="{y0 + 5}">{tps:.1f}</text>')
            data.append(
                f'<path stroke="{colors[i]}" stroke-width="15" d="{"".join(bars)}"/>'
            )
    data.append(
        '<text x="20" y="644" font-size="15">Matched runs force the same IDs. The fork bounds growing KV plus expert pages. The 16 GiB limit is software-enforced.</text></svg>'
    )
    save_svg(data, path)


def save_svg(data, path):
    body = "".join(data) + "\n"
    ET.fromstring(body)
    assert len(body.encode()) < 5000, len(body.encode())
    path.write_text(body, encoding="utf8", newline="\n")


def depth_chart(tests, results, path=DEPTH_SVG):
    index = replay_index(tests)
    depths = (32, 64, 128, 256, 512)
    panels = []
    for tag in (GROUPS[1][1], GROUPS[1][3], GROUPS[3][3]):
        cfg, ctx, _ = index[tag]
        assert ctx == 536576 and cfg.budget == 14848 and not cfg.hybrid
        rows = [results[cfg, ctx, "live" + str(d)] for d in depths]
        for row in rows:
            assert row["he_gate"] == "pass" and row["peak_mib"] <= 16384
            assert row["median_prime_s"] > 0 and row["median_ttft_ms"] > 0
        for d in depths[2:]:
            key = "live" + str(d)
            control = Config(UPSTREAM_SHORTLIST, 0, False, False, ())
            assert hashes(tests[cfg, ctx, key], key) == hashes(
                tests[control, ctx, key], key
            )
        panels.append(rows)
    draw_depth(depths, panels, path)


def draw_depth(depths, panels, path):
    colors = ("#607896", "#3165aa", "#007869")
    names = ("Upstream fixed", "Fork fixed", "Fork growing")
    data = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 970 620" font-family="Arial,sans-serif" font-size="17" fill="#17283c">',
        "<title>RTX 4080 · 16 GiB software ceiling · live Django requests</title>",
        '<rect width="970" height="620" fill="white"/>',
        '<text x="20" y="31" font-weight="bold" font-size="22">16 GiB ceiling · How much of the context to reserve</text>',
        '<text x="20" y="56">536,576 positions available · 8,205 fresh tokens · greedy DFlash2 · 4,096 output tokens (4,053 at 512K)</text>',
        '<text x="20" y="92" font-weight="bold">Cached prefix</text>',
    ]
    columns = [251 + 155 * i for i in range(len(depths))]
    for x, d in zip(columns, depths, strict=True):
        data.append(f'<text x="{x}" y="92" font-weight="bold">{d}K</text>')
    for j, (label, field, factor) in enumerate(
        (
            ("Cold prime · seconds", "median_prime_s", 1),
            ("Time to first token · seconds", "median_ttft_ms", 0.001),
            ("Decode · tokens/s", "median_tps", 1),
        )
    ):
        y = 107 + j * 136
        data.append(
            f'<path fill="#edf2f6" d="M12 {y}h946v27H12z"/><text x="20" y="{y + 20}" font-weight="bold">{label}</text>'
        )
        for i, series in enumerate(panels):
            y0 = y + 53 + i * 29
            data.append(
                f'<g fill="{colors[i]}"><text x="20" y="{y0}">{names[i]}</text>'
            )
            for x, cell in zip(columns, series, strict=True):
                value = cell[field] * factor
                num = f"{value:.1f}" if value >= 10 else f"{value:.2f}"
                data.append(f'<text x="{x}" y="{y0}">{num}</text>')
            data.append("</g>")
    for y, label, key in (
        (531, "Growing · slots/layer", "slots"),
        (560, "Growing · KV + index MiB", "elastic_kv_mib"),
    ):
        data.append(f'<text x="20" y="{y}">{label}</text>')
        for x, cell in zip(columns, panels[-1], strict=True):
            value = int(cell[key])
            assert value > 0
            data.append(f'<text x="{x}" y="{y}">{value:,}</text>')
    data.append(
        '<text x="20" y="600" font-size="15">Fixed KV reserves all positions and leaves 90 slots per layer. Growing KV trades slots for pages. Single trials at 128K and above.</text></svg>'
    )
    save_svg(data, path)


def prefill_chart(tests, results, path=PREFILL_SVG):
    index = replay_index(tests)
    groups = (
        ("Fixed KV", ("swzpc1", "swz4pc1", "swz8pc1", "pwq8pc1")),
        ("Bounded growth", ("edzpe1", "edz4pe1", "edz8pe1", "peq8pe1")),
    )
    data = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 560" font-family="Arial,sans-serif" font-size="17" fill="#17283c">',
        "<title>Prefill batches and expert transfers on a 16 GiB software budget</title>",
        '<rect width="980" height="560" fill="white"/>',
        '<text x="20" y="32" font-weight="bold" font-size="22">Time to first token · 16 GiB ceiling</text>',
        '<text x="20" y="58">Django · 8,205 fresh tokens · 4,096 generated · 536,576 positions · RTX 4080</text>',
        '<g font-weight="bold">',
    ]
    for x, label in (
        (20, "Batch limit"),
        (176, "32K · seconds"),
        (393, "64K · seconds"),
        (608, "64K prime"),
        (737, "64K tok/s"),
        (862, "Peak MiB"),
    ):
        data.append(f'<text x="{x}" y="96">{label}</text>')
    data.append("</g>")
    for section, (title, tags) in enumerate(groups):
        y = 109 + 195 * section
        data.append(
            f'<path fill="#edf2f6" d="M12 {y}h956v30H12z"/><text x="20" y="{y + 21}" font-weight="bold">{title}</text>'
        )
        for i, tag in enumerate(tags):
            cfg, ctx, _ = index[tag]
            assert ctx == 536576 and cfg.budget == 14848 and not cfg.hybrid
            assert cfg.placement() == ("elastic" if section else "fixed")
            assert results[cfg, 8192, "he"]["matches_upstream"]
            cells = [results[cfg, ctx, key] for key in WORK]
            for cell in cells:
                assert cell["he_gate"] == "pass" and cell["matches_upstream"]
            assert min(c["n"] for c in cells[:2]) >= 2
            options = dict(cfg.switches)
            pipe = options.get("SEPPIA_QWEN4_PREFILL_PIPELINE") == "1"
            chunk = int(options.get("SEPPIA_PREFILL_CHUNK", 2048))
            assert pipe == (i == 3) and chunk == (2048, 4096, 8192, 8192)[i]
            label = f"{chunk:,}" + (" + overlap" if pipe else "")
            y0 = y + 57 + i * 36
            data.append(f'<text x="20" y="{y0}">{label}</text>')
            for x, cell in zip((176, 393), cells[:2], strict=True):
                ttft = cell["median_ttft_ms"] / 1000
                width = round(56 * ttft)
                color = "#007869" if pipe else "#3165aa"
                data.append(
                    f'<path stroke="{color}" stroke-width="14" d="M{x} {y0 - 6}h{width}"/><text x="{x + width + 7}" y="{y0}">{ttft:.2f}</text>'
                )
            live = cells[1]
            data.append(
                f'<text x="608" y="{y0}">{live["median_prime_s"]:.2f} s</text>'
                f'<text x="737" y="{y0}">{live["median_tps"]:.1f}</text>'
                f'<text x="862" y="{y0}">{live["peak_mib"]:,}</text>'
            )
    data.append(
        '<text x="20" y="518" font-size="15">Medians of live requests. The cold prime runs before the timed extension. Peak covers the complete server run.</text>'
    )
    data.append(
        '<text x="20" y="542" font-size="15">Overlap stages missing experts during prefill GEMMs. All rows reproduce the plain upstream streams and 154/164 HumanEval.</text></svg>'
    )
    save_svg(data, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--tags", action="store_true", help="List unprofiled study run tags"
    )
    modes.add_argument(
        "--panel",
        action="store_true",
        help="List one run for each HE, live and replay cell in the main chart",
    )
    modes.add_argument(
        "--blocks",
        action="store_true",
        help="List the resident comparison runs in their balanced launch order",
    )
    modes.add_argument(
        "--check",
        action="store_true",
        help="Check tracked outputs without changing them",
    )
    args = parser.parse_args()
    if args.tags:
        for r in study():
            print(r["tag"])
        return
    check_resources()
    validate_profiles()
    tests = groups()
    results = aggregate(tests)
    if args.blocks:
        print(
            "\n".join(
                dict.fromkeys(
                    tag
                    for r in paired(tests, results)
                    for tag in r["launch_order"].split()
                )
            )
        )
        return
    if args.panel:
        tags = {}
        for _, panels in selected(tests, results):
            for series in panels:
                tags[series[0]["he_tags"].split()[0]] = None
                for entry in series:
                    tags[entry["tags"].split()[0]] = None
        print("\n".join(tags))
        return
    check_controls(tests, results)
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch)
        chart(selected(tests, results), out / SVG.name)
        depth_chart(tests, results, out / DEPTH_SVG.name)
        prefill_chart(tests, results, out / PREFILL_SVG.name)
        write(out / TABLE.name, list(results.values()))
        write(out / ACCURACY.name, list(accuracy(tests)))
        write(out / PAIRED.name, list(paired(tests, results)))
        for destination in (TABLE, ACCURACY, PAIRED, SVG, DEPTH_SVG, PREFILL_SVG):
            content = (out / destination.name).read_bytes()
            if args.check:
                if not destination.exists() or destination.read_bytes() != content:
                    raise ValueError(f"Stale output {destination.name}")
            else:
                destination.write_bytes(content)
    print(f"Verified {len(results)} configuration and workload groups.")


if __name__ == "__main__":
    main()
