"""Aggregate concurrent Django requests without requiring a GPU or model files."""

import argparse
import csv
import json
import math
import re
import statistics
import tempfile
from pathlib import Path

from fork_coding import GATE, Config, study
from fork_draft_profile import write
from fork_results import (
    CODING_REFERENCES,
    DOC,
    HC_REDUCTION,
    HOST_SLOTS,
    PROFILE,
    REQUEST_TELEMETRY,
    RUNTIME,
    STACKED_HC,
    check_generation,
    spec_replays,
    telemetry,
    thinking_sampling,
    verified_inputs,
)

MANIFEST = DOC / "fork-4080-clients.json"
BATCHES = DOC / "fork-4080-service.csv"
CLIENTS = DOC / "fork-4080-requests.csv"
SINGLE = "fork-r89-"
DEPTH = 65536
PROMPT = DEPTH + 8227
OUTPUT = 4096
SLOT_MIN = "SEPPIA_KV_HOST_MIN_SLOT_MIB"


def slot_minimum(trial):
    value = trial["options"].get(SLOT_MIN, "0")
    assert re.fullmatch(r"0|[1-9][0-9]*", value)
    if value != "0":
        assert trial["revision"] in (HOST_SLOTS, STACKED_HC, HC_REDUCTION)
        host = re.fullmatch(r"([1-9][0-9]*)mb", trial["host"])
        assert host and int(value) <= int(host[1])
    return int(value)


def host_evictions(log):
    entries = re.findall(r"tier_lru_evict\(x(\d+):", log)
    assert len(entries) == log.count("tier_lru_evict(")
    return sum(map(int, entries))


def summarize(rows):
    assert len({r["prefix_sha256"] for r in rows}) == len(rows)
    assert len({r["fresh_sha256"] for r in rows}) == 1
    assert {r["client"] for r in rows} == set(range(len(rows)))
    last = max(r["start_s"] + r["elapsed"] for r in rows)
    sent = max(r["start_s"] for r in rows)
    assert min(r["start_s"] for r in rows) == 0 and sent < min(
        r["start_s"] + r["ttft"] for r in rows
    )
    return {
        "send_spread_ms": 1000 * sent,
        "clients": len(rows),
        "tokens": sum(r["tokens"] for r in rows),
        "service_tps": sum(r["tokens"] for r in rows) / last,
        "wall_s": last,
        "median_ttft_s": statistics.median(r["ttft"] for r in rows),
        "last_ttft_s": max(r["start_s"] + r["ttft"] for r in rows),
        "median_queued_s": statistics.median(r["queued_s"] for r in rows),
        "median_decode_tps": statistics.median(r["tps"] for r in rows),
        "median_client_tps": statistics.median(
            r["tokens"] / r["elapsed"] for r in rows
        ),
        "hits": sum(r["cached"] >= DEPTH for r in rows),
        "repeated": sum(r["duplicate_windows"] > 0 for r in rows),
    }


def collect(tag):
    if not re.fullmatch("multi-[a-z0-9-]+", tag):
        raise ValueError(tag)
    base = RUNTIME / "followup" / (tag + PROFILE)
    trial = json.loads((base / "clients.json").read_bytes())
    cmd = json.loads((base / "settings.json").read_bytes())
    log = (base / "server.log").read_text(encoding="utf8", errors="replace")
    info = telemetry(log)
    assert trial["tag"] == tag
    assert "UD-IQ4_XS" in cmd[2] and "--embed-host" in cmd
    assert cmd[cmd.index("--quant") + 1] == "dense=bf16,kv=fp8,draft=int8"
    assert "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
    assert (
        info["ple_io"] == "ram" and info["ple_uva"] and info["ple_pinned_gib"] == 10.73
    )
    assert info["codebooks"] == ["host", 123.1] and "spec_graph=ON" in log
    assert "tree_bypass" not in log and "tree_ple_host" not in log
    options = trial["options"]
    for key, marker in (
        ("GDN_SINGLE_STAGE", "single-stage GDN prefill enabled"),
        ("ORDERED_SPARSE", "ordered sparse prefill enabled"),
        ("FIXED_EIGHT", "fixed eight-row S8TC enabled"),
        ("HC_EIGHT", "fixed eight-row HC enabled"),
        ("HC_FOUR_WARPS", "four-warp HC reduction enabled"),
        ("MOE_FREQUENCY", "frequency-aware expert eviction enabled"),
        ("PREFILL_PIPELINE", "pipelining prefill expert transfers"),
        ("MOE_ELASTIC", "qwen4: elastic ctx="),
    ):
        assert (marker in log) == (options.get("SEPPIA_QWEN4_" + key) == "1")
    assert ("ordered grouped FP8 prefill enabled" in log) == (
        options.get("SEPPIA_QWEN4_ORDERED_SPARSE") == "grouped"
    )
    assert ("staging cached expert contributions" in log) == (
        options.get("SEPPIA_QWEN4_MOE_OVERLAP") == "stage"
    )
    assert ("tree I/O=direct" in log) == (
        options.get("SEPPIA_QWEN4_TREE_IO") == "direct"
    )
    if chunk := options.get("SEPPIA_PREFILL_CHUNK"):
        actual = json.loads((base / "prefill-profile.json").read_bytes())
        assert "clamped prefill_chunk" not in log
        assert actual["prefill_chunk_tokens"] == int(chunk)
    assert ("DFlash2 + Suffix drafter" in log) == trial["hybrid"]
    if not trial["hybrid"]:
        assert cmd[cmd.index("--draft-tokens") + 1] == "7"
    assert cmd[cmd.index("--max-queue") + 1] == "8"
    assert cmd[cmd.index("--ctx") + 1] == str(trial["ctx"])
    assert cmd[cmd.index("--kv-host-budget") + 1] == trial["host"]
    floor = slot_minimum(trial)
    assert re.findall(r"tier: host slot minimum (\d+) MiB", log) == (
        [str(floor)] if floor else []
    )
    trial["host_evictions"] = host_evictions(log)
    assert ("--kv-disk" in cmd) == trial.setdefault("disk", False)
    if trial["disk"]:
        assert cmd[cmd.index("--kv-disk-budget") + 1] == "16gb"
    assert "--no-kv-grow" not in cmd
    vram = f"{trial['budget']}mb" if trial["budget"] else "auto"
    assert cmd[cmd.index("--vram-budget") + 1] == vram
    with (base / "gpu.csv").open() as f:
        samples = [int(row[1]) for row in csv.reader(f) if len(row) == 4]
    assert max(samples) == trial["peak_mib"]
    trial["start_mib"] = samples[0]
    extensions = [
        line
        for line in log.splitlines()
        if "[seppia:perf]" in line
        and " reuse=parked " in line
        and f" reused={DEPTH + 18} prefilled={PROMPT - DEPTH - 18} " in line
    ]
    assert len(extensions) == trial["clients"]
    for row, line in zip(trial["rows"], extensions, strict=True):
        signature = f"reuse={row['reuse']} reused={row['cached']} prefilled={PROMPT - row['cached']} generated={row['tokens']}"
        assert signature + " " in line
        if trial["revision"] in REQUEST_TELEMETRY:
            row["spec_graph_replays"] = spec_replays(line)
    return trial


def config(trial):
    options = dict(trial["options"])
    assert options.pop("SEPPIA_PLE_PREFAULT") == "1"
    assert options.pop("SEPPIA_KV_HOST_BUDGET") == trial["host"]
    assert int(options.pop(SLOT_MIN, "0")) == slot_minimum(trial)
    assert options.pop("SEPPIA_QWEN4_TREE", "off") == "off"
    return Config(
        trial["revision"],
        trial["budget"] or 0,
        False,
        trial["hybrid"],
        tuple(sorted(options.items())),
    )


def check_row(r):
    assert r["prompt"] == PROMPT
    check_generation(r, OUTPUT)
    if "sampling" in r:
        assert r["sampling"] == thinking_sampling(r["sampling"]["seed"])
    assert r["cached"] == DEPTH + 18 and r["reuse"] == "parked"
    tm = r["timings"]
    assert tm["cache_n"] == r["cached"] and tm["prompt_n"] == PROMPT - r["cached"]
    assert tm["predicted_n"] == r["tokens"]
    assert tm["prompt_ms"] > 0 and tm["predicted_ms"] > 0
    assert tm["spec_rounds"] > 0 and tm["draft_n_accepted"] >= 0
    assert 0 <= r["queued_s"] < r["server_ttft_s"] < r["elapsed"]
    assert 0 < r["ttft"] <= r["last"] <= r["elapsed"]
    assert math.isclose(r["tps"], (r["tokens"] - 1) / (r["elapsed"] - r["ttft"]))
    assert max(0, r["chars"] - 511) == r["windows"] >= r["duplicate_windows"] >= 0
    assert 0 <= r["longest_nonoverlap"] <= r["chars"] // 2
    for key in ("prefix_sha256", "fresh_sha256", "text_sha256"):
        assert re.fullmatch("[0-9a-f]{64}", r[key])


def rounded(data):
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in data.items()}


def worker_times(rows, elapsed):
    """Measure stream overlap independently of the server's own queue clock."""
    starts = [r["start_s"] + r["ttft"] for r in rows]
    ends = [r["start_s"] + r["last"] for r in rows]
    peak = max(
        sum(begin <= t <= end for begin, end in zip(starts, ends, strict=True))
        for t in starts
    )
    prefill = sum(r["timings"]["prompt_ms"] for r in rows) / 1000
    decode = sum(r["timings"]["predicted_ms"] for r in rows) / 1000
    return {
        "peak_simultaneous_streams": peak,
        "server_prefill_s": prefill,
        "server_decode_s": decode,
        "server_work_per_wall_s": (prefill + decode) / elapsed,
    }


def tables(trials):
    labels = {}
    for r in study(SINGLE):
        if r["test"] == "he":
            key = (Config.of(r), r["exe_sha256"])
            labels.setdefault(key, []).append(r)
    batches, clients = [], []
    inputs = {}
    fresh = set()
    for t in sorted(trials, key=lambda r: (r["tag"].rsplit("-n", 1)[0], r["clients"])):
        cfg = config(t)
        assert t["host_evictions"] >= 0
        if t["host"] == "off":
            assert t["host_evictions"] == 0
        he = labels[cfg, t["binary_sha256"]]
        score = min(r["rows"][0]["passed"] for r in he)
        assert score >= GATE or cfg.revision in CODING_REFERENCES
        assert t["ctx"] == 536576 and t["max_tokens"] == OUTPUT
        assert not cfg.capped or (cfg.budget == 14848 and t["peak_mib"] <= 16384)
        assert 0 < t["start_mib"] < t["peak_mib"]
        rows = t["rows"]
        seeds = {
            r["sampling"]["seed"] - r["client"] if "sampling" in r else None
            for r in rows
        }
        (base_seed,) = seeds
        stats = summarize(rows)
        assert all(t[k] == v for k, v in stats.items())
        assert len(rows) == len(t["primes_s"]) == stats["hits"]
        assert len(rows) in (1, 2, 4, 8) and min(t["primes_s"]) > 0
        assert t["tag"].endswith(f"-n{len(rows)}")
        assert [r["order"] for r in rows] == list(range(1, len(rows) + 1))
        assert rows == sorted(rows, key=lambda r: r["start_s"] + r["ttft"])
        for r in rows:
            check_row(r)
            if cfg.revision in REQUEST_TELEMETRY:
                rounds = r["timings"]["spec_rounds"]
                assert 0 < r["spec_graph_replays"] <= rounds <= r["tokens"]
                if not cfg.hybrid:
                    assert r["spec_graph_replays"] == rounds
            i = r["client"]
            assert inputs.setdefault(i, r["prefix_sha256"]) == r["prefix_sha256"]
            fresh.add(r["fresh_sha256"])
            clients.append(
                rounded(
                    {
                        "tag": t["tag"],
                        "order": r["order"],
                        "client": i,
                        "temperature": r.get("sampling", {}).get("temperature", 0),
                        "seed": r.get("sampling", {}).get("seed", 42),
                        "finish": r["finish"],
                        "start_ms": 1000 * r["start_s"],
                        "cached": r["cached"],
                        "fresh": r["prompt"] - r["cached"],
                        "tokens": r["tokens"],
                        "prime_s": t["primes_s"][i],
                        "queue_s": r["queued_s"],
                        "ttft_s": r["ttft"],
                        "server_ttft_s": r["server_ttft_s"],
                        "server_ttft_after_queue_s": r["server_ttft_s"] - r["queued_s"],
                        "first_token_at_s": r["start_s"] + r["ttft"],
                        "last_token_at_s": r["start_s"] + r["last"],
                        "first_content_s": r["visible"],
                        "server_prefill_s": r["timings"]["prompt_ms"] / 1000,
                        "elapsed_s": r["elapsed"],
                        "decode_tps": r["tps"],
                        "client_tps": r["tokens"] / r["elapsed"],
                        "rounds": r["timings"]["spec_rounds"],
                        "spec_graph_replays": r.get("spec_graph_replays"),
                        "accepted": r["timings"]["draft_n_accepted"],
                        "repeat_chars": r["longest_nonoverlap"],
                        "duplicate_windows": r["duplicate_windows"],
                        "novel_duplicates": r["duplicate_windows"]
                        - r["duplicates_in_input"],
                        "text_sha256": r["text_sha256"],
                        "prefix_sha256": r["prefix_sha256"],
                    }
                )
            )
        batches.append(
            rounded(
                dict(
                    tag=t["tag"],
                    revision=cfg.revision,
                    branch="main" if cfg.revision in CODING_REFERENCES else "fork",
                    placement=cfg.placement(),
                    mode="hybrid" if cfg.hybrid else "plain",
                    temperature=int(base_seed is not None),
                    base_seed=base_seed,
                    host=t["host"],
                    min_slot_mib=slot_minimum(t),
                    host_evictions=t["host_evictions"],
                    disk=t["disk"],
                    **stats,
                    **worker_times(rows, stats["wall_s"]),
                    visible_answers=sum(r["visible"] is not None for r in rows),
                    tool_calls=sum(r["finish"] == "tool_calls" for r in rows),
                    ended_early=sum(r["tokens"] < OUTPUT for r in rows),
                    first_ttft_s=rows[0]["start_s"] + rows[0]["ttft"],
                    min_decode_tps=min(r["tps"] for r in rows),
                    max_decode_tps=max(r["tps"] for r in rows),
                    max_queue_s=max(r["queued_s"] for r in rows),
                    median_server_ttft_after_queue_s=statistics.median(
                        r["server_ttft_s"] - r["queued_s"] for r in rows
                    ),
                    slowest_client_tps=min(r["tokens"] / r["elapsed"] for r in rows),
                    fastest_client_tps=max(r["tokens"] / r["elapsed"] for r in rows),
                    max_repeat_chars=max(r["longest_nonoverlap"] for r in rows),
                    peak_mib=t["peak_mib"],
                    he_pass=score,
                    he_gate=score >= GATE,
                    he_tag=he[0]["tag"],
                )
            )
        )
    assert len(fresh) == 1 and len(inputs) == len(set(inputs.values()))
    return batches, clients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", nargs="+", metavar="TAG")
    mode.add_argument("--check", action="store_true")
    parser.add_argument(
        "--verify-inputs",
        action="store_true",
        help="Also rebuild every 64K prefix and the 8K message using the local tokenizer",
    )
    args = parser.parse_args()
    trials = json.loads(MANIFEST.read_bytes()) if MANIFEST.exists() else []
    index = {r["tag"]: r for r in trials}
    assert len(index) == len(trials)
    for tag in args.collect or ():
        index[tag] = collect(tag)
    trials = [index[tag] for tag in sorted(index)]
    batches, clients = tables(trials)
    if args.verify_inputs:
        from fork_clients import prefixes
        from he_collect import sha

        data = verified_inputs()
        snapshots = [sha(text) for text in prefixes(data)]
        for trial in trials:
            for row in trial["rows"]:
                assert row["prefix_sha256"] == snapshots[row["client"]]
                assert row["fresh_sha256"] == sha(data["swe"])
    with tempfile.TemporaryDirectory() as tmp:
        for path, data in [(BATCHES, batches), (CLIENTS, clients)]:
            dest = Path(tmp) / path.name
            write(dest, data)
            if args.check:
                if path.read_bytes() != dest.read_bytes():
                    raise ValueError(f"Stale {path.name}")
            else:
                path.write_bytes(dest.read_bytes())
    if args.collect:
        MANIFEST.write_text(
            json.dumps(trials, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="ascii",
            newline="\n",
        )
    print(f"Verified {len(batches)} bursts and {len(clients)} parked 64K requests.")


if __name__ == "__main__":
    main()
