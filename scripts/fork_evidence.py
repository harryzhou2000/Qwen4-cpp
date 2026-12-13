"""Check public scheduling and placement evidence. Raw traces and model I/O stay private."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean, quantiles

from fork_results import DOC, OUTPUT, PROFILE, RUNTIME, STOCK, UPSTREAM_MAIN, telemetry


def save(name, data):
    (DOC / name).write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf8", newline="\n"
    )


def collect_rounds(log, trace, source):
    lines = log.read_text(encoding="utf8").splitlines()
    assert any("qwen4_rounds: PASS" in line for line in lines)
    results = []
    for line in lines:
        if not line.startswith("[bounded]"):
            continue
        row = {}
        for k, v in re.findall(r"(\w+)=([\w.]+)", line):
            row[k] = v if k == "mode" else float(v) if "." in v else int(v)
        results.append(row)
    ids = list(
        map(int, (RUNTIME / "prefill/replay/response/path.ids").read_text().split())
    )
    assert len(ids) == 4096
    entries = trace.read_text().splitlines()
    emitted = 0
    cursor = 0
    groups = {cap: 0 for cap in (1, 2, 4)}
    taken = dict.fromkeys(groups, 0)
    for line in entries:
        fields = list(map(int, line.split()))
        assert len(fields) == 25
        pos = fields[0]
        tokens, paths, targets = fields[1:9], fields[9:17], fields[17:25]
        start = pos - 40995
        assert pos >= cursor and 0 <= start <= 4087 and tokens[0] == ids[start]
        for cap in groups:
            if pos != cursor or taken[cap] == cap:
                groups[cap] += 1
                taken[cap] = 0
            taken[cap] += 1
        index = 0
        cursor = pos
        while True:
            target = targets[index]
            cursor += 1
            emitted += 1
            assert target == ids[cursor - 40995]
            child = next(
                (
                    i
                    for i in range(index + 1, 8)
                    if (paths[i] >> 27) & 7 == index and tokens[i] == target
                ),
                None,
            )
            if child is None:
                break
            index = child
    assert all(
        r["emitted"] == emitted
        and r["inputs"] == len(entries)
        and r["groups"] == groups[r["cap"]]
        for r in results
    )
    return {
        "source": source,
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "results": results,
    }


def check_rounds(data, runs):
    src = runs[data["source"]]
    assert (
        src["test"] == "replay" and src["options"]["SEPPIA_TREE_DECISION"] == "device"
    )
    assert re.fullmatch("[0-9a-f]{64}", data["trace_sha256"])
    rows = data["results"]
    assert len(rows) == 6
    for mode in ("fixed", "while"):
        group = [r for r in rows if r["mode"] == mode]
        assert [r["cap"] for r in group] == [1, 2, 4]
        for r in group:
            assert 0 < r["inputs"] <= src["rows"][0]["rounds"]
            assert 0 < r["emitted"] < src["rows"][0]["tokens"]
            assert r["inputs"] <= r["groups"] * r["cap"] and r["groups"] <= r["inputs"]
            assert r["first_p95"] > 0 and r["us_per_step"] > 0
            if r["cap"] > 1:
                assert (
                    r["partial_reads"] > 0
                    and r["cancels"] == 40
                    and r["cancel_p95"] > 0
                )
    assert len({(r["inputs"], r["emitted"]) for r in rows}) == 1


def check_service(data, source):
    assert data["sha256"] == source["exe_sha256"]
    assert data["revision"] == source["revision"]
    assert data["options"] == {
        k: v for k, v in source["options"].items() if k.startswith("SEPPIA_TREE_")
    }
    device, total = data["decision_counts"]
    assert 0 < data["packet_counts"][0] <= device <= total
    if "ple" in source:
        assert data["ple"]["heads"] == source["ple"]["heads"]
        rows, checked, hits = data["ple_counts"]
        assert rows == checked > 0 and 0 <= hits <= rows
        assert data["head_counts"] == data["commit_counts"] == [device]
        assert "tree_ple_host" not in data["diagnostics"]
    ordinary = data["short"]
    long = data["control"]
    for count in (2, 4):
        short = []
        for group in data["queue"]:
            if group["clients"] != count:
                continue
            first, *other = group["requests"]
            assert len(other) == count - 1 and first["cached"] == 32790
            assert (
                first["hash"] == long["hash"] and other[0]["hash"] == ordinary["hash"]
            )
            short.extend(other)
        assert len(short) >= 2 and all(r["queued_ms"] >= 0 for r in short)
        p95 = quantiles([r["ttft"] * 1000 for r in short], n=20, method="inclusive")[-1]
        wait = quantiles([r["queued_ms"] for r in short], n=20, method="inclusive")[-1]
        print(
            f"{data['tag']}, {count} clients, {len(short)} short requests, "
            f"p95 TTFT {p95:.1f} ms, p95 queue {wait:.1f} ms"
        )
    assert [r["chunks"] for r in data["recovery"]] == [1, 4, 16]
    assert all(
        r["output_match"]
        and r["reused"] == 32790
        and 0 < r["probe_ttft_ms"] <= r["probe_done_ms"]
        for r in data["recovery"]
    )


def collect_fallback(tag):
    if not re.fullmatch("fork-[a-z0-9-]+", tag):
        raise ValueError(tag)
    folder = RUNTIME / "followup" / (tag + PROFILE)
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    run = json.loads((folder / "fork.json").read_bytes())
    (row,) = json.loads((folder / "natural.json").read_bytes())
    assert run["tag"] == tag and run["options"]["SEPPIA_TREE_PLE"] == "shadow"
    m = re.search(
        r"tree_ple_host\(x\d+: requested ([\d.]+) MiB exceeds available host RAM "
        r"([\d.]+) MiB \(headroom ([\d.]+) MiB\)",
        log,
    )
    assert m and "[tree-ple] registered=" not in log
    return {
        **run,
        **telemetry(log),
        "requested_mib": float(m[1]),
        "available_mib": float(m[2]),
        "reserve_mib": float(m[3]),
        "sha256": row["sha256"],
        "tokens": row["tokens"],
        "cached": row["cached"],
    }


def check_placement(runs, fallbacks):
    control = runs["fork-ple16ctrl1"]
    assert fallbacks
    for r in fallbacks:
        assert "tree_ple_host" in r["diagnostics"] and "ple_counts" not in r
        assert r["available_mib"] < r["requested_mib"] + r["reserve_mib"]
        assert r["options"]["SEPPIA_TREE_PLE"] == "shadow"
        for key in ("expert_slots", "ctx", "budget", "fixed", "policy"):
            assert r[key] == control[key]
        for key in ("sha256", "tokens", "cached"):
            assert r[key] == control["rows"][0][key]
    for x, y in (
        ("fork-live1", "fork-budget32"),
        ("fork-long1", "fork-budgetlong1"),
        ("fork-growth1", "fork-static1"),
        ("fork-live1", "fork-finallive1"),
        ("fork-live1", "fork-combolive1"),
    ):
        for a, b in zip(runs[x]["rows"], runs[y]["rows"], strict=True):
            for key in ("depth", "prompt", "cached", "tokens", "sha256"):
                assert a[key] == b[key]
    for x, y in (
        ("fork-stagectrl1", "fork-stagelive1"),
        ("fork-stagefixctrl1", "fork-stagefix1"),
        ("fork-tracestage0", "fork-tracestage1"),
    ):
        a, b = runs[x], runs[y]
        for key in ("revision", "exe_sha256", "expert_slots", "ctx", "fixed", "budget"):
            assert a[key] == b[key]
        assert a["options"]["SEPPIA_TREE_OVERLAP_STAGE"] == "0"
        assert b["options"] == dict(a["options"], SEPPIA_TREE_OVERLAP_STAGE="1")
        (left,), (right,) = a["rows"], b["rows"]
        fields = (
            ("ids_sha256", "text_sha256", "rounds")
            if a["test"] == "replay"
            else ("sha256",)
        )
        for key in (*fields, "prompt", "cached", "tokens"):
            assert left[key] == right[key]
        if a.get("trace"):
            continue
        for phase in ("prime", "prefill", "decode"):
            for key in ("hits", "misses", "payload"):
                assert left["memory"][phase][key] == right["memory"][phase][key]
    with (DOC / "fork-stage.csv").open(encoding="utf8") as f:
        before, after = csv.DictReader(f)
    for i, row in enumerate((before, after)):
        assert runs[row["tag"]]["options"]["SEPPIA_TREE_OVERLAP_STAGE"] == str(i)
        for key in ("fills", "gemms"):
            assert int(row[key]) == int(before[key]) > 0
        assert (
            0
            <= int(row["overlapping_fills"])
            <= int(row["auxiliary_fills"])
            <= int(row["fills"])
        )
        assert (
            0
            <= float(row["overlap_ms"])
            <= float(row["auxiliary_fill_ms"])
            <= float(row["fill_ms"])
        )
        assert float(row["overlap_ms"]) <= float(row["gemm_ms"])
    assert int(before["auxiliary_fills"]) == 0 and int(after["overlapping_fills"]) > 0


def check_upstream(runs):
    """Separate the unmodified build, the fork's off policy and tape-only builds."""
    stock = runs["fork-stock0"]
    full = runs["fork-finalfull1"]
    assert (
        stock["revision"] == STOCK
        and stock["digest"] == runs["fork-finaloff1"]["digest"]
    )
    assert full["digest"] == runs["fork-migrate-fulltree"]["digest"]

    def live(tags, reference, constrained=False):
        cases = []
        for tag in tags:
            run = runs["fork-" + tag]
            assert run["test"] == "live" and not run["trace"]
            assert run["ctx"] == 536576 and run["fixed"] == constrained
            assert run["policy"] == reference["policy"]
            assert run["vram"] == ("14848mb" if constrained else "auto")
            assert run["exe_sha256"] == reference["exe_sha256"]
            assert run["revision"] == reference["revision"]
            if constrained:
                assert run["expert_slots"] == [90, 256, 40]
            for row in run["rows"]:
                assert row["prime_cached"] == 0 and row["prime_s"] > 0
                assert row["prompt"] - row["cached"] == 8205
                assert row["tokens"] == (4053 if row["depth"] == 512 else 4096)
                cases.append(row)
        return cases

    up32 = live(["up32a", "up32b"], stock)
    ft32 = live(["full32a", "full32b"], full)
    (off,) = live(["off32a"], runs["fork-finaloff1"])
    assert all(row["sha256"] == off["sha256"] for row in up32)
    assert all(
        row["sha256"] == runs["fork-finallive1"]["rows"][0]["sha256"] for row in ft32
    )
    tip = runs["fork-tiphe"]
    assert tip["revision"] == UPSTREAM_MAIN
    assert tip["policy"] == "off" and tip["test"] == "he"
    grown_tags = ["tip32a", "tip32b", "tip32c"]
    capped_tags = ["tipcap32", "tipcap32b", "tipcap32c"]
    tip32 = live(grown_tags, tip)
    tip16 = live(capped_tags, tip, True)
    for tag in (*grown_tags, *capped_tags, "tipgrow", "tipcaplong", "tiphe", "tipheb"):
        run = runs["fork-" + tag]
        assert run["revision"] == tip["revision"]
        assert run["exe_sha256"] == tip["exe_sha256"]
        assert run["ple_io"] == "ram" and run["ple_uva"]
        assert run["ple_pinned_gib"] == 10.73
    repeat = runs["fork-tipheb"]
    assert repeat["test"] == "he" and repeat["policy"] == "off"
    assert repeat["digest"] == tip["digest"]
    print(
        f"Upstream {tip['revision'][:7]}, HumanEval {tip['rows'][0]['passed']}/164, "
        f"{tip['rows'][0]['tps']:.2f} and {repeat['rows'][0]['tps']:.2f} tok/s"
    )
    for gib, trials in ((32, tip32), (16, tip16)):
        assert len(trials) == 3 and all(r["depth"] == 32 for r in trials)
        ms = [1000 * r["ttft"] for r in trials]
        rates = [r["tps"] for r in trials]
        print(
            f"Upstream {tip['revision'][:7]}, {gib} GiB, 32K live, "
            f"{mean(ms):.1f} ms ({min(ms):.1f} to {max(ms):.1f}), "
            f"{mean(rates):.2f} tok/s ({min(rates):.2f} to {max(rates):.2f})"
        )
    keys = ("sha256", "rounds", "accepted", "tokens", "prompt", "cached")
    for row in tip32 + tip16:
        assert all(row[k] == tip32[0][k] for k in keys)
    for depth, a, b in zip(
        (64, 128, 256, 512),
        live(["tipgrow"], tip),
        live(["tipcaplong"], tip, True),
        strict=True,
    ):
        assert a["depth"] == b["depth"] == depth
        assert all(a[k] == b[k] for k in keys)
        print(
            f"Upstream {tip['revision'][:7]}, {depth}K live, "
            f"{a['tps']:.2f} and {b['tps']:.2f} tok/s"
        )
    for label, pair in (("v0.6.4", up32), ("FullTree", ft32)):
        print(
            f"{label}, 32K live, {1000 * mean(r['ttft'] for r in pair):.1f} ms, "
            f"{mean(r['tps'] for r in pair):.2f} tok/s"
        )
    grown = [up32[0], *live(["upgrow"], stock)]
    capped = live(["upcap32", "upcaplong"], stock, True)
    for depth, a, b in zip((32, 64, 128, 256, 512), grown, capped, strict=True):
        assert a["depth"] == b["depth"] == depth
        assert a["sha256"] == b["sha256"]
    for tag, cap, count in (("replay", False, 2), ("capreplay", True, 1)):
        rates = []
        for worker, ref in (("up", stock), ("full", full)):
            run = runs[f"fork-{worker}{tag}"]
            assert run["test"] == "replay" and len(run["rows"]) == count
            assert run["revision"] == ref["revision"] and run["policy"] == ref["policy"]
            assert run["exe_sha256"] != ref["exe_sha256"]
            assert run["ctx"] == 536576 and run["fixed"] == cap
            assert run["vram"] == ("14848mb" if cap else "auto")
            if cap:
                assert run["expert_slots"] == [90, 256, 40]
            assert all(row["source"] == "path" for row in run["rows"])
            rates.append(mean(row["tps"] for row in run["rows"]))
        print(
            f"{16 if cap else 32} GiB replay, upstream {rates[0]:.2f}, "
            f"FullTree {rates[1]:.2f} tok/s, {rates[1] / rates[0] - 1:+.1%}"
        )


def check_workers(data):
    assert data["peers"] == [0, 0]
    assert (
        data["shard_sha256"]
        == "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"
    )
    assert [r["tokens"] for r in data["results"]] == [1, 8]
    for result in data["results"]:
        rows = result["cases"]

        def output(name, rows=rows):
            return rows[name]["vs_dequantized"]["sha256"]

        for row in rows.values():
            assert 0 < row["latency"]["median_us"] <= row["latency"]["p95_us"]
            assert row["vs_dequantized"]["relative_l2"] < 0.08
            if "partition" in row:
                assert [
                    i for _, start, stop in row["partition"] for i in range(start, stop)
                ] == list(range(8))
        assert output("two-local") == output("contiguous-split")
        assert output("triple") == output("triple-serial")
        for n in (1, 4):
            assert output("resident") == output(f"3060-{n}") == output(f"refill-{n}")
            assert rows[f"refill-{n}"]["cold_bytes"] == 1703936 * n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", default="fork-controltape1", help="Exported replay tag"
    )
    parser.add_argument(
        "--rounds", type=Path, help="Console log from test_qwen4_rounds"
    )
    parser.add_argument(
        "--trace", type=Path, default=RUNTIME / "prefill/replay/narrow.txt"
    )
    parser.add_argument(
        "--fallbacks",
        nargs="+",
        metavar="TAG",
        help="Export failed Engram registrations",
    )
    args = parser.parse_args()
    runs = {r["tag"]: r for r in json.loads(OUTPUT.read_bytes())}
    if args.rounds:
        data = collect_rounds(args.rounds, args.trace, args.source)
        check_rounds(data, runs)
        save("fork-rounds.json", data)
    check_rounds(json.loads((DOC / "fork-rounds.json").read_bytes()), runs)
    if args.fallbacks:
        fallbacks = [collect_fallback(t) for t in args.fallbacks]
        check_placement(runs, fallbacks)
        save("fork-ple-fallbacks.json", fallbacks)
    check_placement(runs, json.loads((DOC / "fork-ple-fallbacks.json").read_bytes()))
    check_upstream(runs)
    service = json.loads((DOC / "fork-service.json").read_bytes())
    combined = json.loads((DOC / "fork-service-combined.json").read_bytes())
    check_service(service, runs["fork-pathlive1"])
    check_service(combined, runs["fork-combolive1"])
    for k in ("control", "short"):
        assert service[k]["hash"] == combined[k]["hash"]
    check_workers(json.loads((DOC / "fork-workers.json").read_bytes()))
    with (DOC / "fork-resources.csv").open(encoding="utf8") as f:
        stats = list(csv.DictReader(f))
    assert stats and all(
        not int(r[k]) for r in stats for k in ("local", "stack", "spill_instructions")
    )
    print(
        "Verified bounded graphs, service, placement, workers and",
        len(stats),
        "kernel variants.",
    )


if __name__ == "__main__":
    main()
