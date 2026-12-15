"""Check the RAM-only miss diagnostic and the opt-in slot allocation experiment."""

import argparse
import csv
import io
import json
import math
import statistics
import subprocess
import tempfile
from pathlib import Path

from fork_bursts import (
    DEPTH,
    MANIFEST,
    PROMPT,
    config,
    host_evictions,
    rounded,
    slot_minimum,
    summarize,
    tables,
)
from fork_draft_profile import write
from fork_results import DOC, HC_REDUCTION, UPSTREAM_NATIVE
from prefix_storage import MIB, STATE, rows

PILOT = DOC / "fork-4080-parking-miss.json"
PROBE = DOC / "fork-4080-slot-orders.csv"
STUDY = DOC / "fork-4080-slots.csv"
PRIME = rows(DEPTH + 18) + STATE
EXTENSION = rows(PROMPT - 4) + STATE
HOST = "7168mb"
COUNT = math.factorial(8)


def collect_miss(folder):
    raw = json.loads((folder / "clients.json").read_bytes())
    assert raw["host"] == HOST and not raw["disk"] and not raw["budget"]
    assert raw["revision"] == UPSTREAM_NATIVE and not raw["hybrid"]
    assert raw["options"] == {"SEPPIA_PLE_PREFAULT": "1", "SEPPIA_KV_HOST_BUDGET": HOST}
    assert all(raw[k] == v for k, v in summarize(raw["rows"]).items())
    keys = [
        "order",
        "client",
        "start_s",
        "elapsed",
        "ttft",
        "queued_s",
        "tps",
        "cached",
        "reuse",
        "prompt",
        "tokens",
        "prefix_sha256",
        "fresh_sha256",
        "text_sha256",
        "sampling",
        "duplicate_windows",
    ]
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    report = {
        "revision": raw["revision"],
        "binary_sha256": raw["binary_sha256"],
        "host": raw["host"],
        "disk": raw["disk"],
        "peak_mib": raw["peak_mib"],
        "host_evictions": host_evictions(log),
        "rows": [{k: row[k] for k in keys} for row in raw["rows"]],
        **summarize(raw["rows"]),
    }
    PILOT.write_text(
        json.dumps(report, indent=2) + "\n", encoding="ascii", newline="\n"
    )


def check_orders(trials):
    miss = json.loads(PILOT.read_bytes())
    control = trials["multi-mr-stock-b1-n8"]
    assert miss["revision"] == control["revision"] == UPSTREAM_NATIVE
    assert (
        miss["host"] == control["host"] == HOST and not miss["disk"] and control["disk"]
    )
    assert miss["binary_sha256"] == control["binary_sha256"]
    assert all(miss[k] == v for k, v in summarize(miss["rows"]).items())
    assert [r["client"] for r in miss["rows"]] == [5, 6, 3, 1, 0, 4, 7, 2]
    refs = {r["client"]: r for r in control["rows"]}
    for i, row in enumerate(miss["rows"], 1):
        assert row["order"] == i and row["prompt"] == PROMPT
        assert (row["cached"], row["reuse"]) in ((0, "none"), (DEPTH + 18, "parked"))
        for key in ("prefix_sha256", "fresh_sha256", "sampling", "tokens"):
            assert row[key] == refs[row["client"]][key]
    mask = "".join(str(int(bool(r["cached"]))) for r in miss["rows"])
    assert (PRIME, EXTENSION) == (769_908_992, 856_553_472)
    with PROBE.open(encoding="ascii") as f:
        records = list(csv.DictReader(f))
    minima = (0, 768, 800, 816, 817, 832, 896, 897)
    for minimum, record in zip(minima, records, strict=True):
        assert int(record["min_slot_mib"]) == minimum
        width = max(PRIME, minimum * MIB)
        slots = min(8, 7168 * MIB // width)
        assert int(record["primed"]) == slots
        assert int(record["used_bytes"]) == slots * width
        counts = [int(record[f"orders_with_{i}_hits"]) for i in range(9)]
        assert sum(counts) == COUNT and min(counts) >= 0
        assert counts[record["pilot_hits"].count("1")] > 0
        if minimum == 0:
            assert record["pilot_hits"] == mask == "11110100"
            assert int(record["pilot_evictions"]) == miss["host_evictions"] == 4
        if EXTENSION <= width <= 896 * MIB:
            assert counts[8] == COUNT and int(record["all_evictions"]) == 0
        elif slots < 8:
            assert counts[8] == 0


def measurements(trials):
    reference_run = trials["multi-cr-fast-b1-n8"]
    reference = {r["client"]: r for r in reference_run["rows"]}
    reports, _ = tables(list(trials.values()))
    reports = {r["tag"]: r for r in reports}
    for tag, spill in (
        ("multi-cr-fast-b1-n8", True),
        ("multi-slot-cr-fast-b1-n8", False),
    ):
        run = trials[tag]
        report = reports[tag]
        assert config(run).revision == HC_REDUCTION
        assert config(run) == config(reference_run)
        assert run["binary_sha256"] == reference_run["binary_sha256"]
        assert run["host"] == ("off" if spill else HOST) and run["disk"] == spill
        assert slot_minimum(run) == (0 if spill else 832)
        assert run["hits"] == run["clients"] == 8 and report["he_gate"]
        if not spill:
            assert run["host_evictions"] == 0
        same = 0
        for row in run["rows"]:
            ref = reference[row["client"]]
            for k in (
                "prefix_sha256",
                "fresh_sha256",
                "cached",
                "prompt",
                "sampling",
            ):
                assert row[k] == ref[k]
            same += (
                all(row[k] == ref[k] for k in ("text_sha256", "tokens", "finish"))
                and row["timings"]["spec_rounds"] == ref["timings"]["spec_rounds"]
                and row["timings"]["draft_n_accepted"]
                == ref["timings"]["draft_n_accepted"]
            )
        yield rounded(
            {
                "tag": tag,
                "disk": run["disk"],
                "min_slot_mib": slot_minimum(run),
                "host_evictions": run["host_evictions"],
                "hits": run["hits"],
                "matched_reference": same,
                "service_tps": run["service_tps"],
                "median_decode_tps": run["median_decode_tps"],
                "median_client_tps": run["median_client_tps"],
                "median_queue_s": run["median_queued_s"],
                "median_ttft_s": run["median_ttft_s"],
                "median_prefill_s": statistics.median(
                    r["timings"]["prompt_ms"] / 1000 for r in run["rows"]
                ),
                "total_prefill_s": report["server_prefill_s"],
                "last_ttft_s": run["last_ttft_s"],
                "wall_s": run["wall_s"],
                "repeated": run["repeated"],
            }
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--miss", type=Path, help="Private directory of the initial RAM-only miss"
    )
    parser.add_argument(
        "--probe", type=Path, help="Run the compiled production Slab probe"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--orders-only", action="store_true")
    args = parser.parse_args()
    if args.check and args.miss:
        parser.error("Collect the pilot before checking")
    if args.miss:
        collect_miss(args.miss)
    if args.probe:
        cmd = [str(args.probe.resolve(strict=True)), str(PRIME), str(EXTENSION)]
        raw = subprocess.check_output(cmd, text=True)
        if args.check:
            assert raw == PROBE.read_text(encoding="ascii")
        else:
            write(PROBE, list(csv.DictReader(io.StringIO(raw))))
    trials = {t["tag"]: t for t in json.loads(MANIFEST.read_bytes())}
    check_orders(trials)
    print(
        f"Checked {COUNT:,} RAM-only orders per slot setting and the miss diagnostic."
    )
    if not args.orders_only and (
        "multi-slot-cr-fast-b1-n8" in trials or STUDY.exists()
    ):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / STUDY.name
            write(dest, list(measurements(trials)))
            if args.check:
                assert dest.read_bytes() == STUDY.read_bytes()
            else:
                STUDY.write_bytes(dest.read_bytes())
        print("Verified two eight-client parking policies on one binary.")


if __name__ == "__main__":
    main()
