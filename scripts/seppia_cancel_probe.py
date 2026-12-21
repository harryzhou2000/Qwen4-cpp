"""Test three immediate next requests after the same public code interruption."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from semantic_live import run_server
from seppia_branch_trace import TRACE


def cases(payload):
    """Give each seed, interruption and follow-up its own isolated conversation."""
    if hashlib.sha256(payload).hexdigest() != TRACE:
        raise ValueError(
            "Provide the exact public trajectory from seppia_branch_trace.py"
        )
    steps = {row[0]: row for row in json.loads(payload)}
    for namespace, (name, turn) in enumerate(
        (("retry", "retry_A"), ("edit", "branch_B"), ("back", "seed")), start=1
    ):
        for label, key in (
            ("seed", "seed"),
            ("interrupt", "interrupt_A"),
            ("next", turn),
        ):
            _, tokens, end, cancel, _ = steps[key]
            yield f"{name}_{label}", tokens, end, cancel, namespace
    # Use the same final tenant isolation control as the long replay.
    yield (*steps["other_tenant"][:-1], 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--slots", type=int, choices=[4])
    parser.set_defaults(
        min_commit_mib=0,
        budget_mib=8192,
        max_batch=1,
        prefill_chunk=2048,
        bf16_dense=True,
        kv="fp8",
        timed_replays=2,
        spill_mode="gpu",
        cache_isolation="tenant",
        replay_boundary=None,
        packed_smoke=False,
    )
    args = parser.parse_args()
    trace = list(cases(sys.stdin.buffer.read().strip()))
    result = run_server(args, trace, {})
    for replay in result["replays"]:
        for offset in (0, 3, 6):
            if (
                replay[offset]["reused"]
                or replay[offset + 1].get("disconnected_after_events") != 7
            ):
                raise RuntimeError("A control was warm or the interruption failed")
    result["trace_sha256"] = TRACE
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
