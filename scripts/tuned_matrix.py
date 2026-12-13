"""Repeat the existing 15-request coding matrix with the selected worker."""

import argparse
from types import SimpleNamespace

from coding_bench import cases, inputs, run
from coding_export import read
from prefill_bench import COMBINED, CTX, WORK, setup
from profile_32k_export import write

SELECTED = "256-0-0-2048-1"
WIDE = "256-5-0-2048-1"
PROFILE = "qwen4_fast-dflash2-7"
HYBRID = {
    "wide": WIDE,
    "mixed": WIDE + "-3-fp8",
    "ldsm": WIDE + "-ldsm",
    "mixed-ldsm": COMBINED[0],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--hybrid", choices=HYBRID)
    opts = parser.parse_args()
    if opts.hybrid and opts.wide:
        parser.error("Choose either --hybrid BUILD or --wide")
    case = WIDE if opts.wide else SELECTED
    name = "wide" if opts.wide else "tuned"
    profile = PROFILE
    if opts.hybrid:
        name = "hybrid-" + opts.hybrid
        case = HYBRID[opts.hybrid]
        profile = "qwen4_fast-hybrid-7"
    cfg = SimpleNamespace(
        root=WORK,
        tag="coding" if name == "tuned" else name,
        hash_output=bool(opts.hybrid),
        ctx=CTX,
        stage="main",
        depths=None,
        repeat=1,
    )
    folder = WORK / f"{cfg.tag}_{profile}"
    if not opts.export_only:
        WORK.mkdir(exist_ok=True)
        if (folder / "rows.jsonl").exists():
            raise FileExistsError(
                "Use --export-only or archive the previous matrix first"
            )
        run(cfg, profile, inputs(), configure=setup(case, launcher=bool(opts.hybrid)))
    data = list(read(folder))
    log = (folder / "server.log").read_text(errors="replace")
    for marker in (
        f"Prefill settings: rows=2048 queries=256 moe={5 if opts.wide or opts.hybrid else 0}",
        "10240/10240",
        "INT8 KV",
        "Lattice-DDTree ON",
        "Decode controls: 0",
        "Packed KV conversion: 1",
        f"BF16 prefill: {3 if case.endswith('-fp8') else 0}",
        "[token-cache] enabled=True",
    ):
        assert marker in log, marker
    if opts.hybrid:
        assert "Mode: hybrid" in log and "replay.exe" not in log
        assert ("Resident E4M3 projections:" in log) == case.endswith("-fp8")
        assert ("attention1.exe" in log) == (opts.hybrid == "ldsm")
        assert ("mixed.exe" in log) == (opts.hybrid == "mixed-ldsm")
        assert "dflash2_q4.q4iq" in log
    assert len(data) == 15
    for row, (task, k, trial, limit) in zip(data, cases(cfg), strict=True):
        assert (row["task"], row["k"], row["trial"], row["limit"]) == (
            task,
            k,
            trial,
            limit,
        )
        assert row["cached"] == k * 1024
        assert row["finish"] in ("stop", "length") and 0 < row["tokens"] <= limit
        if k:
            assert row["fresh"] == 8227
            assert f"[token-cache] reused={k * 1024 + 5} total={row['prompt']} " in log
        row["variant"] = case
    write(f"{name}-matrix.csv", data)


if __name__ == "__main__":
    main()
