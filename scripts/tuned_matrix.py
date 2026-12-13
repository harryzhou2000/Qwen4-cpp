"""Repeat the existing 15-request coding matrix with the selected worker."""

import argparse
from types import SimpleNamespace

from coding_bench import cases, inputs, run
from coding_export import read
from prefill_bench import CTX, WORK, setup
from profile_32k_export import write

SELECTED = "256-0-0-2048-1"
WIDE = "256-5-0-2048-1"
PROFILE = "qwen4_fast-dflash2-7"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--wide", action="store_true")
    opts = parser.parse_args()
    case = WIDE if opts.wide else SELECTED
    name = "wide" if opts.wide else "tuned"
    cfg = SimpleNamespace(
        root=WORK,
        tag="wide" if opts.wide else "coding",
        ctx=CTX,
        stage="main",
        depths=None,
        repeat=1,
    )
    folder = WORK / f"{cfg.tag}_{PROFILE}"
    if not opts.export_only:
        WORK.mkdir(exist_ok=True)
        if (folder / "rows.jsonl").exists():
            raise FileExistsError(
                "Use --export-only or archive the previous matrix first"
            )
        run(cfg, PROFILE, inputs(), configure=setup(case))
    data = list(read(folder))
    log = (folder / "server.log").read_text(errors="replace")
    for marker in (
        f"Prefill settings: rows=2048 queries=256 moe={5 if opts.wide else 0}",
        "10240/10240",
        "INT8 KV",
        "Lattice-DDTree ON",
        "Decode controls: 0",
        "Packed KV conversion: 1",
        "BF16 prefill: 0",
        "[token-cache] enabled=True",
    ):
        assert marker in log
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
