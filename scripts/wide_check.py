"""Differential test of selective wide repair against full and clipped GDN passes."""

import argparse
import re
from pathlib import Path
from textwrap import indent
from types import SimpleNamespace

from build_seppia_controls import SRC, edit
from build_seppia_decode import SPEC
from coding_bench import inputs, run, stream
from prefill_bench import CTX, WORK
from profile_32k_export import write
from seppia_decode import PROFILE, setup


def instrument():
    marker = "    drafter.set_sampling("
    edit(SPEC, marker, "    int tested = 0;\n" + marker)
    marker = "        const int rem_ctx = state_->max_ctx - pos;"
    source = Path(__file__).with_name("check_wide.cpp").read_text()
    edit(SPEC, marker, indent(source, " " * 8) + "\n" + marker)


def check(tag, export):
    config = SimpleNamespace(root=WORK, tag=tag, ctx=CTX, stage="main")
    log = WORK / (tag + "_" + PROFILE) / "server.log"

    def configure(cmd, out):
        setup("repair-int8")(cmd, out)
        cmd[0] = str(SRC / "widecheck.exe")
        (out / "worker.txt").write_text(Path(cmd[0]).name, encoding="ascii")

    if not export:
        data = inputs()

        def request(base, model, out):
            for i in range(2):
                messages = [{"role": "user", "content": data["swe"][: 550 + i * 31]}]
                print(stream(base, model, messages, 64, False), flush=True)
            prefix = [{"role": "user", "content": data["32"]}]
            for i in range(2):
                prime = stream(base, model, prefix, 1, True)
                assert prime["prompt"] == 32790
                r = stream(
                    base,
                    model,
                    prefix
                    + [
                        {"role": "assistant", "content": "OK"},
                        {"role": "user", "content": data["swe"] + "\n" * i},
                    ],
                    64,
                    True,
                )
                assert r["cached"] >= 32790
                print(r, flush=True)

        run(config, PROFILE, data, callback=request, configure=configure)
    assert log.with_name("worker.txt").read_text() == "widecheck.exe"
    fields = ("position", "width", "keep", "gdn", "ple", "tail_layers")
    rows = [
        dict(zip(fields, map(int, s.split(",")), strict=True))
        for s in re.findall(
            r"\[wide-check\] ([0-9,]+)", log.read_text(errors="replace")
        )
    ]
    print(len(rows), {k: sum(r[k] for r in rows) for k in fields[3:]})
    validate(rows)
    write("hybrid-state.csv", rows)


def validate(rows):
    assert not any(r[k] for r in rows for k in ("gdn", "ple", "tail_layers"))
    assert {
        (r["position"] > 2048, r["position"] % 4, r["width"], r["keep"]) for r in rows
    } == {
        (sparse, alignment, width, keep)
        for sparse in (False, True)
        for alignment in range(4)
        for width in (16, 32, 64)
        for keep in (1, 3, 4, 7, 8, 9, 15, 16, 31, 32, 33, width - 1, width)
        if keep <= width
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="widecheck")
    p.add_argument("--export-only", action="store_true")
    opts = p.parse_args()
    check(opts.tag, opts.export_only)
