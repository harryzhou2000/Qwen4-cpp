"""Compare branch commits with independently evaluated, left-packed ancestors."""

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
    marker = "#include <cstring>"
    edit(SPEC, marker, "#include <cstdio>\n#include <cuda_fp16.h>\n" + marker)
    marker = "    drafter.set_sampling("
    edit(
        SPEC,
        marker,
        """    int tested = 0;
    const auto bytes = state_->gdn_arena.capacity_bytes() +
        state_->ple_state_arena.capacity_bytes() + state_->qsa_tail_arena.capacity_bytes();
    std::vector<std::byte> saved(bytes);
    struct Sample {
        std::vector<std::byte> state, logits, taps, kv, pool;
    };
    Sample samples[2];
    for (auto& sample : samples) {
        sample.state.resize(bytes);
        sample.logits.resize(model_.vocab_size * sizeof(float));
        sample.taps.resize(8 * commit.tap_bytes);
        sample.kv.resize(state_->num_full * 16 * commit.kv_bytes);
        sample.pool.resize(state_->num_full * 256);
    }
"""
        + marker,
    )
    marker = "            set_tree_inputs({batch_tokens.data(),"
    source = Path(__file__).with_name("check_seppia_tree.cpp").read_text()
    edit(SPEC, marker, indent(source, " " * 12) + "\n" + marker)


def check(tag, export, ordered, path_order=False):
    worker = "pathcheck" if path_order else "orderedcheck" if ordered else "treecheck"
    config = SimpleNamespace(root=WORK, tag=tag, ctx=CTX, stage="main")
    log = WORK / (tag + "_" + PROFILE) / "server.log"

    def configure(cmd, out):
        setup("tree-int8")(cmd, out)
        cmd[0] = str(SRC / (worker + ".exe"))
        (out / "worker.txt").write_text(Path(cmd[0]).name, encoding="ascii")

    if not export:
        if log.exists():
            raise ValueError("Use a fresh --tag for each differential run")
        data = inputs()

        def request(base, model, out):
            for i in range(2):
                messages = [{"role": "user", "content": data["swe"][: 550 + i * 31]}]
                print(stream(base, model, messages, 64, False))
            prefix = [{"role": "user", "content": data["32"]}]
            for i in range(2):
                prime = stream(base, model, prefix, 1, True)
                assert prime["prompt"] == 32790
                messages = prefix + [
                    {"role": "assistant", "content": "OK"},
                    {"role": "user", "content": data["swe"] + "\n" * i},
                ]
                r = stream(base, model, messages, 64, True)
                assert r["cached"] >= 32790
                print(r)

        run(config, PROFILE, data, callback=request, configure=configure)
    fields = (
        "position",
        "node",
        "kept",
        "blocks",
        "rounded",
        "state",
        "logits",
        "taps",
        "kv",
        "pool",
    )
    rows = [
        dict(zip(fields, map(int, line.split(",")), strict=True))
        for line in re.findall(r"\[path\] ([0-9,]+)", log.read_text(errors="replace"))
    ]
    assert rows
    for sparse in (False, True):
        selected = [r for r in rows if (r["position"] > 2048) == sparse]
        print(
            "sparse",
            sparse,
            len(selected),
            {k: sum(r[k] for r in selected) for k in fields[5:]},
        )
        assert {(r["position"] % 4, r["node"]) for r in selected} == {
            (off, node) for off in range(4) for node in range(8)
        }
    mismatches = sum(any(r[k] for k in fields[5:]) for r in rows)
    print("Differing retained paths", mismatches, "of", len(rows))
    if ordered or path_order:
        assert log.with_name("worker.txt").read_text() == worker + ".exe"
        assert mismatches == 0
    suffix = "-linear" if path_order else "-ordered" if ordered else ""
    write(f"tree-paths{suffix}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--ordered", action="store_true")
    mode.add_argument("--path-order", action="store_true")
    p.add_argument("--export-only", action="store_true")
    opts = p.parse_args()
    check(
        opts.tag
        or (
            "pathcheck"
            if opts.path_order
            else "orderedcheck"
            if opts.ordered
            else "treecheck"
        ),
        opts.export_only,
        opts.ordered,
        opts.path_order,
    )
