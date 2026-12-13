"""Reject stack frames, local allocations and SASS spills in modified CUDA kernels."""

import csv
import re
import subprocess
from pathlib import Path

from build_seppia_controls import SRC

OBJECTS = {
    "conv1d": ("conv1d_decode_kernel",),
    "recurrent": ("recurrent_step_norm_gated_128_q8_kernel",),
    "qsa_indexer": (
        "gqa_pack_and_index_append_kernel",
        "qsa_score_blocks_kernel",
        "qsa_select_topk_fused_kernel",
    ),
    "gqa_decode": ("gqa_decode_tc_split_kernel",),
    "qwen4_kernels": (
        "commit_tree_kernel",
        "ple_dilated_conv_k4d3_kernel",
        "qsa_qkv_prep_bf16_kernel",
        "qsa_idx_prep_bf16_kernel",
    ),
    "dflash2_kernels": ("selector_walk_kernel",),
}


def audit_tree(ordered=False, *, path_order=False):
    rows = []
    objects = OBJECTS if not ordered else {"down": ("moe_down_q4k_bf16_mma_kernel",)}
    for obj, keys in objects.items():
        (path,) = (SRC / "build/CMakeFiles").rglob(
            ("moe/" if ordered else "") + obj + ".cu.obj"
        )

        def dump(arg, path=path):
            return subprocess.check_output(["cuobjdump", arg, path], text=True)

        stats = dump("--dump-resource-usage")
        asm = dump("--dump-sass").split("Function : ")[1:]
        for key in keys:
            resources = re.findall(r"Function [^\n]*" + key + r".*\n\s*(REG:.*)", stats)
            kernels = [s for s in asm if key in s.splitlines()[0]]
            if not resources or len(resources) != len(kernels):
                raise RuntimeError((key, len(resources), len(kernels)))
            for i, (r, sass) in enumerate(zip(resources, kernels, strict=True)):
                fields = dict(re.findall(r"(\w+):(\d+)", r))
                row = {
                    "kernel": key,
                    "variant": i,
                    "reg": int(fields["REG"]),
                    "stack": int(fields["STACK"]),
                    "local": int(fields["LOCAL"]),
                    "shared": int(fields["SHARED"]),
                    "spill_instructions": len(re.findall(r"\b(?:LDL|STL)\b", sass)),
                }
                rows.append(row)
                print(row, flush=True)
    assert not any(r["stack"] or r["local"] or r["spill_instructions"] for r in rows)
    with (
        Path(__file__).resolve().parents[1]
        / "docs/benchmarks/coding"
        / (
            "tree-path-resources.csv"
            if path_order
            else "tree-ordered-resources.csv"
            if ordered
            else "tree-resources.csv"
        )
    ).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    audit_tree()
