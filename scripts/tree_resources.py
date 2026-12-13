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


def audit_tree(ordered=False, *, path_order=False, hybrid=False, fork_build=None):
    rows = []
    objects = OBJECTS if not ordered else {"down": ("moe_down_q4k_bf16_mma_kernel",)}
    root = SRC
    if hybrid:
        root = SRC.parent / "hybrid-build"
        objects = {
            "qwen4_kernels": ("save_delta_kernel", "restore_history_kernel"),
            "dflash2_kernels": ("selector_walk_kernel",),
            "gemv": (
                "hybrid_q6_head_kernel",
                "quantize_x_q8_1_flat_kernelILi(?:16|32|64)ELb0E",
            ),
        }
    if fork_build:
        objects = {
            **OBJECTS,
            "conv1d": (*OBJECTS["conv1d"], "branch_conv_kernel"),
            "recurrent": (*OBJECTS["recurrent"], "branch_eight_kernel"),
            "qsa_indexer": (*OBJECTS["qsa_indexer"], "branch_index_kernel"),
            "down": ("moe_down_q4k_bf16_mma_kernel",),
            "qwen4_kernels": (
                *OBJECTS["qwen4_kernels"],
                "rollback_recurrent_batched_kernel",
                "save_delta_kernel",
                "restore_history_kernel",
                "pack_hc_down",
                "panel_silu_kernel",
            ),
            "gemv": ("hybrid_q6_head_kernel", "TreeMaxEpi", "tree_max_final_kernel"),
            "gdn_panel": ("pack_gdn_panel", "gdn_project_kernel"),
            "tree_decision": ("decide_tree_kernel",),
            "tree_ple": ("gather_tree_ple_kernel",),
            "qwen4_rounds": ("step_kernel",),
            "dflash2_kernels": (
                "selector_walk_kernel",
                "select_width_kernel",
                "fused_kv_norm_rope_store_kernel",
            ),
        }
    for obj, keys in objects.items():
        (path,) = ((fork_build or root / "build") / "CMakeFiles").rglob(
            ("moe/" if ordered else "") + obj + ".cu.obj"
        )

        def dump(*args, path=path):
            return subprocess.check_output(["cuobjdump", *args, path], text=True)

        stats = dump("--dump-resource-usage")
        filters = []
        if obj == "gemv":
            symbols = re.findall(r"Function (\S+):\s*\n\s*REG:", stats)
            names = [s for s in symbols if any(re.search(k, s) for k in keys)]
            assert len(names) == (4 if fork_build else 5)
            filters = ["--function", ",".join(names)]
        asm = dump("--dump-sass", *filters).split("Function : ")[1:]
        for key in keys:
            resources = re.findall(r"Function [^\n]*" + key + r".*\n\s*(REG:.*)", stats)
            kernels = [s for s in asm if re.search(key, s.splitlines()[0])]
            if not resources or len(resources) != len(kernels):
                raise RuntimeError((key, len(resources), len(kernels)))
            for i, (r, sass) in enumerate(zip(resources, kernels, strict=True)):
                fields = dict(re.findall(r"(\w+):(\d+)", r))
                row = {
                    "kernel": key.split("ILi")[0],
                    "variant": i,
                    "reg": int(fields["REG"]),
                    "stack": int(fields["STACK"]),
                    "local": int(fields["LOCAL"]),
                    "shared": int(fields["SHARED"]),
                    "spill_instructions": len(re.findall(r"\b(?:LDL|STL)\b", sass)),
                }
                if hybrid:
                    row["imma_16832_s8"] = sass.count("IMMA.16832.S8.S8")
                    row["async_copy"] = sass.count("LDGSTS.")
                    if key == "hybrid_q6_head_kernel":
                        assert row["imma_16832_s8"] and row["async_copy"]
                rows.append(row)
                print(row, flush=True)
    assert not any(r["stack"] or r["local"] or r["spill_instructions"] for r in rows)
    with (
        Path(__file__).resolve().parents[1]
        / "docs/benchmarks/coding"
        / (
            "fork-resources.csv"
            if fork_build
            else "hybrid-resources.csv"
            if hybrid
            else "tree-path-resources.csv"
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
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument("--fork-build", type=Path)
    args = parser.parse_args()
    if args.fork_build and args.hybrid:
        parser.error("Choose one build")
    audit_tree(hybrid=args.hybrid, fork_build=args.fork_build)
