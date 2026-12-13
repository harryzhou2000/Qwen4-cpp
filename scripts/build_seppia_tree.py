"""Build a seven-node best-first DFlash2 selector in the pinned Seppia tree."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import indent

from build_qsa_tail import FILES, INIT, INTERNAL, audit, fork_shared, pristine, tail
from build_replay import WORK, compile_replay
from build_seppia_controls import SRC, compile_variant, edit
from build_seppia_decode import (
    DRAFT,
    HEADER,
    L0,
    SPEC,
    WALK,
    audit_selector,
    curve,
    tests,
)
from seppia_tree_verify import TOUCHED, verify
from tree_order import DOWN, slot_order
from tree_path_order import MOE_HEADER, path_order

SHARED = "include/seppia/draft.h"
TREE_FILES = tuple(dict.fromkeys((*FILES, SHARED, *TOUCHED, DOWN, MOE_HEADER)))


def between(path, start, end, new):
    src = (SRC / path).read_text(encoding="utf8")
    i = src.index(start)
    edit(path, src[i : src.index(end, i)], new)


def selector(policy):
    assert policy in (1, 2)
    edit(
        SHARED,
        "bool embed_on_host = false;",
        "bool embed_on_host = false;\n    int tree_policy = 0;",
    )
    edit(
        INIT,
        "draft::SharedWeights sw{};",
        f"draft::SharedWeights sw{{}};\n    sw.tree_policy = {policy};",
    )
    edit(
        DRAFT,
        "    float c0_ratio = 0.0f;",
        "    float c0_ratio = 0.0f;\n    int tree_policy = 0;",
    )
    edit(
        DRAFT,
        "    dv.c0_ratio = c0_ratio_;",
        "    dv.c0_ratio = c0_ratio_;\n    dv.tree_policy = shared_.tree_policy;",
    )
    edit(
        DRAFT,
        "v.step_cost_ratio, v.c0_ratio);",
        "v.step_cost_ratio, v.c0_ratio, v.tree_policy);",
    )
    edit(
        HEADER,
        "float c0_ratio = 0.0f);",
        "float c0_ratio = 0.0f, int tree_policy = 0);",
    )
    edit(WALK, "float c0_ratio) {", "float c0_ratio, int tree_policy) {", 2)
    edit(
        WALK,
        "sparse_probs_out, step_cost_ratio, c0_ratio);",
        "sparse_probs_out, step_cost_ratio, c0_ratio, tree_policy);",
    )
    edit(
        WALK,
        "    __shared__ int32_t sm_pred_tok;",
        """    __shared__ int32_t sm_pred_tok;
    __shared__ int sm_depth[8];
    __shared__ float sm_mass[8];
    __shared__ float sm_frontier[7][32];
    const bool tree_mode = tree_policy != 0 && slots == 7 &&
        (temp_dev ? __ldg(temp_dev) : temp_scalar) <= 0.0f;""",
    )
    edit(
        WALK,
        "        sm_pred_tok = anchor_dev",
        """        sm_depth[0] = 0;
        sm_mass[0] = 1.0f;
        sm_pred_tok = anchor_dev""",
    )
    edit(
        WALK,
        """    for (int slot = 0; slot < slots; ++slot) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;""",
        """    for (int it = 0; it < slots; ++it) {
        __syncthreads();
        const int slot = tree_mode ? sm_depth[it] : it;
        const int32_t pred_tok = sm_pred_tok;""",
    )
    marker = "            if (stochastic) {\n                const int top_k_req"
    cuda = Path(__file__).with_name("seppia_tree.cuh").read_text().strip()
    edit(WALK, marker, indent(cuda, " " * 12) + "\n                const int top_k_req")
    marker = "    drafter.set_sampling("
    edit(
        SPEC,
        marker,
        """    SEPPIA_CHECK(drafter.kind() == draft::Kind::dflash2 && drafter.max_tokens() == 7 &&
                 sampler.params.temperature <= 0.0f && !modifier.has_penalties() &&
                 !constraint && need_dflash_taps && !wants_raw_hc_ && model_.vocab_size < (1 << 24),
                 "Tree build requires plain greedy Qwen4 DFlash2 with seven slots");
"""
        + marker,
    )
    # Verify the tree CPU-side. No packed IDs may reach a target kernel.
    marker = "            if (constraint != nullptr && k_draft > 0) {"
    edit(
        SPEC,
        marker,
        """            int parent[8]{};
            bool branched = false;
            for (int i = 1; i <= k_draft; ++i) {
                auto& token = state_->host_draft_tokens_pinned[i - 1];
                parent[i] = (token >> 24) - 16;
                token &= 0xffffff;
                SEPPIA_CHECK(parent[i] >= 0 && parent[i] < i && token < model_.vocab_size,
                             "Invalid DFlash2 tree proposal");
                branched |= parent[i] != i - 1;
            }
"""
        + marker,
    )
    between(
        SPEC,
        "    const kernels::head::VerifyScratch vsc",
        "    TokenConstraint* constraint",
        "",
    )
    between(
        SPEC,
        "            draft::Proposal clipped = prop;",
        "            cuda::sync_download(stream_.get());",
        """            nn::Ctx c = nn::Ctx::over(state_->decode_scratch.data(),
                                      state_->decode_scratch.capacity_bytes(), stream_.get());
            sampler.argmax(c, {logits, m, model_.vocab_size}, state_->dev_argmax,
                           model_.vocab_size, hws);
            CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_tokens_pinned, state_->dev_argmax,
                                       static_cast<std::size_t>(m) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_.get()));
""",
    )


def probe():
    # Diagnostic only. Choose a path AFTER the GPU proposal and move it to the
    # front of an equally wide linear batch. Discard all padding on rollback.
    # This measures proposal coverage, never tree verifier throughput.
    marker = "            set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),"
    edit(
        SPEC,
        marker,
        """            if (replay.ids.empty()) std::abort();
            int cur = 0;
            bool side = false;
            while (true) {
                const auto target = replay.ids.at(replay.produced.size() + static_cast<size_t>(accepted));
                int child = 0;
                bool first = true;
                for (int i = cur + 1; i < m; ++i) {
                    if (parent[i] != cur) continue;
                    if (batch_tokens[static_cast<size_t>(i)] == target) {
                        child = i;
                        if (!first) side = true;
                        break;
                    }
                    first = false;
                }
                if (!child) {
                    next_tok = target;
                    break;
                }
                cur = child;
                batch_tokens[static_cast<size_t>(++accepted)] = target;
            }
            replay.count(m, side, branched);
"""
        + marker,
    )
    between(
        SPEC,
        "            accepted = std::clamp(state_->host_accept_pinned",
        "        for (int i = 0; i < accepted; ++i) {",
        "        }\n\n",
    )


def test_selector():
    edit(
        L0,
        "float temp) {\n        DeviceArray<float> u_dev",
        "float temp, int policy = 0) {\n        DeviceArray<float> u_dev",
    )
    edit(L0, "step_cost, c0);", "step_cost, c0, policy);")
    marker = "    SEPPIA_TEST_CHECK(run_adaptive(decay_u, 0.095f, 0.80f, 0.8f) == 2);"
    edit(
        L0,
        marker,
        marker
        + """
    SEPPIA_TEST_CHECK(run_adaptive(sharp_u, 0.095f, 0.80f, 0.0f, 1) == 7);
    auto chain = out_toks.download();
    SEPPIA_TEST_CHECK(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f, 1) == 0);
    SEPPIA_TEST_CHECK(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f, 2) == 7);
    auto siblings = out_toks.download();
    for (int i = 0; i < slots; ++i) {
        SEPPIA_TEST_EQ(chain[i] >> 24, i + 16);
        SEPPIA_TEST_EQ(chain[i] & 0xffffff, cand_ids[i * top_k]);
        SEPPIA_TEST_EQ(siblings[i] >> 24, 16);
        SEPPIA_TEST_EQ(siblings[i] & 0xffffff, cand_ids[i]);
    }
    SEPPIA_TEST_CHECK(run_adaptive(decay_u, 0.095f, 0.80f, 0.8f, 1) == 2);""",
    )


def build(case, test):
    with pristine(TREE_FILES):
        replay = case.endswith("-replay")
        case = case.removesuffix("-replay")
        tail()
        fork_shared()
        if case == "orderline":
            curve()
        else:
            selector(1 if case in ("canopy", "treecost", "ordered", "path") else 2)
        if case in ("path", "pathcheck"):
            path_order()
        if case in ("ordered", "orderedcheck", "orderline"):
            slot_order()
        if test and case != "orderline":
            test_selector()
        if case in ("canopy", "seven"):
            compile_replay(case, INTERNAL, probe)
        elif replay:
            hook = None if case == "orderline" else lambda: verify(replay=True)
            compile_replay(case, INTERNAL, hook)
        else:
            if case != "orderline":
                verify()
            if case in ("treecheck", "orderedcheck", "pathcheck"):
                from tree_check import instrument

                instrument()
            subprocess.run(
                [sys.executable, "scripts/perf_lint.py", "--strict"],
                cwd=SRC,
                check=True,
            )
            compile_variant(case)
        audit_selector()
        audit()
        if case.startswith(("tree", "ordered", "path")):
            from tree_resources import audit_tree

            audit_tree(
                case.startswith(("ordered", "path")), path_order=case.startswith("path")
            )
        if test:
            tests()
            if case.startswith(("tree", "ordered", "path")):
                subprocess.run(
                    [
                        "cmake",
                        "--build",
                        "build",
                        "--target",
                        "test_kernels_gqa_qsa",
                        "-j",
                        "6",
                    ],
                    cwd=SRC,
                    check=True,
                )
                subprocess.run(
                    [SRC / "build/test_kernels_gqa_qsa.exe"], cwd=SRC, check=True
                )
                if case.startswith(("ordered", "path")):
                    subprocess.run(
                        [
                            "cmake",
                            "--build",
                            "build",
                            "--target",
                            "test_kernels_moe_experts",
                            "-j",
                            "6",
                        ],
                        cwd=SRC,
                        check=True,
                    )
                    exe = SRC / "build/test_kernels_moe_experts.exe"
                    subprocess.run([exe], cwd=SRC, check=True)
                    if case.startswith("ordered"):
                        shutil.copy2(exe, SRC / "ordered-moe.exe")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cases",
        nargs="+",
        choices=[
            "canopy",
            "seven",
            "tree",
            "treecost",
            "tree-replay",
            "treecost-replay",
            "treecheck",
            "orderedcheck",
            "ordered",
            "ordered-replay",
            "orderline",
            "orderline-replay",
            "pathcheck",
            "path",
            "path-replay",
        ],
    )
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    try:
        for name in args.cases:
            build(name, args.test)
    finally:
        subprocess.run(
            ["cmake", "--build", "build", "--target", "seppia", "-j", "6"],
            cwd=SRC,
            check=True,
        )
