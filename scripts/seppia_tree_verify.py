"""Enable live tree verification and compact the winning path on the GPU."""

import subprocess
from pathlib import Path

from build_qsa_tail import SPEC
from build_seppia_controls import SRC, edit

PATCH = Path(__file__).resolve().with_name("seppia-tree.patch")
TOUCHED = tuple(s[6:] for s in PATCH.read_text().splitlines() if s.startswith("+++ b/"))


def verify(replay=False):
    subprocess.run(
        [
            "git",
            "apply",
            "--no-index",
            "--directory=.runtime/seppia-ab",
            "--whitespace=error",
            str(PATCH),
        ],
        check=True,
        cwd=SRC.parents[1],
    )
    assert "set_tree_inputs" in (SRC / "src/models/qwen4/qwen4_internal.h").read_text(
        encoding="utf8"
    )
    marker = (
        "void Qwen4Runtime::set_inputs(std::span<const int32_t> tokens, int position) {"
    )
    edit(
        SPEC,
        marker,
        marker
        + """
    set_tree_inputs(tokens, position, nullptr);
}

void Qwen4Runtime::set_tree_inputs(std::span<const int32_t> tokens, int position,
                                   const int* parents) {""",
    )
    marker = "    state_->last_set_m = m;"
    edit(
        SPEC,
        marker,
        """    // Bits 0..23 map depth to row, 24..26 are depth, 27..29 parent.
    // Bit 30 requests an exact FP32 stash for a nonadjacent child.
    auto& paths = state_->host_paths;
    paths[0] = 0;
    for (int i = 1; i < m; ++i) {
        const int p = parents ? parents[i] : i - 1;
        const auto depth = ((paths[p] >> 24) & 7) + 1u;
        paths[i] = (paths[p] & 0xffffffu) | (static_cast<unsigned>(i) << (3 * depth)) |
                   (depth << 24) | (static_cast<unsigned>(p) << 27);
        if (p != i - 1) paths[p] |= 1u << 30;
    }
    std::memcpy(state_->host_pos_pinned + 2, paths, sizeof(paths));
"""
        + marker,
    )
    edit(
        SPEC,
        "state_->host_pos_pinned, 2 * sizeof(int64_t)",
        "state_->host_pos_pinned, 6 * sizeof(int64_t)",
    )
    marker = "    drafter.set_sampling("
    edit(
        SPEC,
        marker,
        """    kernels_q4::TreeCommit commit{};
    SEPPIA_CHECK(state_->num_full == kernels_q4::TreeCommit::k_layers &&
                 state_->kv_fmt == kv::Format::fp8, "Tree build requires Qwen4 FP8 KV");
    commit.kv_bytes = model_.kv_heads * model_.head_dim;
    commit.tap_bytes = num_taps_ * model_.hidden * static_cast<int>(sizeof(uint16_t));
    commit.taps = state_->dev_taps;
    for (int i = 0; i < state_->num_full; ++i) {
        commit.k[i] = state_->kv_k[i];
        commit.v[i] = state_->kv_v[i];
        commit.pool[i] = state_->qsa_k_pool[i];
        commit.candidates[i] = state_->tree_pool[i];
    }
"""
        + marker,
    )
    marker = "        int accepted = 0;"
    edit(SPEC, marker, marker + "\n        int chosen[8]{};")
    marker = """            set_inputs(std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(m)),
                       round_pos);"""
    edit(
        SPEC,
        marker,
        """            set_tree_inputs({batch_tokens.data(), static_cast<std::size_t>(m)}, round_pos, parent);""",
    )
    src = (SRC / SPEC).read_text(encoding="utf8")
    start = src.index("            accepted = std::clamp(state_->host_accept_pinned")
    end = src.index("        for (int i = 0; i < accepted; ++i) {", start)
    target = "state_->host_draft_tokens_pinned[row]"
    if replay:
        target = f"replay.choose(replay.produced.size() + static_cast<size_t>(accepted), {target})"
    edit(
        SPEC,
        src[start:end],
        """            int row = 0;
            while (true) {
                next_tok = """
        + target
        + """;
                int child = 0;
                for (int i = row + 1; i < m; ++i) {
                    if (parent[i] == row && batch_tokens[static_cast<std::size_t>(i)] == next_tok) {
                        child = i;
                        break;
                    }
                }
                if (!child) break;
                chosen[++accepted] = child;
                batch_tokens[static_cast<std::size_t>(accepted)] = next_tok;
                row = child;
            }
"""
        + ("            replay.count(m, false, branched);\n" if replay else "")
        + """        }

""",
    )
    # The live state already corresponds to the final physical row. Any earlier
    # row has a snapshot. Compact only the surviving ancestors, even at EOS.
    edit(
        SPEC,
        "        if (keep_acc < k_draft) {",
        """        if (!is_wide) {
            const int winner = chosen[keep_acc];
            if (winner < k_draft) rollback_recurrent_to(winner);
            commit.pos = round_pos;
            commit.path = state_->host_paths[winner];
            kernels_q4::commit_tree(commit, stream_.get());
        } else if (keep_acc < k_draft) {""",
    )
    if not replay:
        edit(SPEC, "            bool branched = false;\n", "")
        edit(SPEC, "                branched |= parent[i] != i - 1;\n", "")
