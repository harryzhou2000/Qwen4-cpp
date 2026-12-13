"""Patch the branch-order target and DFlash2 selector in the private build."""

from pathlib import Path
from textwrap import indent

from build_seppia_controls import edit
from build_seppia_decode import DRAFT, HEADER, L0, SPEC, WALK
from build_seppia_tree import between

POLICIES = {
    "graft": 0,
    "lookup": 1,
    "repair": 1,
    "batch": 1,
    "budget": 2,
    "bridge": 3,
    "lattice": 3,
    "resident": 3,
    "packed": 3,
    "graph": 3,
    "prompt": 4,
}


def graft():
    edit(
        L0,
        "float temp, int policy = 0) {",
        "float temp, int policy = 0, const int32_t* suffix = nullptr) {",
    )
    edit(L0, "step_cost, c0, policy);", "step_cost, c0, policy, suffix);")
    marker = (
        "    SEPPIA_TEST_CHECK(run_adaptive(decay_u, 0.095f, 0.80f, 0.8f, 1) == 2);"
    )
    edit(
        L0,
        marker,
        marker
        + """
    std::vector<int32_t> hint{16};
    for (int i = 0; i < slots; ++i) {
        int missing = 0;
        const auto begin = cand_ids.begin() + i * top_k;
        while (std::find(begin, begin + top_k, missing) != begin + top_k) ++missing;
        hint.push_back(i == 0 ? cand_ids[3] : missing);
    }
    DeviceArray<int32_t> suffix_dev(hint);
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f, 2, suffix_dev.get()), 7);
    const auto grafted = out_toks.download();
    for (int i = 0; i < slots; ++i) {
        SEPPIA_TEST_EQ(grafted[i] >> 24, i + 16);
        SEPPIA_TEST_EQ(grafted[i] & 0xffffff, hint[i + 1]);
    }
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f, 3), 7);
    auto bounded = out_toks.download();
    int children[8]{};
    for (int i = 0; i < slots; ++i) {
        const int parent = (bounded[i] >> 24) - 16;
        SEPPIA_TEST_CHECK(parent >= 0 && parent <= i);
        SEPPIA_TEST_CHECK(++children[parent] <= 4);
    }
    SEPPIA_TEST_EQ(children[0], 4);
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f, 3, suffix_dev.get()), 7);
    const auto injected = out_toks.download();
    for (int i = 0; i < slots; ++i) {
        SEPPIA_TEST_EQ(injected[i] >> 24, i + 16);
        SEPPIA_TEST_EQ(injected[i] & 0xffffff, hint[i + 1]);
    }""",
    )
    marker = "    __shared__ float sm_frontier[7][32];"
    edit(
        WALK,
        marker,
        marker
        + """
    __shared__ int sm_suffix[8];
    __shared__ int sm_children[8];""",
    )
    edit(
        WALK,
        "        sm_mass[0] = 1.0f;",
        """        sm_mass[0] = 1.0f;
        sm_suffix[0] = suffix && suffix[0] >= 6 ? 1 : 0;""",
    )
    old = "    const float score = lane < top_k ? sm_scores[lane] : -INFINITY;"
    new = """    const int expected = sm_suffix[it] ? suffix[slot + 1] : -1;
    const bool hit = expected >= 0 && lane < top_k && cand_ids[slot * top_k + lane] == expected;
    const int found = __ffs(__ballot_sync(mask, hit)) - 1;
    int replace = top_k - 1;
    if (tree_policy == 3) {
        const float neg = lane < top_k ? -sm_scores[lane] : -INFINITY;
        const float worst = warp_max(neg);
        replace = __ffs(__ballot_sync(mask, neg == worst)) - 1;
    }
    const int graft = expected < 0 ? -1 : (found >= 0 ? found : replace);
    if (lane == 0) {
        sm_children[it] = 0;
        sm_suffix[it] = graft + 1;
    }
    const float score = lane < top_k ? sm_scores[lane] +
        (hit ? 0.35f * static_cast<float>(suffix[0] - 5) : 0.0f) : -INFINITY;"""
    edit(WALK, indent(old, " " * 12), indent(new, " " * 12))
    edit(
        WALK,
        "expf(score - mx) : 0.0f;",
        "expf((score - mx) * (tree_policy == 3 ? 0.80f : 1.0f)) : 0.0f;",
    )
    edit(
        WALK,
        "sm_mass[it] * (weight / denom)",
        "sm_mass[it] * (tree_policy == 3 ? 0.95f : 1.0f) * (weight / denom)",
    )
    edit(
        WALK,
        "const float candidate = sm_frontier[parent][lane];",
        "const float candidate = (tree_policy == 3 && sm_children[parent] >= 4) ? -1.0f : sm_frontier[parent][lane];",
    )
    edit(
        WALK,
        "sm_frontier[parent][rank_id] = -1.0f;",
        "sm_frontier[parent][rank_id] = -1.0f;\n                    ++sm_children[parent];",
    )
    marker = "    sm_frontier[it][lane] = lane < top_k ? mass : -1.0f;"
    edit(
        WALK,
        indent(marker, " " * 12),
        indent(
            marker
            + """
    if (found < 0 && lane == graft) {
        const float confidence = it == 0 ?
            fminf(0.50f, 0.08f * static_cast<float>(suffix[0] - 4)) : 0.80f;
        sm_frontier[it][lane] = sm_mass[it] * confidence;
    }""",
            " " * 12,
        ),
    )
    old = "        sm_pred_tok = cand_ids[depth * top_k + rank_id];"
    edit(
        WALK,
        indent(old, " " * 12),
        indent(
            """        const bool follows = sm_suffix[parent] == rank_id + 1;
        sm_suffix[it + 1] = follows ? 1 : 0;
        sm_pred_tok = follows ? suffix[depth + 1] : cand_ids[depth * top_k + rank_id];""",
            " " * 12,
        ),
    )
    edit(
        HEADER,
        "    draft::Proposal make_proposal(",
        "    bool skip_tree_ = false;\n    draft::Proposal make_proposal(",
    )
    edit(
        DRAFT,
        "    CUDA_CHECK(cudaMemcpyAsync(params_dev_->suffix,",
        """    skip_tree_ = hint[0] < 0;
    if (skip_tree_) return;
    CUDA_CHECK(cudaMemcpyAsync(params_dev_->suffix,""",
    )
    edit(
        DRAFT,
        "    observe_tokens(anchor_arr);",
        "    observe_tokens(anchor_arr);\n    if (skip_tree_) return {};",
    )
    marker = "    const int next_pos = commit_start + commit_rows;"
    edit(
        DRAFT,
        marker,
        marker
        + """
    if (skip_tree_) {
        commit_taps_only(verified_taps_bf16_dev, commit_rows, commit_start, stream);
        return {};
    }""",
    )


def transform(case, replay):
    policy = POLICIES[case]
    graft()
    marker = '#include "models/qwen4/qwen4_internal.h"'
    body = (
        Path(__file__)
        .with_name("hybrid_lookup.h")
        .read_text(encoding="utf8")
        .replace("#pragma once\n", "")
    )
    edit(SPEC, marker, marker + "\n" + body)
    marker = "    drafter.set_sampling("
    edit(
        SPEC,
        marker,
        """    HistoryLookup history(start_pos + std::min(max_new_tokens, state_->max_ctx - start_pos));
    const auto prepare_lookup = [&]() {
        const int cap = can_wide_verify ? std::min({wide_chunk_cap, state_->max_ctx - pos,
                                                     max_new_tokens - stats.generated_tokens}) : 0;
        if (history.prepare(state_->token_history, anchor, cap, """
        + str(policy)
        + """)) {
            drafter.set_suffix(history.hint.data(), stream_.get());
        }
    };
    prepare_lookup();
"""
        + marker,
    )
    between(
        SPEC,
        "        int wide_k = 0;",
        "        const bool is_wide",
        """        const int wide_k = history.width > 0 ? history.width - 1 : 0;
        if (wide_k) history.fill(batch_tokens.data() + 1);
""",
    )
    edit(
        SPEC,
        "                anchor = single_tok;",
        """                anchor = single_tok;
                history.observe(0, anchor);
                prepare_lookup();""",
    )
    edit(
        SPEC,
        "        anchor = next_tok;\n        prop = drafter.advance(",
        """        anchor = next_tok;
        prepare_lookup();
        prop = drafter.advance(""",
    )
    edit(
        SPEC,
        "            k_draft = wide_k;",
        """            const auto begin_wide = HistoryLookup::Clock::now();
            k_draft = wide_k;""",
    )
    marker = "            round_taps_ptr = wv.taps_ptr;"
    edit(
        SPEC,
        marker,
        marker
        + """
            history.wide_ms += std::chrono::duration<double, std::milli>(
                HistoryLookup::Clock::now() - begin_wide).count();"""
        + ("\n            replay.count(k_draft + 1, true);" if replay else ""),
    )
    edit(
        SPEC,
        "        stats.accepted_tokens += accepted;",
        """        history.observe(accepted, committed[0]);
        stats.accepted_tokens += accepted;""",
    )
    between(
        SPEC,
        "        } else if (keep_acc < k_draft) {",
        "        for (int i = 0; i <= keep_acc; ++i) {",
        """        } else if (keep_acc < k_draft) {
            const auto begin_repair = HistoryLookup::Clock::now();
            ++history.repairs;
            history.retained += keep_acc + 1;
            round_taps_ptr = replay_wide_accepted(
                std::span<const int32_t>(batch_tokens.data(), static_cast<std::size_t>(keep_acc + 1)),
                round_pos, need_dflash_taps, taps_dev);
            history.repair_ms += std::chrono::duration<double, std::milli>(
                HistoryLookup::Clock::now() - begin_repair).count();
        }
""",
    )
    marker = "    return stats;\n}\n\n}  // namespace seppia::models::qwen4"
    edit(SPEC, marker, "    history.report(stats.generated_tokens);\n" + marker)
    if case not in ("graft", "lookup"):
        from wide_repair import repair

        repair()
    if case == "batch" or policy >= 3:
        from wide_mma import batched

        batched(replay, False)
    if policy >= 3:
        between(
            SPEC,
            "            k_draft = download_draft_tokens(prop,",
            "            int parent[8]{};",
            """            if (history.width == 8) {
                SEPPIA_CHECK(max_k == 0 && rem_gen >= 8 && rem_ctx >= 8, "invalid direct copy");
                k_draft = 7;
                for (int i = 0; i < 7; ++i)
                    state_->host_draft_tokens_pinned[i] = ((16 + i) << 24) | batch_tokens[i + 1];
            } else {
                k_draft = download_draft_tokens(prop, max_k, state_->host_draft_count_pinned,
                                                state_->host_draft_tokens_pinned, stream_.get());
            }

""",
        )
    if case in ("lattice", "resident", "packed", "graph", "prompt"):
        from build_qsa_tail import INIT

        edit(INIT, "    sw.tree_policy = 1;", "    sw.tree_policy = 3;")
    if case in ("resident", "packed"):
        resident(case == "packed")
    if case == "graph":
        graph_result()


def graph_result():
    from build_qsa_tail import FORWARD

    # Policy 3 always proposes all seven nodes. The host still clips the last
    # round to the real remaining generation/context budget.
    marker = "                k_draft = download_draft_tokens(prop, max_k,"
    edit(SPEC, marker, "                prop.host_count = max_k;\n" + marker)
    marker = "    make_lm_head().forward(c, final_h, {state_->dev_logits, m, model_.vocab_size});"
    edit(
        FORWARD,
        marker,
        marker
        + """
    if (record_snapshots && !c.is_measuring()) {
        const kernels::head::Workspace ws{state_->head_scratch, state_->head_scratch_bytes,
                                           state_->head_counters, state_->head_counter_bytes};
        kernels::head::argmax(state_->dev_logits, m, model_.vocab_size, model_.vocab_size,
                              state_->dev_argmax, ws, c.stream);
        CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_tokens_pinned, state_->dev_argmax,
                                   static_cast<std::size_t>(m) * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, c.stream));
    }""",
    )
    between(
        SPEC,
        "            const float* logits = run_decode_impl(m, true, true);",
        "            cuda::sync_download(stream_.get());",
        "            (void)run_decode_impl(m, true, true);\n",
    )


def resident(packed):
    from build_qsa_tail import FORWARD, INIT, INTERNAL

    edit(INTERNAL, "#include <vector>", "#include <vector>\n#include <unordered_map>")
    marker = "    cuda::Arena prefill_scratch;"
    storage = """
    cuda::Arena projection_storage;
    std::unordered_map<const void*, weights::Dense> projections;"""
    if packed:
        storage = """
    struct PackedRows {
        weights::Dense weight;
        uint8_t* data = nullptr;
        float* scales = nullptr;
    };
    cuda::Arena projection_storage;
    std::unordered_map<const void*, PackedRows> projections;"""
    edit(INTERNAL, marker, marker + storage)
    marker = (
        "    state_->prefill_scratch.resize(std::max(peak_prefill, std::size_t{4096}));"
    )
    folder = Path(__file__).parent
    name = "packed_projections.cpp" if packed else "resident_projections.cpp"
    body = (
        (folder / name)
        .read_text(encoding="utf8")
        .replace(
            "    // PROJECTION_LIST\n",
            (folder / "projection_list.cpp").read_text(encoding="utf8"),
        )
    )
    if packed:
        decl = "    nn::Linear make_linear(const weights::Dense& w) const noexcept;"
        edit(INTERNAL, decl, "    void cache_fp8_rows();\n" + decl)
        edit(INIT, marker, marker + "\n    cache_fp8_rows();")
        anchor = "nn::Linear Qwen4Runtime::make_linear("
        edit(FORWARD, anchor, body + "\n" + anchor)
        marker = "            kernels::dense::dequant_fp8_rows(w, w_fp8.data, w_scales.data, c.stream);"
        edit(
            FORWARD,
            marker,
            """            const auto it = state_->projections.find(w.data);
            if (it != state_->projections.end() && it->second.weight.rows == w.rows &&
                it->second.weight.cols == w.cols && it->second.weight.format == w.format &&
                n_pad == w.rows && !w.row_map) {
                w_fp8.data = it->second.data;
                w_scales.data = it->second.scales;
            } else {
                kernels::dense::dequant_fp8_rows(w, w_fp8.data, w_scales.data, c.stream);
            }""",
        )
        return
    edit(INIT, marker, marker + "\n" + indent(body, " " * 4))
    marker = "    make_linear(w).forward(c, x, out);"
    edit(
        FORWARD,
        marker,
        """    if (x.rows > 8 && !c.is_measuring() && w.format != weights::DenseFormat::bf16 && !w.row_map) {
        const auto it = state_->projections.find(w.data);
        if (it != state_->projections.end() && it->second.rows == w.rows &&
            it->second.cols == w.cols) {
            make_linear(it->second).forward(c, x, out);
            return;
        }
    }
"""
        + marker,
    )
