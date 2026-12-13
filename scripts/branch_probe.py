"""Measure alternate DFlash2 leaf opportunities in a diagnostic-only replay worker."""

import re
from collections import Counter
from pathlib import Path

from build_seppia_controls import edit
from build_seppia_decode import DRAFT, SPEC, WALK
from profile_32k_export import write


def instrument():
    # Curve selection computes every slot. Keep unsampled selector scores in the
    # otherwise unused greedy sparse proposal workspace. The sampler sees its
    # usual null pointers. Never expose the continuation to the selector.
    marker = "                    const float sum_p = warp_sum(p);"
    edit(
        WALK,
        marker,
        marker
        + """
                    if (sparse_ids_out && sparse_probs_out && lane < top_k && slots == 7) {
                        const int i = slot * k_max_top_k + lane;
                        sparse_ids_out[i] = cand_ids[c_base + static_cast<std::size_t>(lane)];
                        sparse_probs_out[i] = p;
                    }""",
    )
    edit(
        DRAFT,
        "if (stochastic && params_dev_ != nullptr) {",
        "if ((stochastic || max_tokens_ == 7) && params_dev_ != nullptr) {",
    )
    marker = "            k_draft = download_draft_tokens(prop,"
    edit(
        SPEC,
        marker,
        """            std::array<int32_t, 7 * 32> leaf_ids{};
            std::array<float, 7 * 32> leaf_scores{};
            const int leaf_k = prop.sparse_k_elems;
            const bool probe = !replay.ids.empty() && max_k == 7;
            if (probe) {
                if (!prop.sparse_ids_dev || !prop.sparse_probs_dev || prop.sparse_stride_elems != 32 ||
                    leaf_k < 2 || leaf_k > 32) std::abort();
                CUDA_CHECK(cudaMemcpyAsync(leaf_ids.data(), prop.sparse_ids_dev, sizeof(leaf_ids),
                                           cudaMemcpyDeviceToHost, stream_.get()));
                CUDA_CHECK(cudaMemcpyAsync(leaf_scores.data(), prop.sparse_probs_dev, sizeof(leaf_scores),
                                           cudaMemcpyDeviceToHost, stream_.get()));
            }
            prop.sparse_ids_dev = nullptr;
            prop.sparse_probs_dev = nullptr;
            prop.sparse_stride_elems = 0;
            prop.sparse_k_elems = 0;
"""
        + marker,
    )
    marker = "            if (constraint != nullptr && k_draft > 0) {"
    edit(
        SPEC,
        marker,
        r"""            if (probe) {
                float path_prob = 1.0f;
                float best_alt = -1.0f;
                int branch = -1;
                int mismatch = k_draft;
                int runner_up = 0;
                for (int j = 0; j < k_draft; ++j) {
                    const auto chosen = state_->host_draft_tokens_pinned[j];
                    float sum = 0.0f;
                    float alt = -1.0f;
                    int32_t second = -1;
                    bool seen = false;
                    for (int t = 32 * j; t < 32 * j + leaf_k; ++t) {
                        const auto i = static_cast<std::size_t>(t);
                        sum += leaf_scores[i];
                        if (leaf_ids[i] == chosen) {
                            seen = leaf_scores[i] == 1.0f;
                        } else if (leaf_scores[i] > alt) {
                            alt = leaf_scores[i];
                            second = leaf_ids[i];
                        }
                    }
                    if (!seen || second < 0 || !(sum >= 1.0f)) std::abort();
                    path_prob /= sum;
                    if (path_prob * alt > best_alt) {
                        best_alt = path_prob * alt;
                        branch = j;
                    }
                    const auto target = replay.ids.at(replay.produced.size() + static_cast<std::size_t>(j));
                    if (mismatch == k_draft && chosen != target) {
                        mismatch = j;
                        runner_up = static_cast<int>(second == target);
                    }
                }
                std::fprintf(stderr, "[leaf] %d %d %d %d %.7f\n", k_draft, mismatch, branch,
                             runner_up, best_alt);
            }
"""
        + marker,
    )


def summarize(folder, sources):
    log = (Path(folder) / "server.log").read_text(errors="replace")
    blocks = log.split("reused=32790 prefilled=8205 generated=4096")
    # Each request logs both perf and HTTP summaries. Split by probe sequences.
    batches = [
        re.findall(r"\[leaf\] (\d+) (\d+) (-?\d+) ([01]) (-?[\d.]+)", b) for b in blocks
    ]
    batches = [b for b in batches if b]
    rows = []
    for source, batch in zip(sources, batches, strict=True):
        counts = [Counter() for _ in range(8)]
        for entry in batch:
            k, accepted, branch, runner = map(int, entry[:4])
            assert 0 <= accepted <= k <= 7 and -1 <= branch < k
            assert (k == 0) == (branch == -1)
            row = counts[k]
            row["rounds"] += 1
            row["advance"] += accepted + 1
            row["full"] += int(k == accepted)
            row["second_hit"] += runner
            row["best_leaf_hit"] += int(runner and branch == accepted)
            row["confident"] += int(float(entry[4]) >= 0.10)
            row["confident_hit"] += int(
                runner and branch == accepted and float(entry[4]) >= 0.10
            )
        assert 4088 <= sum(r["advance"] for r in counts) <= 4095
        for k, c in enumerate(counts):
            rows.append(
                dict(
                    source=source,
                    drafts=k,
                    **{
                        name: c[name]
                        for name in (
                            "rounds",
                            "advance",
                            "full",
                            "second_hit",
                            "best_leaf_hit",
                            "confident",
                            "confident_hit",
                        )
                    },
                )
            )
    write("qsa-leaves.csv", rows)
