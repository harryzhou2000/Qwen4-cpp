// Called only by warp zero after computing the transition logits for the
// current parent. One lane owns one candidate rank in each frontier row.
// The parent index equals the iteration at which we first expand that node.
if (tree_mode) {
    constexpr unsigned mask = 0xffffffffu;
    const float score = lane < top_k ? sm_scores[lane] : -INFINITY;
    const float mx = warp_max(score);
    const float weight = lane < top_k ? expf(score - mx) : 0.0f;
    const float denom = warp_sum(weight);
    const float mass = denom > 0.0f && isfinite(denom) ?
        sm_mass[it] * (weight / denom) : 0.0f;
    sm_frontier[it][lane] = lane < top_k ? mass : -1.0f;
    __syncwarp();

    // Compare siblings with their original normalizer, even after consuming
    // a higher-ranked candidate. Ties go to earlier parents, then lower ranks.
    float value = -1.0f;
    int key = INT_MAX;
    for (int parent = 0; parent <= it; ++parent) {
        const float candidate = sm_frontier[parent][lane];
        if (candidate > value) {
            value = candidate;
            key = parent * 32 + lane;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float v = __shfl_xor_sync(mask, value, off);
        const int k = __shfl_xor_sync(mask, key, off);
        if (v > value || (v == value && k < key)) {
            key = k;
            value = v;
        }
    }
    if (lane == 0) {
        const int parent = key / 32;
        const int rank_id = key & 31;
        const int depth = sm_depth[parent];
        sm_frontier[parent][rank_id] = -1.0f;
        sm_depth[it + 1] = depth + 1;
        sm_mass[it + 1] = value;
        sm_pred_tok = cand_ids[depth * top_k + rank_id];
        draft_tokens_out[it] = (0x10 + parent) * (1 << 24) + sm_pred_tok;
        if (draft_confidences_out) draft_confidences_out[it] = value;
        if (adaptive && tree_policy == 1) {
            if (it == 0) {
                best_k = 0;
                best_rate = 1.0f / 7.15f;
            }
            exp_toks += value;
            const float cost = it == 0 ? 8.25f : it <= 2 ? 8.99f :
                it == 3 ? 9.52f : it == 4 ? 9.89f : it == 5 ? 10.28f : 10.93f;
            const float rate = exp_toks / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_k = it + 1;
            }
        } else {
            best_k = slots;
        }
    }
} else if (stochastic) {
