"""Keep the BF16 MoE down reduction independent of the rest of the batch."""

from build_seppia_controls import SRC, edit

DOWN = "src/kernels/moe/down.cu"


def slot_order():
    # Experts are compacted in first-seen order, so summing per-warp partials
    # can change a row when an unrelated earlier row takes different experts.
    # Keep the same shared allocation. Store each product by router slot.
    src = (SRC / DOWN).read_text(encoding="utf8")
    begin = src.index("moe_down_q4k_bf16_mma_kernel(")
    end = src.index("\n}", begin)
    old = src[begin:end]
    new = old.replace(
        "    if (warp == 0) {",
        """    static_assert(k_topk == k_warps);
    // Zero entries for absent slots before the existing block barrier.
    for (int i = tid; i < k_topk * k_max_m * k_rows; i += 256) {
        wred[i / (k_max_m * k_rows)][(i / k_rows) % k_max_m][i % k_rows] = 0.0f;
    }
    if (warp == 0) {""",
    )
    a = new.index("    float out_r0[2]")
    b = new.index("    const auto* act_u2", a)
    new = new[:a] + new[b:]
    a = new.index("        if (sl_c0 >= 0) {")
    b = new.index("    __syncthreads();", a)
    new = (
        new[:a]
        + """        if (sl_c0 >= 0) {
            const int rank = sl_c0 & 7;
            const float w0 = swts[sl_c0];
            wred[rank][col0][g] = __fmul_rn(w0, round_bf16(acc[0]));
            wred[rank][col0][g + 8] = __fmul_rn(w0, round_bf16(acc[2]));
        }
        if (sl_c1 >= 0) {
            const int rank = sl_c1 & 7;
            const float w1 = swts[sl_c1];
            wred[rank][col1][g] = __fmul_rn(w1, round_bf16(acc[1]));
            wred[rank][col1][g + 8] = __fmul_rn(w1, round_bf16(acc[3]));
        }
    }

"""
        + new[b:]
    )
    assert "out_r0" not in new and "static_assert(k_topk" in new
    edit(DOWN, old, new)
