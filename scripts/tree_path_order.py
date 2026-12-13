"""Reconstruct the stock Q4_K down reduction for each tree node's linear ancestry."""

from pathlib import Path
from textwrap import indent

from build_qsa_tail import FORWARD
from build_seppia_controls import SRC, edit
from tree_order import DOWN, slot_order

MOE_HEADER = "src/kernels/moe/moe.h"


def path_order():
    edit(
        MOE_HEADER,
        "    uint32_t* counters = nullptr;\n    std::size_t counter_bytes = 0;\n};",
        "    uint32_t* counters = nullptr;\n    std::size_t counter_bytes = 0;\n    const uint32_t* paths = nullptr;\n};",
    )
    marker = "                kernels::moe::down(act_u16, tokens, exec_idx,"
    edit(
        FORWARD,
        marker,
        "                if (!is_prefill && tokens > 1) mws.paths = state_->paths();\n"
        + marker,
    )
    marker = "template <int kH, int kI, int kExperts, bool Tree, l2::Evict E>\n__global__ void __launch_bounds__(256, 1)\nmoe_down_q4k_bf16_mma_kernel("
    raw = (SRC / DOWN).read_text(encoding="utf8")
    i = raw.index(marker)
    stock = raw[i : raw.index("\n}", i)]
    slot_order()
    raw = (SRC / DOWN).read_text(encoding="utf8")
    slot = raw[i : raw.index("\n}", i)]

    # Preserve the stock arithmetic on a purely linear batch, including the
    # left-packed control used by the differential test. The two layouts share
    # the same GEMM, rounding and final writeback.
    start = "        if (sl_c0 >= 0) {"
    stop = "    __syncthreads();\n    pdl_trigger();"
    body = stock[stock.index(start) : stock.index("\n    }\n\n    wred[warp]")]
    post = stock[stock.index("    wred[warp][2 * t]") : stock.index(stop)]
    by_slot = slot[slot.index(start) : slot.index("\n    }\n\n" + stop)]
    out = (
        stock[: stock.index(start)]
        + "        if (branched) {\n"
        + indent(by_slot, "    ")
        + "\n        } else {\n"
        + indent(body, "    ")
        + """
        }
    }
    if (branched) {
        if (warp < m) make_path_plan(umask, u_count, paths[warp], warp, lane, plan[warp]);
    } else {
"""
        + indent(post, "    ")
        + "    }\n"
        + stock[stock.index(stop) :]
    )
    out = out.replace(
        "const uint8_t* __restrict__ tree_mask = nullptr) {",
        "const uint8_t* __restrict__ tree_mask, const uint32_t* paths) {",
    )
    out = out.replace(
        "    if (warp == 0) {",
        """    static_assert(k_max_slots == 64 && k_topk == k_warps);
    __shared__ uint8_t plan[k_max_m][k_topk];
    const bool branched = paths && static_cast<int>((paths[m - 1] >> 24) & 7) != m - 1;
    if (branched && tid < k_max_slots) plan[tid >> 3][tid & 7] = 0xffu;
    if (warp == 0) {""",
    )
    reduction = """#pragma unroll
        for (int wp = 0; wp < k_warps; ++wp) s = __fadd_rn(s, wred[wp][mi][r]);"""
    assert out.count(reduction) == 1 and "const uint32_t* paths" in out
    out = out.replace(
        reduction,
        """        if (branched) {
            float partial = 0.0f;
#pragma unroll
            for (int i = 0; i < k_topk; ++i) {
                const unsigned code = plan[mi][i];
                if (code == 0xffu) continue;
                partial = __fadd_rn(partial, wred[code & 7][mi][r]);
                if (code & 8) {
                    s = __fadd_rn(s, partial);
                    partial = 0.0f;
                }
            }
        } else {
#pragma unroll
            for (int wp = 0; wp < k_warps; ++wp) s = __fadd_rn(s, wred[wp][mi][r]);
        }""",
    )
    helper = Path(__file__).with_name("tree_path_order.cuh").read_text(encoding="utf8")
    edit(DOWN, slot, helper + "\n" + out)
    launch = """                                      act_bf16, idx, wts, w, m, conv_w, conv_state, out_f32,
                                      conv_hist_f32, active_tree_mask));"""
    edit(
        DOWN,
        launch,
        launch.replace("active_tree_mask));", "active_tree_mask, ws.paths));"),
    )
