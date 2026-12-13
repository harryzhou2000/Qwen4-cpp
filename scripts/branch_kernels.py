"""Opt-in SM89 kernel changes for the IQ4 decode experiments."""

from build_branch import FORWARD, HEADER, HERE, INIT, INTERNAL, KERNEL, replace


def gate_up(src, paired):
    """Stage both IQ4_XS rows or hint the next L2 read. Keep the two DP4A sums."""
    a = src.index("moe_up_q8_multi_cpasync_kernel(")
    b = src.index("\n}", a)
    f = src[a:b]
    if paired:
        # 12 warps with two rows each still fit two CTAs per SM on Ada.
        src = replace(
            src,
            "    (k_fmt == ExpertFormat::q5_k || k_fmt == ExpertFormat::q6_k) ? 16 : 20;",
            """    k_fmt == ExpertFormat::iq4_xs ? 12 :
    (k_fmt == ExpertFormat::q5_k || k_fmt == ExpertFormat::q6_k) ? 16 : 20;""",
        )
        f = replace(
            f,
            "s_w[k_warps][k_sw_words];",
            """s_w[k_fmt == ExpertFormat::iq4_xs ? 2 * k_warps : k_warps][k_sw_words];
    constexpr bool pair_rows = k_fmt == ExpertFormat::iq4_xs;
    const int up_warp = int(threadIdx.x >> 5) + (pair_rows ? k_warps : 0);""",
        )
        f = replace(
            f,
            "cp_async_row = [&](std::size_t row_idx)",
            "cp_async_row = [&](std::size_t row_idx, int dest)",
        )
        f = replace(f, "uint8_t*>(s_w[warp]);", "uint8_t*>(s_w[dest]);")
        for expr in ("task", "next_task"):
            f = replace(
                f,
                f"cp_async_row(gate_row({expr}));",
                f"""const auto row = gate_row({expr});
            cp_async_row(row, warp);
            if constexpr (pair_rows) cp_async_row(row + (k_split ? kI : 1), up_warp);""",
            )
        f = replace(
            f, "cp_async_row(ur);", "if constexpr (!pair_rows) cp_async_row(ur, warp);"
        )
        for arg, sub in (("ua", "sb_a"), ("ub", "sb_b")):
            f = replace(
                f,
                f"{arg} = decode_sb_lane<k_fmt>(s_w[warp], {sub}",
                f"{arg} = decode_sb_lane<k_fmt>(s_w[up_warp], {sub}",
            )
    else:
        # 1,088 bytes per IQ4 row. Rows can start 64 bytes into a 128-byte line.
        f = replace(
            f,
            "        cp_async_wait<0>();\n        __syncwarp();\n        const DecodedHalfRow<k_fmt> ga",
            """        if constexpr (k_fmt == ExpertFormat::iq4_xs) {
            const auto prime = [&](std::size_t row) {
                const auto ptr = w + row * k_rb;
                if (lane < 9) asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr + 128 * lane));
            };
            prime(ur);
            if (base + stride < total_tasks) {
                const int next = task_for_round(base + stride);
                if (next < total_tasks) prime(gate_row(next));
            }
        }
        cp_async_wait<0>();
        __syncwarp();
        const DecodedHalfRow<k_fmt> ga""",
        )
    a = src.index("moe_up_q8_multi_cpasync_kernel(")
    return src[:a] + f + src[src.index("\n}", a) :]


def stash(src, shared):
    """Keep the first nonadjacent parent(s) on-chip. Preserve FP32 on each edge."""
    a = src.index("recurrent_step_norm_gated_128_q8_kernel(")
    b = src.index("\n}", a)
    f = src[a:b]
    marker = "    for (int t = 0; t < tokens; ++t) {"
    decl = (
        """    unsigned stashed = 0;
    // No other lane ever reads this lane's values.
    __shared__ Vec cache[2][2][k_threads];
"""
        if shared
        else """    int cached_parent = -1;
    Vec p0 = V::zero(), p1 = V::zero();
"""
    )
    f = replace(f, marker, decl + marker)
    marker = "        if (paths && t && parent != t - 1) {"
    read = (
        """            const int slot = __popc(stashed & ((1u << parent) - 1u));
            if (slot < 2) {
                s0 = cache[slot][0][threadIdx.x];
                s1 = cache[slot][1][threadIdx.x];
            } else {"""
        if shared
        else """            if (parent == cached_parent) {
                s0 = p0;
                s1 = p1;
            } else {"""
    )
    f = replace(f, marker, marker + "\n" + read)
    marker = "            s1 = V::template load_state<float>(branches + base + off1);"
    f = replace(f, marker, marker + "\n            }")
    marker = "        if (path & (1u << 30)) {"
    write = (
        """            const int slot = __popc(stashed);
            stashed |= 1u << t;
            if (slot < 2) {
                cache[slot][0][threadIdx.x] = s0;
                cache[slot][1][threadIdx.x] = s1;
            } else {"""
        if shared
        else """            if (cached_parent < 0) {
                cached_parent = t;
                p0 = s0;
                p1 = s1;
            } else {"""
    )
    f = replace(f, marker, marker + "\n" + write)
    marker = "            V::template store_state<float>(branches + base + off1, s1);"
    f = replace(f, marker, marker + "\n            }")
    return src[:a] + f + src[b:]


def int_down(src):
    """Use Seppia's S8xS8 MMA body with the eight-warp branch-order epilogue."""
    start = src.index("moe_down_q4k_bf16_mma_kernel(")
    bf = src[start : src.index("\n}", start)]
    start = src.index("moe_down_q4k_s8_sb_db_kernel(")
    end = src.index("\n}", start)
    f = src[start:end]
    f = replace(f, "constexpr int k_warps = 4;", "constexpr int k_warps = 8;")
    f = replace(
        f,
        "const uint8_t* __restrict__ tree_mask = nullptr) {",
        "const uint8_t* __restrict__ tree_mask, const uint32_t* paths) {",
    )
    f = replace(
        f,
        "    if (warp == 0) {",
        bf[bf.index("    static_assert(k_max_slots") : bf.index("    if (warp == 0) {")]
        + "    if (warp == 0) {",
    )
    f = (
        f[: f.index("        if (sl_c0 >= 0) {", f.index("        run_sb(1, 1);"))]
        + bf[bf.index("        if (branched) {") :]
    )
    head = src[:start].removesuffix("__global__ void __launch_bounds__(128, 4)\n")
    assert head != src[:start]
    tail = replace(
        src[end:],
        "if (policy.cc < 89 && ws.scratch != nullptr &&",
        "if ((policy.cc < 89 || ws.paths != nullptr) && ws.scratch != nullptr &&",
    )
    tail = replace(
        tail,
        "dim3(128), 0, stream, enable_pdl,\n                                          q8_qs,",
        "dim3(256), 0, stream, enable_pdl,\n                                          q8_qs,",
    )
    tail = replace(
        tail,
        "                                          conv_hist_f32, active_tree_mask));",
        "                                          conv_hist_f32, active_tree_mask, ws.paths));",
    )
    return head + "__global__ void __launch_bounds__(256, 2)\n" + f + tail


def pipe_down(src):
    """One buffer per 256-column panel. Preserve warp/slot order and all arithmetic."""
    a = src.index("moe_down_q4k_bf16_mma_kernel(")
    b = src.index("\n}", a)
    f = src[a:b]
    start = f.index("#pragma unroll 1\n    for (int u = warp;")
    stop = f.index("        const uint64_t mask = umask[u];", start)
    f = (
        f[:start]
        + """    // The two panels occupy disjoint parts of the original padded rows.
    // Present an empty group for the last iteration to keep wait_group 1 valid.
    auto stage_panel = [&](int u, int sb) {
        if (u < u_count) {
            const uint8_t* base =
                w + (static_cast<std::size_t>(uexp[u]) * kH + tile_row) * k_rb;
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                const int lin = i * 32 + lane;
                if (lin < 144) {
                    const int row = lin / 9;
                    const int col = lin % 9 + 9 * sb;
                    l2::cp_async16<E>(&s_w[warp][row * k_stride + col],
                                      base + (row * k_row_u4 + col) * 16, pol);
                }
            }
        }
        cp_async_commit();
    };
    stage_panel(warp, 0);
#pragma unroll 1
    for (int u = warp; u < u_count; u += k_warps) {
        stage_panel(u, 1);
"""
        + f[stop:]
    )
    marker = "            const uint4* b0 = r0_u4 + sb * 9;"
    f = replace(
        f,
        marker,
        """            if (sb == 1) {
                __syncwarp();
                stage_panel(u + k_warps, 0);
            }
            cp_async_wait<1>();
            __syncwarp();
"""
        + marker,
    )
    f = replace(
        f,
        "    if (branched) {\n        if (warp < m)",
        """    cp_async_wait<0>();
    if (branched) {
        if (warp < m)""",
    )
    # Readers of the second panel must all finish before the next write.
    f = replace(
        f,
        "        stage_panel(u, 1);",
        "        __syncwarp();\n        stage_panel(u, 1);",
    )
    return src[:a] + f + src[b:]


def tree_score(src):
    """Use BF16 tensor cores only for groups that precede the whole tree."""
    a = src.index("qsa_score_blocks_tc_kernel(")
    b = src.index("\n}", a)
    f = src[a:b]
    f = replace(
        f,
        "uint32_t* __restrict__ done_ctas) {",
        "uint32_t* __restrict__ done_ctas, bool committed_only) {",
    )
    f = replace(
        f,
        "(p0 + m_end) / compress_ratio;",
        "(p0 + (committed_only ? 0 : m_end)) / compress_ratio;",
    )
    f = replace(
        f,
        "nv < max_blocks ? static_cast<int>(nv) : max_blocks;",
        "nv < n_blocks_max ? static_cast<int>(nv) : n_blocks_max;",
    )
    src = src[:a] + f + src[b:]
    src = replace(
        src,
        "const uint32_t* paths, const uint8_t* tree_pool) {",
        "const uint32_t* paths, const uint8_t* tree_pool, bool tail_only = false) {",
    )
    src = replace(
        src,
        "const int b_first = static_cast<int>(blockIdx.x) * k_score_blocks_per_cta;",
        """const int b_first = tail_only ? static_cast<int>(p0 / compress_ratio)
                                  : static_cast<int>(blockIdx.x) * k_score_blocks_per_cta;""",
    )
    src = replace(
        src, "!args.paths && args.m >= k_score_tc_min_m", "args.m >= k_score_tc_min_m"
    )
    marker = "args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores, fused_done_ctas);"
    return replace(
        src,
        marker,
        """args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores, fused_done_ctas,
                args.paths != nullptr);
            if (args.paths) {
                CUDA_CHECK(cudaGetLastError());
                qsa_score_blocks_kernel<<<dim3(1, args.m), k_score_nt, 0, s>>>(
                    static_cast<const uint16_t*>(args.q_idx), args.k_pool_fp8, args.q_heads,
                    args.compress_ratio, args.pos0, args.pos_dev, max_blocks, scores, nullptr,
                    args.paths, args.tree_pool, true);
            }""",
    )


def prefetch(src):
    marker = """        const uint8_t* row_ptr =
            w + (static_cast<std::size_t>(uexp[u]) * kH + tile_row) * k_rb;"""
    return replace(
        src,
        marker,
        marker
        + """
        // One warp covers 16 Q4_K rows. Warm the 36 cache lines needed by
        // its next expert while the current MMA consumes shared memory.
        if (u + k_warps < u_count) {
            const uint8_t* next = w +
                (static_cast<std::size_t>(uexp[u + k_warps]) * kH + tile_row) * k_rb;
            for (int off = lane * 128; off < int(k_rows * k_rb); off += 4096)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(next + off));
        }""",
    )


def stripe(src):
    # Spread the long reduction over 16 warps, leaving K=512 unchanged.
    a = src.index("template<int K>\n__global__ void __launch_bounds__(128, 3)")
    b = src.index("} // namespace\n", a)
    c = src[a:b]
    c = replace(
        c, "__launch_bounds__(128, 3)", "__launch_bounds__((K == 512 ? 128 : 512), 1)"
    )
    c = replace(
        c,
        "__shared__ float partial[4][8][17];",
        "constexpr int warps = K == 512 ? 4 : 16;\n    __shared__ float partial[warps][8][17];",
    )
    c = replace(
        c,
        "// Same assignment of 32-element blocks to warps as Seppia's 512-wide split.",
        "// Interleave four groups of 32 elements per warp.",
    )
    c = replace(c, "i < blocks / 4;", "i < blocks / warps;")
    c = replace(c, "(i >> 2) * 16 + warp * 4", "(i >> 2) * (warps * 4) + warp * 4")
    c = replace(
        c,
        "    const float val = partial[0][m][j] + partial[1][m][j] + partial[2][m][j] + partial[3][m][j];",
        """    if (tid >= 128) return;
    float val = 0.0f;
    #pragma unroll
    for (int i=0; i<warps; ++i) val += partial[i][m][j];""",
    )
    return (
        src[:a]
        + c
        + replace(
            src[b:],
            "<<<rows / 16,128,0,stream>>>",
            "<<<rows / 16,(decltype(k)::value == 512 ? 128 : 512),0,stream>>>",
        )
    )


def warp(rel, src):
    if rel == HEADER:
        return (
            src
            + """
namespace seppia::models::qwen4::kernels_q4 {
void pack_q8_tiles(const weights::Dense& w, void* dst, cudaStream_t stream);
void project_q8_tiles(const void* tiles, int rows, int cols, const int32_t* qs, const float* ds,
                      __nv_bfloat16* out, cudaStream_t stream);
}
"""
        )
    if rel == KERNEL:
        return src + "\n" + (HERE / "branch_q8.cuh").read_text(encoding="utf8")
    if rel == INTERNAL:
        src = replace(
            src, "#include <vector>", "#include <vector>\n#include <unordered_map>"
        )
        marker = "    cuda::Arena prefill_scratch;"
        src = replace(
            src,
            marker,
            marker
            + """
    cuda::Arena q8_tiles;
    std::unordered_map<const void*, const void*> q8_offsets;""",
        )
        marker = "    nn::Linear make_linear(const weights::Dense& w) const noexcept;"
        return replace(
            src,
            marker,
            """    bool project_tiles(nn::Ctx& c, const weights::Dense& w,
                       nn::Tensor<const __nv_bfloat16> x, nn::Tensor<__nv_bfloat16> out,
                       int slot) const;
"""
            + marker,
        )
    if rel == INIT:
        marker = "    state_->prefill_scratch.resize(std::max(peak_prefill, std::size_t{4096}));"
        body = """
    if (state_->q8_offsets.empty()) {
        std::size_t bytes = 0;
        std::vector<weights::Dense> selected;
        auto reserve = [&](const weights::Dense& w) {
            if (w.format != weights::DenseFormat::q8_0 || !w.data || w.row_map || !w.scales ||
                (w.rows != 2048 && w.rows != 9216) ||
                (w.cols != 512 && w.cols != 2048 && w.cols != 4096)) return;
            if (state_->q8_offsets.emplace(w.data, nullptr).second) {
                selected.push_back(w);
                bytes += static_cast<std::size_t>(w.rows) * (w.cols / 32) * 34;
            }
        };
        for (const auto& layer : weights_->layers) {
            reserve(layer.gdn.out);
            reserve(layer.qsa.qkv);
            reserve(layer.qsa.o);
            reserve(layer.moe.shared_down);
        }
        SEPPIA_CHECK(bytes > 0, "missing split Q8 projections");
        state_->q8_tiles.resize(bytes);
        std::size_t off = 0;
        for (const auto& w : selected) {
            auto* dst = state_->q8_tiles.at(off);
            state_->q8_offsets.at(w.data) = dst;
            kernels_q4::pack_q8_tiles(w, dst, stream_.get());
            off += static_cast<std::size_t>(w.rows) * (w.cols / 32) * 34;
        }
        std::fprintf(stderr, "[q8-tiles] %zu %zu\\n", selected.size(), bytes);
    }"""
        return replace(src, marker, marker + body)
    if rel == FORWARD:
        anchor = "nn::Linear Qwen4Runtime::make_linear("
        src = replace(
            src,
            anchor,
            """bool Qwen4Runtime::project_tiles(nn::Ctx& c, const weights::Dense& w,
        nn::Tensor<const __nv_bfloat16> x, nn::Tensor<__nv_bfloat16> out, int slot) const {
    if (x.rows != 8 || w.format != weights::DenseFormat::q8_0 || w.row_map) return false;
    const auto it = state_->q8_offsets.find(w.data);
    if (it == state_->q8_offsets.end()) return false;
    if (slot < 0) {
        slot = 0;
        kernels::dense::prepare_q8_1(x.data, 8, w.cols, false, c.stream, slot);
    }
    const auto q8 = kernels::dense::q8_1_scratch(slot);
    kernels_q4::project_q8_tiles(it->second, w.rows, w.cols, q8.qs, q8.ds, out.data, c.stream);
    return true;
}

"""
            + anchor,
        )
        for fn, slot in (("gemv_bf16", "-1"), ("gemv_bf16_prepared", "q8_slot")):
            marker = f"        kernels::dense::{fn}(x.data, x.rows, w.cols, w, out.data, cfg_.facts,"
            src = replace(
                src,
                marker,
                f"        if (project_tiles(c, w, x, out, {slot})) return;\n" + marker,
            )
    return src
