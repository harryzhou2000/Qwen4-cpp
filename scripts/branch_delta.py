"""Stage compact GDN updates in the existing narrow rollback arena."""

from build_branch import GDN, HEADER, HERE, INIT, INTERNAL, KERNEL, SPEC, replace


def specialize(src, unroll):
    """Give nvcc a fixed trip count for the tree. Leave every other launch alone."""
    name = "recurrent_step_norm_gated_128_q8_kernel"
    start = src.rindex("template <bool k_tiled_heads>", 0, src.index(name + "("))
    end = src.index("\n}", src.index(name + "(")) + 2
    f = src[start:end].replace(name, "branch_eight_kernel")
    i = f.index("    using V =")
    f = (
        f[:i]
        + """    tokens = 8;
    v_heads = 32;
    eff_snap = 7;
    eff_commit = 8;
"""
        + f[i:]
    )
    i = f.index("    const bool compact =")
    j = f.index("    unsigned stashed", i)
    f = f[:i] + "    constexpr bool compact = true;\n" + f[j:]
    f = replace(f, "paths ? paths[t] : 0", "paths[t]")
    f = replace(f, "if (paths && t && parent", "if (t && parent")
    f = replace(
        f,
        "    for (int t = 0; t < tokens;",
        f"#pragma unroll {unroll}\n    for (int t = 0; t < tokens;",
    )
    src = src[:end] + "\n\n" + f + src[end:]
    i = src.rindex("        if (shape.head_map ==", 0, src.index(name + "<true>"))
    j = src.index("        CUDA_CHECK(cudaGetLastError());", i)
    launch = src[i:j].replace(name, "branch_eight_kernel")
    return (
        src[:i]
        + """        if (paths && tokens == 8 && shape.v_heads == 32 &&
            state_snapshots && eff_snap == 7 && eff_commit == tokens) {
"""
        + launch
        + "        } else "
        + src[i:].lstrip()
    )


def change(rel, src, audit, keep=False):
    # Audit builds leave room for all seven original FP16 snapshots and
    # the final FP32 state before the compact update data for each layer.
    start = 9 * 262144 if audit else 0  # FP32 elements
    if rel == INIT:
        marker = (
            "static_cast<std::size_t>(k_rec_snap_slots) * rec_elems * sizeof(__half);"
        )
        src = replace(
            src,
            marker,
            marker
            + """
        SEPPIA_CHECK(rec_elems == 32 * 128 * 128 && state_->num_gdn == 30,
                     "unsupported recurrent shape for delta verification");""",
        )
        if audit:
            src = replace(
                src, marker, f"{11 if keep else 10} * rec_elems * sizeof(__half);"
            )
        return src
    if rel == INTERNAL and keep:
        marker = "    uint32_t host_paths[8]{};"
        return replace(src, marker, marker + "\n    bool keep_half = false;")
    if rel == GDN:
        begin = src.index("recurrent_step_norm_gated_128_q8_kernel(")
        end = src.index("\n}", begin)
        f = src[begin:end]
        if keep:
            i = f.index("    Vec s0 =")
            j = f.index("    if (eff_commit == 0", i)
            load = """
    // Bit 31 of the root is sent only on a consecutive eight-row verification.
    const bool held = paths && (paths[0] >> 31);
    const auto* prev = held ? state_snapshots + SLOT * 524288 : nullptr;
    Vec s0 = held ? V::template load_state<__half>(prev + off0) :
                      state_in ? V::template load_state<float>(state_in + off0) : V::zero();
    Vec s1 = held ? V::template load_state<__half>(prev + off1) :
                      state_in ? V::template load_state<float>(state_in + off1) : V::zero();
""".replace("SLOT", "10" if audit else "1")
            if audit:
                load += """
    if (held) {
        const float4 a = V::template load_state<float>(state_in + off0);
        const float4 b = V::template load_state<float>(state_in + off1);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if (reinterpret_cast<const unsigned*>(&a)[i] != reinterpret_cast<const unsigned*>(&s0)[i] ||
                reinterpret_cast<const unsigned*>(&b)[i] != reinterpret_cast<const unsigned*>(&s1)[i])
                asm volatile("trap;");
    }
"""
            f = f[:i] + load + f[j:]
        marker = "    unsigned stashed = 0;"
        f = replace(
            f,
            marker,
            """    const bool compact = paths && tokens == 8 && v_heads == 32 &&
                         state_snapshots && eff_snap == 7 && eff_commit == tokens;
"""
            + marker,
        )
        marker = "        if (state_snapshots && t < eff_snap) {"
        body = """        if (compact) {
            // Save the operands already computed by the normal forward pass.
            // Block y=0 owns the key and decay, every warp owns two deltas.
            float* const update = reinterpret_cast<float*>(state_snapshots) +
                                  START + (t * 32 + h) * 260;
            if (blockIdx.y == 0 && wid == 0) {
                *reinterpret_cast<float4*>(update + i0) = kv;
                if (!lane) update[256] = decay;
            }
            if (!lane) *reinterpret_cast<float2*>(update + 128 + j0) =
                make_float2(delta0, delta1);
        }
""".replace("START", str(start))
        save = marker if audit else marker.replace("if (", "if (!compact && ")
        f = replace(f, marker, body + save)
        marker = "    if (eff_commit == tokens && state_out) {"
        audit_copy = (
            """    if (compact) {
        float* const last = reinterpret_cast<float*>(state_snapshots) + 7 * 262144;
        V::template store_state<float>(last + off0, s0);
        V::template store_state<float>(last + off1, s1);
    }
"""
            if audit
            else ""
        )
        f = replace(
            f,
            marker,
            audit_copy + "    if (!compact && eff_commit == tokens && state_out) {",
        )
        return src[:begin] + f + src[end:]
    if rel == SPEC:
        if keep:
            src = retain(src, audit)
        marker = "            if (winner < k_draft) rollback_recurrent_to(winner);"
        src = replace(
            src,
            marker,
            """            if (k_draft == 7) {
                kernels_q4::rollback_recurrent_batched(state_->dev_rollback_regions,
                    state_->rollback_regions_count, state_->rollback_total_ctas,
                    winner, stream_.get(), state_->host_paths[winner]);
            } else if (winner < k_draft) rollback_recurrent_to(winner);""",
        )
        if keep:
            src = replace(
                src,
                "winner, stream_.get(), state_->host_paths[winner]);",
                """winner, stream_.get(), state_->host_paths[winner] |
                    (state_->keep_half ? 0x80000000u : 0u));
                state_->keep_half = winner != 7;""",
            )
        return src
    if rel not in (HEADER, KERNEL):
        return src
    i = src.index("void rollback_recurrent_batched(")
    default = " = 0xffffffffu" if rel == HEADER else ""
    src = src[:i] + src[i:].replace(
        "int accepted_idx, cudaStream_t stream)",
        "int accepted_idx, cudaStream_t stream, uint32_t path" + default + ")",
        1,
    )
    if rel == HEADER:
        return src
    marker = "__global__ void __launch_bounds__(k_threads)\nrollback_recurrent_batched_kernel("
    body = (HERE / "branch_delta.cuh").read_text(encoding="utf8")
    src = replace(src, marker, body + "\n" + marker)
    src = replace(
        src,
        "int accepted_idx) {\n    __shared__ RollbackRegion sm_reg;",
        "int accepted_idx, uint32_t path) {\n    __shared__ RollbackRegion sm_reg;",
    )
    marker = "    if (sm_reg.is_f16) rollback_copy_tile<__half>"
    src = replace(
        src,
        marker,
        """    if (path != 0xffffffffu) {
        if (sm_reg.is_f16) {
            commit_updates<AUDIT, KEEP>(static_cast<float*>(const_cast<void*>(sm_reg.snap_base)), dst,
                                  int(base), accepted_idx, path, tid);
            return;
        }
        // The convolution and indexer already hold row 7 on full acceptance.
        if (accepted_idx == 7) return;
    }
""".replace("AUDIT", str(audit).lower()).replace("KEEP", str(keep).lower())
        + marker,
    )
    if keep:
        marker = "    if (path != 0xffffffffu) {"
        src = replace(
            src,
            marker,
            """    if (path == 0xfffffffeu) {
        if (sm_reg.is_f16) rollback_copy_tile<__half>(sm_reg.snap_base, snap_off, dst, rem, tid);
        return;
    }
"""
            + marker,
        )
    return replace(
        src,
        "        dev_regions, num_regions, accepted_idx);",
        "        dev_regions, num_regions, accepted_idx, path);",
    )


def retain(src, audit):
    marker = "    std::memcpy(state_->host_pos_pinned + 2, paths, sizeof(paths));"
    src = replace(
        src,
        marker,
        marker
        + """
    if (state_->keep_half) {
        SEPPIA_CHECK(parents && m == 8, "Unflushed recurrent state");
        state_->host_pos_pinned[2] |= (int64_t{1} << 31);
    }""",
    )
    marker = "    HistoryLookup history("
    src = replace(
        src,
        marker,
        """
    const auto materialize = [&]() {
        if (!state_->keep_half) return;
        kernels_q4::rollback_recurrent_batched(state_->dev_rollback_regions,
            state_->rollback_regions_count, state_->rollback_total_ctas,
            SLOT, stream_.get(), 0xfffffffeu);
        state_->keep_half = false;
    };
""".replace("SLOT", "10" if audit else "1")
        + marker,
    )
    src = replace(
        src,
        "        if (is_wide) {",
        "        if (is_wide) {\n            materialize();",
    )
    marker = "            if (k_draft == 0) {"
    src = replace(
        src, marker, "            if (k_draft != 7) materialize();\n" + marker
    )
    marker = "    history.report(stats.generated_tokens);"
    return replace(src, marker, "    materialize();\n" + marker)
