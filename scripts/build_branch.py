"""Build isolated, pinned Seppia workers for matched branch-order timing."""

import argparse
from pathlib import Path

from build_hybrid import build
from build_qsa_tail import FORWARD, INIT, INTERNAL
from build_seppia_decode import DRAFT, L0, SPEC, WALK
from build_seppia_decode import HEADER as DRAFT_HEADER

HERE = Path(__file__).parent
KERNEL = "src/models/qwen4/qwen4_kernels.cu"
HEADER = "src/models/qwen4/qwen4_kernels.h"
DOWN = "src/kernels/moe/down.cu"
UP = "src/kernels/moe/up.cu"
INDEX = "src/kernels/attn/qsa_indexer.cu"
INDEX_TEST = "tests/l0/kernels_gqa_qsa.cpp"
GDN = "src/kernels/gdn/recurrent.cu"
CONV = "src/kernels/gdn/conv1d.cu"
DENSE = "src/kernels/dense/gemv.cu"
ROUTER = "src/kernels/dense/router.cu"
DEVICE = "src/gpu/cuda/device.cpp"
PLE = "src/models/qwen4/ple.cpp"
UP_CASES = ("pairedload", "aheadup")
SHORTLIST = {"short32": 32768, "short16": 16384}
WIDE_START = {"confirm": 16, "patient": 24}
SPLITS = {"split4": 4, "split8": 8}
DRAFT_CASES = ("rank32", "window", "root", "depth")
GRAPH_IO = ("graphin", "graphio", "graphseven")
CONV_AUDIT = ("treeconvaudit", "fulltreeaudit")
TREE_CONV = ("treeconv", "fulltree", *CONV_AUDIT, *GRAPH_IO)
SCHEDULE = {
    # Expert rows per router block, warps per IQ4_XS gate/up block.
    "route2": (2, 20),
    "route1": (1, 20),
    "warps16": (4, 16),
    "warps24": (4, 24),
    "conv": (4, 20),
    "fixed": (4, 20),
    "inlineple": (4, 20),
    "serialhc": (4, 20),
    **dict.fromkeys(TREE_CONV, (4, 20)),
}
STATIC_CASES = {
    "unroll": 2,
    "eight": 8,
    "four": 4,
    "roll": 4,
    "rollaudit": 4,
    "carry": 8,
    "carryaudit": 8,
    **dict.fromkeys(SCHEDULE, 8),
}
MIX_CASES = ("mix", "mixaudit", "dual")
HELD_CASES = ("held", "roll", "rollaudit", "carry", "carryaudit", *SCHEDULE)
PANEL_CASES = ("panel", "panelaudit", "dual", *STATIC_CASES, "held")
DELTA_CASES = ("delta", "deltaaudit", *PANEL_CASES, "mix", "mixaudit")
SERIAL_HC = ("serialhc", *TREE_CONV)
HC_CASES = (
    "groups",
    "duo",
    *SPLITS,
    *DRAFT_CASES,
    *(c for c in DELTA_CASES if c not in SERIAL_HC),
)
GDN_CASES = ("strided", "contiguous", *SHORTLIST, *WIDE_START, *HC_CASES, *SERIAL_HC)
INDEX_CASES = ("index", *GDN_CASES)
PREFAULT = ("ready", *INDEX_CASES, *UP_CASES)
COALESCED = ("handoff", "spin", *PREFAULT)
STASHED = ("register", "shared", *COALESCED)
PACKED = ("tile", "compact", *STASHED)
CASES = (
    "taper",
    "trim",
    "prune",
    "warp",
    "stripe",
    "ahead",
    "lean",
    "score",
    "scoretrim",
    "pipe",
    "deep",
    "broad",
    "local",
    "early",
    "s8",
    "s8trim",
    *PACKED,
)


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError((old, src.count(old)))
    return src.replace(old, new)


def handoff(rel, src):
    """Coalesce two pairs of tiny host transfers, retaining both decision barriers."""
    if rel == DRAFT_HEADER:
        src = replace(src, "    int32_t draft_count;\n", "")
        src = replace(
            src,
            "    int32_t draft_tokens[k_max_block_size];",
            "    int32_t draft_count;\n    int32_t draft_tokens[k_max_block_size];",
        )
        return replace(
            src,
            "static_assert(std::is_trivially_copyable_v<DeviceParams>);",
            """static_assert(std::is_trivially_copyable_v<DeviceParams>);
static_assert(offsetof(DeviceParams, draft_tokens) == offsetof(DeviceParams, draft_count) + 4);""",
        )
    if rel == INIT:
        src = replace(
            src,
            "o_tok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);",
            """o_tok = model::bump_offset(b, 64 + 6 * sizeof(int64_t), k_align_bytes);
        static_assert(k_max_decode_m * sizeof(int32_t) <= 64);""",
        )
        src = replace(
            src,
            "o_pos = model::bump_offset(b, 6 * sizeof(int64_t), k_align_bytes);",
            "o_pos = o_tok + 64;",
        )
        src = replace(
            src,
            "state_->host_draft_count_pinned = reinterpret_cast<int32_t*>(p + 256);",
            "state_->host_draft_count_pinned = reinterpret_cast<int32_t*>(p + 316);",
        )
        return replace(
            src,
            "        state_->host_tokens_pinned = reinterpret_cast<int32_t*>(p);",
            """        std::memset(p, 0, 64);
        state_->host_tokens_pinned = reinterpret_cast<int32_t*>(p);""",
        )
    if rel == SPEC:
        i = src.index(
            "    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,"
        )
        j = src.index("\n}", i)
        assert src[i:j].count("cudaMemcpyAsync") == 2
        src = (
            src[:i]
            + """    CUDA_CHECK(cudaMemcpyAsync(state_->dev_tokens, state_->host_tokens_pinned,
                               64 + 6 * sizeof(int64_t), cudaMemcpyHostToDevice, stream_.get()));"""
            + src[j:]
        )
        i = src.index("                k_draft = download_draft_tokens(prop, max_k,")
        j = src.index(";", i) + 1
        return (
            src[:i]
            + """                if (max_k > 0 && prop.count_dev && prop.tokens_dev && prop.host_count < 0 &&
                    reinterpret_cast<std::uintptr_t>(prop.tokens_dev) ==
                        reinterpret_cast<std::uintptr_t>(prop.count_dev) + sizeof(int32_t)) {
                    CUDA_CHECK(cudaMemcpyAsync(state_->host_draft_count_pinned, prop.count_dev,
                                               (max_k + 1) * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream_.get()));
                    cuda::sync_download(stream_.get());
                    k_draft = std::clamp(*state_->host_draft_count_pinned, 0, max_k);
                } else {
                    k_draft = download_draft_tokens(prop, max_k, state_->host_draft_count_pinned,
                                                    state_->host_draft_tokens_pinned, stream_.get());
                }"""
            + src[j:]
        )
    return src


def adaptive(rel, src, scale):
    if rel == L0:
        # For uniform logits at K=16 the first four children each carry d/16,
        # then each grandchild carries (d/16)^2, where d is the depth discount.
        # The old seven-slot topology and graft checks use zero marginal cost.
        return replace(
            src,
            "    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f, 3), 7);",
            """    SEPPIA_TEST_EQ(run_adaptive(flat_u, 1.601f, 0.80f, 0.0f, 3), 3);
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f, 3), 5);
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.501f, 0.80f, 0.0f, 3), 5);
    SEPPIA_TEST_EQ(run_adaptive(sharp_u, 0.501f, 0.80f, 0.0f, 3), 7);
    SEPPIA_TEST_EQ(run_adaptive(flat_u, 0.001f, 0.80f, 0.0f, 3), 7);""",
        )
    if rel == DRAFT:
        marker = "    dv.step_cost_ratio = step_cost_ratio_;"
        return replace(
            src,
            marker,
            marker
            + f"""
    if (shared_.tree_policy == 3 && step_cost_ratio_ > 0.0f)
        dv.step_cost_ratio = 0.001f + {scale}f;""",
        )
    if rel == WALK:
        marker = "                    if (adaptive && tree_policy == 1) {"
        return replace(
            src,
            marker,
            """                    if (adaptive && tree_policy == 3) {
                        // Select among prefixes of the same best-first tree. Every
                        // retained node still has its parent, even if it is a sibling.
                        exp_toks += value;
                        const float scale = fmaxf(0.0f, step_cost_ratio - 0.001f);
                        const float cost = 8.95f + scale * (it == 2 ? 0.f : it == 4 ? 0.72f : 1.43f);
                        const float rate = exp_toks / cost;
                        if (it == 2 || ((it == 4 || it == 6) && rate >= best_rate)) {
                            best_rate = rate;
                            best_k = it + 1;
                        }
                    } else if (adaptive && tree_policy == 1) {""",
        )
    return src


def custom(case):
    def transform(rel, content):
        if case in HC_CASES and rel == DENSE:
            from branch_kernels import parallel_hc

            return parallel_hc(
                content.decode("utf8"), 4 if case == "groups" else 2
            ).encode("utf8")
        if case in INDEX_CASES and rel == INDEX_TEST:
            anchor = "void test_qsa_persistent_grid_stride("
            code = (HERE / "check_branch_index.cpp").read_text(encoding="utf8")
            src = replace(content.decode("utf8"), anchor, code + "\n" + anchor)
            marker = '    test_qsa_fused_topk_exact(gpu, "multi_cta"'
            return replace(
                src, marker, "    test_branch_index(gpu);\n" + marker
            ).encode("utf8")
        if rel not in (
            L0,
            DRAFT,
            WALK,
            INIT,
            FORWARD,
            INTERNAL,
            KERNEL,
            HEADER,
            DOWN,
            UP,
            ROUTER,
            INDEX,
            SPEC,
            GDN,
            CONV,
            DRAFT_HEADER,
            DEVICE,
            PLE,
        ):
            return content
        src = content.decode("utf8")
        if case in SCHEDULE:
            rows, warps = SCHEDULE[case]
            if rel == FORWARD and case in ("inlineple", *TREE_CONV):
                anchor = "    if (state_->ple_dev_in_use) {"
                i = src.index(
                    anchor,
                    src.index(
                        "    weights_->ple_table.gather_rows_raw(state_->ple_row_ids, host_dst);"
                    ),
                )
                src = (
                    src[:i]
                    + """    if (tree) {
        // The next target graph reads this staging buffer on the same stream.
        state_->ple_dev_in_use = false;
        state_->ple_dev_raw.copy_from_host_async(host_dst, n_rows * state_->ple_row_bytes, stream_.get());
        state_->ple_host_done[slot].record(stream_.get());
        state_->ple_host_in_flight[slot] = true;
        return;
    }
"""
                    + src[i:]
                )
                anchor = "        stage_ple_from_history(tok_span, record_snapshots);\n        state_->ple_ready_event.wait(stream_.get());"
                src = replace(
                    src,
                    anchor,
                    anchor.replace(
                        "state_->ple_ready_event.wait",
                        "if (!record_snapshots) state_->ple_ready_event.wait",
                    ),
                )
            if rel == CONV and case in ("conv", *TREE_CONV):
                src = src.replace("\r\n", "\n")
                anchor = "template <class WeightT, int k_conv>\nvoid launch_conv1d_k("
                src = replace(
                    src,
                    anchor,
                    (HERE / "branch_conv.cuh").read_text(encoding="utf8")
                    + "\n"
                    + anchor,
                )
                anchor = "    if (tokens <= k_decode_max_tokens || state_snapshots != nullptr || out == nullptr) {"
                launch = """            branch_conv_kernel<false><<<256,256,0,stream>>>(x, x_row_stride, weight, state_in, state_out,
                                                           out, state_snapshots, paths);"""
                if case in CONV_AUDIT:
                    launch = """            // The Qwen4 arena reserves eight slots. The reference only writes 0..6.
            float* const saved = state_snapshots + 7*3*channels;
            CUDA_CHECK(cudaMemcpyAsync(saved, state_in, 3*channels*sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            const int grid_c = math::ceil_div(channels, k_decode_threads);
            conv1d_decode_kernel<WeightT, k_conv><<<grid_c, k_decode_threads, 0, stream>>>(
                x, x_row_stride, weight, state_in, state_out, out, state_snapshots, tokens, channels,
                eff_commit, eff_snap, paths);
            CUDA_CHECK(cudaGetLastError());
            branch_conv_kernel<true><<<256,256,0,stream>>>(x, x_row_stride, weight, saved, state_out,
                                                          out, state_snapshots, paths);"""
                src = replace(
                    src,
                    anchor,
                    """    if constexpr (k_conv == 4) {
        if (paths && tokens == 8 && channels == 8192 && eff_commit == 8 && eff_snap == 7 &&
            state_in && state_out && out && state_snapshots) {
"""
                    + launch
                    + """
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
"""
                    + anchor,
                )
            if rel == ROUTER and rows != 4:
                anchor = "                    if (64 >= min_grid) {"
                src = replace(
                    src,
                    anchor,
                    f"""                    if constexpr (k_m == 8) {{
                        launch_router_softmax_256_rows<k_m, {rows}, k_ev>(
                            xp, wp, ex_w, ex_o, ws_logits, args.workspace.counters, args.idx,
                            args.wts, facts.sms, use_pdl, stream);
                    }} else if (64 >= min_grid) {{""",
                )
            if rel == UP and warps != 20:
                anchor = "    (k_fmt == ExpertFormat::q5_k || k_fmt == ExpertFormat::q6_k) ? 16 : 20;"
                src = replace(
                    src,
                    anchor,
                    f"    k_fmt == ExpertFormat::iq4_xs ? {warps} :\n" + anchor,
                )
        src = adaptive(
            rel,
            src,
            {
                "taper": 1.0,
                "trim": 0.5,
                "prune": 1.6,
                "lean": 0.5,
                "scoretrim": 0.5,
                "s8trim": 0.5,
                **dict.fromkeys(PACKED, 0.5),
                "fixed": 0.0,
                "fulltree": 0.0,
                "fulltreeaudit": 0.0,
                "graphseven": 0.0,
            }.get(case, 0.0),
        )
        if case in COALESCED:
            src = handoff(rel, src)
        if case in GRAPH_IO:
            from branch_graph import capture_io

            src = capture_io(rel, src, case != "graphin")
        if case in PREFAULT and rel == PLE:
            src = replace(
                src,
                "#include <thread>",
                "#include <thread>\n#include <chrono>\n#include <cstdio>",
            )
            src = replace(
                src,
                "    prefaulter_.start(std::move(ranges));",
                r"""    const auto begin = std::chrono::steady_clock::now();
    prefaulter_.start(std::move(ranges));
    while (prefaulter_.active()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto ms = std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now() - begin).count();
    std::fprintf(stderr,"[ple-ready] %zu %zu %.3f\n",
                 prefaulter_.prefaulted_bytes(), total_bytes, ms);""",
            )
        if case == "spin" and rel == DEVICE:
            marker = "    CUDA_CHECK(cudaSetDevice(device_index));"
            src = replace(
                src,
                marker,
                marker
                + "\n    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));",
            )
        if case in STASHED and rel == GDN:
            from branch_kernels import stash

            src = stash(src, case != "register")
        if case in UP_CASES and rel == UP:
            from branch_kernels import gate_up

            src = gate_up(src, case == "pairedload")
        if case in ("warp", "stripe", "ahead", "lean"):
            from branch_kernels import stripe, warp

            src = warp(rel, src)
            if case != "warp" and rel == KERNEL:
                src = stripe(src)
        if case in ("ahead", "lean") and rel == DOWN:
            from branch_kernels import prefetch

            src = prefetch(src)
        if case in ("score", "scoretrim") and rel == INDEX:
            from branch_kernels import tree_score

            src = tree_score(src)
        if case in INDEX_CASES and rel == INDEX:
            from branch_kernels import branch_index

            src = branch_index(src)
        if case in GDN_CASES:
            from branch_kernels import pack_gdn

            src = pack_gdn(rel, src, case != "contiguous")
        if case in DELTA_CASES:
            from branch_delta import change

            src = change(
                rel,
                src,
                case in ("deltaaudit", "rollaudit", "carryaudit", *CONV_AUDIT),
                case in HELD_CASES,
            )
        if case in PANEL_CASES:
            from branch_panel import stage

            src = stage(rel, src, case in ("panelaudit", "carryaudit", *CONV_AUDIT))
        if case in MIX_CASES:
            from branch_panel import mix

            src = mix(rel, src, case == "mixaudit")
        if case in STATIC_CASES and rel == GDN:
            from branch_delta import specialize

            src = specialize(src, STATIC_CASES[case])
        if case in SPLITS:
            from branch_kernels import split_projection

            src = split_projection(rel, src, SPLITS[case])
        if case == "rank32" and rel == DRAFT:
            src = replace(
                src,
                "constexpr int k_min_selector_top_k = 16;",
                "constexpr int k_min_selector_top_k = 32;",
            )
        if case == "window" and rel == DRAFT:
            # Only the five draft attention layers use a narrower view.
            # Keep the KV address ring, RoPE positions and target intact.
            src = replace(
                src,
                "const int sliding = cfg.use_sliding_window ? cfg.sliding_window : 0;",
                "const int sliding = cfg.use_sliding_window ? std::min(1024, cfg.sliding_window) : 0;",
            )
        if case in ("root", "depth") and rel == WALK:
            first, later = (1.0, 0.7) if case == "root" else (0.7, 1.0)
            src = replace(
                src,
                "tree_policy == 3 ? 0.80f : 1.0f",
                f"tree_policy == 3 ? (slot == 0 ? {first}f : {later}f) : 1.0f",
            )
        if case in SHORTLIST and rel == DRAFT_HEADER:
            # Leave the target vocabulary and selector unchanged. The draft
            # can still back off to larger tiers on out-of-list observations.
            src = replace(
                src,
                "k_shortlist_tier0 = 65536;",
                f"k_shortlist_tier0 = {SHORTLIST[case]};",
            )
        if case in WIDE_START and rel == SPEC:
            # A strong match can still take the cheap eight-row direct path.
            src = replace(
                src,
                "if (match < 12) return 0;",
                f"if (match < {WIDE_START[case]}) return 0;",
            )
        if case == "pipe" and rel == DOWN:
            from branch_kernels import pipe_down

            src = pipe_down(src)
        if case in ("s8", "s8trim", "tile") and rel == DOWN:
            from branch_kernels import int_down

            src = int_down(src)
        if case in ("deep", "broad", "local", "early"):
            temp, depth = {
                "deep": (1.0, 1.0),
                "broad": (0.65, 0.85),
                "local": (0.9, 0.93),
                "early": (0.8, 0.95),
            }[case]
            if rel == WALK:
                src = replace(
                    src, "tree_policy == 3 ? 0.80f", f"tree_policy == 3 ? {temp}f"
                )
                src = replace(
                    src, "tree_policy == 3 ? 0.95f", f"tree_policy == 3 ? {depth}f"
                )
            if case in ("local", "early"):
                if rel == SPEC:
                    src = replace(
                        src, "if (ctx < 6) continue;", "if (ctx < 4) continue;"
                    )
                    src = replace(
                        src, "if (match < 12) return 0;", "if (match < 10) return 0;"
                    )
                    src = replace(src, "!width && match >= 12", "!width && match >= 10")
                    src = replace(src, "double best = 0.55;", "double best = 0.37;")
                if rel == WALK:
                    src = replace(src, "suffix[0] >= 6", "suffix[0] >= 4")
                    src = replace(src, "suffix[0] - 5", "suffix[0] - 3")
                    src = replace(src, "suffix[0] - 4", "suffix[0] - 2")
        return src.encode("utf8")

    return transform


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "builds", nargs="+", choices=[*CASES, *(c + "-replay" for c in CASES)]
    )
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    for name in args.builds:
        suffix = "-replay" if name.endswith("-replay") else ""
        case = name.removesuffix("-replay")
        build(
            ("packed" if case in PACKED else "lattice") + suffix,
            args.test,
            customize=custom(case),
            output=name,
            test_gdn=case in STASHED,
        )
