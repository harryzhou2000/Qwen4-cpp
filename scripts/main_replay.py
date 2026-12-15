"""Export an isolated pinned Seppia diagnostic tree for greedy, fixed-ID replay."""

import argparse
import io
import subprocess
import zipfile
from pathlib import Path

from fork_results import (
    MAIN_BUILDS,
    MERGED_WY,
    ORDERED_SPARSE,
    ROOT,
    RUNTIME,
    UPSTREAM_MAIN,
)

OFFLOAD_BUILDS = (
    "6156af6ad80e21e8f6c1a204f96cf3000c64a5a8",
    "2e3fec58979086c6c13e09b1922a237bc07e0716",
)
OFFLOAD_CURRENT = (
    "40ce0740cc988f578a4ccd7182c0555a5b7420e0",
    "c502159b74bb0840304ec46303c1419e15480878",
)
REPLAY_BUILDS = (*MAIN_BUILDS, *OFFLOAD_BUILDS, *OFFLOAD_CURRENT)


def offload_pair(revision, arm):
    for pair in (OFFLOAD_BUILDS, OFFLOAD_CURRENT):
        if revision == pair[int(arm != "main")]:
            return pair
    raise ValueError(f"Unexpected engine revision for {arm}: {revision}")


def replace(path, old, new):
    text = path.read_text(encoding="utf8")
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence in {path} of {old!r}")
    path.write_text(text.replace(old, new), encoding="utf8", newline="\n")


def draft_control(dst, *, keep_int4):
    """Select an ordinary Q6_K shortlist and optionally restore INT8 projections."""
    path = dst / "src/models/common/dflash2.cpp"
    if not keep_int4:
        for fmt, dim in (
            ("weight_format", "cfg.intermediate_size"),
            ("weight_format_", "inter"),
        ):
            replace(
                path,
                f"""    const bool use_int4_g32_heavy =
        {fmt} != weights::DenseFormat::bf16 && (hidden % 128) == 0 && (q_dim % 128) == 0 &&
        ({dim} % 128) == 0;""",
                "    const bool use_int4_g32_heavy = false;",
            )
    marker = "    if (shared_.unembed.format == weights::DenseFormat::q6_k && shared_.unembed.cols == 2048 &&"
    text = path.read_text(encoding="utf8")
    start = text.index(marker)
    stop = text.index("    cuda::sync_setup(stream);", start)
    assert "kernels::repack_q6k_to_q4_tiles" in text[start:stop]
    projections = "int4_g32" if keep_int4 else "int8"
    if keep_int4:
        marker = "    const int heavy_grp = use_int4_g32_heavy ? 32 : 128;"
        # Guard only the loader. The scratch estimator uses a different weight_format variable.
        marker += "\n\n    for (int l = 0; l < cfg_.num_layers; ++l) {"
        replace(
            path,
            marker,
            '    SEPPIA_CHECK(use_int4_g32_heavy, "Expected grouped INT4 draft");\n'
            + marker,
        )
    replace(
        path,
        text[start:stop],
        f"""    SEPPIA_CHECK(weight_format_ == weights::DenseFormat::int8 &&
                 shared_.unembed.format == weights::DenseFormat::q6_k, "Expected INT8 draft and Q6_K head");
    std::fprintf(stderr, "[replay-draft] projections={projections} shortlist=q6_k\\n");
""",
    )


def record_routes(dst):
    """Add a synchronous router trace to an isolated replay. Discard timings."""
    qwen = dst / "src/models/qwen4"
    marker = "    int32_t* dev_tokens = nullptr;"
    replace(
        qwen / "internal.h", marker, marker + "\n    int32_t* trace_routes = nullptr;"
    )
    marker = "        const std::size_t o_tok = model::bump_offset(b, k_max_decode_m * sizeof(int32_t), k_align_bytes);"
    replace(
        qwen / "qwen4.cpp",
        marker,
        marker
        + """
        const auto o_routes = model::bump_offset(b, 40 * 64 * sizeof(int32_t), k_align_bytes);""",
    )
    marker = "        state_->dev_tokens = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_tok));"
    replace(
        qwen / "qwen4.cpp",
        marker,
        marker
        + """
        state_->trace_routes = reinterpret_cast<int32_t*>(state_->fixed_io_arena.at(o_routes));""",
    )
    marker = "            kernels::dense::router(rcall, cfg_.facts, cfg_.profile.precision.paths, c.stream);"
    replace(
        qwen / "forward.cpp",
        marker,
        marker
        + """
            if (tokens == 8) {
                const auto layer = &lw - weights_->layers.data();
                if (layer < 0 || layer >= 40 || shape.top_k != 8 || shape.experts != 256) std::abort();
                CUDA_CHECK(cudaMemcpyAsync(state_->trace_routes + 64 * layer, top_idx.data,
                                           64 * sizeof(int32_t), cudaMemcpyDeviceToDevice, c.stream));
            }""",
    )
    marker = "    ReplayIds replay(max_new_tokens, model_.vocab_size);"
    replace(
        qwen / "spec.cpp",
        marker,
        marker
        + """
    std::ofstream routes;
    if (replay.active) {
        if (model_.num_layers != 40) std::abort();
        routes.open(REPLAY_ROOT "routes.bin", std::ios::binary | std::ios::trunc);
        if (!routes) std::abort();
    }""",
    )
    marker = "        replay.count(is_tree ? k_max_decode_m : k_draft + 1, is_wide, is_tree);"
    replace(
        qwen / "spec.cpp",
        marker,
        marker
        + """
        if (replay.active && is_tree) {
            std::array<int32_t, 40 * 64> rows{};
            CUDA_CHECK(cudaMemcpyAsync(rows.data(), state_->trace_routes, sizeof(rows),
                                       cudaMemcpyDeviceToHost, stream_.get()));
            auto done = cuda::Event::create();
            done.record(stream_.get());
            cuda::sync_diagnostic(done);
            routes.write(reinterpret_cast<const char*>(rows.data()), sizeof(rows));
            if (!routes) std::abort();
        }""",
    )


def cache_report(dst):
    """Read aggregate remap counts around decode in a separate untimed build."""
    spec = dst / "src/models/qwen4/spec.cpp"
    marker = "    ReplayIds replay(max_new_tokens, model_.vocab_size);"
    replace(
        spec,
        marker,
        marker
        + """
    auto read_counters = [&]() {
        std::array<kernels::moe::cache::Stats, 40> counters{};
        if (!replay.active) return counters;
        if (weights_->layers.size() != counters.size()) std::abort();
        for (std::size_t i = 0; i < counters.size(); ++i) {
            const auto& table = weights_->layers[i].moe.cache;
            if (!table.active() || !table.stats || table.plane_count != 2) std::abort();
            CUDA_CHECK(cudaMemcpyAsync(&counters[i], table.stats, sizeof(counters[i]),
                                       cudaMemcpyDeviceToHost, stream_.get()));
        }
        auto done = cuda::Event::create();
        done.record(stream_.get());
        cuda::sync_diagnostic(done);
        return counters;
    };
    const auto before_decode = read_counters();""",
    )
    marker = "    replay.save();"
    replace(
        spec,
        marker,
        marker
        + """
    if (replay.active) {
        if (replay.ids.empty() || replay.rounds != replay.trees) std::abort();
        const auto after_decode = read_counters();
        std::ofstream counts(REPLAY_ROOT "cache-counts.csv", std::ios::trunc);
        counts << "layer,slots,stride,hits,misses\\n";
        for (std::size_t i = 0; i < after_decode.size(); ++i) {
            const auto& t = weights_->layers[i].moe.cache;
            counts << i << ',' << t.live_slots << ','
                   << t.planes[0].stride_bytes + t.planes[1].stride_bytes << ','
                   << after_decode[i].hits - before_decode[i].hits << ','
                   << after_decode[i].misses - before_decode[i].misses << '\\n';
        }
        counts.close();
        if (!counts) std::abort();
    }""",
    )


def export(
    repo, dst, *, revision=UPSTREAM_MAIN, disable_repacks=False, q6_shortlist=False
):
    if revision not in REPLAY_BUILDS:
        raise ValueError("Unsupported replay revision")
    if revision != UPSTREAM_MAIN and (disable_repacks or q6_shortlist):
        raise ValueError("The draft controls are pinned to 48f951d")
    dst.mkdir(parents=True, exist_ok=False)
    data = subprocess.check_output(
        ["git", "-C", repo, "archive", "--format=zip", revision]
    )
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(dst)
    if disable_repacks or q6_shortlist:
        draft_control(dst, keep_int4=q6_shortlist)
    head = dst / "src/kernels/head"
    spec = dst / "src/models/qwen4/spec.cpp"
    select = head / "select.cu"
    # Pass at most eight forced winners by value with the existing selector launch.
    for path, indent, default in (
        (head / "head.h", 31, " = nullptr"),
        (select, 31, ""),
    ):
        marker = " " * indent + "int32_t* emitted_out, Stream stream)"
        replace(
            path,
            marker,
            marker[:-1]
            + f", const int32_t* tape{default}, int count"
            + (" = 0" if default else "")
            + ")",
        )
    marker = "__global__ void __launch_bounds__(32)\nverify_accept_tree_greedy_kernel("
    replace(
        select,
        marker,
        "struct Tape { int32_t ids[8]; int n; };\n" + marker + "Tape tape, ",
    )
    replace(
        select,
        "const int32_t pred = target_argmax[cur];",
        "const int32_t pred = accepted < tape.n ? tape.ids[accepted] : target_argmax[cur];",
    )
    marker = "    verify_accept_tree_greedy_kernel<<<1, 32, 0, stream>>>("
    replace(
        select,
        marker,
        """    Tape forced{};
    forced.n = std::min(count, 8);
    for (int i = 0; i < forced.n; ++i) forced.ids[i] = tape[i];
"""
        + marker
        + "forced, ",
    )
    marker = '#include "models/qwen4/internal.h"'
    replace(
        spec,
        marker,
        marker
        + f'\n#define REPLAY_ROOT "{RUNTIME.as_posix()}/prefill/replay/"\n'
        + f'#include "{ROOT.as_posix()}/scripts/replay_ids.h"',
    )
    marker = "    if (constraint != nullptr) constraint->accept(anchor);"
    replace(
        spec,
        marker,
        """    ReplayIds replay(max_new_tokens, model_.vocab_size);
    if (replay.active && (constraint || sampler.params.temperature > 0.0f)) std::abort();
    anchor = replay.choose(0, anchor);
    replay.produced.push_back(anchor);
"""
        + marker,
    )
    marker = (
        "                if (constraint != nullptr) constraint->accept(single_tok);"
    )
    replace(
        spec,
        marker,
        """                single_tok = replay.choose(replay.produced.size(), single_tok);
                replay.produced.push_back(single_tok);
                replay.count(1);
"""
        + marker,
    )
    call = "                    state_->dev_emitted, stream_.get());"
    source = spec.read_text(encoding="utf8")
    if "state_->dev_argmax, tree_spec_dev, accept," in source:
        call = (
            "                    state_->dev_argmax, tree_spec_dev, accept, state_->dev_tree_commit,\n"
            "                    emitted, stream_.get());"
        )
    elif "direct ? io.emitted" in source:
        call = (
            "                    state_->dev_tree_commit, direct ? io.emitted : state_->dev_emitted,\n"
            "                    stream_.get());"
        )
    replace(
        spec,
        call,
        call[:-2]
        + """,
                    replay.ids.empty() ? nullptr : replay.ids.data() + replay.produced.size(),
                    replay.ids.empty() ? 0 : rem_gen);""",
    )
    # Update the suffix policy only after comparing the forced winners.
    replace(
        spec, "    drafter.on_wide_round(k_draft, out.accepted);", "    (void)drafter;"
    )
    marker = "        for (int i = 0; i < accepted; ++i) {\n            committed["
    replace(
        spec,
        marker,
        """        replay.count(is_tree ? k_max_decode_m : k_draft + 1, is_wide, is_tree);
        if (!is_tree && !replay.ids.empty()) {
            const auto base = replay.produced.size();
            accepted = 0;
            while (accepted < k_draft && accepted + 1 < rem_gen &&
                   batch_tokens[static_cast<std::size_t>(accepted + 1)] ==
                       replay.ids.at(base + static_cast<std::size_t>(accepted))) ++accepted;
            next_tok = replay.ids.at(base + static_cast<std::size_t>(accepted));
        }
        if (is_wide) drafter.on_wide_round(k_draft, accepted);
"""
        + marker,
    )
    marker = "        stats.generated_tokens += emit_n;"
    replace(
        spec,
        marker,
        marker
        + """
        replay.produced.insert(replay.produced.end(), committed.begin(), committed.begin() + emit_n);""",
    )
    marker = "    return stats;\n}\n\n}  // namespace seppia::models::qwen4"
    replace(spec, marker, "    replay.save();\n" + marker)
    if revision in (ORDERED_SPARSE, MERGED_WY):
        # Allow recording real sampled completions. Forcing IDs still requires greedy verification.
        replace(
            spec,
            "if (replay.active && (constraint || sampler.params.temperature > 0.0f))",
            "if (replay.active && (constraint || (!replay.ids.empty() && sampler.params.temperature > 0.0f)))",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--revision", choices=REPLAY_BUILDS, default=UPSTREAM_MAIN)
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument(
        "--record-routes",
        action="store_true",
        help="Synchronously record 40-layer eight-row expert choices. Never time this binary.",
    )
    diagnostics.add_argument(
        "--cache-report",
        action="store_true",
        help="Read expert cache counters before and after decode. Never time this binary.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--plain-draft",
        action="store_true",
        help="Force INT8 heavy projections and a Q6_K draft shortlist",
    )
    group.add_argument(
        "--q6-shortlist",
        action="store_true",
        help="Keep upstream INT4 heavy projections but use a Q6_K draft shortlist",
    )
    args = parser.parse_args()
    export(
        args.repo,
        args.destination,
        revision=args.revision,
        disable_repacks=args.plain_draft,
        q6_shortlist=args.q6_shortlist,
    )
    if args.record_routes:
        record_routes(args.destination)
    if args.cache_report:
        cache_report(args.destination)
