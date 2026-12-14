"""Export an isolated pinned Seppia diagnostic tree for greedy, fixed-ID replay."""

import argparse
import io
import subprocess
import zipfile
from pathlib import Path

from fork_results import ROOT, RUNTIME, UPSTREAM_MAIN, UPSTREAM_SHORTLIST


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


def export(
    repo, dst, *, revision=UPSTREAM_MAIN, disable_repacks=False, q6_shortlist=False
):
    if revision not in (UPSTREAM_MAIN, UPSTREAM_SHORTLIST):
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
    replace(
        spec,
        "                    state_->dev_emitted, stream_.get());",
        """                    state_->dev_emitted, stream_.get(),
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--revision", choices=(UPSTREAM_MAIN, UPSTREAM_SHORTLIST), default=UPSTREAM_MAIN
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
