"""Build diagnostic-only workers for crossed replay of captured native token IDs."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import build_prefill as q
from build_seppia_controls import ARCHIVE, DIGEST, REV, SRC, compile_variant, edit
from build_seppia_decode import (
    DRAFT,
    HEADER,
    L0,
    SPEC,
    WALK,
    audit_selector,
    curve,
    suffix,
)

WORK = q.RUNTIME / "prefill/replay"


def include():
    header = (Path(__file__).parent / "replay_ids.h").resolve().as_posix()
    return f'#define REPLAY_ROOT "{WORK.as_posix()}/"\n#include "{header}"\n'


def qwen():
    # Start from the clean patched wide worker in an independent scratch tree.
    out = WORK / "csrc"
    shutil.copytree(q.SOURCE, out, dirs_exist_ok=True)
    shutil.copyfile(q.ROOT / "scripts/prefill_expert.cuh", out / "prefill_expert.cuh")
    for name in ("prefill", "control", "wide"):
        subprocess.run(
            ["git", "apply", "--no-index", q.ROOT / f"scripts/qwen4-{name}.patch"],
            cwd=out,
            check=True,
        )
    p = out / "engine_iq.cu"
    code = include() + p.read_text(encoding="utf8")
    for old, new in (
        (
            "        out.push_back(anchor);",
            """        ReplayIds replay(max_new, VOCAB_SIZE);
        if (replay.active && use_sampling) std::abort();
        anchor = replay.choose(0, anchor);
        out.push_back(anchor);""",
        ),
        (
            "pred = verify_ids[cur];",
            "pred = replay.choose(out.size() + n_acc, verify_ids[cur]);",
        ),
        (
            "emitted[n_acc++] = pred;",
            """emitted[n_acc++] = pred;
                    if (!replay.ids.empty() && out.size() + n_acc == replay.ids.size()) break;""",
        ),
        (
            "emitted[k] = verify_ids[k];",
            """emitted[k] = replay.choose(out.size() + k, verify_ids[k]);
                        if (!replay.ids.empty() && out.size() + k + 1 == replay.ids.size()) break;""",
        ),
        ("verify_ids[k] == draft_blk[k + 1]", "emitted[k] == draft_blk[k + 1]"),
        (
            "            total_acc += n_acc;",
            """            total_acc += n_acc;
            replay.count(T, got_lookup, is_tree_step);""",
        ),
        (
            "        avg_accept = (steps > 0)",
            """        for (const auto id : out) {
            if (id < 0 || id >= VOCAB_SIZE) std::abort();
            replay.produced.push_back(static_cast<int32_t>(id));
        }
        replay.save();
        avg_accept = (steps > 0)""",
        ),
    ):
        if code.count(old) != 1:
            raise ValueError((old, code.count(old)))
        code = code.replace(old, new)
    p.write_text(code, encoding="utf8", newline="\n")
    subprocess.run(
        [
            "nvcc",
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "-I.",
            "-arch=sm_89",
            "engine_iq.cu",
            "-lcublas",
            "-o",
            WORK / "q-replay.exe",
        ],
        cwd=out,
        check=True,
    )


def seppia(case):
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected Seppia source")
    internal = "src/models/qwen4/qwen4_internal.h"
    with ZipFile(ARCHIVE) as z:
        files = {
            p: z.read(f"seppia-{REV}/{p}")
            for p in (SPEC, internal, DRAFT, HEADER, L0, WALK)
        }
    for path, buf in files.items():
        if (SRC / path).read_bytes() != buf:
            raise ValueError(f"Expected a pristine {path}")
    try:
        if case == "guard":
            curve()
            suffix(True)
        # Make the choice at each actual slice, so early exit, window adaptation
        # and recurrent replay see the same acceptance decisions as the client.
        edit(
            internal,
            "                                    draft::Drafter& drafter);",
            "                                    draft::Drafter& drafter, std::span<const int32_t> tape);",
        )
        edit(
            SPEC,
            "TokenConstraint* constraint, draft::Drafter& drafter) {",
            "TokenConstraint* constraint, draft::Drafter& drafter, std::span<const int32_t> tape) {",
        )
        edit(
            SPEC,
            "modifier, constraint, drafter);",
            """modifier, constraint, drafter,
                replay.ids.empty() ? std::span<const int32_t>{}
                                   : std::span<const int32_t>(replay.ids).subspan(replay.produced.size()));""",
        )
        edit(
            SPEC,
            "const int32_t target_tok = state_->host_draft_tokens_pinned[j];",
            """const int32_t target_tok = tape.empty() ? state_->host_draft_tokens_pinned[j]
                                                    : tape[static_cast<std::size_t>(r)];""",
        )
        marker = '#include "models/qwen4/qwen4_internal.h"'
        edit(SPEC, marker, marker + "\n" + include())
        marker = "    if (constraint != nullptr) constraint->accept(anchor);"
        edit(
            SPEC,
            marker,
            """    ReplayIds replay(max_new_tokens, model_.vocab_size);
    if (replay.active && (constraint != nullptr || sampler.params.temperature > 0.0f)) std::abort();
    anchor = replay.choose(0, anchor);
    replay.produced.push_back(anchor);
"""
            + marker,
        )
        edit(SPEC, "const int32_t single_tok =", "int32_t single_tok =")
        marker = (
            "                if (constraint != nullptr) constraint->accept(single_tok);"
        )
        edit(
            SPEC,
            marker,
            """                single_tok = replay.choose(replay.produced.size(), single_tok);
                replay.produced.push_back(single_tok);
                replay.count(1);
"""
            + marker,
        )
        marker = "        for (int i = 0; i < accepted; ++i) {"
        edit(
            SPEC,
            marker,
            """        replay.count(k_draft + 1, is_wide);
        if (!is_wide && !replay.ids.empty()) {
            const size_t base = replay.produced.size();
            accepted = 0;
            while (accepted < k_draft &&
                   batch_tokens[static_cast<size_t>(accepted + 1)] ==
                       replay.ids.at(base + static_cast<size_t>(accepted))) ++accepted;
            next_tok = replay.ids.at(base + static_cast<size_t>(accepted));
        }
"""
            + marker,
        )
        marker = "        stats.generated_tokens += emit_n;"
        edit(
            SPEC,
            marker,
            marker
            + """
        replay.produced.insert(replay.produced.end(), committed.begin(), committed.begin() + emit_n);""",
        )
        marker = "    return stats;\n}\n\n}  // namespace seppia::models::qwen4"
        edit(SPEC, marker, "    replay.save();\n" + marker)
        subprocess.run(
            [sys.executable, "scripts/perf_lint.py", "--strict"], cwd=SRC, check=True
        )
        name = ("s" if case == "seppia" else case) + "-replay"
        compile_variant(name)
        if case == "guard":
            audit_selector()
        shutil.copy2(SRC / (name + ".exe"), WORK / (name + ".exe"))
    finally:
        for path, buf in files.items():
            if (SRC / path).read_bytes() != buf:
                (SRC / path).write_bytes(buf)
        # Keep the ordinary CMake target free of replay instrumentation.
        subprocess.run(
            ["cmake", "--build", "build", "--target", "seppia", "-j", "6"],
            cwd=SRC,
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", nargs="+", choices=["qwen", "seppia", "guard"])
    WORK.mkdir(exist_ok=True, parents=True)
    for name in parser.parse_args().builds:
        if name == "qwen":
            qwen()
        else:
            seppia(name)
