"""Build opt-in SM89 decode experiments against the pinned Seppia controls."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from zipfile import ZipFile

from build_seppia_controls import ARCHIVE, DIGEST, REV, SRC, Q, compile_variant, edit

SPEC = Q + "qwen4_spec.cpp"
WALK = "src/models/common/dflash2_kernels.cu"
HEADER = "src/models/common/dflash2.h"
DRAFT = "src/models/common/dflash2.cpp"
L0 = "tests/l0/dflash2_kernels.cpp"


def curve():
    edit(
        HEADER,
        "float c0_ratio = 0.0f);",
        "float c0_ratio = 0.0f, bool use_curve = false);",
    )
    edit(
        DRAFT,
        "v.step_cost_ratio, v.c0_ratio);",
        "v.step_cost_ratio, v.c0_ratio, true);",
    )
    edit(WALK, "float c0_ratio) {", "float c0_ratio, bool use_curve) {", 2)
    edit(
        WALK,
        "sparse_probs_out, step_cost_ratio, c0_ratio);",
        "sparse_probs_out, step_cost_ratio, c0_ratio, use_curve);",
    )
    # Median total round time in ms on the 4080, normalized by width two.
    # Pool widths 3/4 and compare all prefixes, including the zero-draft case.
    edit(
        WALK,
        """                    if (adaptive) {
                        bellman_step(max_prob,""",
        """                    if (adaptive && use_curve && slots == 7 && temperature <= 0.0f) {
                        if (slot == 0 && c0_ratio > 0.0f) best_rate = 8.25f / 7.15f;
                        cum_surv *= max_prob;
                        exp_toks += cum_surv;
                        const float cost = slot == 0 ? 8.25f : slot <= 2 ? 8.99f :
                            slot == 3 ? 9.52f : slot == 4 ? 9.89f : slot == 5 ? 10.28f : 10.93f;
                        const float rate = exp_toks * (8.25f / cost);
                        if (rate > best_rate) {
                            best_rate = rate;
                            best_k = slot + 1;
                        }
                    } else if (adaptive) {
                        bellman_step(max_prob,""",
    )
    edit(
        L0,
        "float temp) {\n        DeviceArray<float> u_dev",
        "float temp, bool curve = false) {\n        DeviceArray<float> u_dev",
    )
    edit(L0, "step_cost, c0);", "step_cost, c0, curve);")
    marker = "    SEPPIA_TEST_CHECK(run_adaptive(decay_u, 0.095f, 0.80f, 0.8f) == 2);"
    edit(
        L0,
        marker,
        marker
        + """
    SEPPIA_TEST_CHECK(run_adaptive(decay_u, 0.095f, 0.80f, 0.0f, true) == 3);
    SEPPIA_TEST_CHECK(run_adaptive(decay_u, 0.095f, 0.80f, 0.8f, true) == 2);
    SEPPIA_TEST_CHECK(run_adaptive(flat_u, 0.095f, 0.80f, 0.0f, true) == 0);
    SEPPIA_TEST_CHECK(run_adaptive(sharp_u, 0.095f, 0.80f, 0.0f, true) == slots);
    SEPPIA_TEST_CHECK(run_adaptive(flat_u, 0.0f, 0.80f, 0.0f, true) == slots);""",
    )


def timing():
    edit(
        SPEC,
        "#include <cstring>",
        "#include <chrono>\n#include <cstdio>\n#include <cstring>",
    )
    edit(
        SPEC,
        "    drafter.set_sampling(",
        """    using Timer = std::chrono::steady_clock;
    struct Round {
        int width;
        int emitted;
        double draft;
        double verify;
    };
    std::vector<Round> measurements;
    measurements.reserve(static_cast<std::size_t>(std::min(max_new_tokens, 8192)));
    auto start_round = Timer::now();
    auto draft_end = start_round;
    auto record = [&](int width, int emitted) {
        const auto done = Timer::now();
        measurements.push_back({width, emitted,
            std::chrono::duration<double, std::micro>(draft_end - start_round).count(),
            std::chrono::duration<double, std::micro>(done - draft_end).count()});
        start_round = done;
    };
    drafter.set_sampling(""",
    )
    edit(
        SPEC,
        "            if (constraint != nullptr && k_draft > 0) {",
        "            draft_end = Timer::now();\n            if (constraint != nullptr && k_draft > 0) {",
    )
    edit(
        SPEC,
        "                if (constraint != nullptr) constraint->accept(single_tok);",
        "                record(1, 1);\n                if (constraint != nullptr) constraint->accept(single_tok);",
    )
    edit(
        SPEC,
        "            next_tok = state_->host_accept_pinned->next;",
        "            next_tok = state_->host_accept_pinned->next;\n            record(m, accepted + 1);",
    )
    marker = "    return stats;\n}\n\n}  // namespace seppia::models::qwen4"
    edit(
        SPEC,
        marker,
        r"""    for (const auto& r : measurements) {
        std::fprintf(stderr, "[width] %d %d %.2f %.2f\n", r.width, r.emitted, r.draft, r.verify);
    }
"""
        + marker,
    )


def suffix(guard):
    """Count the cost of wide rounds, including state replay on partial matches."""
    if guard:
        edit(
            DRAFT,
            "if (temperature <= 0.0f) return strong_suffix_match(0.0f);",
            """if (temperature <= 0.0f) {
            auto match = strong_suffix_match(0.0f);
            if (match && match->match_len >= 12) return match;
            return std::nullopt;
        }""",
        )
        marker = "    std::optional<draft::SuffixMatch> lookup_override(float temperature) const noexcept {"
        edit(
            DRAFT,
            marker,
            """    int wide_draft_tokens(std::span<int32_t> tokens, float temperature) const noexcept override {
        if (temperature > 0.0f) return 0;
        const int limit = std::min({wide_max_tokens_, aimd_.window_tokens(),
                                    static_cast<int>(tokens.size())});
        if (limit < draft::k_suffix_aimd_min_tokens) return 0;
        const auto m = suffix_.lookup_wide(tokens.first(static_cast<std::size_t>(limit)));
        if (m.match_len < 12 || m.count < draft::k_suffix_aimd_min_tokens) return 0;
        return m.count;
    }

"""
            + marker,
        )
    edit(
        SPEC,
        "#include <cstring>",
        "#include <chrono>\n#include <cstdio>\n#include <cstring>",
    )
    marker = "    const int wide_chunk_cap = prefill_chunk_cap();"
    edit(
        SPEC,
        marker,
        """    using Timer = std::chrono::steady_clock;
    int wide_rounds = 0;
    int wide_proposed = 0;
    int wide_accepted = 0;
    int wide_replays = 0;
    double wide_ms = 0.0;
    auto start_wide = Timer::now();
"""
        + marker,
    )
    edit(
        SPEC,
        "            k_draft = wide_k;",
        """            start_wide = Timer::now();
            k_draft = wide_k;""",
    )
    marker = "            accepted = wv.accepted;"
    edit(
        SPEC,
        marker,
        marker
        + """
            ++wide_rounds;
            wide_proposed += wide_k;
            wide_accepted += accepted;""",
    )
    marker = "                round_taps_ptr = replay_wide_accepted("
    edit(SPEC, marker, "                ++wide_replays;\n" + marker)
    marker = "        for (int i = 0; i <= keep_acc; ++i) {"
    edit(
        SPEC,
        marker,
        """        if (is_wide) {
            wide_ms += std::chrono::duration<double, std::milli>(Timer::now() - start_wide).count();
        }
"""
        + marker,
    )
    marker = "    return stats;\n}\n\n}  // namespace seppia::models::qwen4"
    edit(
        SPEC,
        marker,
        r"""    std::fprintf(stderr, "[suffix] %d %d %d %d %.3f\n", wide_rounds, wide_proposed,
                 wide_accepted, wide_replays, wide_ms);
"""
        + marker,
    )


def tests():
    def run(*args):
        subprocess.run(args, cwd=SRC, check=True)

    run("cmake", "-S", ".", "-B", "build", "-DSEPPIA_BUILD_TESTS=ON")
    data = subprocess.check_output(
        ["ctest", "--test-dir", "build", "-L", "cpu", "--show-only=json-v1"], cwd=SRC
    )
    targets = ["test_" + t["name"] for t in json.loads(data)["tests"]]
    assert targets
    run(
        "cmake",
        "--build",
        "build",
        "--target",
        *targets,
        "test_dflash2_kernels",
        "-j",
        "6",
    )
    run(
        "ctest",
        "--test-dir",
        "build",
        "--output-on-failure",
        "-R",
        "^(" + "|".join(t[5:] for t in targets) + "|dflash2_kernels)$",
    )


def audit_selector():
    obj = SRC / "build/CMakeFiles/seppia_models_common.dir" / (WALK + ".obj")
    stats = subprocess.check_output(
        ["cuobjdump", "--dump-resource-usage", obj], text=True
    )
    asm = subprocess.check_output(["cuobjdump", "--dump-sass", obj], text=True)
    resources = re.findall(r"Function [^\n]*selector_walk_kernel.*\n\s*(REG:.*)", stats)
    kernels = [
        s
        for s in asm.split("Function : ")[1:]
        if "selector_walk_kernel" in s.splitlines()[0]
    ]
    assert len(kernels) == len(resources) == 3
    assert all("LOCAL:0 " in s and "STACK:0 " in s for s in resources)
    assert not any(re.search(r"\b(?:STL|LDL)\b", s) for s in kernels)
    print("Selector, no local loads or stores", resources)


def build(case, test):
    with ZipFile(ARCHIVE) as z:
        originals = {
            p: z.read(f"seppia-{REV}/{p}") for p in (SPEC, WALK, HEADER, DRAFT, L0)
        }
    for path, content in originals.items():
        if (SRC / path).read_bytes() != content:
            raise ValueError(f"Refusing to overwrite changed {path}")
    try:
        if case == "clock":
            timing()
        if case in ("curve", "guard"):
            curve()
        if case in ("suffix", "guard"):
            suffix(case == "guard")
        subprocess.run(
            [sys.executable, "scripts/perf_lint.py", "--strict"], cwd=SRC, check=True
        )
        compile_variant(case)
        if case in ("curve", "guard"):
            audit_selector()
        if test:
            tests()
    finally:
        for path, content in originals.items():
            if (SRC / path).read_bytes() != content:
                (SRC / path).write_bytes(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument(
        "cases", nargs="+", choices=("stock", "clock", "curve", "suffix", "guard")
    )
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected archive. Run build_seppia_controls.py first.")
    args = parser.parse_args()
    for case in args.cases:
        build(case, args.test)
