"""Build and validate Seppia's opt-in IQ4 sparse indexer rollback experiment."""

import argparse
import csv
import hashlib
import re
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

from build_seppia_controls import ARCHIVE, DIGEST, REV, SRC, Q, compile_variant, edit
from build_seppia_decode import (
    DRAFT,
    HEADER,
    L0,
    SPEC,
    WALK,
    audit_selector,
    curve,
    tests,
)

KERNEL = "src/kernels/attn/qsa_indexer.cu"
ARGS = "src/kernels/attn/gqa_qsa.h"
INTERNAL = Q + "qwen4_internal.h"
FORWARD = Q + "qwen4_forward.cpp"
INIT = Q + "qwen4.cpp"
TEST = "tests/l0/kernels_gqa_qsa.cpp"
FILES = (KERNEL, ARGS, INTERNAL, FORWARD, INIT, TEST, SPEC, DRAFT, HEADER, L0, WALK)


@contextmanager
def pristine(files=FILES):
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected Seppia source archive")
    with ZipFile(ARCHIVE) as z:
        originals = {p: z.read(f"seppia-{REV}/{p}") for p in files}
    for path, content in originals.items():
        if (SRC / path).read_bytes() != content:
            raise ValueError(f"Refusing to overwrite changed {path}")
    try:
        yield
    finally:
        for path, content in originals.items():
            if (SRC / path).read_bytes() != content:
                (SRC / path).write_bytes(content)


def tail():
    edit(
        ARGS,
        "float* k_raw_tail = nullptr;",
        """float* k_raw_tail = nullptr;
    float* prefix_tails = nullptr;""",
    )
    edit(
        KERNEL,
        "                                 uint8_t* __restrict__ k_pool_fp8) {",
        """                                 uint8_t* __restrict__ k_pool_fp8,
                                 float* __restrict__ prefix_tails) {""",
    )
    # All warps read the old tail before warp zero overwrites it. Slot j stores
    # the group ending after j+1 kept rows. The full-width result is already live.
    marker = """    __syncthreads();
    if (warp == 0) qsa_save_tail_warp(k_idx_raw, compress_ratio, tokens, p0, k_raw_tail, lane);"""
    edit(
        KERNEL,
        marker,
        """    if (prefix_tails != nullptr) {
        constexpr int r = k_qsa_compress_ratio;
        for (int j = warp; j < tokens - 1; j += k_append_nw) {
            const int used = static_cast<int>((p0 + j + 1) % r);
#pragma unroll
            for (int slot = 0; slot < r; ++slot) {
                float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (slot < used) {
                    const int row = j + 1 - used + slot;
                    if (row < 0) {
                        val = *reinterpret_cast<const float4*>(
                            k_raw_tail + slot * k_qsa_head_dim + 4 * lane);
                    } else {
                        float x[4];
                        load_bf16x4(k_idx_raw + row * k_qsa_head_dim + 4 * lane, x);
                        val = make_float4(x[0], x[1], x[2], x[3]);
                    }
                }
                *reinterpret_cast<float4*>(prefix_tails +
                    (j * r + slot) * k_qsa_head_dim + 4 * lane) = val;
            }
        }
    }
"""
        + marker,
    )
    edit(
        KERNEL,
        "append.k_raw_tail, append.k_pool_fp8);",
        "append.k_raw_tail, append.k_pool_fp8, append.prefix_tails);",
        2,
    )
    edit(
        KERNEL,
        "    if (!can_fuse) {",
        """    SEPPIA_CHECK(!append.prefix_tails ||
                 (can_fuse && append.compress_ratio == k_qsa_compress_ratio && append.tokens <= 8),
                 "QSA prefix snapshots require fused width <= 8 and ratio 4");
    if (!can_fuse) {""",
    )
    edit(
        INTERNAL,
        "float* qsa_k_tail[kv::k_max_full_visits]{};",
        """float* qsa_k_tail[kv::k_max_full_visits]{};
    float* qsa_tail_snap[kv::k_max_full_visits]{};""",
    )
    for path, end in ((INTERNAL, ";"), (FORWARD, " {")):
        edit(
            path,
            " " * 44 + "bool sparse_qsa) const" + end,
            " " * 44 + "bool sparse_qsa, bool record_snapshots) const" + end,
        )
    edit(
        FORWARD,
        "pos_dev, mrope_thw, is_prefill, sparse_qsa)",
        "pos_dev, mrope_thw, is_prefill, sparse_qsa, record_snapshots)",
    )
    edit(
        FORWARD,
        "        app.k_raw_tail = state_->qsa_k_tail[full_idx];",
        """        app.k_raw_tail = state_->qsa_k_tail[full_idx];
        if (record_snapshots) app.prefix_tails = state_->qsa_tail_snap[full_idx];""",
    )
    edit(
        INIT,
        "const int num_regions = 2 * state_->num_gdn",
        "const int num_regions = state_->num_full + 2 * state_->num_gdn",
    )
    marker = "        const std::size_t rb_off = model::bump_offset("
    edit(
        INIT,
        marker,
        """        const std::size_t ts_off = model::bump_offset(
            b, static_cast<std::size_t>(state_->num_full) * k_rec_snap_slots * tail_b,
            k_align_bytes);
"""
        + marker,
    )
    marker = "        state_->dev_rollback_regions ="
    edit(
        INIT,
        marker,
        """        for (int f = 0; f < state_->num_full; ++f) {
            const auto off = ts_off + static_cast<std::size_t>(f) * k_rec_snap_slots * tail_b;
            state_->qsa_tail_snap[f] = reinterpret_cast<float*>(state_->snap_arena.at(off));
            push_region(state_->qsa_tail_snap[f], state_->qsa_k_tail[f], tail_b / sizeof(float), false);
        }
"""
        + marker,
    )


def fork_shared():
    # Reuse Seppia's fork/join events for the shared expert on the 76-SM 4080.
    # The routed experts stay on the main stream.
    edit(
        FORWARD,
        "state_->aux_stream && cfg_.facts.sms >= 100",
        "state_->aux_stream && cfg_.facts.sms >= 76",
    )


def exposure():
    edit(SPEC, "#include <cstring>", "#include <cstdio>\n#include <cstring>")
    marker = "    drafter.set_sampling("
    edit(
        SPEC,
        marker,
        """    int partial = 0;
    int exposed = 0;
"""
        + marker,
    )
    marker = "                rollback_recurrent_to(keep_acc);"
    # A committed partial group requires one or more current proposal rows.
    # If a full proposal also stays in this group, all needed slots are valid.
    edit(
        SPEC,
        marker,
        """                ++partial;
                const auto end = round_pos + keep_acc + 1;
                if (end % 4 != 0 && end / 4 != (round_pos + k_draft + 1) / 4) ++exposed;
"""
        + marker,
    )
    marker = "    return stats;\n}\n\n}  // namespace seppia::models::qwen4"
    edit(
        SPEC,
        marker,
        r"""    std::fprintf(stderr, "[tail] %d %d %d\n", static_cast<int>(stats.rounds), partial, exposed);
"""
        + marker,
    )


def audit():
    obj = SRC / "build/CMakeFiles/seppia_kernels_attn.dir" / (KERNEL + ".obj")
    stats = subprocess.check_output(
        ["cuobjdump", "--dump-resource-usage", obj], text=True
    )
    asm = subprocess.check_output(["cuobjdump", "--dump-sass", obj], text=True)
    name = "gqa_pack_and_index_append_kernel"
    resources = re.findall(r"Function [^\n]*" + name + r".*\n\s*(REG:.*)", stats)
    kernels = [s for s in asm.split("Function : ")[1:] if name in s.splitlines()[0]]
    assert len(kernels) == len(resources) == 2
    assert all("LOCAL:0 " in s and "STACK:0 " in s for s in resources)
    assert not any(re.search(r"\b(?:STL|LDL)\b", s) for s in kernels)
    print("Fused append, no local loads or stores", resources)


def differential():
    marker = "}  // namespace\n\nint main("
    source = Path(__file__).with_name("check_qsa_tail.cpp").read_text()
    edit(TEST, marker, source + "\n" + marker)
    marker = "    GpuContext gpu;\n\n    if (argc > 1"
    edit(
        TEST,
        marker,
        """    GpuContext gpu;

    if (argc > 1 && (std::strcmp(argv[1], "--tail") == 0 ||
                     std::strcmp(argv[1], "--tail-profile") == 0)) {
        check_tail_rejection(gpu, std::strcmp(argv[1], "--tail-profile") == 0);
        return 0;
    }
    if (argc > 1""",
    )
    tests()
    subprocess.run(
        ["cmake", "--build", "build", "--target", "test_kernels_gqa_qsa", "-j", "6"],
        cwd=SRC,
        check=True,
    )
    exe = SRC / "build/test_kernels_gqa_qsa.exe"
    result = subprocess.check_output([exe, "--tail"], cwd=SRC, text=True)
    rows = [
        s.split()[1].split(",")
        for s in result.splitlines()
        if s.startswith("[tail-case]")
    ]
    assert len(rows) == 224 and all(r[-2:] == ["0", "0"] for r in rows)
    for fmt, off, width, keep, bad, pool, *_ in rows:
        end = int(off) + int(keep)
        expected = int(end % 4 != 0 and end // 4 != (int(off) + int(width)) // 4)
        assert int(bad) == int(pool) == expected
    print("Tail failures", sum(int(r[4]) for r in rows), "-> 0 of", len(rows))
    with (
        Path(__file__).resolve().parents[1] / "docs/benchmarks/coding/qsa-tail-test.csv"
    ).open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "kv",
                "offset",
                "width",
                "keep",
                "old_tail_bad",
                "old_pool_bad",
                "new_tail_bad",
                "new_pool_bad",
            ]
        )
        writer.writerows(rows)
    subprocess.run([exe], cwd=SRC, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cases", nargs="+", choices=["tail", "tailcurve", "tailfork", "observe"]
    )
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    for case in args.cases:
        with pristine():
            if case != "observe":
                tail()
            if case in ("tailcurve", "tailfork"):
                curve()
            if case == "tailfork":
                fork_shared()
            exposure()
            subprocess.run(
                [sys.executable, "scripts/perf_lint.py", "--strict"],
                cwd=SRC,
                check=True,
            )
            compile_variant(case)
            if case != "observe":
                audit()
                if args.test:
                    differential()
            if case in ("tailcurve", "tailfork"):
                audit_selector()
