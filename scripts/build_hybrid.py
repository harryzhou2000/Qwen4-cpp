"""Build the IQ4 hybrid workers incrementally in a separate SM89 tree."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from build_qsa_tail import INTERNAL, fork_shared, pristine, tail
from build_replay import WORK, instrument_replay
from build_seppia_controls import ARCHIVE, REV, SRC, edit
from build_seppia_decode import DRAFT, HEADER, WALK
from build_seppia_tree import SHARED, TREE_FILES, selector, test_selector
from seppia_tree_verify import verify
from tree_path_order import path_order

ROOT = SRC.parent / "hybrid-build"
SCRIPTS = Path(__file__).resolve().parent


def hint():
    marker = "    virtual void set_sampling("
    edit(
        SHARED,
        marker,
        "    virtual void set_suffix(const int32_t*, Stream) {}\n" + marker,
    )
    edit(
        HEADER,
        "    int32_t draft_count;",
        "    int32_t draft_count;\n    int32_t suffix[8];",
    )
    marker = "    void set_sampling(int32_t top_k, float top_p) noexcept override;"
    edit(
        HEADER,
        marker,
        "    void set_suffix(const int32_t* hint, Stream stream) override;\n" + marker,
    )
    marker = "void DFlash2::set_sampling("
    edit(
        DRAFT,
        marker,
        """void DFlash2::set_suffix(const int32_t* hint, Stream stream) {
    CUDA_CHECK(cudaMemcpyAsync(params_dev_->suffix, hint, sizeof(params_dev_->suffix),
                               cudaMemcpyHostToDevice, stream));
}

"""
        + marker,
    )
    edit(
        HEADER,
        "int tree_policy = 0);",
        "int tree_policy = 0, const int32_t* suffix = nullptr);",
    )
    edit(
        DRAFT,
        "v.c0_ratio, v.tree_policy);",
        "v.c0_ratio, v.tree_policy, v.params->suffix);",
    )
    edit(WALK, "int tree_policy) {", "int tree_policy, const int32_t* suffix) {", 2)
    edit(WALK, "c0_ratio, tree_policy);", "c0_ratio, tree_policy, suffix);")


def stage(case, customize=None):
    replay = case.endswith("-replay")
    with pristine(TREE_FILES):
        tail()
        fork_shared()
        selector(1)
        path_order()
        test_selector()
        hint()
        if replay:
            instrument_replay(case, INTERNAL, lambda: verify(replay=True))
        else:
            verify()
        if case != "base":
            from hybrid_patch import transform

            transform(
                "repair"
                if case in ("widecheck", "headcheck")
                else case.removesuffix("-replay"),
                replay,
            )
            if case == "widecheck":
                from wide_check import instrument

                instrument()
            if case == "headcheck":
                from wide_mma import batched

                batched(False, True)
        with ZipFile(ARCHIVE) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                rel = info.filename.removeprefix(f"seppia-{REV}/")
                out = ROOT / rel
                if not out.resolve().is_relative_to(ROOT.resolve()):
                    raise ValueError(rel)
                content = (
                    (SRC / rel).read_bytes() if rel in TREE_FILES else z.read(info)
                )
                if rel == "src/kernels/dense/gemv.cu":
                    from wide_mma import kernel

                    content = kernel(content.decode("utf8")).encode("utf8")
                if customize is not None:
                    content = customize(rel, content)
                if not out.exists() or out.read_bytes() != content:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(content)


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def build(case, test, *, customize=None, output=None, test_gdn=False):
    stage(case, customize)
    run(sys.executable, "scripts/perf_lint.py", "--strict")
    if not (ROOT / "build/build.ninja").exists():
        run(
            "cmake",
            "-S",
            ".",
            "-B",
            "build",
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=89",
            "-DSEPPIA_BUILD_TESTS=ON",
        )
    run("cmake", "--build", "build", "--target", "seppia", "-j", "6")
    if test:
        import build_seppia_decode as controls

        run(
            "cl",
            "/nologo",
            "/EHsc",
            "/std:c++20",
            "/Fo:build/check_lookup.obj",
            "/Fe:build/check_lookup.exe",
            SCRIPTS / "check_lookup.cpp",
        )
        run(ROOT / "build/check_lookup.exe")
        controls.SRC = ROOT
        controls.audit_selector()
        controls.tests()
        targets = ("test_kernels_gqa_qsa", "test_kernels_moe_experts")
        if test_gdn:
            targets += ("test_kernels_gdn",)
        for name in targets:
            run("cmake", "--build", "build", "--target", name, "-j", "6")
            run(ROOT / "build" / (name + ".exe"))
    if case != "base":
        dest = WORK if case.endswith("-replay") else SRC
        dest.mkdir(exist_ok=True, parents=True)
        shutil.copy2(ROOT / "build/seppia.exe", dest / ((output or case) + ".exe"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    from hybrid_patch import POLICIES

    p.add_argument(
        "cases",
        nargs="+",
        choices=[
            "base",
            "widecheck",
            "headcheck",
            *POLICIES,
            *(c + "-replay" for c in POLICIES),
        ],
    )
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    for variant in args.cases:
        build(variant, args.test)
