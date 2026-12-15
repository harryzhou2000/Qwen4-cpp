"""Export a pinned Seppia tree with one prefill dispatch decision changed."""

import argparse
import hashlib
import io
import subprocess
import zipfile
from pathlib import Path

from fork_results import PREFILL_CONTROLS, UPSTREAM_GDN, UPSTREAM_PREFILL, UPSTREAM_WY
from main_replay import replace

SOURCES = {
    "onepart": "src/kernels/dense/s8tc.cu",
    "rounded": "src/kernels/dense/s8tc.cu",
    "selective": "src/kernels/dense/s8tc.cu",
    "chunk32": "src/models/qwen4/forward.cpp",
}


def export(repo, destination, revision, kind="onepart"):
    """Reuse either the unsplit weight converter or the workspace-free GDN kernel."""
    if revision not in PREFILL_CONTROLS[kind]:
        raise ValueError(f"Unsupported {kind} control for {revision}")
    blob = subprocess.check_output(
        ["git", "-C", repo, "archive", "--format=zip", revision]
    )
    destination.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        archive.extractall(destination)
    path = destination / SOURCES[kind]
    if kind in ("onepart", "rounded"):
        replace(
            path,
            "    const int target_ctas = std::max(1, device_sms() * 2);",
            "    const int target_ctas = 1;",
        )
    if kind == "selective":
        # Let the original dispatch choose the arithmetic but always use one CTA per tile.
        replace(path, "if (k_splits == 1) {", "if (k_splits >= 1) {")
        replace(
            path,
            "out_scales, int rows, int cols) {",
            "out_scales, int rows, int cols, bool rounded) {",
        )
        replace(path, "w.rows, w.cols);", "w.rows, w.cols, k_splits > 1);")
    if kind in ("rounded", "selective"):
        for j in (0, 1):
            direct = f"(448.0f / amax{j})"
            reciprocal = f"(1.0f / __fmul_rn(amax{j}, 1.0f / 448.0f))"
            replace(
                path,
                direct,
                reciprocal
                if kind == "rounded"
                else f"(rounded ? {reciprocal} : {direct})",
            )
    if kind == "chunk32":
        replace(
            path,
            "const std::size_t wy_bytes = kernels::gdn::prefill_workspace_bytes(shape, tokens);",
            "const std::size_t wy_bytes = 0;",
        )
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--kind", choices=SOURCES, default="onepart")
    parser.add_argument(
        "--revision",
        choices=(UPSTREAM_PREFILL, UPSTREAM_GDN, UPSTREAM_WY),
        default=UPSTREAM_PREFILL,
    )
    args = parser.parse_args()
    print(
        SOURCES[args.kind],
        export(args.repo, args.destination, args.revision, args.kind),
    )
