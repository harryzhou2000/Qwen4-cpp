"""Export a pinned Seppia tree with one prefill dispatch decision changed."""

import argparse
import hashlib
import io
import subprocess
import zipfile
from pathlib import Path

from fork_results import UPSTREAM_GDN, UPSTREAM_PREFILL
from main_replay import replace

SOURCES = {
    "onepart": "src/kernels/dense/s8tc.cu",
    "chunk32": "src/models/qwen4/forward.cpp",
}


def export(repo, destination, revision, kind="onepart"):
    """Reuse either the unsplit weight converter or the workspace-free GDN kernel."""
    if revision not in (UPSTREAM_PREFILL, UPSTREAM_GDN):
        raise ValueError("Expected a pinned upstream revision with split-K dispatch")
    if kind == "chunk32" and revision != UPSTREAM_GDN:
        raise ValueError("Use the parallel GDN revision for the chunk32 diagnostic")
    blob = subprocess.check_output(
        ["git", "-C", repo, "archive", "--format=zip", revision]
    )
    destination.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        archive.extractall(destination)
    path = destination / SOURCES[kind]
    if kind == "onepart":
        replace(
            path,
            "    const int target_ctas = std::max(1, device_sms() * 2);",
            "    const int target_ctas = 1;",
        )
    else:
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
        "--revision", choices=(UPSTREAM_PREFILL, UPSTREAM_GDN), default=UPSTREAM_PREFILL
    )
    args = parser.parse_args()
    print(
        SOURCES[args.kind],
        export(args.repo, args.destination, args.revision, args.kind),
    )
