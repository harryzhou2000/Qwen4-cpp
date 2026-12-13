"""Build the opt-in qwen4_fast prefill worker in a private source copy."""

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
REV = "9f4f8e7915a6c1ba014269e7958241ff3fecb8ea"
SOURCE = RUNTIME / f"cache-build/qwen4_fast-{REV}/csrc"
OUT = RUNTIME / "prefill/csrc"
EXE = RUNTIME / "qwen4_cache/qwen4_fast_iq_tuned.exe"


def build(controls=False):
    if "saved_tokens_total - reused_before" not in (SOURCE / "engine_iq.cu").read_text(
        encoding="utf8"
    ):
        raise RuntimeError("Build the pinned worker with build-qwen4-cache.ps1 first")
    shutil.copytree(SOURCE, OUT, dirs_exist_ok=True)
    subprocess.run(
        ["git", "apply", "--no-index", ROOT / "scripts/qwen4-prefill.patch"],
        cwd=OUT,
        check=True,
    )
    if "--pf-queries" not in (OUT / "engine_iq.cu").read_text(encoding="utf8"):
        raise RuntimeError("Prefill patch was skipped")
    exe = EXE
    if controls:
        subprocess.run(
            ["git", "apply", "--no-index", ROOT / "scripts/qwen4-control.patch"],
            cwd=OUT,
            check=True,
        )
        if "verify_pin" not in (OUT / "engine_iq.cu").read_text(encoding="utf8"):
            raise RuntimeError("Control patch was skipped")
        exe = EXE.with_name("qwen4_fast_iq_control.exe")
    subprocess.run(
        [
            "nvcc",
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "-I.",
            "-gencode",
            "arch=compute_89,code=sm_89",
            "engine_iq.cu",
            "-lcublas",
            "-o",
            exe,
        ],
        cwd=OUT,
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", action="store_true")
    build(parser.parse_args().controls)
