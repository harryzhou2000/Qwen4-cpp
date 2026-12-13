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


def build(controls=False, wide=False, recurrent=False):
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
    if controls or wide or recurrent:
        subprocess.run(
            ["git", "apply", "--no-index", ROOT / "scripts/qwen4-control.patch"],
            cwd=OUT,
            check=True,
        )
        if "verify_pin" not in (OUT / "engine_iq.cu").read_text(encoding="utf8"):
            raise RuntimeError("Control patch was skipped")
        exe = EXE.with_name("qwen4_fast_iq_control.exe")
    if wide or recurrent:
        shutil.copyfile(ROOT / "scripts/prefill_expert.cuh", OUT / "prefill_expert.cuh")
        subprocess.run(
            ["git", "apply", "--no-index", ROOT / "scripts/qwen4-wide.patch"],
            cwd=OUT,
            check=True,
        )
        if "k_expert_s8tc_wide" not in (OUT / "engine_iq.cu").read_text(
            encoding="utf8"
        ):
            raise RuntimeError("Wide expert patch was skipped")
        exe = EXE.with_name("qwen4_fast_iq_wide.exe")
    if recurrent:
        # The upstream --no-wy flag also disables the FP16 projection
        # workspace. Change only the GDN dispatch in a separate executable.
        path = OUT / "engine_iq.cu"
        text = path.read_text(encoding="utf8")
        cond = "if (!is_verify && B >= 64 && d_wy_W != nullptr)"
        if text.count(cond) != 1:
            raise RuntimeError("Unexpected GDN dispatch")
        path.write_text(text.replace(cond, "if (false)"), encoding="utf8")
        exe = EXE.with_name("qwen4_fast_iq_recurrent.exe")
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
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--controls", action="store_true")
    profiles.add_argument("--wide", action="store_true")
    profiles.add_argument("--recurrent", action="store_true")
    args = parser.parse_args()
    build(args.controls, args.wide, args.recurrent)
