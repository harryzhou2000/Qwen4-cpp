"""Build matched diagnostic binaries from a pinned archive with MSVC, Ninja and CUDA."""

import hashlib
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / ".runtime"
SRC = ROOT / "seppia-ab"
REV = "a0e33c296326dffbea5f23d7e76ab29b635fe69f"
ARCHIVE = ROOT / "seppia-ab.zip"
DIGEST = "0cecc868f0fe3f1cd956b7c3900dfcae7979d9555cfe25cda51e240c5b96cfee"
Q = "src/models/qwen4/"
G = "src/kernels/gdn/"


def edit(path, old, new, count=1):
    p = SRC / path
    s = p.read_text(encoding="utf8")
    if s.count(old) != count:
        raise ValueError((path, old, s.count(old)))
    p.write_text(s.replace(old, new), encoding="utf8", newline="\n")


def compile_variant(tag):
    subprocess.run(
        ["cmake", "--build", "build", "--target", "seppia", "-j", "6"],
        cwd=SRC,
        check=True,
    )
    shutil.copy2(SRC / "build/seppia.exe", SRC / f"{tag}.exe")


def variants():
    forward = Q + "qwen4_forward.cpp"
    check = "if (m < 64 || w.rows < 64 || w.cols < 256"
    # Force the existing BF16 linear fallback for quantized prefill only on SM89.
    edit(forward, check, "if (true || m < 64 || w.rows < 64 || w.cols < 256")
    compile_variant("bf16prefill")
    edit(forward, "if (true || m < 64 || w.rows < 64 || w.cols < 256", check)

    # Keep live FP32 GDN state at full precision across partial acceptance.
    edit(Q + "qwen4.cpp", "rec_elems * sizeof(__half)", "rec_elems * sizeof(float)")
    edit(
        Q + "qwen4.cpp",
        "reinterpret_cast<__half*>(state_->snap_arena.at(rs_off",
        "reinterpret_cast<float*>(state_->snap_arena.at(rs_off",
    )
    edit(Q + "qwen4.cpp", "rec_elems, true);", "rec_elems, false);")
    edit(
        Q + "qwen4_internal.h",
        "vector<__half*> gdn_rec_snap",
        "vector<float*> gdn_rec_snap",
    )
    edit(forward, "__half* const rec_snap", "float* const rec_snap")
    edit(forward, "recurrent_step_fused_snap16(", "recurrent_step_fused(")
    recur = G + "recurrent.cu"
    edit(
        recur,
        "__half* __restrict__ state_snapshots",
        "float* __restrict__ state_snapshots",
    )
    edit(
        recur,
        "store_state<__half>(state_snapshots",
        "store_state<float>(state_snapshots",
        2,
    )
    for file in (G + "gdn.h", recur):
        p = SRC / file
        text = p.read_text(encoding="utf8")
        start = text.index("bool recurrent_step_fused_norm_gated_q8(")
        suffix = text[start:]
        assert suffix.count("__half* state_snapshots") == 1
        suffix = suffix.replace("__half* state_snapshots", "float* state_snapshots")
        suffix = suffix.replace(
            "recurrent_step_fused_snap16(shape", "recurrent_step_fused(shape"
        )
        p.write_text(text[:start] + suffix, encoding="utf8", newline="\n")
    compile_variant("snap32")


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        urlretrieve(f"https://codeload.github.com/sfumato-ai/seppia/zip/{REV}", ARCHIVE)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected Seppia archive")
    SRC.mkdir(exist_ok=True)
    with ZipFile(ARCHIVE) as z:
        for item in z.infolist():
            p = SRC / item.filename.removeprefix(f"seppia-{REV}/")
            if not item.is_dir() and (not p.exists() or p.read_bytes() != z.read(item)):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(item))
    subprocess.run(
        [
            "cmake",
            "-S",
            ".",
            "-B",
            "build",
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=89",
            "-DSEPPIA_BUILD_TESTS=OFF",
        ],
        cwd=SRC,
        check=True,
    )
    compile_variant("stock")
    variants()
