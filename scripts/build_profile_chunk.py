"""Compile a separate SM89 test worker using qwen4_fast's existing 2048-row chunk."""

import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1] / ".runtime"
src = root / "cache-build/qwen4_fast-9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc"
out = root / "profile32"
out.mkdir(exist_ok=True)
code = (src / "engine_iq.cu").read_text(encoding="utf8")
old = "pf_chunk = (req_max_seq <= 262144) ? 2048 : ((req_max_seq <= 524544) ? 1024 : 512);"
assert code.count(old) == 1
cu = out / "engine_iq_pf2048.cu"
cu.write_text(code.replace(old, "pf_chunk = 2048;"), encoding="utf8")
subprocess.run(
    [
        "nvcc",
        "-O3",
        "-std=c++17",
        "--use_fast_math",
        "-I",
        str(src),
        "-gencode",
        "arch=compute_89,code=sm_89",
        cu.name,
        "-lcublas",
        "-o",
        str(root / "qwen4_cache/qwen4_fast_iq_pf2048.exe"),
    ],
    cwd=out,
    check=True,
)
