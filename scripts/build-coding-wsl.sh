#!/usr/bin/env bash
# Run in Ubuntu WSL from the repository root after build-qwen4-cache.ps1.
set -eu
out="$PWD/.runtime/coding"
src="$PWD/.runtime/cache-build/qwen4_fast-9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc"
mkdir -p "$out/wheels"
python3 -m pip install --target "$out/pylibs" --no-deps tokenizers==0.23.3 jinja2==3.1.6 markupsafe==3.0.4
python3 -m pip download -d "$out/wheels" --no-deps nvidia-cuda-nvcc==13.5.79 nvidia-cuda-crt==13.5.79 nvidia-cuda-runtime==13.5.76 nvidia-cublas==13.11.0.59 nvidia-cuda-cccl==13.3.5.0.6 nvidia-nvvm==13.5.79 nvidia-cuda-nvrtc==13.5.79
for f in "$out"/wheels/*.whl; do
    unzip -qo "$f" 'nvidia/cu13/*' -d "$out/toolkit"
done
cuda="$out/toolkit/nvidia/cu13"
export LD_LIBRARY_PATH="$cuda/lib:${LD_LIBRARY_PATH:-}"
"$cuda/bin/nvcc" -O3 -std=c++17 --use_fast_math -I"$src" -I"$cuda/include/cccl" -gencode arch=compute_89,code=sm_89 "$src/engine_iq.cu" -L"$cuda/lib" -Xlinker "-rpath=$cuda/lib" -l:libcublas.so.13 -o "$out/qwen4_fast_iq135"
ldd "$out/qwen4_fast_iq135"
