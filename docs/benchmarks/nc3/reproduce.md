# Reproduce the single-GPU Cascade 3 run

The original resident baseline used local Seppia revision `4be626a`. For the published source and current measurements start with the [expert spill and DFlash2 instructions](spill/reproduce.md). The engine runs natively on Windows. Docker runs only the isolated Python grader and the command that extracts the pinned Django source tree. No HTTP listener or remote inference is involved.

## Build and verify the target

In a Visual Studio x64 developer shell, put Ninja, CMake and CUDA on PATH. Start in the Seppia checkout. The recorded build used Windows, MSVC 19.42, CUDA 13.5, SM89, Release, driver 610.88 and a modified 32 GiB GeForce RTX 4080. Make sure device 0 in PCI bus order is the intended card.

```powershell
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
$env:PYTHONUTF8 = "1"
$engine = $PWD.Path
cmake -S . -B build/sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/sm89 -j 3 --target seppia test_models_nemotronh test_text_tokenizer test_models_qwen4 test_fastpath_contracts test_kernels_mul1 test_kernels_nemotronh_mamba test_model_contract_nemotronh
$exe = Join-Path $engine "build/sm89/seppia.exe"
```

Switch to the Qwen4-cpp checkout in that shell. The local runner used Python 3.13.7. The pinned [target](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8/tree/e776cfd4361a83563554633360e9875053786152) contains three safetensors shards with mixed projection widths. Download only missing packs. The `tokenizer` pack is used by the benchmark to reconstruct the original Qwen4-sized Django excerpts. Seppia reads the NC3 tokenizer from the target.

```powershell
python -m pip install huggingface-hub==1.33.0 tokenizers==0.23.3 Jinja2==3.1.6 numpy==2.5.5
python scripts/download_model.py nc3-exl3
python scripts/download_model.py nc3-exl3 --verify
python scripts/download_model.py tokenizer
$model = (Resolve-Path "models/nc3/targets/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8").Path
$env:SEPPIA_MODEL_PATH = $model
& $exe plan $model --ctx 81920 --max-batch 1 --quant kv=bf16 --checkpoint-slots 4 --cache-isolation tenant --kv-disk off
ctest --test-dir "$engine/build/sm89" -R '^(models_nemotronh|text_tokenizer|models_qwen4|fastpath_contracts|kernels_mul1|kernels_nemotronh_mamba|model_contract_nemotronh)$' --output-on-failure
```

Inspect the fitted context. The static `plan --json` value of `checkpoint_slots` is a capability indicator on this base. The runtime sizes the actual pool after loading. Look for `batch pool slots=1 ckpt=4` and `kv_pages=5120/5120` in the cached Django logs. The runner checks those values. Check that `model_contract_nemotronh` actually ran. CTest can report success when the L1 test skips a missing model. For a quick single prompt see `docs/NEMOTRONH.md` in Seppia.

## Run the measurements

Use a fresh work directory per build and KV policy. Raw prompts, outputs, traces, logs and hashes remain under the ignored `.runtime` directory. Running with `--resume` checks the binary hash, CLI arguments, device, input definitions and output digest. Reverify the target when changing weights in place. The optional Windows guard checks commit headroom, stops just its own child under memory pressure and retries. Omit it on other systems. Set `--device` if your 4080 is at another PCI-ordered index.

```powershell
$work = Join-Path $PWD.Path ".runtime/nc3-native"
foreach ($job in "proof","edges","coding","humaneval") {
    python scripts/nc3_bench.py $job --bin $exe --work $work --windows-guard --resume
    if ($LASTEXITCODE) { throw "Stage failed $job" }
}
python scripts/nc3_bench.py grade --work $work --controls
python scripts/nc3_bench.py reasoning --bin $exe --work $work --windows-guard --resume
python scripts/nc3_bench.py coding --kv int8 --bin $exe --work "$work-int8" --windows-guard --resume
python scripts/nc3_bench.py humaneval --kv int8 --bin $exe --work "$work-int8" --windows-guard --resume
python scripts/nc3_bench.py grade --work "$work-int8" --controls
& $exe validate $model --ctx 4096 --prefill-chunk 128 --quant kv=bf16 --no-cuda-graphs --compare-logits "$work/proof.bin"
& $exe validate $model --ctx 4096 --prefill-chunk 128 --quant kv=bf16 --no-cuda-graphs --verify-path "$work/he-out.json"
```

* `proof` renders six prompts with the model template and records prefill and eight decode rows of 131,072 logits. It checks rendered token IDs against Jinja and Hugging Face Tokenizers, finite values, greedy token consistency and byte equality between graph-enabled and eager traces.
* `edges` constructs exact 511, 512, 513, 1,024 and 2,048-token prefixes of real Django code, then compares 128 and 2,048-token prefill chunks. `edges.json` includes the next unused logit row. This compares two native paths.
* `coding` checks every [pilot prompt hash](../coding/pilot.json), tokenization, decoded text, graph use, counters and actual checkpoint hits. It exercises three HumanEval prompts, cap sensitivity, a replay and three Django cases. `summarize` recomputes `coding.json` offline from those outputs. The INT8 repeat uses a separate `--work` path. [CopyStats](../../../scripts/hybrid_copies.py) counts repeated 512-character windows and finds the longest nonoverlapping repeated substring in each answer after generation.
* `reasoning` uses the open thinking block on HumanEval 0, 32 and 161. It checks the split between reasoning and answer text, with 3,072 generated tokens per prompt. These are diagnostics and stay outside the pass@1 score.
* `humaneval` evaluates all 164 prompts once apiece, in groups of eight sequential requests per model load. `grade` runs the shared [grader](../../../scripts/he_grade.py) in disposable unprivileged containers with no network, a read-only filesystem and strict resource limits. It runs five controls with `--controls`. Program hashes include the extracted solution and the test harness. A cached grade is specific to the program and pinned Python image. Use a fresh directory to re-execute all programs.

The driver downloads [HumanEval at b9453e8](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz) when absent. It verifies the archive and serialized dataset digests. [The source extractor](../../../scripts/swe_pilot.py) reads the issue from [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) and uses `git archive` on the pinned task image at Django revision [14d026c](https://github.com/django/django/tree/14d026cccb144c6877294ba4cd4e03ebf0842498). No reference patch or generated trajectory is included in the source prefix.

For the host-memory fallback check, run the following in the same Windows shell after `coding`. It limits pinning for this subprocess only. Check the performance log for `nemotronh_pageable_io(x1)`.

```powershell
python -c "import os, subprocess, sys; sys.exit(subprocess.call(sys.argv[1:], env=dict(os.environ, SEPPIA_HOST_PIN_LIMIT_MB='0')))" $exe validate $model --ctx 4096 --prefill-chunk 128 --quant kv=bf16 --prompts "$work/he.json" --gen-tokens 512 --temperature 0 --json "$work/fallback-out.json"
python -c "import json, pathlib, sys; read=lambda p: [r['token_ids'] for r in json.loads(pathlib.Path(p).read_bytes())['items']]; assert read(sys.argv[1]) == read(sys.argv[2])" "$work/he-out.json" "$work/fallback-out.json"
```

To compare the two recorded scores, run this Python snippet from the benchmark checkout. For fresh runs, point the two reads at the respective work directories' `humaneval.json` files.

```python
import json
from pathlib import Path

d = Path("docs/benchmarks/nc3")
bf, i8 = [json.loads((d / name).read_bytes()) for name in ("humaneval.json", "humaneval-int8.json")]
assert bf["kv"] == "bf16" and i8["kv"] == "int8"
assert all(bf[k] == i8[k] for k in ("binary_sha256", "source", "image", "gpu"))
assert all([t["id"] for t in r["tasks"]] == list(range(164)) for r in (bf, i8))
def passes(run):
    return {t["id"] for t in run["tasks"] if t["result"] == "pass"}

print("Gained with INT8", sorted(passes(i8) - passes(bf)))
print("Lost with INT8", sorted(passes(bf) - passes(i8)))
print("Same extracted program", sum(a["program"] == b["program"] for a, b in zip(bf["tasks"], i8["tasks"])))
```

## Check the logits independently

Use a CUDA PyTorch environment in the same shell, with only the 4080 visible. The recorded environment used PyTorch 2.14.1+cu130, NumPy 2.5.5 and safetensors 0.8.0. Run the oracle separately from Seppia. The longer replay used about 22 GiB of Windows commit. The [reference](../../../scripts/nc3_reference.py) implements [NVIDIA's model equations](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/69f8b672dd1512d2c3025183798d2276ef400c52) and decodes the [EXL3 trellis](https://github.com/turboderp-org/exllamav3/blob/030a1bd4e710207af7d1020d59dfc69eece2b337/tests/testlib/trellis.py) independently. It reads checkpoint tensors directly, uses FP32 reductions and evaluates the same prefix and generated token IDs as the native run. Only the trace reader is shared with the benchmark driver.

```powershell
python scripts/nc3_reference.py $model "$work/proof.bin" --also "$work/eager.bin" "$work/split.bin" "$work/int8.bin" --summary "$work/bf16-control.json"
python scripts/nc3_reference.py $model "$work/int8.bin" --kv int8 --summary "$work/ref-int8.json"
python scripts/nc3_reference.py $model "$work/edge-128.bin" --also "$work/edge-2048.bin" --summary "$work/ref-edges.json"
```

The next two diagnostics include FP8. The script writes the summaries before returning a nonzero status if any trace misses mean cosine greater than 0.99 or mean forward KL below 0.10 nats. The recorded FP8 runs missed the cosine requirement. `--also` requires identical prompt and decode IDs. When a different platform produces different tokens, run one trace at a time.

```powershell
python scripts/nc3_reference.py $model "$work/proof.bin" --also "$work/eager.bin" "$work/split.bin" "$work/int8.bin" "$work/fp8.bin" --summary "$work/ref-bf16.json"
python scripts/nc3_reference.py $model "$work/fp8.bin" --kv fp8 --summary "$work/ref-fp8.json"
```

## Additional regression checks

From the Seppia checkout, check both kernels with `compute-sanitizer --tool memcheck --error-exitcode 64 build/sm89/test_kernels_mul1.exe --fast`. Repeat for `test_kernels_nemotronh_mamba.exe` and for `synccheck` and `racecheck`. For the full Linux lint check on a host with many processes, run in a private PID namespace with an init process that reaps children. The short synthetic profiler tests can miss their children if polling every system process outlasts the workload.

```bash
CUDA_VISIBLE_DEVICES='' unshare --map-current-user --fork --pid --mount-proc /usr/libexec/docker/docker-init -- python3 scripts/premerge_gate.py --mode lint
```

This command uses the host's user systemd manager for the upstream cgroup tests and does not require a GPU. The Windows lint suite includes Linux filesystem mocks. Use the Linux invocation for that part of the gate.
