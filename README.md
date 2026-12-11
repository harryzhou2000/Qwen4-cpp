# Qwen4 on GeForce

Start with **Qwen4-35B-A3B, Unsloth UD-IQ4_XS GGUF, and Seppia on the RTX 4080**. The 4080 in this machine reports 32 GiB. The model's main shard is 19.11 GiB and its 10.73 GiB n-gram lookup table can live in host memory. This leaves room on an idle card for the context cache, recurrent state and prefill workspace. The same download works as a llama.cpp reference and for a two-GPU layer split. Start with text chat and one active sequence. [Model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Seppia](https://github.com/sfumato-ai/seppia/tree/v0.6.4)

## Download

Run from the repo root in PowerShell. Python 3.10+ and an internet connection are required. The script pins the model revision, fetches only the selected files, and uses the Hub client's local download metadata for retries. All packs go under the Git-ignored `models/` directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install huggingface_hub==1.33.0
.\.venv\Scripts\python scripts/download_model.py --dry-run
.\.venv\Scripts\python scripts/download_model.py
```

| Argument | Download | Use |
| --- | ---: | --- |
| `iq4` (default) | 29.84 GiB | Two Unsloth UD-IQ4_XS GGUF shards. Shard 1 contains the main model and built-in MTP. Keep shard 2 beside it for n-gram lookups. Open shard 1. |
| `iq3` | 25.15 GiB | qwen4_fast's packed GSQ-RCO-IQ3_XXS main weights, IQ4_NL lookup table, DFlash2 drafter, routing profile and tokenizer. Use on the 3060 when preserving VRAM matters. |

Download the optional 3060 pack with `scripts/download_model.py iq3` using the same Python interpreter. A dry run checks the pinned remote inventory and prints file sizes without fetching weights. Both packs together occupy about 55 GiB on disk. The native pack and GGUF have different loaders. [IQ4 files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS) · [IQ3 files](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/tree/19470ce0e2f23c891123b288879d9396980a437e)

The default endpoint is Hugging Face. Direct requests intermittently timed out from this host. Both inventories and a small tokenizer-file transfer succeeded with `$env:HF_ENDPOINT = 'https://hf-mirror.com'` set for the PowerShell session.

## Run

Use the Windows CUDA build of Seppia v0.6.4, extract it, and put its executable directory on PATH. These examples assume the PCI bus order observed on this machine. Check `nvidia-smi` for available memory before launching. The 4080 already had about 10 GiB in use during the survey. [Seppia binaries](https://github.com/sfumato-ai/seppia/releases/tag/v0.6.4)

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$model = 'models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
seppia serve $model --embed-host --quant kv=int8 --ctx 32768 --drafter mtp --host 127.0.0.1 --port 8003
```

Use the local UI at [localhost:8003](http://127.0.0.1:8003) or its OpenAI-compatible `/v1/chat/completions` endpoint. Use `--drafter none` for the plain-decode baseline. For a one-download 3060 trial, select GPU 1 and add `--vram-budget auto` to use Seppia's host-backed expert cache.

For the smaller IQ3 pack, use the qwen4_fast v0.4.0 source tree with its matching Windows release binary `qwen4_fast_iq.exe` and bundled runtime DLLs at the root of that checkout. From this repo, set the path to that checkout and run the upstream server. [Source](https://github.com/chenwainuo/qwen4_fast/tree/a44fa901c0f0b97e86931e35d5fd399c8128d4fd) · [Binaries](https://github.com/chenwainuo/qwen4_fast/releases/tag/v0.4.0)

```powershell
$engine = 'D:\path\to\qwen4_fast'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '1'
.\.venv\Scripts\python -m pip install tokenizers jinja2
.\.venv\Scripts\python "$engine/tools/serve.py" --models-dir (Resolve-Path models) --track iq3_xxs --max-seq 32768 --kv int8 --mode hybrid --port 8004
```

For the two-card capacity baseline, use a CUDA build of llama.cpp with Qwen4 support. Start both cards in PCI order, verify their device IDs, then split whole layers and their KV by an initial 3:1 ratio. Tune against per-device free memory and actual offload counts. [Qwen4 implementation](https://github.com/ggml-org/llama.cpp/pull/33626) · [Server flags](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/tools/server/README.md)

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0,1'
llama-server --list-devices
$model = 'models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
llama-server -m $model --device CUDA0,CUDA1 --split-mode layer --tensor-split 3,1 --lazy-mode on -c 32768 -np 1 --port 8005
```

The [engine survey and placement plan](docs/inference.md) gives the benchmark evidence, memory budget and scheduling policy for using the GPUs and CPU together.
