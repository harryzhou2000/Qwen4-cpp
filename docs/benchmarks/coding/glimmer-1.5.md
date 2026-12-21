# Muse Glimmer 1.5 on the RTX 4080

The default run measures the same three HumanEval prompts and the same Django issue and source excerpts used for Qwen4. It verifies the [published input hashes](pilot.json) before starting the model. No generated code is run or graded.

## Run on Windows

From the repository root, use the [existing Python environment](../../../README.md#download) and GitHub CLI. The first two commands install the engine and fetch the model on a fresh machine. Skip them when already prepared. The runner uses the frozen `.runtime/coding/inputs.json`. If it is missing, first follow the [coding input preparation](reproduce.md#generate-the-trajectory-and-freeze-inputs).

```powershell
.\scripts\prepare-glimmer.ps1
.\.venv\Scripts\python scripts/download_model.py glimmer-1.5-int4
.\.venv\Scripts\python scripts/download_model.py glimmer-1.5-int4 --verify
.\.venv\Scripts\python scripts/glimmer_bench.py
```

The [setup script](../../../scripts/prepare-glimmer.ps1) checks the SHA-256 of both Windows x64 CUDA 13.5 archives from [llama.cpp b13580](https://github.com/ggml-org/llama.cpp/releases/tag/b13580). It installs in `.runtime/glimmer/llama` and leaves the Qwen4 installation alone. The [official Meta snapshot](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) includes a vision projector. This text-only run disables it.

The [runner](../../../scripts/glimmer_bench.py) starts one loopback server with a temporary key and selects physical GPU 0 by UUID. It stops its own server and GPU monitor on exit. The printed directory contains the command and settings in `run.json`, per-request measurements in `rows.jsonl`, a 500 ms GPU trace in `gpu.csv` and `server.log`. Each invocation gets a fresh directory.

| Optional arguments | Workload |
|---|---|
| `--depths 0 32 64 128 256 512` | Extend the Django sweep to every frozen prefix. Zero sends the issue alone. |
| `--skip-he --greedy` | Django with the original greedy performance matrix settings. |
| `--depths` | HumanEval only, three repetitions each of tasks 0, 32 and 161. |
| `--plain` | Same tasks with speculation disabled. |
| `--repeat 3` | Three fresh primes and requests per nonzero Django depth with the same seed. |

## Validation run

One Windows RTX 4080, 32 GiB, driver 610.88. The server used a 536,576-token context, Flash Attention, a single slot and Q8_0 target KV. The official drafter used FP16 KV and `draft-dflash2` with 15 proposals plus one anchor. llama.cpp reported 53/53 target layers and 6/6 draft layers on the GPU, plus 721 MiB of CPU-mapped target weights. The target reserved 3,618.88 MiB of global KV and 51.83 MiB of sliding-window KV. The draft reserved 50 MiB. Peak sampled device usage was 21,639 MiB.

The [request records](glimmer-1.5.jsonl) contain counters and hashes only. TTFT starts after priming and ends on the first streamed reasoning or visible text. Decode speed is (completion tokens − 1) divided by the time from that first text to the end of the stream. It includes reasoning.

### Django

The labels are Qwen4 token counts. We retained identical user text for `django__django-10554`, including the 8,192-Qwen-token issue and source excerpts. For each depth the server starts with a fresh prefix, generates one token, then receives the original prefix, an assistant acknowledgement of `OK`, and the issue. We verify the actual cache hit against the Glimmer prime. The server's separate host cache is disabled.

| Qwen4 prefix | Cold prime | Cached Glimmer tokens | New tokens | TTFT | Decode tok/s | Accepted / drafted | Output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32K | 14.10 s | 30,601 | 7,680 | 4.00 s | 109.5 | 381 / 1,665 | 493 |
| 64K | 29.83 s | 61,041 | 7,680 | 4.54 s | 69.7 | 2,712 / 20,695 | 4,096 |

Both requests restored the entire prime. Neither returned a unified diff. The 32K request emitted a brief update and stopped. The 64K request spent all 4,096 tokens on reasoning. These are single live trials of different lengths. They cannot isolate a slowdown due to context length. Neither stream repeated a 512-character span.

Django uses high effort and the [sampled Qwen4 live settings](fork-4080-reproduction.md) with temperature 1, top-p 0.95, top-k 20, min-p 0 and seed 42. The Glimmer template date is fixed at 2026-12-21. Cross-model comparisons use identical task text, with different tokenizers, templates, output streams and proposal caps.

The greedy control (`--skip-he --greedy`) reached 104.6 and 107.4 tok/s at 32K and 64K, with TTFT of 4.01 and 4.50 seconds. Each stopped after a 98-character visible response with zero diff hunks. The [original Qwen4 llama.cpp rows](measurements.csv) used an older build, seven proposals, and a different tokenizer. Live generations vary in length and content.

### Separate Django answer diagnostic

The default high-effort generation can consume the output budget before a patch appears. A short progress message also counts as visible content. In a raw 32K control the model emitted a progress message, followed by a final message with an empty body and the end-of-turn token. The server had not cut that turn short.

For a separate diagnostic, `--direct` adds a system message requesting a complete patch with no progress updates. It adds 32 tokens to the prime. Alone, this used all 4,096 tokens without visible content at 32K. Adding `--budget 2048` constrains reasoning within the same overall cap, as in the [Qwen4 answer study](fork-4080-answers.csv). Both budgeted trials produced visible diffs. A hunk count checks only for unified-diff headers and says nothing about whether a patch applies or passes a test.

```powershell
.\.venv\Scripts\python scripts/glimmer_bench.py --skip-he --direct --depths 32
.\.venv\Scripts\python scripts/glimmer_bench.py --skip-he --direct --budget 2048 --depths 32
.\.venv\Scripts\python scripts/glimmer_bench.py --skip-he --direct --budget 2048 --depths 64
```

| Prefix | TTFT | First visible content | Decode tok/s | Output tokens | Visible chars | Diff hunks |
|---|---:|---:|---:|---:|---:|---:|
| 32K | 3.99 s | 32.83 s | 79.2 | 3,254 | 4,994 | 2 |
| 64K | 4.51 s | 31.62 s | 81.9 | 3,494 | 6,012 | 3 |

### HumanEval

Each row is the median of three fresh, greedy requests with speculation enabled. Glimmer's lowest template effort is `low`. Qwen4 used thinking off. Repeated output hashes agreed within each task. Greedy decoding can still change across kernels and batching conditions.

| Task | TTFT | Decode tok/s | Output tokens | Stop |
|---|---:|---:|---:|---|
| HumanEval/0 | 254 ms | 191.8 | 277 | End of turn |
| HumanEval/32 | 315 ms | 230.2 | 512 | Output limit |
| HumanEval/161 | 251 ms | 180.7 | 96 | End of turn |

## Record layout

The JSONL contains the 11 default requests, the two greedy Django controls, one 32K direct-only trial and two direct trials with a 2,048-token reasoning budget. The `direct` flag marks the extra system instruction. The `sampling` object records the optional budget and the sampling profile. To reproduce the table, group the rows by task, prefix, direct flag, temperature and reasoning budget. Use `ttft` and `tps` for the timing columns, `visible` for first content and `prime.elapsed` for cold prime duration. `chunks` and `rchunks` count streamed chunks, which can contain multiple tokens.
