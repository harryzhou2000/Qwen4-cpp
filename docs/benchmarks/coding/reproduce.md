# Reproducing the IQ4 coding measurements

Run from the repository root. Hardware for this run was one 32 GiB RTX 4080 (SM89), driver 610.88, on Windows. Keep other GPU work off the card. No generated program, patch or test is executed. This campaign measures the inference path.

## Read or rebuild results

The [CSV](measurements.csv) contains one row per completed measured HTTP request. Rebuild tables and compact SVGs offline with Python 3.10 or later using `python scripts/coding_report.py`. This does not load weights. The [pilot manifest](pilot.json) identifies the issue, tool actions, response hashes, token counts, and exact input text hashes.

## Prepare the machine

Use the [root setup instructions](../../../README.md) for the Unsloth UD-IQ4_XS shards, qwen4_fast UD-IQ4_XS repack, tokenizer-compat, IQ4_NL PLE, DFlash2 packs, Seppia v0.6.4, llama.cpp b13171, qwen4_fast v0.4.0 tools and patched cache build. The cached worker is built from [9f4f8e7](https://github.com/boxabirds/qwen4_fast/tree/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea) with the repository's accounting patch. The IQ4 expert types are IQ4_XS gate/up and Q4_K down. The model-specific 10.73 GiB lookup table resides on the host.

Use PowerShell, GitHub CLI, Docker Desktop with Linux containers and Ubuntu WSL2. The Strata preparation script downloads the Windows CUDA 13 component 0.1.77 from release v0.2.29 and its matching [source](https://github.com/Niko1221/Strata/tree/84b1e8307f54). It needs about 23 GB of extra disk. The WSL script uses Python pip, unzip and g++ in Ubuntu. It stages the CUDA 13.5 toolkit locally, without replacing the host's default CUDA installation.

```powershell
.\.venv\Scripts\python -m pip install tokenizers==0.23.3 jinja2==3.1.6 numpy regex
.\scripts\build-qwen4-cache.ps1 -CudaPath 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'
.\scripts\prepare-strata.ps1
wsl -d ubuntu -- bash scripts/build-coding-wsl.sh
```

The Strata packer splits the trunk at block 40. Its compatibility pass converted 382 tensors, including 302 rounded BF16 projections. The experts and PLE retain their original bytes. MTP uses block 40 with native Q5_K experts. DFlash2 uses a Q4_0 pack with Strata's English draft vocabulary. The GPU cache has 10,240 slots with memory-mapped weights and PLE. Strata's `--spec` and `--draft-cap` count the anchor, so the runner adds one to each proposal cap. It disables the automatic answer reservation, suffix lookup and conversation parking while keeping the active prompt checkpoints.

## Generate the trajectory and freeze inputs

Start the resident server in one terminal, then run the pilot in another. Stop that server before running any matrix job.

```powershell
.\scripts\serve.ps1 qwen4_fast -Gpu 0 -Context 65536 -Port 18921 -Method dflash2 -Track ud_iq4_xs -QwenBuild cached
```

```powershell
.\.venv\Scripts\python -X utf8 scripts/swe_pilot.py
.\.venv\Scripts\python -X utf8 scripts/coding_inputs.py
```

The task is [django__django-10554](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified). Docker supplies Git objects from a digest-pinned SWE-bench image. The archive reads the issue's base commit, which differs from the image's default checkout. The read-only agent chooses literal searches and source ranges and returns a proposed diff. It has a 12-turn ceiling, a final-turn instruction and a 16,384-token per-turn cap. Local logs contain source and model responses. The tracked manifest omits those contents. The pilot refuses to overwrite an existing trajectory.

The timed replay uses one fixed 8,192-token message with the issue, source ranges from the investigation and a patch request. It omits the generated patch. Prefixes are progressively longer source excerpts from the same base tree, ordered with ORM files and query tests first. A short end marker may adjust the last token boundary. No repeated padding corpus is used. This is a custom benchmark using SWE-bench data. Agent tool time and grading are outside the measurements.

## Run the matrix

New runs default to BF16 dense, FP8 target KV and an INT8 DFlash2 draft. To reproduce the original FP8 dense Seppia rows below, set `$env:QWEN4_SEPPIA_DENSE = 'fp8'` for that run. Remove the variable afterward with `Remove-Item Env:QWEN4_SEPPIA_DENSE`. The [32K profiling controls](profile32.md) explicitly select BF16 dense.

Each invocation starts and stops one engine at a time. `cal` uses an 81,920-token capacity and 1,024 generated tokens at 64K cached. `match` uses that same capacity for the Windows and WSL2 comparison. `main` reserves 536,576 tokens and runs three passes through HumanEval 0, 32 and 161, then SWE at 0/32/64/128/256/512K cached. All depths add 8K of new user content. Change the run tag (first argument) for new repetitions. Local raw data is appended under `.runtime/coding/<tag>_<profile>`. Run on a clean results directory when reproducing the full report.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 scripts/coding_bench.py sweep cal seppia-plain-0 seppia-mtp-1 seppia-mtp-2 seppia-mtp-3 seppia-mtp-4 seppia-mtp-6 seppia-dflash2-3 seppia-dflash2-5 seppia-dflash2-7
& $py -X utf8 scripts/coding_bench.py sweep cal llama-plain-0 llama-mtp-1 llama-mtp-2 llama-mtp-3 llama-mtp-4 llama-mtp-6 llama-dflash2-3 llama-dflash2-5 llama-dflash2-7
& $py -X utf8 scripts/coding_bench.py sweep cal strata-plain-0 strata-mtp-1 strata-mtp-2 strata-mtp-3 strata-mtp-4 strata-dflash2-3 strata-dflash2-5 strata-dflash2-7
& $py -X utf8 scripts/coding_bench.py sweep cal qwen4_fast-plain-0 qwen4_fast-dflash2-7
& $py -X utf8 scripts/coding_bench.py match match qwen4_fast-dflash2-7 wsl-dflash2-7
& $py -X utf8 scripts/coding_bench.py confirm cal seppia-plain-0 llama-mtp-4 llama-mtp-3 seppia-dflash2-7 seppia-dflash2-5 strata-mtp-3 strata-mtp-2 seppia-mtp-4 seppia-mtp-3 llama-mtp-3 llama-mtp-4 seppia-dflash2-5 seppia-dflash2-7 strata-mtp-2 strata-mtp-3 seppia-mtp-3 seppia-mtp-4
& $py -X utf8 scripts/coding_bench.py main main qwen4_fast-dflash2-7 qwen4_fast-plain-0 seppia-dflash2-7 seppia-plain-0 strata-dflash2-7 strata-plain-0 llama-dflash2-7 llama-plain-0
& $py -X utf8 scripts/coding_bench.py main main seppia-mtp-3 strata-mtp-3 llama-mtp-3
& $py -X utf8 scripts/coding_bench.py fresh he llama-dflash2-7 llama-plain-0 llama-mtp-3 --ctx 536576
& $py -X utf8 scripts/coding_bench.py repeat1 check seppia-dflash2-7
& $py -X utf8 scripts/coding_bench.py repeat2 check seppia-dflash2-7
& $py -X utf8 scripts/coding_bench.py pair check seppia-dflash2-7 qwen4_fast-dflash2-7 qwen4_fast-dflash2-7 seppia-dflash2-7 --depths 64
& $py -X utf8 scripts/coding_export.py
& $py -X utf8 scripts/coding_report.py
```

## Timing and counters

The primary table uses the fresh `he` rows for llama.cpp. Its original `main` HumanEval requests reused 13 template tokens initially and all but four prompt tokens on subsequent passes. The dedicated rerun disables RAM prompt caching and sets `cache_prompt=false`. The original 27 rows and the two Seppia `check` restarts are kept for diagnosis and excluded from the primary aggregates. The `time` column records Unix seconds at request completion. Sort on that column for execution order. The original calibration and confirmation runs used several local tags, which can differ from the tags in this recipe.

The `pair` check also stays separate. It uses the main capacity and runs HumanEval before priming 64K directly, skipping 0K and 32K. The first Strata smoke used automatic answer reservation and was excluded before calibration. For the three original `sc_strata-mtp-*` folders, the logged cap included the anchor. The exporter subtracts one only for those historical filenames. New runs already record proposal counts.

- A warmup precedes each resident profile. Greedy, top-p 1 and seed 42 are requested. HumanEval follows the [upstream HTTP user wrapper](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/tools/eval_accuracy_a2a.py#L190), thinking off, natural stop or 512 tokens. Prompt IDs and completion lengths can vary by engine. The older IQ3 native test prefills an assistant fence and uses a different timer.
- SWE uses high effort and a 4,096-token measurement window. At positive depths, first prime the repository message with a one-token request. Replay the prefix with a fixed assistant acknowledgement and append the issue turn. Check the server's reported reused count. Prefix priming seconds can include reuse from an earlier depth. The 0K case means no long repository prefix.
- TTFT begins immediately before the HTTP call, ending at the first reasoning or content delta. Visible latency is blank if no answer text arrived. Chunk counts describe streaming events. They are not token counts. Decode rate uses (reported completion tokens − 1) / (stream end − first delta). Draft bursts can affect this estimate.
- Memory and power are whole-board samples at 500 ms during the timed request. A short request can have no sample. Draft counters come from each engine's telemetry where available. Seppia reports accepted drafts per round and qwen4_fast reports advancement including the anchor. Empty fields are unreported. Power samples are descriptive only.
- The WSL comparison keeps the HTTP client on Windows, changes the server and worker OS together, and uses Linux CUDA 13.5.79 and cuBLAS 13.11.0.59 with the same SM89 flags as Windows. Model loading from the Windows filesystem through /mnt/d is excluded. Client throughput includes the WSL networking path.
