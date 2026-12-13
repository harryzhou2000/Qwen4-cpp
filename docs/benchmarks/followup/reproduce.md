# Reproduce the follow-up

Use the [coding setup](../coding/reproduce.md) with the same Windows releases and weights. Run from the repository root on an idle GPU 0. The 3060 is excluded. Only the grading step needs Docker Desktop. The grader and inference can run concurrently because no timed GPU results use the grading run. Use a clean `.runtime/followup` for a new experiment. The collector resumes completed IDs without resampling. Local JSON contains generated Python and must remain private.

## HumanEval

```powershell
$py = '.\.venv\Scripts\python.exe'
docker pull python@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
$env:QWEN4_SEPPIA_DENSE = 'fp8'  # Historical baseline for the precision study
& $py -X utf8 scripts/he_collect.py
Remove-Item Env:QWEN4_SEPPIA_DENSE
& $py -X utf8 scripts/he_grade.py
& $py -X utf8 scripts/he_export.py
& $py -X utf8 scripts/he_report.py
```

The first command after the pull generates 164 completions per profile using the original OpenAI HumanEval set through qwen4_fast's dataset loader. It requests 8,192 context, temperature 0, top-p 1, seed 42, thinking off, no assistant prefill and 512 new tokens. Engines differ in how they implement sampling. We use the [upstream HTTP wrapper and extraction](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/tools/eval_accuracy_a2a.py#L131-L204) and check cached tokens and reasoning after collection. llama.cpp has RAM cache and per-request prompt reuse disabled. Invalid answers and truncations count as submitted. Each attempt is scored on the original tests, without HumanEval+ or patch repair.

The grader assembles the prompt, first Python code fence or body, tests and entry-point check as data on the host. It starts one disposable Linux container per distinct assembled program SHA-256. Identical programs on the same tests reuse the verdict. No host directory is mounted. The non-root interpreter runs with networking disabled, read-only root, no capabilities, one CPU, 256 MiB RAM, 16 processes, five-second execution alarm, CPU limit and an outer 30-second timeout. Unexpected container exits stop grading for investigation. Passing, assertion, syntax, exception and timeout controls precede the run. Use `--watch` to grade as results arrive. Only hashes, counters and verdicts are exported.

The exporter downloads pinned task-level RTX 3090 results on first use. The last command uses the two committed CSVs alone. It verifies the full matrix, reconstructs the pass counts and creates all 55 paired comparisons. A raw hash change may be formatting alone. The program hash also includes the problem and tests. No confidence interval is implied by a single nearly deterministic attempt.

## Budgeted timing

Use the original [frozen inputs](../coding/pilot.json). The accepted configurations can be run with these commands. Use new directories for new trials. A run refuses to overwrite a previous tag/profile pair. The scripts preserve the HTTP workload, 536,576-token capacity, 8-bit target cache and concurrency of one. The system has a Ryzen 9 7900X, about 63 GiB usable RAM, a 32 GiB RTX 4080 in WDDM mode and driver 610.88.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 scripts/coding_inputs.py
& $py -X utf8 .runtime/coding/Strata-84b1e8307f54/terminal/tools/qwen4_neutral_profile.py .runtime/followup/qwen4-neutral.bin
& $py -X utf8 scripts/budget_bench.py main qwen4_fast-dflash2-7 qwen4_fast-plain-0
& $py -X utf8 scripts/budget_bench.py main llama-dflash2-7 llama-plain-0 llama-mtp-3 --depths 0 32 64 128 256
& $py -X utf8 scripts/budget_bench.py fixed seppia-dflash2-7 seppia-plain-0 seppia-mtp-3 strata-dflash2-7 strata-plain-0 strata-mtp-3
& $py -X utf8 scripts/budget_bench.py long llama-dflash2-7 llama-plain-0 llama-mtp-3 --depths 512
& $py -X utf8 scripts/cold_prime.py
& $py -X utf8 scripts/budget_export.py
& $py -X utf8 scripts/budget_report.py
```

The offline command `python scripts/budget_report.py` pairs [budget.csv](budget.csv) with the [prior measurements](../coding/measurements.csv) and checks [attempts.csv](attempts.csv). It retains the first nine HumanEval timings per profile and excludes the additional warm HumanEval passes in the separate long runs. The earlier full-memory llama.cpp HumanEval numbers likewise use fresh prompts. TTFT ends on the first reasoning or answer delta, so it includes HTTP overhead. Output speed divides tokens after the first by stream time after that delta. The total stream excludes prefix priming. The 512K measurement counts actual generated tokens after chat overhead and reserves. No answer quality is inferred from the timing replay.

### Memory controls

The attempt log's knob column records the following engine-specific value. All limits include desktop use in the final board check. These placements were chosen to fit and are not optimized per depth.

- qwen4_fast uses `--force-vram-mb 16384 --vram-reserve-mb 768`. The [planner](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu#L1153) accounts for existing allocations. The worker reported 3,355 resident expert slots, a 16.25 GiB host expert arena, adaptive caching, 12 AVX2 CPU threads and DMA staging.
- Seppia uses `--vram-budget 14848mb --no-kv-grow`. Logs reported 103 of 256 slots per layer in plain and 91 with either drafter, plus 16.70 GiB pinned host experts. Its growing-cache DFlash2 trial exceeded the board ceiling. That trial also reported a pageable shortlist fallback. No rows from that trial are included.
- Strata uses 2,304 plain, 1,920 DFlash2 or 1,536 MTP GPU slots with mapped experts and the Qwen4 neutral profile. An initial partial-cache attempt without a profile could not verify. The general bundled profile was 48 × 512, so all three launches rejected it. The upstream Qwen4 tool writes the required 40 × 256 ranking without training on the test data. Strata warns about positions beyond 262,144 without RoPE scaling. We preserved the original timing settings.
- llama.cpp uses `--fit off --cache-ram 0` and `--n-cpu-moe` of 30 plain, 34 DFlash2 or 36 MTP. The first 30 or 34 layers moved 12,480 or 14,144 MiB of experts into CPU-mapped buffers. The active slot can reuse the SWE prefix. The extra RAM prompt cache is disabled. Each original sequence paused after 256K because priming exceeded 300 seconds. The 512K trials prime directly in fresh processes. The commands above split these explicitly.

The collector starts nvidia-smi before the server and requests board samples every 100 ms until server shutdown. The maximum measured gap is recorded per process. Sampled peaks can miss short allocations. Windows can page device memory, and this telemetry cannot isolate WDDM spill from deliberate host mappings. An over-budget sample invalidates the entire run. This is a software placement experiment on a larger physical card. No GPU partition, CUDA allocator interposition or artificial background allocation is used. The 3060 does no inference.

### Separate cold primes and PCIe trace

The main depth sweep can reuse an earlier prefix while priming. For a cold comparison the plain server gets a short unrelated warmup, then one request containing 524,310 prompt tokens and one completion token. Each server restarts. The exporter requires zero cached tokens for [cold.csv](cold.csv). The 16 GiB llama.cpp plain row comes from the direct long run after HumanEval. The server log confirms evaluation of all 524,310 tokens. The CSV peak covers that entire server lifetime. The extra Seppia repeat used the same command path with `cold("seppia", 14848, inputs(), repeat=True)` in the cold_prime module.

For the optional trace redirect the long-run stdout to `.runtime/coding/long.log` using unbuffered Python. During late llama.cpp MTP priming run `scripts/pcie-sample.ps1 -ServerId <llama-server PID>` in another PowerShell. It samples GPU 0 and the server's CPU time about once per second. Copy the trace to the report directory and run `python scripts/pcie_report.py` with the corresponding budget CSV. The script uses completion timestamps to exclude the fresh 8K prefill and two seconds near stage boundaries. The trace is a late observation of one configuration. Additional monitoring can affect timings.
