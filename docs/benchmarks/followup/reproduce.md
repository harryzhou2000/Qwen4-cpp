# Reproduce the follow-up

Use the [coding setup](../coding/reproduce.md) with the same Windows releases and weights. Run from the repository root on an idle GPU 0. The 3060 is excluded. Only the grading step needs Docker Desktop. The grader and inference can run concurrently because no timed GPU results use the grading run. Use a clean `.runtime/followup` for a new experiment. The collector resumes completed IDs without resampling. Local JSON contains generated Python and must remain private.

## HumanEval

```powershell
$py = '.\.venv\Scripts\python.exe'
docker pull python@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
& $py -X utf8 scripts/he_collect.py
& $py -X utf8 scripts/he_grade.py
& $py -X utf8 scripts/he_export.py
& $py -X utf8 scripts/he_report.py
```

The first command after the pull generates 164 completions per profile using the original OpenAI HumanEval set through qwen4_fast's dataset loader. It requests 8,192 context, temperature 0, top-p 1, seed 42, thinking off, no assistant prefill and 512 new tokens. Engines differ in how they implement sampling. We use the [upstream HTTP wrapper and extraction](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/tools/eval_accuracy_a2a.py#L131-L204) and check cached tokens and reasoning after collection. llama.cpp has RAM cache and per-request prompt reuse disabled. Invalid answers and truncations count as submitted. Each attempt is scored on the original tests, without HumanEval+ or patch repair.

The grader assembles the prompt, first Python code fence or body, tests and entry-point check as data on the host. It starts one disposable Linux container per distinct assembled program SHA-256. Identical programs on the same tests reuse the verdict. No host directory is mounted. The non-root interpreter runs with networking disabled, read-only root, no capabilities, one CPU, 256 MiB RAM, 16 processes, five-second execution alarm, CPU limit and an outer 30-second timeout. Unexpected container exits stop grading for investigation. Passing, assertion, syntax, exception and timeout controls precede the run. Use `--watch` to grade as results arrive. Only hashes, counters and verdicts are exported.

The exporter downloads pinned task-level RTX 3090 results on first use. The last command uses the two committed CSVs alone. It verifies the full matrix, reconstructs the pass counts and creates all 55 paired comparisons. A raw hash change may be formatting alone. The program hash also includes the problem and tests. No confidence interval is implied by a single nearly deterministic attempt.
