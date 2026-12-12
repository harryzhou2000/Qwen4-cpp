# Qwen4 coding performance campaign

## Follow-up approved for execution · 12 December 2026

The original performance-only run is [complete](../benchmarks/coding/README.md). This extension adds HumanEval grading and a separate single-GPU memory experiment. SWE remains a performance replay. Keep the existing data immutable.

### HumanEval correctness

1. Run all 164 original HumanEval tasks once per supported IQ4 profile on the 32 GiB RTX 4080. Use the same 11 Windows profiles as the coding matrix, plain and DFlash2-7 on all four engines plus MTP-3 where available. Use 8,192 context, the upstream HTTP wrapper, greedy decoding, thinking off, no assistant prefill, fresh prompts and 512 output tokens. Keep target KV and draft formats from the main report. No retry for a wrong answer. Retry transport failures separately.
2. Grade the first completion against the original tests using the upstream HTTP extraction convention. Run untrusted Python only inside a disposable, non-root, networkless container with no host mounts, read-only root, bounded memory, processes, CPU and wall time. Verify known passing, failing and timeout controls. Separate infrastructure errors from wrong answers. Publish task IDs, response hashes, token counts, failure categories and pass@1 counts without publishing solutions.
3. Pair tasks across engines and against each engine's plain path. Report wins, losses, common failures, output changes and truncation. Record actual expert formats, dense conversion, KV, indexer, draft type and available dispatch evidence. Distinguish observed execution from source-based inference. This measures combined numerical paths. Attributing a score difference to one kernel requires a controlled ablation.
4. Review upstream reports for all four engines. Link pinned results and record dataset, scoring, quant, prompt, decoding, cap, hardware and revision where available. Separate protocol matches from contextual references, including IQ3, native assistant-prefill and hybrid runs. Never substitute throughput for pass@1.

### 16 GiB performance

Use GPU 0 only, host PLE and 8-bit target KV. The physical board remains 32 GiB. WDDM offers no reliable per-process hard partition here. Target at most 16,384 MiB total sampled board use including desktop overhead. Use Seppia's VRAM budget, Strata's expert cache, llama.cpp CPU MoE layers and qwen4_fast's memory planner with an explicit planning ceiling if required. Keep kernel math unchanged. Document any patch. Record process placement and sample board memory from startup through shutdown. Exclude over-budget runs, flag shared-memory spill and label this a software budget simulation. Do not claim physical 16 GiB equivalence.

Probe each engine first. Compare the repeated three-task HumanEval subset and the same Django replay at 0 and 64K plus 8K, then extend to 32, 128, 256 and 512K where practical. Use the same speculative settings, timing and cache checks. Start with the full matrix capacity where feasible. Label reduced capacities and compare to matched full-memory controls when needed. Track loading, priming, TTFT, decode, peak memory and actual offload. Record infeasible profiles, cache misses and excessive runtimes explicitly. Keep cold and cached requests separate. Publish reproducible commands, compact data, charts and limitations, then commit and push.

Proposed 12 December 2026. Measure single-request latency, sustained generation and memory on the 32 GiB RTX 4080. Use two public datasets and one to three fixed tasks from each. No generated-code execution, patch grading, local accuracy claims, new engine development or full-matrix length sweep.

## Common matrix

Warm each engine, keep concurrency at one, use greedy decoding, and pin both canonical Unsloth UD-IQ4_XS shards, tokenizer, chat template and CPU-resident PLE. Verify provenance for repacks. Use 8-bit K and V and record the actual indexer, scales, placement and draft precision. Mark incompatible configurations unavailable. Keep fallback precision or offload results separate.

| Engine | KV target | Plain | Native MTP | Pure DFlash2 |
|---|---|---|---|---|
| qwen4_fast | INT8 | Cached build for SWE | Native pack omits head | Q4 draft |
| Seppia | FP8 | Yes | Check adaptive policy | INT8 draft |
| Strata | 8-bit if supported | Verify exact GGUF, PLE and prefix reuse | Verify | Verify |
| llama.cpp | Q8_0 or supported FP8 | Verify 8-bit dispatch | Verify cap | BF16 draft |

## Medium-context speculation pilot

Use one frozen SWE turn with 64 Ki cached tokens and 8 Ki fresh. Count proposals after the anchor. Start with plain, then measure supported caps on each engine. Restore the same verified prefix for every trial. Keep confidence thresholds and draft weights fixed within each engine.

- **MTP** — try 1, 2, 3 and 4. Include 6 only as an adaptive reference where supported, or if 4 still improves throughput. [Seppia's six-step default](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/mtp.cpp#L29) uses confidence-based stopping. A fixed six-step draft has different costs.
- **Pure DFlash2** — try 3, 5 and 7 where configurable. The [trained block](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/config.json) has eight positions including the anchor. Distinguish truncating verification from actually shortening draft computation. Run fixed-block implementations once. Disable hybrid, suffix and fallback drafting where possible.

Measure the first 1,024 generated tokens including reasoning for calibration. Flag early EOS. Record actual proposals, acceptance, tokens advanced per round, verification time when available, TTFT and decode TPS. Re-run close contenders three times with alternating order. Choose one common supported cap per method for the matrix using the geometric mean of each engine's speedup over its own plain baseline. Prefer the shorter cap within 3% of the best. Report per-engine winners separately. If no common cap exists, label unmatched settings. Preserve plain even when all speculative caps lose. Exclude calibration runs from final aggregates.

## Workloads and reasoning

[Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B#usage) supports `off`, `low`, `high` (default) and `xhigh`. Set it explicitly. Verify serialized input IDs and reasoning channels on each engine. A nonzero effort can still produce a direct answer. Keep prior reasoning preservation consistent. Avoid inserting engine-specific generated history into later requests.

1. **[HumanEval](https://github.com/openai/human-eval)** — freeze IDs 0, 32 and 161, thinking off, temperature zero, natural stop, maximum 512 new tokens. Use independent fresh prompts on a warm server. Mirror the upstream HTTP wrapper below. Do not score or run the completions.
2. **[SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)** — start with one Django issue. Pilot one complete patch request at `high` with up to 16,384 generated tokens including reasoning and natural EOS. Check whether code actually appears and log truncation. For the timed matrix measure a 4,096-token performance window, recording early EOS. This window does not represent task completion. Do not run an effort sweep. Add at most two issues for confirmation.

The [official SWE-bench harness](https://github.com/SWE-bench/SWE-bench) evaluates submitted patches in Docker. Its inference CLI can use [mini-SWE-agent](https://mini-swe-agent.com/latest/usage/swebench/), which makes multiple tool-using calls. A live agent trajectory has separate per-call and cumulative budgets. The matrix uses deterministic single-turn replay without running generated commands or tests. If a real trajectory is needed, replay recorded tool observations at fixed checkpoints and report turn-level timings separately. Keep the longer pilot at medium depth or increase capacity to fit it.

Pin the issue, base commit, eligible file list, ordering and tokenizer. Build nested prefixes from real source, tests and documentation at that revision. Exclude generated files, binaries, duplicates, reference fixes and future commits. Reserve the issue, relevant code and patch instructions for the identical final 8,192-token turn. Select another issue if the repository is too short. Record file boundaries, actual template overhead, input hashes and token counts. This is a custom performance workload using SWE-bench data.

Use 0, 32, 64, 128, 256 and 512 Ki cached tokens plus the fresh turn. Size context for the full rendered prompt and output cap. Use 536,576 at the longest depth only if it fits after rendering. Prime a frozen history, branch the timed follow-up, then restore both KV and recurrent state before extending. Confirm actual cache hits from logs. Re-prime independently if rollback fails. Report priming separately and exclude cache misses from warm results.

## Matching qwen4_fast

Keep these measurement protocols distinct. Pin upstream revision [a44fa90](https://github.com/chenwainuo/qwen4_fast/tree/a44fa901c0f0b97e86931e35d5fd399c8128d4fd).

- **Local cross-engine HTTP** follows [eval_accuracy_a2a.py](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/tools/eval_accuracy_a2a.py#L190) for prompt and timing only. Send the exact fenced Python user message with no assistant prefill, temperature 0, top_p 1, seed 42 where supported, thinking disabled, streaming and usage enabled. The script uses `none` as an API alias for off. Verify identical rendered tokens. Aggregate sum(max(completion tokens − 1, 0)) divided by summed seconds from first generated delta to stream end. Strip out grading and execution.
- **Optional published 4080 comparison** uses the [native harness](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/tools/eval_accuracy.py#L250) for prompt construction and engine timing only. Use the published IQ3_XXS pack, IQ4_NL PLE, Q4 DFlash2, INT8 KV, 8,192 context, tokenizer-compat, off, greedy, 512 new tokens and stop IDs 248044 and 248046. Append the opening Python fence and newline as assistant prefill. Pass token IDs to the native binary in DFlash2 mode. Check binary, flags, power, clocks and expert residency. Report per-task engine TPS and arithmetic mean of positive task TPS. Compare only shared IDs. The published card has 16 GiB. A three-task subset cannot reproduce a 164-task mean.
- **Other online results** use different settings. [Strata standard-v1](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/tools/bench_standard_v1_a2a.py#L35) uses xhigh and temperature 1. Some [upstream comparisons](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/docs/BENCHMARKS.md) use hybrid lookup versus pure DFlash2. Cite external accuracy with model and protocol metadata only.

| [Published 4080 IQ3 records](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/benchmarks/multi_gpu/rtx4080/iq_acc_humaneval164.json) | Tokens | Native tok/s |
|---|---:|---:|
| HumanEval/0 | 165 | 535.3 |
| HumanEval/32 | 258 | 549.3 |
| HumanEval/161 | 150 | 646.4 |
| Three-task arithmetic mean | | 577.0 |

## Separate IQ3 replication

Run [the performance-only driver](../../scripts/replicate_iq3.py) once with the stock Windows binary. This is the only full-suite exception to the small matrix. The [published native run](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/benchmarks/multi_gpu/rtx4080/iq_humaneval.txt) averaged 614.8 tok/s across 164 tasks. Report both that comparison and the three fixed IDs above. Check output lengths and acceptance alongside speed. Treat the Windows build, GPU capacity and unverified binary equivalence as replication limits.

```powershell
.\.venv\Scripts\python -X utf8 scripts/replicate_iq3.py --all --wait
```

Omit `--all` for the three-task subset. Use `--prepare-only` to validate inputs without inference. The one-shot waiter requires at least 22,000 MiB free and at most 5% GPU use on three consecutive samples 20 seconds apart. Results go to `.runtime/iq3-replication/native-*.json`. No generated code is executed. Keep this separate from the HTTP matrix and publish only reviewed measurements.

### Observed native Windows result

The [local 164-task run](../benchmarks/2026-12-12-iq3-humaneval.json) averaged 703.2 tok/s on the 32 GiB RTX 4080, 14.4% above the published 614.8 tok/s. Tasks 0, 32 and 161 averaged 669.6 tok/s locally versus 577.0 online. Only 116 of 164 token counts matched by task ID. Equal counts do not establish token equality. This comparison cannot isolate OS performance or establish accuracy. The local 72.5 seconds measures the native batch subprocess and excludes grading.

## Run order and reporting

1. Verify compatibility and one complete SWE response. Freeze task IDs, reasoning and templates. Run the 64 Ki calibration above and freeze the chosen caps in the manifest.
2. Run all supported profiles on three HumanEval prompts and one SWE issue at six depths. At most 108 timed requests before unsupported cells, excluding calibration, warmups and repeats.
3. Repeat close results and unusual slowdowns. Record missing cells, OOMs, cache misses and budget truncation. Keep optional external reproduction separate.

Report first generated delta including reasoning, first visible answer, total wall time, reasoning and answer token counts when available, aggregate decode TPS, fresh prefill TPS, accepted/proposed counts, tokens advanced per round and peak VRAM. Use server timing if reasoning is hidden and label it separately. Leave unavailable metrics missing. Never divide hidden reasoning tokens by visible-answer time. Record sustained speed at a common generated-token cutoff when token timestamps permit. Preserve engine revisions, flags, placement, hashes, seeds, run order, raw counters and chart-generation scripts. Keep large repository snapshots and prompts out of Git.
