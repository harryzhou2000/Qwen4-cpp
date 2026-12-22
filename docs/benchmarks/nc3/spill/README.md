# Cascade 3 on a 32 GiB RTX 4080 before the upstream rebase

**[See the PR build and current results](rebase/README.md)** for the measurements on the published Seppia branch.

**For this Django workload, use target-only decoding in Seppia.** Fully resident DFlash2 was essentially tied at 32K and 1.9% slower at 64K. Under a 15 GiB model placement budget it lost 21–23% of the decode rate. The same drafter was useful on short function completions. Prompt type and available expert capacity matter.

[Reproduce the runs](reproduce.md) · [How the engine works](implementation.md) · [ExLlamaV3 protocol](exllama.md) · [Windows memory probe](wddm.md)

![Measured first-token latency and output tokens per second by engine, placement and drafting mode](coding.svg)

## Cached Django

The target was the [4.50 bpw SC-H8 EXL3 checkpoint](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8/tree/e776cfd4361a83563554633360e9875053786152). Both engines used the [same 8-bit EXL3 drafter](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw/tree/1db54525569d42d426526d58fb274b5eda44338e), up to seven proposals, engine-specific adaptive policies and 8-bit target KV. Seppia expanded draft projections to BF16 by default. ExLlamaV3 1.7.5 used the author's dynamic recipe. All measurements used one active request, greedy decoding, a closed thinking block and the same modified RTX 4080 under Windows.

Each cell gives **TTFT in seconds / output tok/s**. The last column gives the separate priming times in seconds. Each resident number is a median over three fresh processes. Each constrained case ran once. Inference times exclude load, the warmup prompt, priming and the intervening request.

| Engine and placement | Draft | 32K + 8K | 64K + 8K | Prime 32K / 64K |
|---|---|---:|---:|---:|
| Seppia resident | Off | 1.99 / 165.6 | 2.45 / 158.2 | 6.81 / 15.39 |
| Seppia resident | DFlash2 | 2.02 / 165.4 | 2.47 / 155.2 | 6.92 / 15.47 |
| ExLlamaV3 resident | Off | 1.35 / 161.2 | 1.52 / 156.8 | 4.52 / 9.70 |
| ExLlamaV3 resident | DFlash2 | 1.36 / 166.4 | 1.56 / 145.9 | 4.57 / 9.80 |
| Seppia 15 GiB | Off | 5.64 / 51.9 | 6.54 / 51.3 | 20.31 / 41.43 |
| Seppia 15 GiB | DFlash2 | 7.19 / 40.8 | 8.20 / 39.3 | 25.97 / 52.37 |

ExLlamaV3 reached the first token sooner. For target-only decoding Seppia was 2.7% faster at 32K and 0.9% faster at 64K. Both differences are small for live responses on a shared desktop. The two engines generated different answers, and use different timing boundaries and KV layouts. This is an end-to-end comparison of two native inference paths on equal input IDs. It cannot isolate a kernel speedup.

### What was cached

The [input builder](../../../../scripts/coding_inputs.py) concatenates files from Django commit [14d026c](https://github.com/django/django/commit/14d026cccb144c6877294ba4cd4e03ebf0842498) and separately selects source excerpts accompanying SWE-bench Verified issue `django__django-10554`. Qwen's tokenizer was used to size the original workload. The model saw repository code, a short fixed assistant acknowledgement, and a request for a diagnosis, patch and regression test. **NC3 generated the answers live.** No other model's token trajectory was forced during decode.

The primer requested one token. A short unrelated request displaced the live state before the scored turn. Each run reported a genuine checkpoint hit. The sizes below include the NC3 chat template. Seppia checkpoints at 16-token pages and ExLlamaV3 at 256-token pages. Each scored answer used the full 1,024-token budget. No patch was executed or graded.

| Case | Prompt IDs | Seppia reused / fresh | ExLlamaV3 reused / fresh |
|---|---:|---:|---:|
| 32K + 8K | 39,904 | 31,824 / 8,080 | 31,744 / 8,160 |
| 64K + 8K | 72,319 | 64,240 / 8,079 | 64,000 / 8,319 |

All 12 resident Seppia continuations matched the corresponding original target tokens. ExLlamaV3 repeated each mode's answer across its three launches, but its draft and target-only answers diverged at zero-based token indices 22 and 314. Longest non-overlapping repeated spans were 72 / 66 characters for Seppia, 113 / 311 for ExLlamaV3 target-only and 113 / 183 with ExLlamaV3 drafting. None contained a duplicated 512-character window.

### Why drafting did little here

Seppia accepted 514 tokens in 473 proposal rounds at 32K and 515 in 471 at 64K. That is about 1.09 accepted tokens per proposal round. Verification, Mamba rollback and draft execution still cost time. Spill also requires fetching missing expert rows over PCIe. On these cases the observed acceptance was insufficient for a consistent speedup. Isolating the effect of context length from task difficulty would require more prompts.

ExLlamaV3's first 64K DFlash2 TTFT was 4.51 s. The other two were both 1.56 s. The first run wrote two new Triton paged-prefill binaries. The first three-problem DFlash2 pilot also wrote eight paged-decode binaries. Its weighted speed was 74.9 tok/s, followed by 238.3 and 252.7 tok/s on repeat. Cache timestamps are consistent with compilation overhead, but do not measure its exact cost. All observations are retained.


## HumanEval

Each mode ran one nearly deterministic greedy pass over all 164 tasks. We capped each response at 512 tokens. The grader checks the extracted program against the public tests in a disposable, networkless Docker container. Identical complete programs and tests reuse a grade only with the same pinned image. The five positive and negative grader controls passed. Weighted decode divides total output tokens after the first returned chunk by total decode time. TTFT below is the median, in milliseconds.

| Engine and placement | Draft | Pass@1 | Capped | TTFT ms | Output tok/s | Same IDs as Seppia reference |
|---|---|---:|---:|---:|---:|---:|
| Seppia resident | Off | 147/164 | 2 | 70 | 174.8 | 164 |
| Seppia resident | DFlash2 | 147/164 | 2 | 70 | 341.2 | 164 |
| ExLlamaV3 resident | Off | 137/164 | 4 | 68 | 160.7 | 99 |
| ExLlamaV3 resident | DFlash2 | 139/164 | 4 | 78 | 314.8 | 105 |
| Seppia 15 GiB | Off | 147/164 | 2 | 787 | 52.1 | 164 |
| Seppia 15 GiB | DFlash2 | 147/164 | 2 | 1,222 | 64.4 | 164 |
| Seppia 8 GiB | Off | 147/164 | 2 | 2,241 | 22.4 | 164 |
| Seppia 8 GiB | DFlash2 | 147/164 | 2 | 2,916 | 25.3 | 164 |

The Seppia reference is the [original target with INT8 KV](../humaneval-int8.json). The resident DFlash2 run accepted 22,794 draft tokens over 5,921 rounds, or **3.85 per round**. Its 1.95× decode gain is specific to this workload. DFlash2 improved weighted throughput by 23.6% at 15 GiB and by 12.9% at 8 GiB. On the 8 GiB setting, the higher first-token cost can outweigh the decode gain for short completions. HumanEval tests programming problems. It does not measure general instruction following or patch accuracy.

ExLlamaV3's two modes gave identical tokens on 124 problems. Five problems began passing with DFlash2 and three stopped passing. All tasks that passed in its target-only run also passed on the Seppia reference. These are paired results for this prompt, cap and extraction procedure. The engines use different arithmetic and accumulation order, KV layouts, short-prompt chunk sizes and speculative verification paths. The score differences cannot be attributed to any single kernel.

[Seppia task records](tasks.csv) · [ExLlamaV3 task records](exllama-tasks.csv) · [Grader implementation](../../../../scripts/he_grade.py)

## Expert placement and memory

These are **software placement limits** on the same 32 GiB device. The VRAM column is the whole-device reading returned with the scored 64K response in the first run. CUDA overhead, the desktop and background work are included. It is a sample, so actual peak usage can be higher. The 15 GiB setting leaves about 1 GiB for allocations outside the model plan. An 8 GiB planner limit did not keep device usage under 8 GiB.

| Budget | Draft | VRAM GiB | Routed experts in VRAM | Layers with spill | 32K TTFT / tok/s | 64K TTFT / tok/s |
|---|---|---:|---:|---:|---:|---:|
| Resident | Off | 19.62 | 2,944 | 0 | 1.99 / 165.6 | 2.45 / 158.2 |
| Resident | DFlash2 | 20.82 | 2,944 | 0 | 2.02 / 165.4 | 2.47 / 155.2 |
| 15 GiB | Off | 15.70 | 2,024 | 8 | 5.64 / 51.9 | 6.54 / 51.3 |
| 15 GiB | DFlash2 | 15.77 | 1,806 | 11 | 7.19 / 40.8 | 8.20 / 39.3 |
| 11 GiB | Off | 11.75 | 1,218 | 15 | 9.70 / 31.1 | 10.86 / 30.1 |
| 11 GiB | DFlash2 | 11.82 | 1,087 | 18 | 11.16 / 26.7 | 13.27 / 25.7 |
| 8 GiB | Off | 8.74 | 710 | 19 | 11.67 / 24.0 | 13.70 / 24.1 |
| 8 GiB | DFlash2 | 8.80 | 564 | 23 | 14.03 / 19.6 | 15.97 / 19.2 |

The constrained runs fetched compressed routed experts through a reusable 790 MiB pinned host window. All arithmetic ran on the 4080. At 15 GiB the drafter displaced 218 expert slots. For the 64K case the cache recorded 45,097 misses with drafting and 31,805 without, including the prime and the other requests in that process. These counters describe the change in transfer demand. They do not measure the number of seconds lost to PCIe.

Quantizing the draft projections to INT8 gave 168.1 / 156.9 tok/s at 32K / 64K in a single resident trial. The 11 GiB suffix-only trials reached 31.2 / 33.3 tok/s versus 24.0 / 24.8 with hybrid drafting. These single observations are exploratory. All rows, including the small graph-cache controls, are in the raw tables.

## Provenance

This first campaign used local engine revision `a1203e3` on upstream [aef0558](https://github.com/sfumato-ai/seppia/commit/aef0558). The reference was the earlier resident build `4be626a`. The [public PR build and fresh results](rebase/README.md) include the upstream [batch-invariance change](https://github.com/sfumato-ai/seppia/pull/530). That change affects router arithmetic and greedy continuations. The two campaigns are reported separately.

* [Trial definitions, executable hashes, weight checksums, logit digests and state checks](summary.json)
* [One row per coding request](coding.csv) and [one per HumanEval task and configuration](tasks.csv)
* [Expert placement, pinning and cache counters per process](placement.csv)
* [Independent ExLlamaV3 records](exllama.json) and [chart renderer](../../../../scripts/nc3_chart.py)

The hashes identify inputs and outputs without publishing generated programs, model files or full prompts. Raw performance data include warmup and control requests so that the scored rows can be checked in context.
