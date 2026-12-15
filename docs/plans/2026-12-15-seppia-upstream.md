# Seppia contributions for Qwen4 with limited VRAM

**Approved scope, 15 December 2026.** Submit one draft pull request with four focused commits. Leave the upstream schedule as the default. Keep shared overflow out of the submission.

## What to submit

Pin [upstream main](https://github.com/sfumato-ai/seppia/tree/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8) and compare the cumulative modes in the same binary. Use a separate unmodified build as the baseline. The estimates below come from the [earlier prototype](../benchmarks/coding/fork-4080-packed.md).

| Order | Scope | Evidence to repeat |
|---|---|---|
| 1 | Pipeline prefill copies and expert computation with two event-ordered buffers. Reuse the scratch allocator and keep the serial path for small or unsupported shapes. | Cached 8K extension TTFT fell from 1,160 to 1,111 ms at 32K and from 1,225 to 1,154 ms at 64K. Check cold prefill and scratch too. |
| 2 | Overlap down-weight copies with gate/up work and start cached gate/up routes while misses arrive. Preserve down reduction order. | The two steps together raised matched decode by 4.6% and 6.0% on top of the preceding cache changes. Test each step and all-hit overhead. |
| 3 | Test decay-weighted frequency against LRU with identical placement. Keep it independent of KV growth. | The screening gains were 2.3% and 5.0%. Check replacement cost, changing working sets, host traffic and the small-batch remap path. |
| 4 | Allocate slots by layer from the first prefill chunk of at least 512 tokens. Keep the original slot and page-rounded plane budgets. | The earlier 2.5% and 2.3% gains used fixed Django offsets. Measure the new online policy separately, including the first allocation and mixed-placement fallback. |

Each row above comes from one [incremental comparison](../benchmarks/coding/fork-4080-packed-components.csv) per depth. The repeated 16 GiB gains of 9.2% and 6.3% cover the whole fork configuration. Keep the calibrated table, unrelated verifier switches, bounded KV changes and early down computation out of the initial series. Preserve defaults. Use Qwen4 eligibility checks and existing shared primitives, with no new family-specific flags in shared code.

## Eight GiB and the deferred sidecar

Eight verifier rows can select eight distinct experts apiece. The [upstream placement policy](https://github.com/sfumato-ai/seppia/blob/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8/src/models/qwen4/placement.cpp#L85-L115) gives a cached layer at least 64 slots. When a layer has zero slots the GPU reads its weights directly from pinned host memory. Report the number of uncached layers separately, since the cache counter excludes their requests. This mixed placement retains the first three optimizations on eligible layers. A shared overflow pool would require a new scheduling and lifetime contract. Defer its implementation and delivery.

## GPU tests

Use upstream's [Qwen4 HTTP benchmark](https://github.com/sfumato-ai/seppia/blob/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8/benchmark/bench.py) with [llm-serving-bench v3.3](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3), temperature zero, graphs on and vision off. Follow the [low-memory recipe](https://github.com/sfumato-ai/seppia/blob/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8/README.md#L232-L250) with UD-IQ4_XS, host embeddings, DFlash2, 131,072 context and Seal2 KV. Report the separate [Django FP8 KV tests](../benchmarks/coding/fork-4080-reproduction.md#packed-expert-comparison) with matched 4,096-token responses and live temperature-one samples. The public driver has no 64K window.

| VRAM | Public suite | Django cached prefix plus 8K |
|---|---|---|
| Resident | Check for regressions on short, Code, Agent and 32K | 32K and 64K |
| 16 GiB | Short, Code, Agent and 4K through 32K | 32K and 64K |
| 12 GiB | Short, Code, Agent and 32K | 32K first, then 64K if it fits |
| 8 GiB | Start with short, Code, Agent and 4K / 8K | One 32K comparison if it fits |

On Windows start paired planner budgets at 14,848 / 10,752 / 6,656 MiB and separately sample board usage against 16 / 12 / 8 GiB. Label these software ceilings. Exclude spills and over-budget runs, report infeasible shapes and monitor host commit. Prefer a physical or verified Linux balloon cap for independent confirmation. Record placement at load and after KV growth.

Target at least three fresh pairs for the primary matched results, alternate order and extend close calls to five if feasible. Label single pairs and limited public subsets as screening runs. Separate memory-mapped PLE with linear verification from pinned PLE with tree verification. Record both the sampled board peak and Seppia’s CUDA memory reading on Windows. Keep the driver's native aggregates. Publish paired ranges, TTFT, prefill and decode tok/s, ms per verification round, acceptance, repetitions, peak VRAM and expert coverage. Link raw sanitized logs, exact commands and hashes from the benchmark repo. Include regressions.

Follow the [contribution guide](https://github.com/sfumato-ai/seppia/blob/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8/CONTRIBUTING.md) and [PR template](https://github.com/sfumato-ai/seppia/blob/6156af6ad80e21e8f6c1a204f96cf3000c64a5a8/.github/pull_request_template.md). Include logit parity and one-, four- and eight-row GPU checks covering graph replay, duplicates, all hits, all misses, mixed placement and resizing. Run the required build, sanitizer, spill and memory checks. Gate the combined candidate on a nearly deterministic greedy HumanEval run with all 164 tasks, at least 153 passes and investigation of every changed answer. Keep the code license and the separate contributor agreement distinct.
