# Seppia CUDA failures found during NC3 validation

## Scope and baseline

Plan a separate upstream PR for the two CUDA L0 failures. Keep [NC3 #551](https://github.com/sfumato-ai/seppia/pull/551) unchanged. Investigate compiler spills and Qwen4 concurrency independently.

The upstream tip checked on December 24 was [2db56b2](https://github.com/sfumato-ai/seppia/commit/2db56b2d330acfe5388029bdbba344bc5858c920), the same commit used for the [paired validation](../benchmarks/nc3/spill/rebase/final/validation.md). These are the recorded results, pending a fresh reproduction before implementation.

| L0 test | RTX 4080, Windows SM89 | RTX A5000, Linux SM86 |
| --- | --- | --- |
| `models_expert_tier` | Illegal address at synchronization on both builds | Both rejected the source pointer in `moe::cache::seed` |
| `core_dma_batch` | Illegal address at synchronization on both builds | Passed on both builds |

[Paired L0 results](../benchmarks/nc3/spill/rebase/final/cuda-tests.csv) and [Windows memcheck diagnostics](../benchmarks/nc3/spill/rebase/final/inherited-memcheck.json) establish the symptoms. The first failing synchronization does not identify the faulting operation. Later CUDA errors can be consequences of the first fault.

## First PR — CUDA L0 correctness

1. Fetch upstream main and record its SHA. Build the baseline and candidate with matching toolkit, driver, architecture and build flags per machine. Reproduce each test in its own process with one GPU visible. Neither test requires model weights.
2. **Expert tier.** Trace `tests/l0/models_expert_tier.cpp` through `src/models/common/expert_tier.cpp` to `src/kernels/moe/cache.cu`. The UVA fixture passes a pageable vector as `host_src`. Verify the caller contract, then test mapped pinned storage with the correct device-visible address. Fill through the host mapping and keep the allocation alive through stream completion. Audit the peer fixture separately. Preserve the pointer guard, expected bytes and cache assertions. Confirm independently whether this fixes Windows.
3. **DMA batch.** Isolate the first failing phase of `tests/l0/core_dma_batch.cpp` with Compute Sanitizer and temporary test-only synchronization. In fresh processes compare the same transfer list through `cudaMemcpyBatchAsync` and individual copies in `src/core/dma_batch.cpp`. Check pointer provenance, allocation lifetime after moves, bounds, overlap and stream ordering. Retain the forced-failure test, fallback latch and telemetry assertions. Avoid a global fallback as a workaround.
4. Submit independently reviewable commits. If the DMA failure requires a runtime change unrelated to the fixture, split it into a follow-up PR so the verified fixture fix can land first.

### Evidence required

- Run each affected test directly and under Compute Sanitizer memcheck on both GPUs. Record exit codes, first error, repeated results and actual copy path. Each fixed test must pass without sanitizer errors. Keep the Linux DMA pass as a regression control.
- Run the broader CUDA L0 suite, CPU tests, strict performance lint and style checks. Repeat the focused sanitizer suite. Include the strict hot-spill scan for CUDA kernel changes. Report outstanding baseline failures explicitly.
- Publish a compact before/after table with exact revisions, toolchain versions, commands and any remaining limitations. Exclude raw prompts, build trees and large traces.

## Independent follow-ups

**CUDA 13.5 register spills.** The [compiler comparison](../benchmarks/nc3/spill/rebase/final/compiler.json) found two existing pruned projection spills on both platforms and one more in Glimmer on Windows. CUDA 13.4 SM89 was clean. Rebuild with matched flags, identify each affected specialization and compare register counts, spill loads/stores and runtime. Require numerical parity and no throughput regression before proposing a kernel change. Keep the strict check intact.

**Qwen4 concurrent decoding.** The [quick release results](../benchmarks/nc3/spill/rebase/final/quick.json) show both revisions diverging at character 121 in the three-request prose check. Reproduce with fixed prompts, sampling and cache state. Compare token IDs and logits at the first divergence for one versus three slots, then vary request ordering, graph replay and speculation one at a time. Check slot isolation and verifier state before attributing divergence to numerical rounding. Preserve the identity assertion. Track A3 cache reuse and B1 verifier clamping separately because their paired reruns agreed.
