# Partial prefix reuse for Qwen4 in Seppia

**Superseded design.** The [first implementation](2026-12-16-seppia-semantic-checkpoints.md) uses upstream's shared radix tree and bounded turn checkpoints. The interval policies and host storage calculations below remain candidates for arbitrary edits.

**Plan, 16 December 2026.** Start `codex/qwen4-prefix-checkpoints` at [upstream main `6e87c56`](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/DESIGN.md). Keep it independent of [expert-offload PR #223](https://github.com/sfumato-ai/seppia/pull/223). First target one active conversation on a GeForce RTX 4080, with text, FP8 KV and either plain decoding or DFlash2. The feature is opt-in. The service stays unchanged during development.

## Why keep intermediate state?

In the [64K Django probe](../prefix-storage.md#one-token-edit-on-the-rtx-4080), changing a single token just past 60K made Seppia recompute **65,558 tokens**. The edited request took 5.77–5.78 s through its one-token response on the older `a6af8e6` build. The first test on the new branch should recover **61,440 tokens** and prefill **4,118** if the rendered prefix still matches through 60K. Verify the actual rendered token IDs before asserting that result.

[Seppia's turn split](https://github.com/sfumato-ai/seppia/pull/118) already handles a branch just before the assistant header. [Session](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/engine/session.cpp#L59-L246) can extend live state, restore one device checkpoint, or select a longer [parked prefix](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/tier/prefix.h#L14-L42). Interior edits can miss all three. The 30 Gated DeltaNet layers need the exact recurrent and convolution state after the last reused token. A longer state cannot be truncated like attention rows.

## Implementations worth studying

These are source references at pinned revisions. Their scheduling policies are relevant even when their model formats differ.

| Implementation | What to borrow |
|---|---|
| **vLLM** | The [hybrid coordinator](https://github.com/vllm-project/vllm/blob/99ba8f3a028da4730e76cb61a23c4f2214e959b6/vllm/v1/core/kv_cache_coordinator.py#L739-L823) reduces the hit to a length that all cache groups support. [MambaManager](https://github.com/vllm-project/vllm/blob/99ba8f3a028da4730e76cb61a23c4f2214e959b6/vllm/v1/core/single_type_kv_cache_manager.py#L2427-L2465) selects valid interior states and [demotes superseded states](https://github.com/vllm-project/vllm/blob/99ba8f3a028da4730e76cb61a23c4f2214e959b6/vllm/v1/core/single_type_kv_cache_manager.py#L2921-L2965) while keeping a one-turn fallback and treating forks separately. [Matching granularity](https://github.com/vllm-project/vllm/blob/99ba8f3a028da4730e76cb61a23c4f2214e959b6/vllm/config/cache.py#L221-L228) and [retention](https://github.com/vllm-project/vllm/blob/99ba8f3a028da4730e76cb61a23c4f2214e959b6/vllm/config/cache.py#L307-L314) are independent. For Mamba groups, `0` selects semantic boundaries and `None` dense retention. The [validator rejects positive periodic intervals](https://github.com/vllm-project/vllm/blob/99ba8f3a028da4730e76cb61a23c4f2214e959b6/vllm/v1/core/kv_cache_coordinator.py#L34-L47). [Shared junction capture](https://github.com/vllm-project/vllm/blob/99ba8f3a028da4730e76cb61a23c4f2214e959b6/vllm/config/cache.py#L345-L349) is optional. |
| **SGLang** | [Level 2](https://github.com/sgl-project/sglang/blob/c768541c5ee6416d2b78910661538c9c92ba4693/python/sglang/srt/arg_groups/fields/exec_.py#L610-L632) normally keeps branches and request ends, with a soft cap of one per path. Level 3 publishes eligible prefill chunks and tracked decode boundaries. [The grids differ](https://github.com/sgl-project/sglang/blob/c768541c5ee6416d2b78910661538c9c92ba4693/python/sglang/srt/runtime_context.py#L2079-L2092). The [Mamba component](https://github.com/sgl-project/sglang/blob/c768541c5ee6416d2b78910661538c9c92ba4693/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L200-L227) can learn a branch when KV matches beyond the last state. Its [path cap](https://github.com/sgl-project/sglang/blob/c768541c5ee6416d2b78910661538c9c92ba4693/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L443-L527) sheds shallow states while retaining full KV and protecting forks, locks and the tail. [CPU tests](https://github.com/sgl-project/sglang/blob/c768541c5ee6416d2b78910661538c9c92ba4693/test/registered/unit/mem_cache/test_mamba_path_state_cap.py#L106-L240) cover host copies and in-flight work. |
| **qwen4_fast** | The [IQ implementation](https://github.com/chenwainuo/qwen4_fast/blob/d0e0fcf5b2a9223b30fd09f659c98610007fe9f5/csrc/prefix_cache.cuh#L190-L289) is the closest small-engine reference. It keeps KV in place, copies recurrent and drafter state to host slots, requires a strict prefix, and invalidates deeper slots on rewind. Its [documented policy](https://github.com/chenwainuo/qwen4_fast/blob/d0e0fcf5b2a9223b30fd09f659c98610007fe9f5/benchmarks/rtx3080ti_prefix_cache.md#L1-L15) saves the last eligible chunk before the end. A single long prefill needs more coverage for arbitrary edits. |

SGLang also offers [cost-based eviction](https://github.com/sgl-project/sglang/blob/c768541c5ee6416d2b78910661538c9c92ba4693/python/sglang/srt/mem_cache/evict_policy.py#L85-L118). Its [priority](https://github.com/sgl-project/sglang/blob/c768541c5ee6416d2b78910661538c9c92ba4693/python/sglang/srt/mem_cache/unified_cache/components/mamba.py#L685-L763) combines a last-use watermark with the estimated cost of rebuilding from the nearest surviving predecessor. Recompute that cost when predecessors disappear. Test it later with measured Seppia prefill times. The supplied coefficients were fitted to a different model.

## Which checkpoints survive?

Use token distance from the prompt end as age. For a cold prefill of length `T`, consider existing chunk ends `p` on the 4K grid, with `0 < p < T`. Keep every 64K anchor. For the others, let `d` be the largest power of two dividing `p` in tokens. Keep the point while `T − p ≤ 4d`. This yields 4K spacing over the newest 16K, then 8K, 16K, 32K and finally 64K. An aligned 512K prefill keeps these positions in K tokens.

```text
64  128  192  256  320  384  416  448  464  480  488  496  500  504  508
```

Plan captures against the known prompt end **before** starting prefill. Copy only the surviving states. On extension, retire obsolete positions and add newly crossed eligible boundaries. A point retired under this rule never becomes eligible again as the prompt grows. After a rewind, only previously saved and newly materialized positions exist. Record holes from shifted chunks, skipped captures and decode-only spans. Never claim a maximum replay bound for those cases.

### Calculated storage and unchanged tokens replayed

The [payload calculation](../prefix-storage.md#payload-calculation) gives 77,658,112 bytes per complete restart state with DFlash2. The proposed interior format drops the 993,280 bytes of logits, leaving **76,664,832 bytes (73.11 MiB)**, or **63.11 MiB** without DFlash2. The GPU retains one copy of FP8 KV and sparse index rows, 5,280 MiB at 512K. These estimates exclude alignment, metadata, pinned allocator overhead, working memory and the existing device endpoint.

| Cold prompt | Interior states | Extra host payload | Every 4K, host | Largest gap with age bands |
|---:|---:|---:|---:|---:|
| 64K | 7 | 0.50 GiB | 1.07 GiB | 16K |
| 128K | 9 | 0.64 GiB | 2.21 GiB | 32K |
| 256K | 11 | 0.79 GiB | 4.50 GiB | 64K |
| 512K | 15 | 1.07 GiB | 9.07 GiB | 64K |

| 512K policy | Slots | Mean replay for edits in last 16K | Mean replay for edits anywhere | Largest gap |
|---|---:|---:|---:|---:|
| Endpoint only | 0 | 504K | 256K | 512K |
| Every 32K | 15 | 24K | **16K** | 32K |
| Newest 15 at 4K spacing | 15 | **2K** | 199.75K | 452K |
| Age bands with 64K anchors | 15 | **2K** | 26.69K | 64K |

Each mean assumes a uniformly located first difference within the stated region. Replay counts only unchanged tokens between the restored position and the first difference. All policies must process the changed suffix. If edits are uniform within each of the last 16K and the earlier 496K, age bands beat 32K spacing in replay tokens when **more than 34.8%** of edits land in the last 16K. TTFT also depends on depth, copies, earlier endpoint parking and queue time. Measure the edit distribution before choosing a default.

Reproduce both estimates with the [policy simulator](../../scripts/prefix_retention.py) and the [storage calculator](../../scripts/prefix_storage.py). K means 1,024 tokens.

```sh
python -S scripts/prefix_retention.py
python -S scripts/prefix_storage.py --tokens 524288
```

## Implementation order on the Seppia branch

1. **Plan and select checkpoints on CPU.** Add a bounded, per-session list and a disabled-by-default option in [engine options](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/engine/options.cpp). Use a single token history for the active path. Compute its longest common prefix with the new rendered IDs once. Among ready interior states, require matching cache identity, valid rows through `p`, `p ≤ common` and `p < new_length`. Compare with live, device and validated parked hits by usable length. Preserve today's priority on ties. Test with the fake runtime in [engine_session.cpp](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/tests/cpu/engine_session.cpp#L256-L375).
2. **Budget the host slots.** Carve an explicit sub-budget from the [resolved pinned host allowance](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/tier/make.cpp#L191-L235) before sizing the parking slab. Test 1,152 MiB within 8 GiB, leaving 7,040 MiB for parking. Cap slots by actual aligned payload plus metadata. Preserve space for one full parked history when the original allowance could hold one. On a smaller allowance, thin by doubling the base stride and anchor spacing until the plan fits, or skip with a counter. With host caching off, allocate nothing. Keep interior slots out of [ordinary slab replacement](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/tier/slab.cpp#L59-L89), which removes superseded ancestors. No disk format change.
3. **Capture at existing chunk boundaries.** Add an optional model-neutral hook to [PrefillRequest](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/models/common/model.h#L79-L91). Qwen4 exposes its own state spans and metadata after [drafter advancement and position updates](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/models/qwen4/forward.cpp#L2719-L2749). Start with cold and grid-aligned 2K or 4K chunks. Skip unaligned points without forcing extra calls to the model head. Preserve PLE prefetch. Copy the GDN matrices and convolutions, PLE convolution, QSA tail and positional metadata. Reconstruct token history from the validated IDs. Keep the [existing device checkpoint](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/models/qwen4/qwen4.cpp#L1257-L1342) intact. Interior chunks have no valid last logits, so require at least one new token before sampling.
4. **Restore safely.** First order transfers on the producer stream. Reserve each slot until its copy completes. Publish a ready record only after the event, with row generation, length, format and drafter identity. Before overwriting rows, preserve the previous endpoint through the existing parking path when applicable and invalidate all descendants of the restored point. Drop the entire list on reset, cancellation, incompatible session, unrelated parked restore or loss of backing rows. Reject invalid metadata before writing. If adoption fails after writing, reset and prefill cold. Never read a state from an abandoned branch. Benchmark a separate copy stream only if traces justify staging costs.
5. **Add DFlash2 and validate.** Use the [ring, position and shortlist](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/models/common/dflash2.cpp#L2197-L2250) from the same boundary as the target. Honor the auxiliary-stream completion event. Start with suffix lookup explicitly off. [Hybrid suffix adoption](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/models/common/spec_helpers.h#L483-L516) resets its index, so test rebuilding from the confirmed prefix before enabling it. Keep the current path for images, [MTP windows](https://github.com/sfumato-ai/seppia/blob/6e87c56c6aeeeb10b7d37c087c29d58d21a93256/src/models/qwen4/mtp.cpp#L1361-L1398), sealed KV, unsupported runtimes and speculative decode captures. Track each bypass.

## Evidence before proposing a PR

- Compare upstream, feature off, uniform, newest-only and age bands under the same total host and VRAM budgets. Test the [Django sequence](../../scripts/fork_prefix.py) at both chunk sizes, plus early edits, boundary ±1, exact truncation, repeated forks, append, regenerate, cancellation, pressure and A → B → A switches. Preserve full endpoint hits. A request ending at an interior checkpoint must use an earlier state to regenerate logits.
- Verify saved state bytes against a pause at the same chunk boundary. Compare subsequent logits and greedy output to a cold run with identical chunking. Separately measure normal cold-versus-replay drift, DFlash2 acceptance and repetition. Run all 164 HumanEval tasks as a regression check against this exact base and investigate changed answers. Short standalone tasks rarely exercise recovery, so include forced-reuse tests. Follow the upstream CPU, GPU, sanitizer and memory gates.
- Start with three alternating pairs at 32K and 64K cached plus 8K input on resident and software-limited 16 GiB configurations. Extend to 128K, 256K and 512K where feasible. Log common length, actual reuse, unchanged replay, changed suffix, TTFT, decode tok/s, capture and restore bytes/time, old endpoint park time, peak pinned RAM and VRAM, eviction reasons and skipped points. Check 2/4/8 independent 64K clients for parking regressions. Store counters without prompt contents.
- For the first prototype, aim for a correct 60K restart, lower median edit TTFT, no incorrect reuse, and at most 2% overhead on cold prefill and normal append versus feature off. Repeat close calls. If the smaller parking slab loses important hits, report the tradeoff before deployment.

**Follow-up for multiple sessions.** The first branch can only rewind while its matching GPU rows survive. To handle an edit after switching conversations, store one immutable parked KV/index history with several restart states that reference it. Restore rows only to the chosen boundary, pin the owner during transfer and invalidate references on eviction. Test branch promotion, one-turn rollback and measured cost-based retirement separately. Evaluate decode checkpoints only at accepted, fully materialized boundaries.
