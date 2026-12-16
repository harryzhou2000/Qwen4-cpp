# Bounded turn checkpoints for Qwen4

**16 December 2026** · [Feature branch](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-prefix-checkpoints) · [Replay and controls](../benchmarks/coding/semantic-checkpoints/README.md)

**Updated after [#274](https://github.com/sfumato-ai/seppia/pull/274).** The [rebased draft](https://github.com/sfumato-ai/seppia/pull/275) uses upstream's single-shot pool setup and KV-first budgeting. Zero keeps upstream's automatic policy. With one active slot that means zero checkpoints, although an exact continuation can extend the idle sequence. With multiple slots the planner can allocate checkpoints automatically. A positive count enables bounded turn history from remaining memory. See the [new comparison](../benchmarks/coding/semantic-checkpoints/after-274.md).

## Original scope before the upstream fix

Start from [Seppia main `30a9613`](https://github.com/sfumato-ai/seppia/commit/30a9613660a02bdd807fc2ace12cd5802fc58c3b). Keep this work independent of [expert offload #223](https://github.com/sfumato-ai/seppia/pull/223). The first use case is a coding agent that retries an interrupted response or forks a conversation. Preserve the last few complete *prompt* boundaries. An assistant response enters a later checkpoint when it is part of a subsequent prompt. Restarting halfway through a generated response still requires replaying its unsaved suffix.

## What main already provides

1. The [chat renderer](https://github.com/sfumato-ai/seppia/blob/30a9613660a02bdd807fc2ace12cd5802fc58c3b/src/serve/openai.cpp#L647-L675) verifies up to four explicit cache boundaries against the rendered IDs. With none, it supplies a split before the assistant header.
2. The [radix pool](https://github.com/sfumato-ai/seppia/blob/30a9613660a02bdd807fc2ace12cd5802fc58c3b/src/engine/kv_pool.cpp#L425-L489) shares complete KV pages and checks the token path and namespace. A recurrent model needs a restart state at the selected node. A longer common prefix alone cannot recover the earlier Gated DeltaNet matrices.
3. The [Qwen4 runtime](https://github.com/sfumato-ai/seppia/blob/30a9613660a02bdd807fc2ace12cd5802fc58c3b/src/models/qwen4/batch_pool.cpp#L513-L591) already copies the Gated DeltaNet recurrent and convolution state, PLE convolution and previous IDs, sparse indexer tail and position. Attention pages stay shared.

The live path leaves these snapshots unavailable. [Initialization](https://github.com/sfumato-ai/seppia/blob/30a9613660a02bdd807fc2ace12cd5802fc58c3b/src/models/common/model.h#L169-L180) creates one active slot and zero checkpoint slots. [Qwen4 reports those counts](https://github.com/sfumato-ai/seppia/blob/30a9613660a02bdd807fc2ace12cd5802fc58c3b/src/models/qwen4/batch_pool.cpp#L144-L165). The [second planner](https://github.com/sfumato-ai/seppia/blob/30a9613660a02bdd807fc2ace12cd5802fc58c3b/src/engine/plan.cpp#L28-L64) requires multiple active slots and an existing positive checkpoint count. The [64 MiB estimate](https://github.com/sfumato-ai/seppia/blob/30a9613660a02bdd807fc2ace12cd5802fc58c3b/src/models/qwen4/probe.cpp#L101-L102) alone cannot create a slot. The CPU control manually supplies slots to isolate this gap.

## First implementation

- Request 0–32 device slots with `--checkpoint-slots` or `SEPPIA_CHECKPOINT_SLOTS`. Zero is the default. Account for state in model placement, then fit the requested count to measured space after warmup, independently of active request count. Inspect the fitted count in the startup log. With cache isolation off the request is ignored.
- Start with four slots globally, shared across all conversations. For independent clients use tenant isolation and separate namespaces. A tenant can exert eviction pressure on another tenant, but cannot match its tokens. Shared cache mode intentionally permits cross-client reuse.
- Prefer explicit splits or the pre-assistant boundary. Align down to 16 tokens. For raw completions use the last page strictly before the prompt end, leaving at least one token to compute logits. A warm-only call can capture an exact page end for a later extension. Never save a partially processed chunk or speculative tail.
- Reuse the deepest eligible node. Keep earlier complete boundaries after cancellation. Skip duplicate copies. Invalidate a slot on copy failure and unwind failed admission. Evict intermediate states before final states, with a temporary preference for nodes with multiple children. That preference expires after twice the slot count in checkpoint touches. The underlying KV pages can still be evicted.
- Restrict the option to compatible Qwen4 text runs with unsealed KV and no drafter. Use `--no-vision --drafter none --quant kv=fp8`. Supporting images, sealed KV or speculative decoding requires validating rotary offsets, mutable tails or drafter history at the same boundary.

## Decision after the replay

Keep this as an opt-in experiment. The main benefit came from provisioning slots. Three slots nearly matched four in the scheduler replay. Four is a useful starting point for one conversation when about 253 MiB is available. The experiment does not establish the best eviction policy.

Before deployment, compare next-token logits under matched chunking and test long contexts and concurrent page pressure. Measure prompt latency, capacity displaced by checkpoints and accuracy separately. Add DFlash2 only after its history can be restored safely. Revisit [interval checkpoints and nonuniform retirement](2026-12-16-seppia-prefix-checkpoints.md) if real edits frequently land inside long, previously unsplit turns.
