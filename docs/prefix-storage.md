# Prefix reuse and checkpoint storage for Qwen4-35B-A3B

The [current comparison](benchmarks/coding/semantic-checkpoints/after-274.md) covers upstream’s automatic checkpoints with multiple slots and the explicit single-request option in [#275](https://github.com/sfumato-ai/seppia/pull/275). The [earlier semantic checkpoint replay](benchmarks/coding/semantic-checkpoints/README.md) tests Seppia's newer paged runtime at `30a9613`. Four opt-in device checkpoints cost 252.45 MiB of state for the tested Qwen4 configuration. The [earlier proposal](plans/2026-12-16-seppia-prefix-checkpoints.md) compares vLLM, SGLang and qwen4_fast and estimates the cost of denser checkpoints near the end of a conversation. The measurements below describe the older session runtime.

**Seppia has no automatic interval checkpointing.** It can reuse a saved prefix when every token in that state matches the start of the next prompt. A match that ends inside a saved sequence gives no restart point by itself. The 30 Gated DeltaNet layers need their recurrent matrices and convolution histories at the exact boundary. Attention rows alone cannot supply them.

The [newer 4080 baseline](https://github.com/sfumato-ai/seppia/commit/df833db2a4e416a7a6d2bf4391ae23c2732a1a23) has the same [session](https://github.com/sfumato-ai/seppia/blob/df833db2a4e416a7a6d2bf4391ae23c2732a1a23/src/engine/session.cpp#L184-L245), chat split and parked-prefix code as the build in the edit test below. The fork isolates changes in Gated DeltaNet, sparse attention and hyper-connection arithmetic under separate fingerprints. Its [optional host slot minimum](benchmarks/coding/fork-4080-parking.md) can reduce fragmentation when a conversation grows. All these options leave the restart locations unchanged.

The [session](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/engine/session.cpp#L59-L246) checks whether the new prompt extends live state, can restart from one device checkpoint, or has a longer [parked prefix](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/tier/prefix.h#L14-L40). Chat normally [places the checkpoint](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/serve/openai.cpp#L644-L648) before the assistant generation header. On a fresh prefill the engine saves the prompt endpoint instead if the split is absent, too short or followed by an image. A longer parked sequence normally [supersedes its ancestors](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/tier/slab.cpp#L74-L81).

The deployed SM86 build and upstream `a6af8e6` use the same session, prefix search and host eviction code. The service uses a 524,288-token context and 8 GiB of host parking with no disk tier. Three settings control different resources.

| Setting | What it controls |
|---|---|
| `--prefill-chunk` | Compute batch size, 2,048 tokens on the deployed A5000. No intermediate snapshots are retained by the chunk loop. |
| `--min-park-tokens` | Minimum length for parking, 256 by default. It also sets a lower bound on the chat split. |
| `--kv-host-budget` | Bytes available for complete parked histories. Increasing it can reduce eviction across conversations. It does not create earlier restart points within a prompt. |

The separate [warmup command](https://github.com/sfumato-ai/seppia/blob/a6af8e60ddd299731595009cd28ec717bf28f015/src/cli/warmup.cpp#L76-L110) can precompute a known shared prefix with disk parking enabled. It requires the prefix to be chosen in advance. All periodic layouts below are design estimates.

### One-token edit on the RTX 4080

I ran the unmodified upstream `a6af8e6` server with a 2 GiB host tier and an 81,920-token context. The [probe](../scripts/fork_prefix.py) verifies that only token 61,443 (zero-based, before chat formatting) changed in the 65,536-token Django input. Both 2,048- and 4,096-token prefill chunks gave the same [cache counters](benchmarks/coding/fork-4080-prefix.csv).

| Request in order | Source | Prompt | Reused | Recomputed |
|---|---|---:|---:|---:|
| Original | Cold | 65,558 | 0 | 65,558 |
| One-token edit after 60K | Cold | 65,558 | 0 | 65,558 |
| Restore original | Parked | 65,558 | 65,554 | 4 |
| Regenerate original | Device checkpoint | 65,558 | 65,554 | 4 |
| Append assistant and user turns | Live extension | 73,763 | 65,558 | 8,205 |

The edited requests took 5.77–5.78 seconds through the one-token response, close to the initial 5.74 seconds. Regeneration took 20–36 ms. These are local measurements. The A5000 service stayed online and was not used for the probe.

For example, if a 512K conversation changes at position 350K, an endpoint at 512K cannot be used. A surviving 256K snapshot would allow reuse through 256K. Periodic 16K checkpoints could instead restart at 336K, replay 14K of unchanged input and process the changed suffix. A change near the first system token defeats nearly every checkpoint. Stable effort tags, tool schemas, image dimensions and image encodings matter.

## Payload calculation

Use `K = 1,024 tokens`. For FP8 KV and the compressed sparse index in this model, the [packed rows](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/models/qwen4/qwen4.cpp#L1395-L1417) occupy

```text
R(t) = 10 × (2 × 2 × 256 × t + 128 × ceil(t / 4)) bytes
```

This gives 10,240 KV bytes and an average 320 index bytes per token. A 512K history has 5,120 MiB of KV and 160 MiB of index rows. The [target checkpoint](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/models/qwen4/qwen4.cpp#L1244-L1283) and [DFlash2 ring](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/models/common/dflash2.cpp#L2209-L2212) add a fixed **77,658,112 bytes**. The sliding KV ring is BF16 even with the `draft=int8` weight policy.

| Restart component | Calculation in bytes | MiB |
|---|---|---:|
| FP32 recurrent matrices | 30 × 32 × 128² × 4 | 60.000 |
| FP32 GDN convolution | 30 × 3 × 8,192 × 4 | 2.813 |
| FP32 PLE convolution | 9 × 4 × 2,048 × 4 | 0.281 |
| FP32 sparse index tail | 10 × 4 × 128 × 4 | 0.020 |
| FP32 last logits | 248,320 × 4 | 0.947 |
| BF16 DFlash2 ring | 5 × 2 × 2,048 × 2 × 128 × 2 | 10.000 |

### One shared copy of the rows

Calculated GiB for one history, including its endpoint. Only the endpoint row describes an ordinary complete parked snapshot. The other rows model a possible extension for unchanged history. They exclude the live working state, allocator and VMM rounding, token IDs, host metadata, weights and scratch.

| Spacing | 64K | 128K | 256K | 512K |
|---|---:|---:|---:|---:|
| Endpoint only | 0.72 | 1.36 | 2.65 | 5.23 |
| 64K | 0.72 | 1.43 | 2.87 | 5.73 |
| 32K | 0.79 | 1.58 | 3.16 | 6.31 |
| 16K | 0.93 | 1.87 | 3.74 | 7.47 |
| 8K | 1.22 | 2.45 | 4.89 | 9.79 |
| 4K | 1.80 | 3.60 | 7.21 | 14.41 |
| 2K | 2.96 | 5.92 | 11.84 | 23.67 |

For interval `d`, checkpoint count `n = ceil(t / d)` and state size `S`, the payload is `R(t) + nS`. Keeping all independent snapshots would add `R(d) + R(2d) + … + R((n−1)d)`. At 512K with 8K spacing, independent snapshots would cost 172.21 GiB. Sharing the rows costs 9.79 GiB.

**For an 8 GiB host budget** a fully parked 512K history could use 16K spacing at 7.47 GiB, with little space left for other histories. A single active history could keep KV, index and the last restart point on the GPU. Its earlier 8K restart points would then cost only `(n−1)S`, or 4.56 GiB in host RAM. This assumes valid GPU rows through the selected boundary. An implementation must invalidate rewritten descendants, preserve positional and drafter metadata and avoid splitting images. A fixed grid with every point retained bounds redundant prefill to fewer than one interval, averaging about half an interval for uniformly distributed edits. Changed tokens still need to be processed.

Run the [calculator](../scripts/prefix_storage.py) without a GPU. It prints all three layouts and checks the aligned and partial final interval formulas.

```shell
python -S scripts/prefix_storage.py
python -S scripts/prefix_storage.py --lengths 64 128 256 512 --steps 32 16 8 4 --tokens 65558
```
