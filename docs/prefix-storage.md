# Prefix reuse and checkpoint storage for Qwen4-35B-A3B

**Seppia can restore a complete saved prefix of a longer request.** A partial match inside a saved sequence gives no restart point by itself. The 30 Gated DeltaNet layers need their recurrent matrices and convolution histories at the exact boundary. Attention rows alone cannot supply them.

The [session](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/engine/session.cpp#L59-L246) checks whether the new prompt extends live state, can restart from one device checkpoint, or has a longer [parked prefix](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/tier/prefix.h#L14-L40). Chat normally [places the checkpoint](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/serve/openai.cpp#L644-L648) before the assistant generation header. Split eligibility depends on prompt length and image positions. A longer parked sequence normally [supersedes its ancestors](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/tier/slab.cpp#L74-L81). A 2,048-token prefill chunk is a compute batch. These builds do not create a reusable checkpoint every 2,048 tokens.

For example, if a 512K conversation changes at position 350K, an endpoint at 512K cannot be used. A surviving 256K snapshot would allow reuse through 256K. Periodic 16K checkpoints could instead restart at 336K, replay 14K of unchanged input and process the changed suffix. A change near the first system token defeats nearly every checkpoint. Stable effort tags, tool schemas, image dimensions and image encodings matter.

## Payload calculation

Use `K = 1,024 tokens`. For FP8 KV and the compressed sparse index in this model, the [packed rows](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/models/qwen4/qwen4.cpp#L1395-L1417) occupy

```text
R(t) = 10 × (2 × 2 × 256 × t + 128 × ceil(t / 4)) bytes
```

This gives 10,240 KV bytes and an average 320 index bytes per token. A 512K history has 5,120 MiB of KV and 160 MiB of index rows. The [target checkpoint](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/models/qwen4/qwen4.cpp#L1244-L1283) and [DFlash2 ring](https://github.com/sfumato-ai/seppia/blob/affaaa734dd0f97520c36217207f9d1e2d784b68/src/models/common/dflash2.cpp#L2209-L2212) add a fixed **77,658,112 bytes**. The draft weights are INT8 and the sliding KV ring is BF16.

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
