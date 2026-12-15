# Why eight 64K prefixes missed in a 7 GiB host cache

[RTX 4080 results](fork-4080.md) · [Storage arithmetic](../../prefix-storage.md) · [Per-request records](fork-4080-requests.csv) · [Reproduction](fork-4080-reproduction.md)

**The first run restored five of eight prefixes.** Each stored snapshot fit the available memory. After the requests started, larger snapshots replaced smaller ones and left gaps that were too small for the next write.

## What happened on the GPU

We primed eight independent Django prompts in client order 0 through 7. A short unrelated request parked the final prime. Then all eight clients submitted their own continuation. The upstream `bfb216e` server handled the requests in the order below. It had a 7,168 MiB pinned host cache and no disk cache.

| Client in service order | 5 | 6 | 3 | 1 | 0 | 4 | 7 | 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reused tokens | 65,554 | 65,554 | 65,554 | 65,554 | 0 | 65,554 | 0 | 0 |
| First token less queue time, s | 0.78 | 0.81 | 0.84 | 0.83 | 6.30 | 0.85 | 6.35 | 6.34 |

The [miss diagnostic](fork-4080-parking-miss.json) records four host LRU evictions, 249.4 service tok/s, 131.40 seconds wall time and a last first token at 118.01 seconds. Three clients had to prefill all 73,763 tokens. We excluded this run from the fully cached comparisons. The [earlier resident study](fork-4080-history.md) added 16 GiB of SSD overflow to 7 GiB of host parking at eight clients. The [latest comparison](fork-4080.md#independent-64k-requests) uses SSD alone at both GPU budgets. The SSD allowance is independent of the VRAM placement budget.

## Why total capacity was misleading

For this model and drafter, the packed bytes for a snapshot of length `n` are

~~~text
77,658,112 + 10 × (1,024 × n + 128 × ceil(n / 4))
~~~

The fixed term includes the recurrent state and the DFlash2 ring. The [calculator](../../../scripts/prefix_storage.py) lists the components. A prime has 65,558 formatted tokens. Its restart point precedes the last four tokens. The extension adds 8,205 formatted tokens and moves that restart point forward by the same amount.

| Parked state | Tokens | Bytes | MiB each | GiB for eight |
|---|---:|---:|---:|---:|
| Prime | 65,554 | 769,908,992 | 734.24 | 5.736 |
| Extended prompt | 73,759 | 856,553,472 | 816.87 | 6.382 |

The [session](https://github.com/sfumato-ai/seppia/blob/bfb216e9b404b3c668897a6315e27d534f518f62/src/engine/session.cpp) finds and protects the next matching checkpoint, parks the previous extended prompt, then restores the protected checkpoint. The [slab](https://github.com/sfumato-ai/seppia/blob/bfb216e9b404b3c668897a6315e27d534f518f62/src/tier/slab.cpp) releases a superseded prefix and looks for the first contiguous gap that fits. A 734.24 MiB gap cannot hold an 816.87 MiB replacement. The allocator can evict other clients to make a larger gap. A host eviction can preserve a cache hit when SSD overflow is available.

## Replaying all queue orders

The [CPU probe](../../../scripts/fork_slot_probe.cpp) calls the actual fork `tier::Slab` at [7811595](https://github.com/harryzhou2000/seppia/commit/781159547d1b28022ebc224b204a4f71bf7b94ea), using the two measured payload sizes and distinct short token keys. It primes in a fixed order and enumerates every permutation of the next eight clients. It models one burst with no SSD and stops after the final restore. It allocates metadata only. Actual traffic may favor particular arrival orders.

| Minimum slot, MiB | Primed | Orders with 8 hits out of 40,320 | Hits in the observed order |
|---:|---:|---:|---:|
| 0, default | 8 | 24 | 5 |
| 768 | 8 | 24 | 5 |
| 800 | 8 | 0 | 4 |
| 816 | 8 | 0 | 4 |
| 817 | 8 | 40,320 | 8 |
| 832 | 8 | 40,320 | 8 |
| 896 | 8 | 40,320 | 8 |
| 897 | 7 | 0 | 6 |

The [full histogram](fork-4080-slot-orders.csv) shows 5.53 hits on average with default allocation under equally weighted orders. The observed order reproduced the four evictions and the exact five-hit pattern. A floor just below the extension size wastes space while still forcing the replacement to move.

For these eight similar requests, `SEPPIA_KV_HOST_MIN_SLOT_MIB=832` reserves 6.5 GiB inside the existing 7 GiB host allocation. Each extension fits in the original slot. The extra space is available to that slot alone. Payload lengths, restart positions, copy sizes, the disk format and model arithmetic stay unchanged. Unset or zero retains default allocation. The option applies to every nonempty host snapshot, so it can substantially reduce capacity for short conversations. Larger extensions can outgrow it.

**The 832 MiB result is an allocator test.** The Windows host had 35.73 GiB of commit headroom after the primary trials, below the 41.5 GiB reserved for an additional RAM-only model run. We skipped that run. The [timed eight-client comparison](fork-4080.md#independent-64k-requests) uses SSD parking and has no host slot minimum. It provides no measurement of this option's effect on throughput.

This setting addresses fragmentation. It does not add periodic checkpoints or let the engine resume from an arbitrary shared substring. See the [prefix-storage comparison](../../prefix-storage.md) for the difference.
