# Where Qwen4 spends time during prefill and decode

[Speed and accuracy](fork-coding.md) · [Reproduce the measurements](fork-coding-reproduction.md) · [Engine branch](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-hybrid)

A greedy DFlash2 round verifies the anchor and seven candidates in one target forward pass. The tree can contain siblings. At each of 40 MoE layers the eight rows request eight experts apiece. The two recorded continuations average 28.4 and 29.0 **distinct** experts per layer per round. Reusing the same expert across rows is essential.

With the full model on the 4080 the large projections already stream weights efficiently. At a fixed 16 GiB ceiling, missing experts add a second bottleneck. Each miss needs 1,114,112 bytes of IQ4_XS gate and up weights plus 589,824 bytes of Q4_K down weights. Moving one expert at 25 GB/s would take about 68 µs. A resident layer's entire expert computation often takes less than twice that.

## What the unprofiled screens showed

The cells are tokens/s on the same 4,096 target IDs, with 536,576 KV positions reserved and a 14,848 MiB engine budget. Each pair is a single trial. Use the [repeat panel](fork-coding.md) for comparisons with upstream. The prefix `fork-cd-` is omitted from [run tags](fork-runs.json). Rows at different revisions can also differ in compiler output.

| Change | Revision | 32K | 64K | Tags |
|---|---|---:|---:|---|
| Frequency-aware eviction | `9de8d97` | 191.2 | 191.4 | `fpc1 fmc1` |
| Also overlap transfers and compute | `cab10f3` | 205.4 | 205.8 | `o6pc o6mc` |
| Also start cached gate and up work early | `cab10f3` | 208.3 | 208.6 | `xpc1 xmc1` |
| Also specialize eight-row projections | `8515eb3` | 210.2 | 212.1 | `k8pc1 k8mc1` |
| Also redistribute slots | `8515eb3` | 221.2 | 222.1 | `b8pc1 b8mc1` |
| Same options on the staged build | `9735fc3` | 221.0 | 220.3 | `bxpc1 bxmc1` |
| Also stage cached down results | `9735fc3` | 230.0 | 229.1 | `sxpc1 sxmc1` |

## Which expert stays in VRAM

The stock cache evicts the least recently used expert among entries outside the current active set. The [frequency policy](https://github.com/harryzhou2000/seppia/blob/9735fc3399b08ebd36b49f12c5133bc64014c5ab/src/kernels/moe/cache.cu) adds one 32-bit counter per layer and expert, 40 KiB total. A layer updates it once per routed batch. Let $I_e$ be 1 if any row requests expert $e$, else 0. Let $a_e$ be the number of rounds since its last request, capped at 65,535.

$$
d_e = f_e - \lceil f_e/128\rceil,\qquad
f_e \leftarrow d_e + 64 I_e,\qquad
p_e = \left\lfloor\frac{(d_e+32)2^{16}}{a_e+8}\right\rfloor .
$$

The GPU protects all current hits, uses empty slots first, then evicts entries with the smallest $p_e$, breaking ties by oldest stamp and then lowest slot. This changes storage decisions. Router logits, top-eight choices and expert weights stay the same.

Some layers benefit more than others from a larger cache. For example the [first 256 rounds at 32K](fork-coding-costs.csv) had 2,637 misses in layer 0 with 90 slots. Giving it 154 slots cut that count to 747. The same shift in layer 3 saved 250 misses. We solve a small integer allocation problem using one cost curve $C_i$ per layer.

$$
\min_{\Delta} \sum_{i=0}^{39} C_i(90+\Delta_i),
\quad \Delta_i\in\{-16,0,16,32,48,64\},
\quad \sum_i\Delta_i=0 .
$$

[Dynamic programming](../../../scripts/route_cache.py) keeps the least costly prefix of layers for each cumulative shift. The same vector applies unchanged across context lengths. It uses no future requests at serving time. The 32K matched continuation contributed the calibration prefix. The 64K cases did not. All are from one Django task, so transfer to unrelated code remains uncertain. Equal-sized experts and a mapped-page check prevent capacity inflation.

[Simulation](fork-coding-routes.csv) starts from sequential expert IDs. The [GPU counter run](fork-coding-cache.csv) includes the actual warm cache state when decode starts, with two snapshots around the measured rounds. Both count a routed expert once per batch even if all eight rows need it. Requested bytes are the miss count times the two plane strides. Nsight Systems records the time of the copy kernels. Neither measurement counts PCIe packets.

| Mean slots | Continuation | LRU misses | Frequency misses | With layer shifts | Hit rate change | Requested GiB saved vs LRU |
|---:|---|---:|---:|---:|---:|---:|
| 90 | 32K | 188,706 | 158,670 | 144,546 | 85.44% → 88.85% | 70.08 |
| 90 | 64K | 197,115 | 162,095 | 149,400 | 84.57% → 88.31% | 75.72 |
| 161 | 32K | 42,536 | 35,349 | 30,292 | 96.72% → 97.66% | 19.43 |
| 161 | 64K | 39,641 | 34,308 | 29,574 | 96.90% → 97.68% | 15.98 |

The GPU and simulation agreed on all 1,296,154 distinct requests at 32K and 1,277,488 at 64K. They differed by up to 334 misses across the twelve comparisons.

### How much could a better eviction policy save?

[Belady's offline algorithm](../../../scripts/route_cache.py) gives a lower bound for a fixed assignment of slots to layers. The simulator starts from the same sequential IDs as the causal policies. At each layer it pins every expert in the current request and evicts unrequested residents in decreasing order of the time until their next use. All the experts in a request must fit at once. This calculation sees the entire trace. Serving has no information about future routes.

| Mean slots | Output | Simulated misses after redistribution | Offline minimum with the same slots | Possible reduction in loads |
|---:|---|---:|---:|---:|
| 90 | 32K | 144,591 | 88,101 | 39.1% |
| 90 | 64K | 149,485 | 90,703 | 39.3% |
| 161 | 32K | 30,527 | 14,954 | 51.0% |
| 161 | 64K | 29,810 | 14,744 | 50.5% |

The absolute opportunity is bigger with 90 slots. At 64K an oracle could avoid 58,782 loads with 90 slots and 15,066 with 161 slots. The corresponding reduction in response time would be smaller than the percentage of loads avoided because compute overlaps some transfers. The [trace summary](fork-coding-routes.csv) also includes the lower bound with uniform slot counts.

## Hiding transfers

The [scheduler](https://github.com/harryzhou2000/seppia/blob/9735fc3399b08ebd36b49f12c5133bc64014c5ab/src/models/qwen4/forward.cpp) uses the existing two CUDA streams and events. The router records the hit and miss positions before replacing any slots. A hit's weights must stay resident until that layer finishes.

1. The main stream selects slots and starts bringing in the missing gate and up weights. The other stream runs the shared expert, then computes the routed gate and up projections for hits.
2. As soon as the hit activations are ready, the second stream also runs their Q4_K down projections. Its 512 KiB scratch stores one FP32 weighted contribution per row, route and hidden channel. The main stream can still be filling either weight plane.
3. The missing gate and up projections can start once their weights have arrived. The final down pass waits for those activations and the missing down weights. It computes the remaining terms and reads the early ones in the original order.

Reassociation of FP32 sums can alter greedy answers. The [merge kernel](https://github.com/harryzhou2000/seppia/blob/9735fc3399b08ebd36b49f12c5133bc64014c5ab/src/kernels/moe/down.cu) retains the stock expert compaction, warp assignment, BF16 rounding and FP32 addition sequence. The separate branch-order experiment is incompatible with this path. The GPU test poisons inactive activations with NaNs and compares output bytes for all hits, no hits and mixed partitions.

### Nsight Systems on one live 32K response

The [aligned node trace](fork-coding-steady.csv) covers the same 90 rounds of live reasoning for each setting. Numbers are means in milliseconds per round. Timings of overlapping work cannot be added to get elapsed time.

| Policy on an early build | Fill kernels | Fill overlapping gate/up | Whole round |
|---|---:|---:|---:|
| LRU | 9.330 | 0 | 19.328 |
| Frequency | 7.834 | 0 | 18.026 |
| Frequency + overlap | 8.020 | 1.607 | 16.742 |
| Frequency + split | 8.049 | 2.186 | 16.613 |

With slot redistribution and the eight-row kernels enabled, [staging](fork-coding-staging.csv) cut the combined interval from remap through final down across the 40 layers from **9.400 to 8.833 ms** at 90 slots. Of the 1.363 ms spent on early down work, 0.996 ms overlapped a fill. At 161 slots only 0.317 of 1.280 ms overlapped a fill.

The [paired layer timings](fork-coding-fill.csv) show why. For each layer of each aligned round, group by the shorter of the two total fill durations. A short duration is a proxy for few or zero misses. A delayed kernel alone cannot identify the exact number.

| Mean slots | Fill duration | Layer observations | Median time saved per layer |
|---:|---|---:|---:|
| 90 | <20 µs | 690 | −2.61 µs |
| 90 | 20 to <95 µs | 812 | +3.57 µs |
| 90 | ≥95 µs | 2,098 | +23.17 µs |
| 161 | <20 µs | 2,424 | −2.78 µs |
| 161 | 20 to <95 µs | 755 | +2.02 µs |
| 161 | ≥95 µs | 421 | +21.60 µs |

## Prefill with a fixed expert cache

The [eight Nsight Systems captures](fork-coding-prefill.csv) use one 32K cached prefix and 8,205 new tokens on [the same binary](https://github.com/harryzhou2000/seppia/commit/207135ddba83101967d364be9e6698c5b7a94ea4). Each layer has 90 slots on average after redistribution. All eight runs stage the missing experts in groups of up to 32. The [pipeline](https://github.com/harryzhou2000/seppia/blob/207135ddba83101967d364be9e6698c5b7a94ea4/src/nn/moe.cpp#L93-L143) alternates two scratch buffers at 512 rows and above. It starts the first fill on the auxiliary stream while the main stream computes the cache hits. Subsequent fills overlap the preceding group's GEMM. Stream events protect the reader before either buffer is reused.

| Batch cap | Fill launches | Fill ms, serial → pipelined | Grouped GEMM ms, serial → pipelined | Concurrent ms | Routed MoE ms, serial → pipelined | Saved ms |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 2,144 | 1,639 → 1,640 | 240 → 350 | 237 | 1,908 → 1,791 | 117 |
| 4,096 | 1,232 | 889 → 888 | 190 → 272 | 185 | 1,108 → 1,007 | 100 |
| 8,192 | 776 | 491 → 492 | 166 → 233 | 157 | 689 → 601 | 88 |
| 8,320 | 536 | 436 → 436 | 159 → 227 | 156 | 627 → 538 | 89 |

The main gain comes from bringing the same weights over PCIe fewer times. At 8,192 the serial fill kernels take 1,149 ms less in total than at 2,048. The two streams give another **88 ms** at 8,192. Though 157 ms of fills and GEMMs run concurrently, the grouped GEMM kernels themselves take about 67 ms longer while sharing the device. The net gain depends on that contention.

`fill_ms` sums `stage_fill_kernel` durations. `gemm_ms` sums `wgemm_q8_kernel` durations. `concurrent_ms` counts their intersection. `split_to_combine_ms` sums elapsed time from tile split through top-eight combination for each chunk and layer. This last measure includes waits and other work inside those intervals. It excludes attention, the shared expert, the rest of the forward pass and streaming. The [live client](fork-coding.md#prefill-and-the-first-token) measures actual TTFT.

The 8,192 cap leaves nine tokens before the checkpoint and four generation-prompt tokens after it. With the pipeline enabled, the nine-token batch took 60.5 ms and the four-token batch 24.8 ms of routed MoE time. The 8,320 cap absorbs those nine rows and saves about 64 ms in this trace. Its different live outputs make it a separate numerical experiment.

## What changes with resident experts

* **Eight-row projections.** Specialize the prepared Q5_K and Q8_0 projections at their actual inner dimensions. Pipeline the larger Q8 reads. Retain the original integer tensor-core operations and four-warp reduction order. The hyper-connection SiLU and gated mixing kernels use fixed dimensions and shared-memory permutations. [Aligned node traces](fork-coding-steady.csv) show 120 specialized dense launches and 160 specialized mixing launches per full round. Mean period fell from 9.700 to 9.568 and then 9.518 ms.
* **Greedy results.** The acceptance kernel can write the decision and emitted tokens directly to mapped pinned host memory. This removes two tiny downloads while keeping the synchronization before host inspection. [Graph-level tracing](fork-coding-graphs.csv) measured a gap of 117 µs after acceptance with the original copies and 70 µs with direct writes. The complete round improved by only 31 µs. Also combining the two small inputs did not help consistently. This design still hands control to the host every round.
* **Hardware limits.** In six isolated [Nsight Compute cases](fork-coding-ncu.csv), DRAM throughput reached 62–72% of peak, versus 0.50–0.88% active tensor cycles and 14–17% achieved occupancy. The counters cover these small kernels only. [Compiler output and SASS](fork-coding-resources.csv) confirm INT8 IMMA in the specialized dense kernels and [BF16 HMMA](fork-coding-down.csv) in Q4_K expert down. The audited variants had zero stack, local memory and local load/store instructions. The acceleration comes from moving and scheduling weights more effectively.

## Why the proposal changes did not win

A greedy tree ranking temperature of 1.05 changed the neural proposal order. It still passed 154 tasks. Live decode on that build reached 380.6 tokens/s at 32K but fell to 348.7 at 64K. The two live text hashes changed. The same-ID 32K and 64K rates were 376.3 and 387.0. Ranking temperature affects the proposal tree even with greedy target sampling.

Two [history-window experiments](https://github.com/harryzhou2000/seppia/commit/5a502c36688f8ef6fe8d3f8330e1c38f4b651e49) restricted history copies to seven tokens or allowed a 31-token probe after a complete copy. They reached 385.8 and 388.0 tokens/s respectively on the matched 32K continuation but passed only 151 and 152 HumanEval tasks. Both missed the 154 gate. We kept the main performance path on the original plain DFlash2 proposals.
