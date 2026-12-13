# How much CPU time can we save between decode graphs?

[Full target-to-target cycles](decode-cycles.csv) · [Profiler controls](graph-overhead.csv) · [Verifier-only measurements](tree.md#where-the-time-went) · [Reproduction](branch-order-reproduction.md)

**The visible launch gaps in the node traces overstate the opportunity.** On the local RTX 4080, tracing every CUDA graph node added 1.81 ms per decode round to a short Seppia request. The whole graph trace added 0.51 ms. Optimize against live unprofiled timings. Use node traces to locate kernels, overlap and dependencies.

## Same bytes, different profiler settings

Six fresh two-stream linear Seppia workers each generated the same 128 tokens on cached 32K + 8K Django, matching the streamed SHA-256. All six took 36 rounds after the initial token. The workload used UD-IQ4_XS, BF16 dense, FP8 KV, INT8 DFlash2, an 8,205-token suffix and the same NVTX markers and sleeps. We ran the rows in order and then in reverse. The two timings in each row are independent server launches. A CPU-only CUDA compilation was in progress during the series. No other inference job used the card.

| Nsight Systems setting | HTTP output tok/s | Mean ms/round | Change vs plain | CPU time in graph launch per round |
|---|---:|---:|---:|---:|
| No profiler | 338.5 / 343.2 | 10.350 | — | Unmeasured |
| Graph | 324.7 / 325.1 | 10.859 | +4.9% | 0.271 ms |
| Node | 286.2 / 294.1 | 12.160 | +17.5% | 1.456 ms |

The two tracing modes each recorded 108 graph launches. Node tracing added 1.30 ms/round relative to graph tracing. Time recorded inside launch calls grew by 1.18 ms/round. Launch duration can overlap already scheduled work. The close correspondence supports a profiling effect, but these are different time intervals. The measured increase is specific to this request, Windows driver and tracing setup. It is unsafe to subtract a constant penalty from other traces.

## A complete cycle includes the previous commit and the next draft

The [cycle exporter](../../../scripts/decode_cycles.py) spans consecutive target selections. It starts at the end of the prompt argmax, then measures to the end of each successive target argmax. In qwen4_fast the equivalent boundary is the second-stage logits top-k. The verifier starts with the first kernel after the draft selector. The rest includes the previous decision, any state repair, draft preparation, selection and host gaps. The interval excludes the final commit and any HTTP tail. Kernel and transfer time use unions of device intervals across streams. Each column below reports mean milliseconds for cycles after the first, excluding any cycle containing graph instantiation.

| Worker | Cycles | Total | Verifier kernel time | Other kernel time | Transfers alone | GPU gap | Gap during launch |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen4_fast wide hybrid | 42 | 10.771 | 8.597 | 1.080 | 0.005 | 1.087 | 0.891 |
| Seppia linear | 29 | 10.607 | 8.383 | 0.968 | 0.009 | 1.247 | 1.022 |
| Seppia fixed tree | 40 | 11.746 | 9.482 | 1.006 | 0.010 | 1.247 | 1.016 |
| Seppia adaptive tree | 45 | 11.734 | 8.883 | 1.004 | 0.010 | 1.836 | 1.538 |
| Seppia branch order | 37 | 11.799 | 8.958 | 0.996 | 0.009 | 1.835 | 1.389 |

These are separate node-traced 128-token responses with different continuations and widths. qwen4_fast reused 32,768 tokens and the Seppia builds reused 32,790. The GPU gap is time with no captured kernel, copy or memset. Its overlap with a graph launch is a subset of that gap. Traces cannot attribute all remaining idle intervals to the CPU. No row is a wall-clock prediction for the 4,096-token workload.

* **Synchronization.** Linear Seppia spent 9.260 ms/round inside CUDA stream, device or event synchronization, of which 9.147 ms overlapped recorded GPU activity. Eliminating the calls would still leave the dependency on the result. qwen4_fast recorded 0.023 ms in these specific APIs. Its other wait mechanisms are outside that count.
* **Graph boundaries.** Linear Seppia issued three launches per warm round and qwen4_fast issued two. Linear Seppia's 1.247 ms of observed gap included 1.022 ms inside graph launches. The remaining 0.225 ms is small relative to the decode gap. The six-run control above shows why assuming the full 1.022 ms is recoverable would be misleading.
* **Fusion and scheduling.** The [shared expert stream](qsa-tail.md#what-overlapped-on-the-4080) delivered an actual 2.9% gain on identical live text. The tree commit kernel already combines KV, pooled-key and draft-tap moves in about 1.5 µs. Reducing dispatch there has little upside. A larger gain would need cheaper target work or more accepted tokens per evaluation. [Matched replay](tree.md#what-branching-buys-on-identical-answers) shows the lead that successful long suffix proposals can deliver.
