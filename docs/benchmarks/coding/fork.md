# Seppia fork measurements on the RTX 4080

The [experimental engine branch](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce) starts at [upstream v0.6.4](https://github.com/sfumato-ai/seppia/tree/a0e33c296326dffbea5f23d7e76ab29b635fe69f). Its [BSL 1.1 license](../../../scripts/Seppia-LICENSE.txt) applies. This repository remains the workload and measurement harness. See the [plan](../../plans/2026-12-13-seppia-fork.md), [individual measurements](fork-runs.json), [GPU profiles](fork-profile.csv) and [register audit](fork-resources.csv).

**At 32K + 8K on the 32 GiB 4080, FullTree gained 12.4% live and 22.2% on identical output tokens against its upstream base.** The newer [upstream main](#upstream-main-at-48f951d) narrowed the live gap to 4.6% and led at three of the four longer contexts. Under the [16 GiB software ceiling](#long-context-with-a-constrained-board), both upstream builds beat FullTree at 32K. The [earlier qwen4_fast hybrid](branch-carry.md) achieved 436.6 live and 376.65 fixed. The live continuations differ. The experimental paths below remain opt-in. The [matched decode investigation](fork-decode.md) replays both 64K continuations on both engines and breaks down the gap at both budgets.

## Upstream and fork comparison

The modified 32 GiB GeForce RTX 4080 ran the Unsloth UD-IQ4_XS GGUF, Q4_K expert down, BF16 dense policy, FP8 KV, host Engram and token embeddings, INT8 DFlash2 and seven proposal slots. The HumanEval column uses one completion per task across all 164 prompts with greedy decoding, thinking off, 8,192 context and a 512-token limit. This is nearly deterministic. For Django, thinking is enabled and the rate counts all generated tokens after the first one. The pass counts reuse isolated grading only when the generated program hash matches. All four migration runs matched every response hash in their respective [stock](seppia-decode-he.csv) or [tree](branch-phase-he.csv) references.

| 32K cached + 8K new | HumanEval | Live TTFT | Live tok/s | Accepted per round | Fixed tok/s |
|---|---:|---:|---:|---:|---:|
| Upstream v0.6.4 | 154/164 | 768 ms | 331.6 | 2.20 | 311.8 |
| [Upstream main at 48f951d](#upstream-main-at-48f951d) | 154/164 | 793 ms | 356.4 | 2.35 | — |
| Fork, tree mode off | 154/164 | 758 ms | 333.8 | 2.20 | — |
| FullTree | 157/164 | 758 ms | 372.9 | 2.79 | 380.8 |

The original live trials ran v0.6.4 → FullTree → fork off → FullTree → v0.6.4, each in a fresh process. The [upstream base](https://github.com/sfumato-ai/seppia/tree/a0e33c296326dffbea5f23d7e76ab29b635fe69f) was unmodified. The executable hash matches the original upstream HumanEval run. Both fork modes used the same [final engine binary](https://github.com/harryzhou2000/seppia/commit/973629b90e31354250baa7895b6e56dbeafc5c34). All five reused 32,790 tokens, processed 8,205 new tokens and generated 4,096. The two v0.6.4 TTFTs were 754 and 781 ms versus 764 and 751 ms for FullTree. The 10 ms difference in means is smaller than the upstream spread. Total follow-up time averaged 13.12 versus 11.74 seconds.

The fork with tree mode off matched the upstream live output byte for byte. FullTree followed a different trajectory. Its longest repeated substring was 544 characters versus 736 upstream. Both responses consisted of reasoning through the token cap. HumanEval is the correctness check. The original HumanEval run yielded 642.4 aggregate decode tok/s upstream, compared with 647.8 for fork off and 906.2 for FullTree in the final checks. These rates exclude each request's first token and TTFT.

The fixed column covers only the v0.6.4 base and FullTree. It uses separate test builds with a [replay adapter](../../../scripts/build_replay.py) for v0.6.4 and a [test header](../../../scripts/replay_ids.h) for the fork. Two runs per engine matched all 4,096 [branch-order IDs and streamed bytes](branch-phase-reproduction.md). FullTree required **1,037 rounds versus 1,355**, a reduction of 23.5%. Each round took 10.37 ms versus 9.69 ms. The gain came from advancing farther per round, 3.95 versus 3.02 tokens. Forced replay cannot grade a response.

### Upstream main at 48f951d

The [December 13 upstream snapshot](https://github.com/sfumato-ai/seppia/commit/48f951d294d93f1acb1d93a2e8ab03cae82e7c53) was 60 commits ahead of the fork base. Both builds identify themselves as v0.6.4. We built this snapshot unmodified in a separate directory and checked the remote revision again before repeating the live tests. The original live series used ordinary serving binaries. The [subsequent replay](fork-decode.md#crossover-at-64k--8k) used a separate diagnostic export.

At 32K + 8K, upstream main averaged **7.5% higher live throughput than the base** on the 32 GiB card. FullTree led main by **4.6%**. Under the 16 GiB software ceiling, main averaged 178.4 tok/s against 175.8 for FullTree and 184.2 for the base. The latter two had one capped trial each. All three builds produced distinct continuations.

| Upstream main, 32K + 8K | First launch | Repeat 1 | Repeat 2 | Mean |
|---|---:|---:|---:|---:|
| 32 GiB TTFT, ms | 798.8 | 780.1 | 799.6 | 792.8 |
| 32 GiB decode, tok/s | 353.31 | 357.90 | 357.94 | 356.38 |
| 16 GiB TTFT, ms | 2,466.5 | 2,455.5 | 2,452.8 | 2,458.3 |
| 16 GiB decode, tok/s | 177.74 | 178.70 | 178.62 | 178.36 |

Each launch used a fresh process. All six had 32,790 cached tokens, 8,205 new tokens and byte-identical 4,096-token responses. Each accepted 2,875 proposals in 1,222 rounds. The longest repeated passage was 156 characters. The first 32 GiB run began with 22,826 MiB already in use on the board. That dropped to 1,389 MiB before the server was ready. We retained its timing in the mean. The two repeats started at 217 MiB and both peaked at 20,752 MiB. All three capped launches peaked at 14,952 MiB.

HumanEval remained at **154/164**. Compared with the base, 59 response hashes changed. Tasks 93 and 132 started passing. Task 12 produced a syntax error and 118 raised an exception. The harness saved all 164 verdicts and then returned a nonzero exit because the score fell below the fork's experimental threshold of 155. This result is included as an upstream reference.

The first HumanEval run measured 711.7 decode tok/s and 76.0 ms median TTFT. Board memory briefly reached 31,503 MiB, so we repeated the timing in a fresh process. The repeat measured **733.3 tok/s** and **74.3 ms** with a peak of 20,342 MiB. Both runs produced identical hashes, verdicts and 26,990 output tokens. They count as one accuracy result. Board telemetry alone cannot identify the source of the first peak.

The loader reported all 10.73 GiB of Engram pinned in host RAM for zero-copy GPU reads. The harness passes `off` for the fork's tree switch, which upstream ignores. Upstream has its own [tree eligibility checks](https://github.com/sfumato-ai/seppia/blob/48f951d294d93f1acb1d93a2e8ab03cae82e7c53/src/models/qwen4/spec.cpp#L473-L486). The logs give proposal counts and rounds. A [later GPU trace](fork-decode.md#where-the-time-goes) confirmed that the native tree verifier ran at 64K.

### Migration

The original TreeConv check measured 758 ms TTFT, 355.1 live tok/s and 376.3 fixed tok/s. The initial FullTree check measured 751 ms, 370.0 live and 379.4 fixed. Both passed 157/164. Each used one live request and two valid fixed replays. The first TreeConv replay detected a wide-pass tape mismatch. The test adapter was corrected in [9b48b09](https://github.com/harryzhou2000/seppia/commit/9b48b0956a7638c88d7466d6f7d4e4bc1a301be3). Only trials with matching IDs and bytes are included.

### Final regression check

After the last engine change, the same executable ran all three policies again. Off matched the upstream 154/164 and 28,261 generated tokens. TreeConv and FullTree each matched all 164 corresponding reference hashes, 157 passes and 27,418 tokens. The final FullTree live response matched the migration result, including 2.79 accepted proposals per round and the 544-character repeat. The eight-row graph recorded 1,070 hits and one capture. Nine wide passes included six repairs. There were no graph fallbacks or invalidations. The board peaked at 22,807 MiB. Two fixed replays ran at 381.60 and 382.06 tok/s with 1,037 rounds each. These are regression checks, with too few trials to resolve small speed changes.

The build passed 37 CPU tests, six selected GPU suites and strict performance lint. The GPU suites cover QSA/GQA, GDN, MoE experts, DFlash2, tree verification and bounded rounds. The [head regression test](https://github.com/harryzhou2000/seppia/commit/2e99ee28289db0d40c55863505cea0330ae50b3c) also verified the saved first row and all eight winners against ordinary GEMV at 248,320 vocabulary rows, including repeated maxima and a completely tied row. The register audit found no stack frames, local memory or SASS local loads and stores in the 53 selected SM89 variants. The engine reported both graph paths active, automatic host KV parking unavailable and L2 hints disabled by its runtime check. These measurements use a 13.5 build toolchain. The engine reported runtime 13.3 for the L2 check.

## GPU acceptance and repair

[The decision experiment](https://github.com/harryzhou2000/seppia/commit/f2cd0536d8bc92743af897cd29b720d1d1e72dbf) holds all 164 FullTree responses and the 157 passes in shadow and device modes. The shadow compared the emitted tokens, stop flags, position, winner, carry and path on all 1,071 eligible rounds out of 1,081 in the live request. The CUDA test checks 5,040 tree topologies, eight possible winners and nine stop configurations.

| FullTree decision | Live TTFT | Live tok/s | Fixed tok/s |
|---|---:|---:|---:|
| Host | 764.7 ms | 370.09 | 376.63 |
| Device | 744.8 ms | 370.27 | 374.96 |

Same binary, same live output, same prefix. These single live runs and two fixed trials per mode show no convincing speedup. Some runs overlapped compilation. Keep host decisions as default. The device path queues the recurrent and KV repair before waiting for the decision-copy event. The CPU still consumes that event and handles suffix lookup, streaming and draft tier selection. Changes to the winner after a terminal stop retain only the rows preceding the final emitted token.

Nsight Systems 2026.5.2 sampled 107 host and 110 device rounds. The median case is an eight-row narrow target. The mean interval from argmax completion to rollback start moved from 100.5 to 83.7 microseconds. Each interval had three graph launches. Two stream waits and one event wait became one stream wait and two event waits. Host API spans include time waiting for GPU work. Node tracing inflates launch costs. Use unprofiled rates above. The [profile table](fork-profile.csv) splits each interval at the end of the selector, first following kernel, end of argmax, beginning of rollback, end of tree commit and end of the next selector. Other columns overlap these phases. Nsight Compute 2026.4.1 measured one eight-thread decision kernel at 2,304 ns and 20 registers per thread. The mean Systems node time was 1.27 microseconds. The target Q6_K kernel took about 680 microseconds, followed by about 13 microseconds of argmax.

## Placement

Three optional copies take 1,582,087,680 bytes for FP8 projection rows, 519,045,120 bytes for GDN panels and 189,480,960 bytes for hyperconnections. The packs are runtime views. The GGUF is unchanged. Each row reports two fixed 32K + 8K replays. Board samples include other allocations and WDDM effects. Small deltas warrant more trials.

| Packs disabled | Mean tok/s | Peak MiB |
|---|---:|---:|
| None | 379.39 | 22,821 |
| FP8 rows | 373.94 | 21,311 |
| GDN | 370.19 | 22,325 |
| Hyperconnections | 374.69 | 22,639 |
| All | 370.96 | 20,633 |

All packs disabled also reproduced 157/164 with all hashes intact. The constrained control uses a 14,848 MiB engine budget, fixed KV and all packs off. The loader reported 90 of 256 expert slots per layer with 16.70 GiB of total pinned host allocations. Some host staging fell back to pageable allocations. A software ceiling on a 32 GiB WDDM device cannot emulate every property of a physical 16 GiB card. At 32K, the 4,096-token live run used 14,819 MiB at peak, had 2,432 ms TTFT and achieved 175.77 tok/s. It matched the resident output byte for byte. The separate 512-token smoke test is excluded from these comparisons.

## Long context with a constrained board

Each cell shows **cached TTFT in milliseconds / output tok/s** on the same Django prompts. The 32 GiB runs grow KV. FullTree also uses all three packs there. The 16 GiB runs reserve fixed KV with a 14,848 MiB engine budget and 90 of 256 experts cached per layer. FullTree disables its optional packs under that ceiling.

| VRAM | Cached + new | Upstream base | Upstream main at 48f951d | FullTree |
|---|---|---:|---:|---:|
| 32 GiB | 32K + 8K | 768 / 331.6 | 793 / 356.4 | 758 / 372.9 |
| 32 GiB | 64K + 8K | 778 / 296.0 | 811 / 384.8 | 788 / 335.2 |
| 32 GiB | 128K + 8K | 816 / 293.7 | 841 / 379.6 | 799 / 348.0 |
| 32 GiB | 256K + 8K | 911 / 313.5 | 930 / 341.4 | 894 / 365.6 |
| 32 GiB | 512K + 8K | 1,065 / 282.7 | 1,161 / 341.8 | 1,043 / 331.2 |
| 16 GiB | 32K + 8K | 2,414 / 184.2 | 2,458 / 178.4 | 2,432 / 175.8 |
| 16 GiB | 64K + 8K | 2,438 / 176.1 | 2,473 / 172.8 | 2,422 / 161.1 |
| 16 GiB | 128K + 8K | 2,401 / 176.2 | 2,441 / 169.4 | 2,390 / 168.3 |
| 16 GiB | 256K + 8K | 2,489 / 182.3 | 2,521 / 173.7 | 2,490 / 159.1 |
| 16 GiB | 512K + 8K | 2,649 / 171.0 | 2,717 / 175.2 | 2,660 / 171.1 |

At 32K, upstream main uses three fresh launches per budget. The 32 GiB base and FullTree figures average two launches each. All other cells are single trials. The longer FullTree measurements come from the earlier migration and decision-control builds recorded in `fork-long1`, `fork-budget32` and `fork-budgetlong1`. The 32K FullTree run with growing KV from that earlier series was 751 ms and 370.0 tok/s.

**On the 32 GiB card, main led live decode at 64K, 128K and 512K. FullTree led at 32K and 256K.** Main took longer to reach the first token at all five depths. Under the software ceiling, the base led live decode through 256K and main led at 512K. Main was ahead of FullTree by only 1.1 tok/s at 128K under the ceiling. The trial counts are too small to establish a reliable advantage for small differences.

Each build returned identical bytes at both budgets at every depth. The three builds generated different continuations from one another, so these rates include differences in how many draft tokens the model accepted. At 64K main accepted 2.71 proposals per round against FullTree's 2.44. At 256K the rates were 2.32 and 3.12 respectively. Acceptance alone does not predict throughput with expert offloading.

All 512K follow-ups reused 524,310 tokens, processed 8,205 new tokens and hit the 536,576-token context cap at 4,053 generated tokens. The other follow-ups generated 4,096. The newer upstream build reported evictions of older conversations from host KV parking during the capped run. The measured prefix still hit in full.

| Build | 512K prime, 32 GiB | 512K prime, 16 GiB | Long run peak MiB, 32 GiB | Long run peak MiB, 16 GiB |
|---|---:|---:|---:|---:|
| Upstream base | 52.9 s | 149.1 s | 25,563 | 14,845 |
| Upstream main at 48f951d | 54.3 s | 151.2 s | 25,672 | 14,952 |
| FullTree | 51.7 s | 149.6 s | 27,761 | 14,853 |

Prime time includes the first request that builds the prefix. TTFT in the first table starts with the follow-up. Some host allocations used pageable memory under the ceiling.

In a single fixed 32K + 8K pair under the same ceiling, the v0.6.4 base reached **176.15 tok/s** and FullTree **173.64 tok/s**. Both emitted the same 4,096 IDs and bytes. Upstream took 17.16 ms per round and FullTree 22.74 ms. The latter verified 9,200 rows across 1,037 rounds versus 6,043 across 1,355 upstream. The cost per round grew enough to offset the drop in round count. A 1.4% rate difference in one pair is too small to claim a reliable winner. We did not measure per-expert transfers in the unmodified upstream build.

## Host-backed Engram

The canonical second shard contains an 11,520,258,048-byte IQ4_NL table after its 192-byte header. [The Windows probe](../../../scripts/fork_map_probe.py) registered read-only ranges of 64 KiB, 64 MiB, 512 MiB, 2 GiB and the entire tensor. Each returned a distinct CUDA alias. All 256 sampled words per range matched.

An isolated test at [2b292fb](https://github.com/harryzhou2000/seppia/commit/2b292fbc78e8b786e7e3b1aa4df780515247dad0) used all 16 heads and the real branch-order IDs grouped into eight-row trees with synthetic parents. It compared all output bytes against the CPU hash and gather. Repeating 512 groups 16 times measured 8.67 microseconds per group direct and 8.47 with a 4,980,800-byte cache. The warmed cache hit 586,976 of 1,048,576 lookups. These are amortized kernel tests. The repeated input and synthesized ancestry limit their predictive value for live use.

With the model resident, an initial safety check rejected full registration. A diagnostic build that counted only physical headroom registered the whole file, then failed with CUDA out-of-memory during startup. Windows commit headroom proved material. The current code checks both limits after allocating the model, reserves headroom for KV growth and tries 16, two, one, then zero heads. Every fallback is logged. The production default remains CPU gather. Ordinary token embeddings took Seppia's separate mapped-host path on this machine.

The following matched controls use a 49,152-token window to avoid reserving growth space for 512K. Two complete heads were mapped (1,440,010,240 registered bytes). The other 14 used CPU hashing and staging. Shadow checked all 31,144 mapped rows across HumanEval and 17,166 across live Django, including warmup. Every mode preserved the same 164 HumanEval hashes and 157 passes, and the same live output. A cache hit saves a mapped read of 72 useful bytes. Actual bus traffic also includes transaction overhead.

| Narrow PLE | TTFT | Live tok/s | GPU row hits including warmup |
|---|---:|---:|---:|
| CPU gather | 761 ms | 371.05 | |
| Shadow | 772 ms | 369.98 | 8,805 / 17,166 |
| Mapped | 763 ms | 370.27 | |
| Mapped with cache | 777 ms | 371.02 | 8,805 / 17,166 |

The partial mapping retained the host dependency and showed no end-to-end speed benefit. Use `SEPPIA_TREE_PLE=host|shadow|mapped|cached` with a fresh process and add `--ctx 49152` for this live comparison. With the fork build at the cited revision, run `test_qwen4_tree.exe <first-gguf-shard> .runtime/prefill/replay/response/path.ids` to repeat the isolated full-table check. Without arguments this test uses generated data and also exercises cache collisions. Run `.venv/Scripts/python scripts/fork_map_probe.py` separately, with headroom for the tested mapping.

## Selection, draft commit and vocabulary reduction

Every row below kept **157/164** and the full historical HumanEval response digest. Live numbers are one 32K + 8K Django request per row. Fixed numbers average two 4,096-token runs. Compare within each group. One or two tok/s is within the variation seen here.

| Experiment | Live TTFT | Live tok/s | Fixed tok/s | Fixed rounds | Live longest repeat |
|---|---:|---:|---:|---:|---:|
| Host selector control | 755 ms | 374.31 | | | 544 |
| Packed paths with GPU decision | 756 ms | 374.29 | 374.97 | 1,037 | 544 |
| Host-selected commit with GPU decision | 761 ms | 374.77 | 376.55 | 1,037 | 544 |
| Masked eight-row commit | 762 ms | 357.02 | 375.43 | 1,039 | 992 |
| CUDA switch by emitted count | 746 ms | 373.51 | 373.17 | 1,037 | 544 |
| Separate target argmax | 755 ms | 371.28 | 378.15 | 1,037 | 544 |
| Fused Q6_K tile maxima | 761 ms | 371.94 | 378.44 | 1,037 | 544 |

[Path packing](https://github.com/harryzhou2000/seppia/commit/4e4939cd33f674df59f0d0fd9a784b23a5fedf8d) produced 1,055 packed rounds in the live trial. Shadow mode cross-checked paths against the CPU. Direct suffix copies, wide verification and the tail still use their existing routes. Host PLE still requires the proposal IDs. The control changes both decision location and path packing. Only the separate host/device pair above isolates decision location.

[Early draft commit](https://github.com/harryzhou2000/seppia/commit/6b45a392ffbdc43b9c50c2e086f5042a94051bbf) queues repaired taps before the CPU consumes the acceptance event. The switch dispatches one of eight draft commit graphs. The masked path runs eight-row projections and guards ring writes by actual count. It changed draft behavior even with identical forced tokens, taking 1,039 rounds instead of 1,037. Live acceptance fell from 2.79 to 2.61 proposals per round, and duplicate 512-character windows rose from 57 to 481. Different GEMM widths can change rounding. These data do not isolate the first differing instruction. The switch preserved acceptance and live bytes. Keep host-selected commit as the default.

[The head experiment](https://github.com/harryzhou2000/seppia/commit/e3231a340ffbd0005fc8a25a309117400c22e1be) uses the SM89 Q6_K by Q8 integer MMA path at width eight. It rounds each logit to BF16 before comparison, keeps the lower vocabulary ID on ties, retains the checkpoint's first row and reduces 16-way local winners inside the target graph. A final exact reduction supplies the eight target IDs. The original argmax occupied about 13 microseconds of an approximately 10.5 ms round. No material end-to-end gain was observed. The new epilogue and final reduction used 64 and 22 registers per thread respectively.

### Combined switches

The final build also ran device selection, packed paths, CUDA switch commit, fused vocabulary reduction and cached Engram shadow checks together. It kept **157/164** and all response hashes. On the 49,152-token window it returned the same Django bytes at 741 ms TTFT and 372.88 tok/s. This single short-window run checks compatibility. It used 1,071 GPU decisions, switch commits and fused heads, plus 1,055 packed proposals. Two Engram heads were mapped. Shadow compared 31,144 mapped rows across HumanEval and 17,166 on Django, including warmup. Every comparison passed. See the [disconnect and reuse checks](#fifo-service-and-recovery) below.

## Bounded GPU decisions and delivery

[The CUDA control test](https://github.com/harryzhou2000/seppia/commit/3c789e3d7fbfb6ad7bafff111239813ddfba2f5c) reuses the production eight-lane path walk. Its inputs are 995 narrow proposal trees, positions and tape-supplied target IDs from a real Django replay. It skips history-provided proposals and returns to the host on gaps. The [results](fork-rounds.json) cover 3,388 emitted tokens. All six configurations agreed with the CPU oracle on emitted IDs, position, winner, next anchor, carry and path. The independent exporter also checks the IDs against the original tape.

| Graph | Round cap | Launches | Median µs/step | First publication p95 µs | Observed gap p95 µs | Cancel p95 µs |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 1 | 995 | 13.50 | 25.4 | | |
| Fixed | 2 | 503 | 9.60 | 13.3 | 4.8 | 5.6 |
| Fixed | 4 | 257 | 7.08 | 12.9 | 4.8 | 9.2 |
| WHILE | 1 | 995 | 32.40 | 36.6 | | |
| WHILE | 2 | 503 | 20.75 | 39.0 | 7.2 | 10.0 |
| WHILE | 4 | 257 | 12.28 | 51.2 | 7.3 | 9.9 |

These are host-observed **control-only** times. No transformer, draft projections, KV writes or PLE loads run in the loop. Each sample divides launch-to-completion wall time by steps in that launch and includes polling and host checks. System-scope publication allows reading earlier records during the graph. Coalesced observations do not produce individual gap measurements. Each multi-step variant also passed 40 cancellation and resume probes with an artificial polling interval inserted after the first publication. Cancellation timing starts at the host signal and ends at graph completion. Preflight tests exercise stop, length, output pressure, KV headroom and fallback. Resume checks decision state. The service check below separately exercises model recovery.

The best observed saving is about 6 µs per step. A live serving round takes roughly 10,500 µs. The server retains one-round supervision because partial PLE mapping, suffix matching, tier selection, graph boundaries and tokens for the client still require host work. The control data cannot justify a prediction of autonomous inference speed.

## Memory, expert misses and alternating sessions

[Memory diagnostics](https://github.com/harryzhou2000/seppia/commit/0ad3cf7319d50e12130d07b4e1d08f58ad5b87ca) sample cumulative GPU cache counts and arena sizes at phase boundaries. At 32K the resident target heap used 18,616 MiB, optional packs 2,184.5 MiB, mapped KV and index state 500 MiB, prefill/decode scratch approximately 294/9 MiB, speculative snapshots 249 MiB and checkpoints 64 MiB. The loader separately reported the 446.6 MiB draft heap and 46 MiB draft scratch. Graphs, allocator granularity, CUDA libraries and other desktop allocations also affect board samples.

With 256 output tokens, alternating 32K, 128K, 32K, 128K and 32K prefixes produced matching bytes across both policies. The measured KV and index allocation followed 500, 1,500, 500, 1,500 and 500 MiB with growth. Reset released the previous high-water allocation. Fixed capacity held 5,420 MiB throughout. The growth run recorded 49 mapping changes and 391 ms cumulative host time in the resizing code, including setup. Fixed allocation recorded one change and 27 ms. Peak board memory was 23,821 versus 27,950 MiB. No invalidations or eager fallbacks appeared. Prefer growth for resident interactive use and fixed allocation for a predictable software ceiling. The short trials include occasional background activity and cannot settle small throughput differences.

| 16 GiB screen | Expert slots/layer | Peak MiB | 8K misses | Decode misses | Decode payload | TTFT | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| No packs, 14,848 MiB | 90 | 14,819 | 25,023 | 181,721 | 309.64 GB | 2,432 ms | 174.96 |
| GDN only, 14,848 MiB | 90 | 15,315 | 25,023 | 181,721 | 309.64 GB | 2,428 ms | 175.74 |
| GDN only, 14,352 MiB | 83 | 14,915 | 26,113 | 208,909 | 355.97 GB | 2,494 ms | 163.38 |

The loader selects expert slots before allocating tree packs. The last row lowers the budget by 496 MiB to approximate paying for the GDN copy from the same board allowance. At 90 slots, the 8K follow-up hit 35.9% of deduplicated expert lookups. Decode hit 85.4%. Each miss accounts for 1,703,936 bytes of IQ4_XS gate/up and Q4_K down weights. Payload is logical tensor data, excluding protocol overhead and any cache effects. Preloading, transfers and computation overlap in parts of execution. The diagnostic read itself includes waiting for preceding GPU work. It adds a barrier at phase boundaries. Never equate the read timer with transfer time.

The 40 layers of 256 complete host copies account for 16.25 GiB. The loader's 16.70 GiB counter covers all pinned allocations at that point. The JSON's `host` field is the planner's nominal offloaded portion. The `experts` field counts mapped GPU cache planes, separate from the base heap. Under the ceiling, preserving slots matters more than adding the GDN pack.

A separate 49,152-token fixed window allowed 166 slots with all packs off. In [two attempts](fork-ple-fallbacks.json) the headroom guard reported only 357.9 and 230.7 MiB available, below the smallest 686.6 MiB Engram mapping plus a 2 GiB reserve. The second ran with the other benchmark and build jobs stopped. The server used host PLE both times and matched the CPU control's 256 output tokens by byte hash. The harness rejected both as mapped-path results. The expert counts and host pressure depend on the model, context and Windows commit headroom.

### Overlap of expert staging and prefill

[The staging experiment](https://github.com/harryzhou2000/seppia/commit/973629b90e31354250baa7895b6e56dbeafc5c34) starts the first batch of missing expert weights on the auxiliary stream after deduplication. The main stream processes resident tiles in the meantime. Expert reduction order is unchanged. Both controls used 90 slots per layer, fixed KV, all packs disabled and the same phase counters. Each cell is one unprofiled run. The live staged run also logged an unpinned host allocation.

| 32K + 8K, 16 GiB ceiling | Live TTFT | Live tok/s | Fixed TTFT | Fixed tok/s |
|---|---:|---:|---:|---:|
| Original staging | 2,403 ms | 175.53 | 2,430 ms | 173.00 |
| First batch on auxiliary stream | 2,422 ms | 175.67 | 2,436 ms | 172.87 |

Each pair matched on output bytes, expert hits, misses and logical payload. Both replays matched all token IDs and took 1,037 rounds. With the smaller 8,192-token HumanEval window, the staged run had 172 slots, peaked at 14,849 MiB, produced the same 164 responses and passed 157 tests. Its median TTFT was 150 ms.

The [Nsight Systems traces](fork-stage.csv) explain why the extra stream made little difference. Before the first streamed delta both traces had 2,240 expert fills and 2,640 grouped GEMMs. The control spent 1,631.3 ms in fill kernels and 244.8 ms in grouped GEMMs. With staging enabled, 400 fills moved to the auxiliary stream. Of those, 228 intersected a grouped GEMM, but the intervals overlapped by just **6.07 ms** in total out of 399.25 ms on that stream and 1,631.96 ms across all fills. The intersection measures concurrency. Actual time saved depends on the full execution timeline. Keep staging off and prioritize reducing cold transfers.

## A second GPU and CPU experts

[The worker harness](../../../scripts/fork_workers.py) runs actual quantized ggml expert graphs, independent of the serving engines. It loads the first eight IQ4_XS gate/up and Q4_K down experts from the canonical GGUF. Each test uses all eight experts in the same order, with seeded synthetic input activations and mixture weights. The 4080 and 3060 both reported no peer access. Each measurement includes an ordered CPU merge, return to the 4080, and worker synchronization. Secondary workers receive activations staged through the host. Refill copies the same weights into GPU buffers on every iteration. The controlled graphs use the existing Windows ggml CUDA and Zen 4 backends and eight CPU threads. They exclude routing, attention, draft execution and full-model memory pressure. The [raw summaries](fork-workers.json) include individual transfers, compute, ordered merge, overlap of host worker intervals, output hashes and relative errors.

| Placement of eight routes | One row median µs | Eight rows median µs | Eight rows p95 µs |
|---|---:|---:|---:|
| 4080 resident | 74.6 | 235.6 | 295.2 |
| Refill one on 4080 | 261.7 | 409.0 | 563.7 |
| One on 3060 | 222.8 | 338.0 | 643.3 |
| One on CPU | 193.1 | 400.3 | 564.2 |
| Refill four on 4080 | 556.9 | 715.4 | 897.9 |
| Four on 3060 | 265.9 | 424.1 | 804.2 |
| Four on CPU | 292.1 | 599.3 | 732.5 |
| 4080 / 3060 / CPU, 4 / 3 / 1 sequential | 246.1 | 554.7 | 1,017.4 |
| Same three workers concurrently | 345.5 | 478.2 | 935.3 |

The 3060 splits matched the 4080 output bytes on both fixtures. CPU participation moved the merged vector by 0.62–1.47% relative L2 against the 4080. Serial and concurrent three-worker outputs matched each other. Component timings for eight rows include 77.9 µs for the resident 4080 graph and 43.4 µs for the host merge. A two-block capacity control used consecutive layers' expert banks and a residual between them. At eight rows, both local took 483 µs versus 710 µs for the second on the 3060. This is a two-block proxy for a contiguous split. It has no attention layers.

Keep hot experts on the 4080. The strongest remote candidate is a stable 3060 expert partition when several misses would otherwise force transfers. A miss can also buy future cache hits, which the forced-refill control excludes. The timings include Python and ggml submission overhead. They cannot establish a Seppia speedup. CPU fallback needs a separate HumanEval gate before live use. No tensor, expert or pipeline parallel serving mode was enabled.

## FIFO service and recovery

[Five trials per configuration](fork-service.json) submitted a primed 256-token Django request 50 ms before one or three short HumanEval prompts. The isolated short control had 83 ms TTFT. Queued p95 TTFT was 1,623 ms with two clients (five short probes) and 1,866 ms with four (15 short probes). The corresponding server-side queue p95 values were 1,558 and 1,816 ms. Each long request reused 32,790 tokens and returned the control hash. Disconnects after 1, 4 and 16 streaming deltas were followed by a fresh probe with 91.5, 84.4 and 81.7 ms TTFT. Re-priming restored 32,790 reused tokens and the same response after every disconnect.

The [combined-switch check](fork-service-combined.json) repeated three trials per client count. The service checked 15,004 mapped Engram rows and recorded 933 GPU decisions, switch commits and fused heads. Queued short-request p95 was 1,611 and 1,877 ms. The same three disconnects recovered the expected cold and re-primed responses with 32,790 tokens reused after each prime.

These recovery probes measure client-visible availability. They cannot timestamp device cancellation. HTTP transport cannot explain most of the queue delay. Seppia's FIFO scheduler pops one job at a time. A future scheduler study should measure switching cost at a safe completed-round boundary, including both target and drafter checkpoints, prefix ownership and host parking. Reordering waiting jobs alone cannot preempt an active request. The measured service retained the upstream scheduler.

## Reproduction

Run the public checker without CUDA, weights or private responses.

~~~powershell
python -I -S scripts/fork_results.py
python -S scripts/fork_evidence.py
python -S scripts/fork_decode.py
~~~

The verifier prints the current number of runs and HumanEval suites, including the [decode crossover](fork-decode.md). The checker reconstructs each suite digest from historical task hashes, verdicts and any listed changes. It checks the service, memory, worker and staging comparisons separately. Graph arrays in the JSON give width, snapshots, sparse mode, hits, captures, fallbacks and invalidations, in order. Memory peaks cover the entire board from launch through the last sample, including other allocations. For the newer upstream build, `board_mib` also gives the first, lowest and last samples. Run-level counters include warmup. Each executable digest refers to the binary tested here. Use the recorded source revision for rebuilding.

Prepare the [workloads, tokenizer, local environment and tapes](branch-phase-reproduction.md). Use a separate Seppia clone, a VS 2022 x64 developer shell, Ninja and CUDA 13.5. Build the pinned revision in its own directory. The optional head test was added at `2e99ee28289db0d40c55863505cea0330ae50b3c` with the same engine sources. Substitute unique tags for every run and keep GPU workloads sequential.

~~~powershell
$py = '.venv/Scripts/python.exe'
$src = 'C:/src/seppia'
$build = 'C:/build/seppia'
$rev = '973629b90e31354250baa7895b6e56dbeafc5c34'
git -C $src switch --detach $rev
cmake -S $src -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
cmake --build $build --target seppia test_qwen4_tree test_qwen4_rounds -j 6
ctest --test-dir $build -R '^qwen4_(tree|rounds)$' --output-on-failure
& $py scripts/tree_resources.py --fork-build $build
$exe = "$build/seppia.exe"
$env:SEPPIA_TREE_DECISION = 'host'
& $py scripts/fork_bench.py he fulltree fork-newhe $exe --revision $rev
& $py scripts/fork_bench.py live fulltree fork-newlive $exe --revision $rev --depth 32 64 128 256 512
& $py scripts/fork_results.py --collect fork-newhe fork-newlive
~~~

Without tag arguments, `--collect` re-exports the existing tags from private local runs. Keep the historical 536,576-token context for migration. At 512K it limits the follow-up to 4,053 generated tokens. Pass `--ctx 540672` to measure a larger window separately. For the constrained runs set `SEPPIA_TREE_PACK_FP8`, `SEPPIA_TREE_PACK_GDN` and `SEPPIA_TREE_PACK_HC` to 0 and add `--fixed --budget 14848` to live generation. The harness checks the observed peak against 16,384 MiB. Do not reuse those environment variables for the packed controls.

For replay, build a dedicated binary with a test-only header. The private tape contains the actual response. Its digests cannot reconstruct it. Never grade or serve this binary.

~~~powershell
$root = (Get-Location).Path.Replace('\','/')
$header = "$build/replay.h"
@("#define REPLAY_ROOT `"$root/.runtime/prefill/replay/`"", "#include `"$root/scripts/replay_ids.h`"") | Set-Content -Encoding ascii $header
cmake -S $src -B "$build-replay" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON "-DSEPPIA_TREE_REPLAY_HEADER=$header"
cmake --build "$build-replay" --target seppia -j 6
Copy-Item "$build-replay/seppia.exe" "$build-replay/test-replay.exe"
& $py scripts/fork_bench.py replay fulltree fork-newfixed "$build-replay/test-replay.exe" --repeat 2 --revision $rev
~~~

### Reproduce the upstream comparison

Build the pristine source separately. The commands below assume a fresh shell with the same `$py`, `$exe`, `$build` and `$rev` as the ordinary fork build above. Keep the tree experiment variables unset. The harness sets host Engram prefault and uses `off` for programs without the fork's tree policy. The unmodified upstream executable ignores the fork switch. All live trials use the normal server.

~~~powershell
$baseRev = 'a0e33c296326dffbea5f23d7e76ab29b635fe69f'
$baseSrc = 'C:/src/seppia-upstream'
$baseBuild = 'C:/build/seppia-upstream'
git clone https://github.com/sfumato-ai/seppia.git $baseSrc
git -C $baseSrc switch --detach $baseRev
cmake -S $baseSrc -B $baseBuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
cmake --build $baseBuild --target seppia -j 6
$baseExe = "$baseBuild/seppia.exe"
& $py scripts/fork_bench.py he off fork-newbasehe $baseExe --revision $baseRev
& $py scripts/fork_bench.py live off fork-newbasea $baseExe --revision $baseRev
& $py scripts/fork_bench.py live fulltree fork-newfulla $exe --revision $rev
& $py scripts/fork_bench.py live off fork-newoff $exe --revision $rev
& $py scripts/fork_bench.py live fulltree fork-newfullb $exe --revision $rev
& $py scripts/fork_bench.py live off fork-newbaseb $baseExe --revision $baseRev
& $py scripts/fork_bench.py live off fork-newbaselong $baseExe --revision $baseRev --depth 64 128 256 512
& $py scripts/fork_bench.py live off fork-newbasecap $baseExe --revision $baseRev --fixed --budget 14848
& $py scripts/fork_bench.py live off fork-newbasecaplong $baseExe --revision $baseRev --fixed --budget 14848 --depth 64 128 256 512
~~~

To reproduce the later upstream snapshot, use the same build settings and a separate source and build directory. Each 32K trial starts a new server. The HumanEval commands come last because `--experiment` reports a failure after writing the summary if fewer than 155 tasks pass. Inspect the summary and the grading log before collecting a below-threshold run.

~~~powershell
$tipRev = '48f951d294d93f1acb1d93a2e8ab03cae82e7c53'
$tipSrc = 'C:/src/seppia-48f951d'
$tipBuild = 'C:/build/seppia-48f951d'
git clone https://github.com/sfumato-ai/seppia.git $tipSrc
git -C $tipSrc switch --detach $tipRev
cmake -S $tipSrc -B $tipBuild -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
cmake --build $tipBuild --target seppia -j 6
$tipExe = "$tipBuild/seppia.exe"
foreach ($trial in '32a', 'cap32a', 'cap32b', '32b', '32c', 'cap32c') {
    $extra = @()
    if ($trial.StartsWith('cap')) { $extra = @('--fixed', '--budget', '14848') }
    & $py scripts/fork_bench.py live off "fork-newtip$trial" $tipExe --revision $tipRev @extra
}
& $py scripts/fork_bench.py live off fork-newtipgrow $tipExe --revision $tipRev --depth 64 128 256 512
& $py scripts/fork_bench.py live off fork-newtipcaplong $tipExe --revision $tipRev --fixed --budget 14848 --depth 64 128 256 512
& $py scripts/fork_bench.py he off fork-newtiphe $tipExe --revision $tipRev --experiment
& $py scripts/fork_bench.py he off fork-newtipheb $tipExe --revision $tipRev --experiment
~~~

For forced output on the original v0.6.4 base and FullTree, prepare the [separate pinned archive and diagnostic builds](replay-reproduction.md) and the [branch-order tape](branch-match-reproduction.md#prepare-the-runs). The stock replay adapter instruments the archive in the benchmark workspace. It never edits either checkout. Its only purpose is to force token choices and record acceptance while the real models run. Keep the three packs enabled for the resident fork replay. Disable them for the capped fork replay.

~~~powershell
& $py scripts/build_replay.py seppia
$baseTape = '.runtime/prefill/replay/s-replay.exe'
$fullTape = "$build-replay/test-replay.exe"
& $py scripts/fork_bench.py replay off fork-newbasereplay $baseTape --revision $baseRev --repeat 2
& $py scripts/fork_bench.py replay fulltree fork-newfullreplay $fullTape --revision $rev --repeat 2
& $py scripts/fork_bench.py replay off fork-newbasecapreplay $baseTape --revision $baseRev --fixed --budget 14848
$env:SEPPIA_TREE_PACK_FP8 = '0'
$env:SEPPIA_TREE_PACK_GDN = '0'
$env:SEPPIA_TREE_PACK_HC = '0'
& $py scripts/fork_bench.py replay fulltree fork-newfullcapreplay $fullTape --revision $rev --fixed --budget 14848
~~~

### Profiles

Clear the experiment variables before profiling. For profiling the original decision experiment, build `f2cd0536d8bc92743af897cd29b720d1d1e72dbf` and set `$rev` and `$exe` accordingly. Run once with `SEPPIA_TREE_DECISION=host` and once with `device`. Provide a fresh output stem for each trial. The capture starts at the follow-up and ends about 1.25 seconds after the first streamed delta. Run the commands from the benchmark repository.

~~~powershell
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx --nvtx-capture='forkbench@*' --capture-range-end=stop --export=sqlite --output=$stem $py -X utf8 scripts/fork_bench.py live fulltree fork-newtrace $exe --revision $rev --trace
python -I -S scripts/fork_profile.py "$hostStem.sqlite" "$deviceStem.sqlite"
ncu --target-processes all --kernel-name-base function --kernel-name "regex:^decide_tree_kernel" --launch-count 1 --metrics gpu__time_duration.sum,sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,launch__registers_per_thread --csv --log-file decision-ncu.csv $py -X utf8 scripts/fork_bench.py live fulltree fork-ncu $exe --revision $rev --tokens 64
~~~

### Experimental controls

Return to the complete engine build for the remaining commands. The [fork switches](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-geforce/docs/QWEN4_GEFORCE.md) are process-wide. The exact switch values and executable hashes for each run are in [fork-runs.json](fork-runs.json). Build the corresponding commit instead of applying the historical patches again. Use `973629b90e31354250baa7895b6e56dbeafc5c34` for the complete engine as tested. The next two commits cover documentation and the standalone vocabulary test. Close old shells or clear the experiment variables between configurations.

~~~powershell
Get-ChildItem Env:SEPPIA_TREE_* | ForEach-Object { Remove-Item -LiteralPath "Env:$($_.Name)" }
$env:SEPPIA_TREE_MEMORY_STATS = '1'
& $py scripts/fork_bench.py live fulltree fork-alternate $exe --revision $rev --tokens 256 --depth 32 128 32 128 32
& $py scripts/fork_bench.py live fulltree fork-alternatefixed $exe --revision $rev --tokens 256 --depth 32 128 32 128 32 --fixed
$env:SEPPIA_TREE_PACK_FP8 = '0'
$env:SEPPIA_TREE_PACK_GDN = '0'
$env:SEPPIA_TREE_PACK_HC = '0'
$env:SEPPIA_TREE_MEMORY_STATS = '0'
$env:SEPPIA_TREE_OVERLAP_STAGE = '1'
& $py scripts/fork_bench.py he fulltree fork-stagehe $exe --revision $rev --fixed --budget 14848
$env:SEPPIA_TREE_MEMORY_STATS = '1'
& $py scripts/fork_bench.py live fulltree fork-stagelive $exe --revision $rev --fixed --budget 14848
& $py scripts/fork_bench.py replay fulltree fork-stagefixed "$build-replay/test-replay.exe" --revision $rev --fixed --budget 14848
~~~

Use the same settings with `SEPPIA_TREE_OVERLAP_STAGE=0` for the control. On the 8,192-token HumanEval window the loader can devote more slots to experts than in the 536,576-token Django window. When repeating short-window benchmarks, report the window and observed slots explicitly.

For the prefill traces, keep the three packs off and use fresh trace and run names. The exporter intersects the auxiliary fill intervals with grouped GEMMs before the NVTX decode marker. Write reruns outside the tracked CSV until their tags and settings have been checked.

~~~powershell
$env:SEPPIA_TREE_MEMORY_STATS = '0'
foreach ($mode in 0,1) {
    $env:SEPPIA_TREE_OVERLAP_STAGE = "$mode"
    $tag = "fork-newstage$mode"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx --nvtx-capture='forkbench@*' --capture-range-end=stop --export=sqlite --output="$build/$tag" $py -X utf8 scripts/fork_bench.py live fulltree $tag $exe --revision $rev --trace --tokens 512 --fixed --budget 14848
}
python -I -S scripts/fork_profile.py --stage "$build/fork-newstage0.sqlite" "$build/fork-newstage1.sqlite" --out "$build/stage.csv"
~~~

To repeat the constrained mapping check with the same packs disabled, set `SEPPIA_TREE_OVERLAP_STAGE=0`, `SEPPIA_TREE_MEMORY_STATS=1`, `SEPPIA_TREE_PLE=shadow` and run live generation with `--fixed --budget 14848 --ctx 49152 --tokens 256`. A CPU fallback deliberately fails the mapped-path assertion. Use `python -S scripts/fork_evidence.py --fallbacks TAG1 TAG2` only for rejected runs with the same CPU reference and window. It records the guard limits and response hash separately.

For the control-only CUDA graph trial, start in a fresh shell. Build the replay binary as above with an additional line `#define SEPPIA_TREE_RECORD_INPUTS 1` **before** the include in the replay header. This instrumented build records the private trace and its speed is excluded from paired results. The normal test binary consumes the trace and compares all device records against the CPU. The exporter independently checks grouping and continuity against `path.ids`. The generated-input CTest case requires no tape.

~~~powershell
$env:SEPPIA_TREE_DECISION = 'device'
cmake --build $build --target test_qwen4_rounds test_qwen4_tree -j 4
& $py scripts/fork_bench.py replay fulltree fork-newtape "$build-replay/test-replay.exe" --revision $rev
& "$build/test_qwen4_rounds.exe" .runtime/prefill/replay/narrow.txt | Set-Content -Encoding ascii "$build/control.log"
& $py scripts/fork_results.py --collect fork-newtape
& $py scripts/fork_evidence.py --rounds "$build/control.log" --source fork-newtape
~~~

For the service run use the ordinary CLI with device decisions, `SEPPIA_TREE_PACK_PATHS=1`, all three weight packs and a fresh process. Run `& $py scripts/fork_service.py fork-newservice $exe $rev`. The redacted [service file](fork-service.json) is the resulting `service.json` under the private run directory. The short probes are workload IDs 0, 32 and 161. The queue percentiles use inclusive interpolation.

For the combined check, use a new shell with the same executable and revision. The PLE safety guard can select fewer heads or the CPU path under memory pressure. Check the registration and decision counters before comparing runs.

~~~powershell
$env:SEPPIA_TREE_DECISION = 'device'
$env:SEPPIA_TREE_PACK_PATHS = '1'
$env:SEPPIA_TREE_COMMIT = 'switch'
$env:SEPPIA_TREE_HEAD_ARGMAX = '1'
$env:SEPPIA_TREE_PLE = 'shadow'
& $py scripts/fork_bench.py he fulltree fork-newcombohe $exe --revision $rev
& $py scripts/fork_bench.py live fulltree fork-newcombolive $exe --revision $rev --ctx 49152
& $py scripts/fork_service.py fork-newcombosvc $exe $rev --repeat 3
~~~

For the worker tests, restore visibility of both GPUs in PCI bus order, install the [pinned Windows llama.cpp and qwen4_fast files](../../../README.md) and run the following on the same machine. The standalone probe uses the ggml ABI of b13171 and the Zen 4 CPU DLL. It reads the original tensor formats and verifies the first shard digest before dispatch. Use a new output path for each trial and retain the DLL hashes. Warm-up consists of ten iterations before each set of 200 measurements.

~~~powershell
Remove-Item Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
& $py scripts/fork_workers.py "$build/workers.json" --threads 8 --repeats 200
~~~
