# Seppia on the RTX 4080 at upstream #428

20 December 2026 · [#439 integration](after-439.md) · [#431 replication](after-431.md) · [Reproduce](reproduce-428.md) · [Structural review](audit-428.md) · [Engine logs](rtx4080-428-perf.txt) · [Benchmark CSV](rtx4080-428-bench.csv) · [Coding replay](rtx4080-428-trace.csv) · [Validation and controls](rtx4080-428-checks.json)

**One checkpoint was enough for a simple follow-up.** Main and the four-state fork both reached a 230.5 ms median follow-up TTFT. On a coding conversation with interruptions and branches, four states reduced the median sum of first-token waits from **7.61 to 3.81 seconds**. When two requests fit, main already retained enough history to reuse the same branches.

Both PRs were closed as superseded. These independent fork branches preserve the review changes and reproduce the remaining differences. Neither branch changes the other's behavior.

| Tested revision | Source | Question |
|---|---|---|
| Main [`0b4d348`](https://github.com/sfumato-ai/seppia/commit/0b4d348fcf89b02a20c17bfd5d24c70996f830f1) | [#416](https://github.com/sfumato-ai/seppia/pull/416), [#417](https://github.com/sfumato-ai/seppia/pull/417) and [#428](https://github.com/sfumato-ai/seppia/pull/428) | How far does automatic sizing go? |
| Checkpoints [`f24b36b`](https://github.com/harryzhou2000/seppia/commit/f24b36bc2d28fd8e5b75044e7fd46271a54f4488) | [Closed #275](https://github.com/sfumato-ai/seppia/pull/275) | Can one active request retain additional history? |
| Prefill [`a89cb9d`](https://github.com/harryzhou2000/seppia/commit/a89cb9deb5063193434042f77d5eb273ba4fa191) | [Closed #223](https://github.com/sfumato-ai/seppia/pull/223) | Does staging two batches of expert misses improve total time? |

Windows 11, driver 610.88, CUDA 13.5 Release, modified **32 GiB RTX 4080** with clocks unlocked. We used Unsloth Qwen4-35B-A3B UD-IQ4_XS with BF16 dense layers, FP8 KV, memory-mapped PLE, host input embeddings and greedy sampling. We disabled speculative decoding, vision and KV parking on host and disk. The MiB targets govern placement. The machine had additional memory for pools and workspace. These measurements cannot certify a physical 8 or 16 GiB card.

## #275 · What extra history buys

Upstream #416 handles ancestry and eviction. #417 already reserves one state for a single active slot when memory allows. The experimental `--checkpoint-slots auto|0..32` keeps automatic sizing by default. An explicit positive cap lets more history use the memory remaining after active slots and speculative verification. Zero disables recurrent snapshots. Exact idle-slot extensions and separately configured host or disk parking can still apply.

### Simple follow-up

[llm-serving-bench v3.3](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3), 8K window, 2,048-token chunks, 8,192 MiB placement. Each build handled six measured pairs across two processes in reversed order. The first prompt had 6,168 tokens. The follow-up had 6,236, of which **6,160** were reused on every run. Both builds placed 62 of 256 experts per layer in VRAM across 40 layers.

| One active request | First TTFT | Follow-up TTFT | Median pair total | Mean follow-up decode | Engine peak |
|---|---:|---:|---:|---:|---:|
| Main, one state | 1,869 ms | 230.5 ms | 3.2095 s | 80.15 tok/s | 8,483.5 MiB |
| Fork, four states | 1,870 ms | 230.5 ms | 3.1855 s | 84.09 tok/s | 8,683.5 MiB |

The additional three states cost **200 MiB** here. The earlier large follow-up speedup against a zero-state baseline no longer applies. The short 48-token outputs and two processes per arm give little evidence for a decode difference.

### Interrupted coding conversation

This trace came from a real coding session. We interrupted A at the seventh streaming event, retried, branched and revisited earlier work. Four replays per build ran in two processes, reversing the order. Medians below use eight completed requests per replay with 31,834 input tokens in total and 12 output tokens per response. The interruption affected history but its own duration is excluded. The last request repeated B under another tenant.

| One active request | Reused tokens | Sum of first-token waits | Six follow-ups only | Sum of request wall times |
|---|---:|---:|---:|---:|
| Main, one state | 8,032 | 7,607.5 ms | 5,350.0 ms | 8,487.7 ms |
| Fork, four states | 22,672 | 3,807.9 ms | 1,534.1 ms | 4,674.1 ms |

| Request | Main hit | Four-state hit | Main TTFT | Four-state TTFT |
|---|---:|---:|---:|---:|
| Root | 0 | 0 | 1,096.8 ms | 1,104.8 ms |
| Retry A | 4,016 | 4,016 | 62.2 ms | 62.7 ms |
| Extend A | 4,016 | 4,016 | 388.8 ms | 385.3 ms |
| Branch B | 0 | 3,200 | 1,170.3 ms | 490.0 ms |
| Return to A | 0 | 4,192 | 1,430.6 ms | 84.6 ms |
| Redirect C | 0 | 3,200 | 1,126.1 ms | 426.5 ms |
| Return to B | 0 | 4,048 | 1,164.6 ms | 80.0 ms |
| Other tenant | 0 | 0 | 1,160.1 ms | 1,169.0 ms |

The per-request medians need not sum to the median total. Only counters and comparisons from this session are published. The public replay below lets others repeat the experiment without access to private input.

### Public code replay

The [public trace](../../../../scripts/seppia_branch_trace.py) uses Seppia’s own KV pool implementation and short review turns. We replayed the same interruption, retry, edits and return to B with 37,993 input tokens across eight completed requests. The [timing CSV](rtx4080-428-public-time.csv) includes four runs per setting across two processes in reverse order. Every process placed 62 experts per layer in VRAM.

| One active request | Reused tokens | Sum of first-token waits | Six follow-ups only | Return to B | Sum of wall times |
|---|---:|---:|---:|---:|---:|
| Main, auto → 1 | 9,600 | 9,826.3 ms | 6,945.3 ms | 1,665.5 ms | 10,752.6 ms |
| Fork, auto → 1 | 9,600 | 9,843.6 ms | 6,951.0 ms | 1,652.4 ms | 10,768.5 ms |
| Fork, 2 | 25,856 | 5,370.2 ms | 2,502.2 ms | 548.1 ms | 6,365.1 ms |
| Fork, 4 | 27,424 | 4,475.8 ms | 1,601.9 ms | 103.3 ms | 5,456.4 ms |

With a second state the server retained the common 4,064-token prefix through both returns. With four it also retained 4,864 tokens for A and 4,832 for B. Median total first-token wait fell **45.35%** with two states and **54.45%** with four. In all four settings the first request and the last request under another tenant had zero hits. This trace was constructed to revisit branches, so the benefit depends on how often users revisit them.

### Do the answers match?

We compared the generated text in memory and saved just the comparison results. Counts include the cold requests and, for the larger suites, separate branch histories. These are short greedy comparisons, with 12 generated tokens per completed request. The tests do not estimate task success or long-generation fidelity.

| Trace | Active slots | Main → fork states | KV and chunk | Equal texts |
|---|---:|---|---|---:|
| Public | 1 | 1 → 4 | FP8, 2,048 | **9/11** |
| Public | 2 | 5 → auto 5 or 4 | FP8, 2,048 | 20/20 each |
| Private | 1 | 1 → auto 1 or 4 | FP8, 2,048 | 20/20 each |
| Private | 2 | 5 → 4 | FP8, 2,048 | 20/20 |
| Private | 2 | 6 → auto 6 | FP8, 512 | 20/20 |
| Private | 1 | 1 → 0 | FP8, 512 | **17/20** |
| Private | 2 | 5 → 4 | Seal4, Seal42, Seal3, Seal2, 2,048 | 11/11 each |

The 512-token cases use the default dense format. At one active slot the public changes were B and its repeat. On the private zero-state comparison the seed and both B answers changed. Comparing builds at two active slots addresses the original return-to-B concern. **Both builds agree with each other on this sample, yet each can disagree with a fresh session.** In the full two-slot public replay both warm returns A and B differed from cold. In the private SealKV replays only Seal42 changed the warm B text on both builds.

A separate control seeded only the common prefix before asking for B twice. With two active slots and 2,048-token chunks, the public 4,064-token hit changed the first generated token on both builds. The first two scores were separated by 0.125 warm versus 0.375 cold. On the private seed-only control, a 3,200-token hit changed the **fourth** token, with a tie warm and a 0.125 gap cold. In both cases, using a 3,072-token prefix instead restored agreement. The full private FP8 trajectory agreed with cold at the same chunk size. Request history matters.

### What the GPU restore check proves

A separate [instrumented Qwen4 runtime](../../../../scripts/semantic_verify_428.patch) compared the serialized state at capture and restore, checked shared page IDs outside the private SealKV tail, and checked position and n-gram history. **All 104 sampled restores matched byte for byte**. The count includes 78 on the private trace and controls, 24 on public code and two in a [packed-prefill check](../../../../scripts/semantic_packed_307.patch). We observed three packed calls and the edits reused 848 of 849 and 880 of 885 prompt tokens. A disconnected stream can still restore before the disconnect, so its restore has no final client usage report.

These checks test the copy of an already computed state. They cannot guarantee that computing the entire prompt from scratch, possibly in different chunks, would produce those same bytes. We did not use diagnostic binaries for performance measurements.

### Change the split, hold the model and input fixed

A [diagnostic build of upstream](../../../../scripts/seppia_boundary_428.patch) logged the actual prefill boundaries and page substitutions. We repeated the run on that same executable with one explicit split at the prefix used for the warm branch. All seven fresh B requests in each run had zero admission hits and zero shared pages. Two used ordinary completions and five requested log probabilities.

| Input | Usual cold chunk ends | Forced cold chunk ends | Fresh texts changed |
|---|---|---|---:|
| Public code | 2,048 → 4,096 → 4,832 → 4,847 | 2,048 → 4,064 → 4,832 → 4,847 | 7/7 |
| Private code | 2,048 → 4,048 → 4,058 | 2,048 → 3,200 → 4,048 → 4,058 | 5/7 |

For public code the warm answer was stable. Shifting the cold split by 32 tokens made every fresh response agree with it. **Changing the split was sufficient to change a greedy completion without a restore.** This explains the observed public mismatch without requiring a damaged snapshot. The experiment does not identify which numerical operation changed the result.

For the private input only the five fresh requests with log probabilities changed. They now matched the seed-only warm response. The two ordinary cold calls kept their original answer. The log-probability requests also had a different position in the request sequence, so this test cannot separate a reporting effect from earlier activity on the server. The private trajectory and the isolated controls answer different questions.

### What a zero-hit counter misses

In a second test we disabled recurrent snapshots, used two active slots and replayed the private requests with 512-token chunks and default dense precision. All 13 B requests had **zero reused tokens at admission** and the same eight chunk boundaries. We counted page substitutions during KV sealing separately.

| Cache sharing | Page substitutions | Chunks affected | Return B equals cold |
|---|---:|---:|---|
| Same tenant | 1,401 | 45/104 | No |
| Off | 0 | 0/104 | Yes |

The 1,401 events include repeated uses of the same pages. The first branch B substituted 250 pages and the return substituted 253. Seven fresh B requests substituted none. The diagnostic and release builds agreed on the hits and all reported comparisons. With 2,048-token chunks and BF16 dense layers both sharing modes matched cold in the ordinary replay.

`cached_tokens` describes skipped prefix computation. A request that recomputes every token can still start using an older physical KV page after a chunk is sealed. Turning sharing off removed the observed difference in this 512-token control. We have not isolated a specific arithmetic operation, and the 2,048-token control changes dense precision as well as chunk length.

### Failed copies and synthetic controls

The fork contains a [standalone rollback fix](https://github.com/harryzhou2000/seppia/commit/e3c12282fecaedf7c5a7643748bded870f76a121) separate from the history limit. The [test-only patch](../../../../scripts/seppia_seal_failure_428.patch) injects a failure while copying private SealKV tail pages. Upstream still reports **one used checkpoint when the expected count is zero**. The rollback commit and the complete branch each passed 30 consecutive `engine_loop` runs. We also reproduced the failure on #431. This is an injected exception. We saw no such runtime failure during normal serving.

The fork removes incomplete saves from the correct backing store and releases their pinned pages. It keeps an existing valid checkpoint if admission fails before the active slot can bind. It uses upstream’s admission guard, makes ownership nontransferable, and removes failed requests from the waiting queue before waking the caller. We kept the upstream eviction policy.

The [synthetic CPU fixture](cpu-428.json) reproduced exactly on #428 and #431. It includes the interruption’s tokens and a constructed common prefix. The scheduler reused 15,232 tokens with automatic solo sizing on main or the fork. Two, three and four explicit states reused 24,832, 25,648 and 25,872. With two active slots, both auto policies already reached 25,872. The CPU fixture has room for 24 checkpoints in this case, more than the five fitted by the two-slot 2,048-token GPU configuration. These are scheduler controls, separate from GPU timings.

## #223 · Double-buffered expert prefill

The closed PR predates [hybrid expert placement](https://github.com/sfumato-ai/seppia/pull/393), [layer-major prefill](https://github.com/sfumato-ai/seppia/pull/398) and [VMM staging](https://github.com/sfumato-ai/seppia/pull/409). Both sides include those changes. Here `--spill-mode auto` resolves to **GPU** because this model's expert format lacks CPU-in-place miss compute. We pinned GPU miss compute for timings. The fork overlaps the next group of at most 32 missed experts with the current projection using an existing auxiliary CUDA stream. It applies to eligible prefill tiles of at least 512 rows. Decode, the expert kernels and the host placement policy are unchanged.

### Full-model result

A 32K window here contains **29,380 prompt tokens**, a 48-token greedy answer and a 29,448-token follow-up input with 29,376 cached tokens, then another 48-token answer. Each process handles two measured pairs after the built-in warm-up pair. The table uses medians from individual requests and pairs. Decode is the mean follow-up rate across processes. Pair time sums the engine's `total` counters for both requests and excludes startup.

| Placement | Build | Expert slots | Pairs | Prefill tok/s | First TTFT | Follow-up TTFT | Decode tok/s | Pair time | Engine peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 MiB | Main | 60 | 10 | 5,297.6 | 5,546.0 ms | 215.0 ms | 87.13 | 6.8475 s | 8,809.5 MiB |
| 8,192 MiB | Prefill | 60 | 10 | 5,663.6 | 5,187.5 ms | 215.0 ms | 86.86 | 6.4870 s | 8,809.5 MiB |
| 14,848 MiB | Main | 158 | 8 | 7,983.6 | 3,680.5 ms | 93.5 ms | 113.21 | 4.6175 s | 15,091.5 MiB |
| 14,848 MiB | Prefill | 158 | 8 | 8,298.6 | 3,540.5 ms | 95.0 ms | 113.01 | 4.4750 s | 15,091.5 MiB |

At 8,192 MiB the fork cut median pair time **5.26%** and first-token wait **6.46%**. The first upstream prefill took 9.212 s. Removing the entire first process block from both builds changes the time comparison to 6.844 versus 6.486 s, **5.23%** shorter. The fork won all five process blocks. The median within-block change was −5.24%. All ten processes reported 100,948 hits and 146,243 misses. Follow-up latency was unchanged.

At 14,848 MiB all four blocks favored the fork. Median pair time fell **3.09%** and first-token wait **3.80%**. Excluding the first block left a 2.98% reduction in pair time. Each of the eight processes reported 178,949 hits and 68,242 misses. The follow-up took 1.5 ms longer on the fork. The smaller gain at this placement is consistent with fewer experts needing transfer. The 48-token outputs are too short to infer a reliable decode difference.

### Scratch under pressure

With the [scratch probe](../../../../scripts/seppia_validate_scratch_428.patch) both builds estimated exactly 402,915,328 bytes (384.25 MiB) at 4,096 rows, with 29 expert slots at 6,144 MiB and 60 at 8,192 MiB. Neither halved the chunk. The isolated 4,096-row test with 192 misses grew from 214,469,640 to 250,129,672 bytes, **34.0 MiB** more. In this model the extra workspace fits inside the existing full-model peak. This says nothing about configurations where the expert stage itself sets the peak, especially large BF16 experts.

### How much work overlaps?

Nsight Systems traced a separate 8K-window run with one measured pair, 8-token outputs and warm-up included. Both builds issued 3,760 `stage_fill_kernel` and 4,480 `wgemm_q8_kernel` launches. We [merged concurrent intervals](../../../../scripts/seppia_stage_overlap.py) within each family and measured their intersection.

| Build | Fill | Expert GEMM | Concurrent | Either active |
|---|---:|---:|---:|---:|
| Main | 2,028.12 ms | 263.57 ms | 0 ms | 2,291.69 ms |
| Prefill | 2,029.02 ms | 373.99 ms | 254.77 ms | 2,148.24 ms |

The overlap covers 12.56% of fill time and 68.12% of expert GEMM time. GEMMs themselves take about 110 ms longer, consistent with contention on the SMs. The two kernel families occupy about **143 ms less** in aggregate. That interval excludes other work and differs from end-to-end latency. No CPU/DMA overlap is inferred from these GPU kernels.

### Isolated routed projection

Each cell shows the relative change in median latency at 4,096 rows across ten samples per build. Negative values mean less time. We measured 512 and 2,048 rows too. The CSV links cover all sizes and both process orders.

| Probe configuration | 0 misses | 65 misses | 192 misses |
|---|---:|---:|---:|
| [CUDA Graph](rtx4080-428-staging.csv) | +0.15% | −1.05% | −1.12% |
| [Graph, high priority](rtx4080-428-high-staging.csv) | −0.47% | −0.90% | −1.19% |
| [Eager](rtx4080-428-eager-staging.csv) | +8.10% | −5.03% | −7.81% |
| [Eager, high priority](rtx4080-428-priority-staging.csv) | +4.57% | −15.73% | −9.78% |

The reviewer's concern about small graph gains holds here. Eager execution also has a real downside on all-hit inputs. At 512 rows and zero misses the normal-priority eager test took 31% longer. A zero-miss sample still uses a partially resident table with staging work provisioned. A fully resident model uses a different path. The high-priority stream was confined to the probe. We have no full-model evidence for making it the default.

## Output checks

### Recorded logits

The teacher-forced validator uses a fresh recording from the matching upstream build. It tests a single token (M1), eight rows (M8) and a multi-slot verification shape (R20). Our scripts keep the validator's own 99% top-1, 0.02 mean KL and 0.15 maximum KL thresholds. Matching a reference on the same shape and matching across shapes answer different questions.

| Placement | Prompts | M1 | M8 | R20 | Overall |
|---|---|---:|---:|---:|---|
| 27,648 MiB | 16 upstream defaults | 144/144 | 127/128 | 508/512 | Pass |
| 27,648 MiB | 3 code-review prompts | 27/27 | 24/24 | 92/96 | **Fail** |
| 14,848 MiB | 16 upstream defaults | 144/144 | 127/128 | 508/512 | Pass |
| 14,848 MiB | 3 code-review prompts | 27/27 | 24/24 | 92/96 | **Fail** |
| 8,192 MiB | 16 upstream defaults | 144/144 | 127/128 | 508/512 | Pass |
| 8,192 MiB | 3 code-review prompts | 27/27 | 24/24 | 96/96 | Pass |

All six rows have identical validator JSON across main and both forks within each row. For each suite the 14,848 and 27,648 MiB JSON files also matched. In two instrumented repeats per build at 27,648 MiB the four R20 misses were the same `procfs-review` decision in slots 0–3 at round 1, step 5. The reference's top choices tied. The candidate margin was 0.25. A tie explains why a small shift can change the winner. It still counts against the actual gate.

At 8,192 MiB, all **6,704,640** sequential review logits matched at every element on a second main recording and each fork. This is much stronger than a top-1 match. Before [#349](https://github.com/sfumato-ai/seppia/pull/349), a [#364](https://github.com/sfumato-ai/seppia/commit/e3f7d78ba04f83d707095f97e09d38f2e906aa49) main-to-main repeat matched 27/27 winners but only 4,510,804 elements. Other changes landed between the two measurements.

The wide tests ran with 62 resident expert slots per layer at 8,192 MiB and 160 at 14,848 MiB. No remap guard was disabled. The 8,192 MiB review test passed despite a nonzero maximum R20 KL divergence of 0.01125. The lower placement changed the numerical path across all three builds. We cannot attribute the four different decisions to either fork.

### Live output identity

On each build we ran the upstream serving gate at concurrency four, seed 42, temperature zero and a 64-token limit, with a separate long-prompt check. Each candidate reproduced all four upstream solo completions, all four concurrent completions and the long completion. The repeated and post-batch solo checks passed. **All three builds failed batch-versus-solo identity** with only 1/4 equal texts, despite matching completion lengths and finish reasons. These are nearly deterministic samples for a fixed execution schedule. Changing the schedule can change the output. This test does not score coding accuracy.

### Nsight decode checks

The [upstream strict profiler](https://github.com/sfumato-ai/seppia/blob/0b4d348fcf89b02a20c17bfd5d24c70996f830f1/scripts/check_nsys_budget.py) failed on both 8K overlap traces. Its automatic decode window spanned multiple prompts, so it counted later prefills, pageable transfers and cuBLASLt kernels. The fork also exceeded the relative budget for total GPU time and the MoE up projection category. The mixed trace is useful for measuring overlap across the entire process. It does not isolate steady decode.

We reran the profiler on one built-in B-tree prompt with 37 input and 128 generated tokens, using the same memory-mapped PLE mode as the timed runs. All six traces covered **127 decode rounds**. We used a 3% relative budget, with a separate main reference at each placement.

| Placement | Main ms/round | Prefill ms/round | Checkpoints ms/round | Eager launches/round, all builds | Strict result |
|---|---:|---:|---:|---:|---|
| 8,192 MiB | 11.654 | 11.156 | 11.540 | 730.86 | Fail on all |
| 27,648 MiB | 8.890 | 8.256 | 8.322 | 650.87 | Fail on all |

All four relative comparisons passed. The absolute check still found no graph launches and more than 25 eager launches per round. The single-request windows contained no live graph instantiation, device synchronization or pageable host-to-device copies. These are individual profiled samples. Use the unprofiled benchmark for performance comparisons.

The upstream Qwen4 implementation [skips capture for PLE without a GPU-accessible pointer](https://github.com/sfumato-ai/seppia/blob/0b4d348fcf89b02a20c17bfd5d24c70996f830f1/src/models/qwen4/batch.cpp#L32-L34) and [checks the pointer again at replay](https://github.com/sfumato-ai/seppia/blob/0b4d348fcf89b02a20c17bfd5d24c70996f830f1/src/models/qwen4/batch.cpp#L614-L620). Nsight captured `PLE io=mmap (10.73 GiB)` and `decode_graph=N/A` for these runs. The [#431 comparison](after-431.md) repeats the memory-mapped control. We left pinning the PLE table out after the Windows commit interruptions.

## Build and resource checks

### Linux checks and timing sensitivity

On all three revisions the Linux warnings-as-errors CPU workflow finished with 70 tests and no skips. The CUDA-enabled build’s CPU gate ran 73 tests and 32 multithreaded tests five times. Both forks passed 70 tests each under Clang ASan/LSan/UBSan and GCC TSan, with 31 multithreaded TSan tests repeated five times.

There were initial failures on the busy build host, including `engine_loop.cpp:2575`, the profile-memory harness’s B14 case and `engine_loop.cpp:2369` in the sanitizer run. Unchanged reruns passed. For a stress check we compared the main and prefill `engine_loop` binaries, which had identical SHA-256. Each passed **47/50** under high load, failing at different timing assertions. On the quieter host all three builds passed **50/50**. The checks JSON lists the failing assertions. We kept the tests and thresholds unchanged.

CUDA 13.4.92 Release with warnings as errors compiled on Linux for SM86, SM89 and SM120 across the three revisions. The strict hot-kernel spill scan found zero offenders on each build, across 17,254 kernel/architecture entries at SM86 or SM89 and 18,248 at SM120. A separate [CUDA 13.2 SM86 scan](sm86-428-spills.md) flagged the same eight hot entries on all three builds. The [Windows 13.5 SM89 scan](sm89-428-spills.md) flagged one hot entry. These failures are specific to the measured toolchains and device images. Compiling for another architecture does not validate inference on it.

### Windows memory safeguards

The driver stopped six attempts when Windows commit ran low. We completed fresh retries of the FP8 restore check, the paired public return and the 14,848 MiB checkpoint validator. The three attempts to record the upstream reference at 16,384 MiB placement all stopped before producing a usable record. We used 14,848 MiB for **both** builds in the higher placement comparison. This leaves 1,536 MiB of a nominal 16 GiB for pools and other allocations. A completed measurement on this 32 GiB card cannot establish a hard 16 GiB limit.

The [checks file](rtx4080-428-checks.json) lists the interrupted attempts. The complete four-block 14,848 MiB comparison reported above belongs to #428. Host memory pressure limited the separate [#431 replication](after-431.md) to two matched blocks at that placement.

### Native Windows tests

All three builds passed the 70-test CPU workflow and the separate 70-test CPU gate without skips. The Windows CUDA 12.8 SM89 Release build with warnings as errors produced 114 device images per executable. Their SHA-256 multisets were equal across the three arms. The strict 12.8 spill scan passed all 17,254 entries. The separate CUDA 13.5 scan above still failed. Equal CUDA device images within a toolchain do not guarantee identical host scheduling.

| CUDA 13.5 on the 4080 | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Main | 51 | 2 | 1 |
| Prefill | 52 | 2 | 1 |
| Checkpoints | 51 | 2 | 1 |

All three failed `core_dma_batch` and `models_expert_tier` with `cudaErrorIllegalAddress` at stream synchronization. These tests use synthetic transfers. The additional `nn_moe_prefill` test passed. The [parking test](https://github.com/sfumato-ai/seppia/blob/0b4d348fcf89b02a20c17bfd5d24c70996f830f1/tests/l0/vmm_ram_park.cpp#L22-L24) explicitly skips Windows because RAM parking through VMM is Linux-only. See the [separate DMA diagnostic](reproduce-428.md#isolating-the-windows-dma-failures) for the controls on #442.
