# Seppia on the RTX 4080 after #282

For #223, see the [repeat after #284](after-284.md). The #275 results below use its published head.

17 December 2026 · [Public benchmark](rtx4080-282-bench.csv) · [Cached Django](rtx4080-282-django.csv) · [Branching trace](rtx4080-282-trace.csv) · [Engine timings and warnings](rtx4080-282-perf.txt) · [Correctness and build checks](rtx4080-282-checks.json)

**Double-buffered expert staging improved median prefill by 6.4% on a 29,380-token code prompt.** Four recurrent checkpoints cut cumulative first-token latency by **54.4%** on the single-slot coding replay. Upstream already handles that replay well with two slots and a larger automatic checkpoint pool.

Each PR was tested separately against the same main build. These results replace the [earlier comparison](rtx4080.md) for the rebased PRs. The historical [four-feature study](../offload/submission/README.md) included decode and placement changes that are outside #223.

| Build | Measured source | Change |
|---|---|---|
| Main | [`0efc89d`](https://github.com/sfumato-ai/seppia/commit/0efc89dc93a73608c888b8a422e9a52d8c7835f6) | Upstream after #282 |
| [#223](https://github.com/sfumato-ai/seppia/pull/223) | [`5884e3e`](https://github.com/harryzhou2000/seppia/commit/5884e3ef6463d9392518218349175d088dcd5091) | Pipeline host expert transfers for eligible MoE prefills |
| [#275](https://github.com/sfumato-ai/seppia/pull/275) | [`e0afb9f`](https://github.com/harryzhou2000/seppia/commit/e0afb9fdcb69719daafdf899f10f86b68a69903a) | Bound recurrent history independently of the active request count |

The two PRs share a [test-only lock](https://github.com/harryzhou2000/seppia/commit/75c7ebed32faf7647f8fc1215802e6880fc149b7). Both local merges with [upstream #283](https://github.com/sfumato-ai/seppia/commit/29956f475558fbfe4e2579ef20b68b4d098f6c2b) also compiled on Linux and passed the CPU premerge gate. The timings below all use the three commits in the table.

## Public code benchmark

We used Seppia’s built-in long suite with llm-serving-bench v3.3, the first LongBench v2 code repository example, Unsloth Qwen4-35B-A3B UD-IQ4_XS, BF16 dense, FP8 KV, host embeddings and memory-mapped PLE. All 40 expert layers had partial GPU caches backed by 16.70 GiB pinned host RAM. One active slot, no drafter, vision or KV parking. Each measured response reached 48 tokens at temperature zero.

| Window · chunk | Build | Trials | First prefill tok/s | First TTFT ms | Follow-up TTFT ms | Follow-up decode tok/s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 8K · 2,048 | Main | 6 | 2,960 | 2,083.5 | 2,195.0 | 69.55 | 7,069.5 |
| 8K · 2,048 | #223 | 6 | 3,112 | 1,982.0 | 2,103.5 | 68.79 | 7,069.5 |
| 8K · 2,048 | #275, four checkpoints | 6 | 2,914 | 2,117.0 | 314.0 | 69.70 | 7,321.5 |
| 32K · 4,096 | Main | 4 | 5,308 | 5,535.5 | 5,508.0 | 89.05 | 10,039.5 |
| 32K · 4,096 | #223 | 4 | 5,646 | 5,204.0 | 5,202.5 | 91.33 | 10,039.5 |

Each size had two process blocks in opposite orders. The 8K case used 6,168 prompt tokens, a placement budget of 8,192 MiB and 37/256 expert slots per layer. The 32K case used 29,380 tokens, 10,752 MiB and 75/256 slots. Each first prompt had zero reuse. The table gives per-request medians from engine logs, excluding two warm-ups per process. Decode is the mean of the short follow-up rates reported by the benchmark. Peak is the highest engine reading.

**#223** improved 8K first prefill by 5.1%. At 32K the two process pairs improved mean prefill by 6.4% and 6.1%. First TTFT fell by 332 ms at the median. Short decode varied with run order. The PR changes prefill only.

**#275** used 252 MiB more at 8K. First TTFT rose by 33.5 ms, then the follow-up reused 6,160 of 6,236 tokens in every trial. Median follow-up TTFT fell from 2,195 to 314 ms. Main and #223 had zero reuse on that follow-up.

## Cached Django on #223

Each fresh process primed the same [hash-checked SWE-bench Django input](../offload/reproduce.md), generated one token and received the fixed follow-up. Every extension reused exactly 32,790 or 65,558 tokens and prefilled **8,205** new tokens. The client requested high reasoning effort, temperature zero, seed 42 and 48 generated tokens.

| Cached | Matched pairs | Prime s, main → #223 | Extension prefill tok/s | Change | Client TTFT ms | Short decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 32K | 2 | 7.284 → 6.803 | 4,198 → 4,489 | +6.9% | 1,973 → 1,851 | 63.38 → 63.83 |
| 64K | 2 | 14.440 → 13.457 | 4,163 → 4,439 | +6.6% | 1,993 → 1,878 | 65.82 → 63.71 |

**The first token arrived about 0.12 s sooner at both depths.** Both orders improved. These are per-build medians of two fresh processes at each depth. Prime is client elapsed time. The extension rate uses the engine prefill timer. The short live streams do not establish sustained decode throughput.

We used `--ctx 81920 --max-batch 1 --prefill-chunk 4096 --vram-budget 10752mb`, DFlash2 with seven draft tokens, INT8 draft weights and suffix off. All 40 layers had 19/256 expert slots. The engine extended the idle slot with zero recurrent checkpoints. The verification graph replayed and the engine reported tree verification disabled with memory-mapped PLE. During the extensions the engine reported about **12.6 GiB**. We used one active slot to reduce Windows commit pressure, so these results are separate from the [earlier two-slot runs](rtx4080.md#223-on-cached-django-prompts).

## Branching and interruption on #275

The [loopback client](../../../../scripts/semantic_live.py) replayed nine requests derived from a private DeepSeek coding conversation. One stream was disconnected after seven events. It returned no usage, so the table sums only the eight completed requests. Each produced 12 greedy tokens with seed 1. All requests were sequential. Each replay began in a fresh namespace after a separate warm-up. The initial prompt and the other tenant always had zero reuse.

| Build · request slots | Checkpoints | Replays | Reused of 31,834 | Sum of TTFTs, s | Six follow-ups, s | Sum of wall times, s | Device peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Main · 1 | 0 | 5 | 0 | 10.674 | 8.227 | 11.839 | 6,031 |
| #275 · 1 | 4 | 5 | 21,824 | 4.865 | 2.296 | 6.015 | 6,283 |
| Main · 2 | 32 | 2 | 22,672 | 4.385 | 1.821 | 5.548 | 8,117 |
| #275 · 2 | 32 | 2 | 22,672 | 4.405 | 1.823 | 5.560 | 8,117 |

All times are medians of per-replay sums. Client TTFT ends at the first nonempty text event. The six follow-ups omit the initial prompt and the other tenant. The single-slot comparison used two process blocks in reverse order with three and two replays respectively. Automatic two-slot mode used one block. Each build had 37 expert slots per layer.

With one slot, four checkpoints recovered 4,016 tokens on retry A, 4,192 on return A and 3,200 on return B. Median retry latency dropped from 1,261 to 67 ms. With two slots, both builds retained 4,048 tokens for return B. At that setting main saved another 0.48 s of cumulative waiting relative to #275 with four checkpoints and used an extra 1,834 MiB of device memory. Upstream can also extend an exact idle prefix with one slot, as the Django runs show. The difference here is retaining earlier branches after intervening requests.

## Correctness and limits

The validation set contains three prompts of 46, 1,481 and 2,977 tokens. We compared all 248,320 logits after prefill and eight forced decode steps per prompt against one recording of main. All comparisons passed Seppia’s thresholds. Only the longest prompt varied, including on a repeat of main.

| Build | Top-1 matches | Mean KL | Maximum KL |
|---|---:|---:|---:|
| Main repeated | 27/27 | 0.001844 | 0.016300 |
| #223 | 27/27 | 0.001763 | 0.019657 |
| #275 | 27/27 | 0.001219 | 0.016288 |

`validate` bypasses the serving scheduler. A separate untimed #275 build checked **24 of 24 restores byte for byte** against their saved prefix page IDs, packed KV, recurrent state, position and PLE history. Ten were on one slot and fourteen on two, including two restores on disconnected requests without usage. The diagnostic used 512-token chunks and `--quant kv=fp8`. The timed builds used 2,048-token chunks and `dense=bf16,kv=fp8` for the trajectory.

Retry A, return A and return B matched their fresh cold responses in each primary replay with controls. In extra tests of B, **two of four** fresh requests on main and **four of four** on the instrumented PR diverged from each build’s isolated reference at token four. All eight had zero cache hits. The reference on the PR had tied top scores. Main also varied with nonzero margins. These small samples show that a restore is unnecessary for the divergence. The cause of the numerical variation remains open. Neither this probe nor logit agreement measures HumanEval accuracy.

## Build and test status

- All three builds passed five focused Windows CPU tests. The full #223 numerical MoE test passed, including packed and unpacked layouts, resizing and graph replay. Compute Sanitizer passed memcheck, synccheck and racecheck on the focused `--fast` case with 65 misses. The full GPU suite remains open.
- Linux CPU premerge passed on all three builds with 61 tests and 22 multithreaded tests repeated five times. Each PR completed 58/58 under both Clang ASan/UBSan with leak checks and GCC TSan. The separate five-repeat TSan gate passed on #223. On #275 it saw an intermittent `serve_admin` HTTP 404 and passed on retry. The [public scheduler fixture](cpu-278.json) matched byte for byte.
- On stock main, TSan found the [fake drafter’s reset vector read](https://github.com/sfumato-ai/seppia/blob/0efc89dc93a73608c888b8a422e9a52d8c7835f6/tests/cpu/engine_loop.cpp#L1364) racing cleanup after the clients returned. The shared test lock alone passed 50 repetitions. In a separate `engine_loop` stress run, a different assertion in that test, `stats[2].finish == FinishReason::stop`, failed on iteration 79 on main with the test lock, 166 on #223 and 113 on #275. That fixture uses `any_page` with zero checkpoints. The intermittent failure remains unresolved.
- Strict hot-spill checks failed on all builds. SM89 with CUDA 13.5 reported one spill in `pruned::pass1_plane012_b1_kernel<5120, 2>` across 14,612 entries. All 98 active CUDA object hashes matched between main and #223. Only three DeepSeek objects differed on #275 and their separate scan passed. SM86 with CUDA 13.2 reported the same nine spills across 14,612 entries on all three builds. Neither PR changes CUDA sources. The requested CUDA 12.8 and 13.4 checks remain open.
- [Earlier A5000 memory profiles](after-278.md#expert-staging-and-logits) found zero retained VRAM across two runs per command. They used earlier revisions. Seppia’s `profile_mem.py` requires Linux. Windows device peaks here come from 200 ms `nvidia-smi` samples. Compare peaks from the same source because the engine’s allocation figures differ from device usage. Placement budgets are software settings on a modified 32 GiB card.

## Reproduce

Use the [SM89 build, prompt generation, validation and benchmark commands](rtx4080.md#reproduce-on-sm89) with the three commits at the top of this page. Hardware and tools were unchanged. The system used a modified 32 GiB RTX 4080, Ryzen 9 7900X, Windows 11 Pro 26300, driver 610.88, MSVC 19.42 and CUDA Toolkit 13.5. Clocks were unlocked. A local watchdog stopped benchmark processes if Windows commit headroom fell below 1,800 MiB or available physical memory fell below 720 MiB. All scheduled measurements in this comparison completed without triggering the guard. The engine reported L2 hints off at runtime 13.3 and batch graph bypass with memory-mapped PLE. Verify the input hashes as in the linked instructions and follow the CSV `order` column. Each process gets a new output path.

~~~powershell
# Recalculate both reports from the committed logs and tables without a GPU.
python scripts/seppia_pr_summary.py --after-282
python scripts/seppia_pr_summary.py

# From the benchmark checkout with the model, DFlash2 and hashed Django inputs ready.
$probe = @('scripts/seppia_django_probe.py','--model',$model,'--max-batch','1',
           '--budget-mib','10752','--dflash','models/dflash2','--tokens','48')
python @probe --binary $main --depth 32 --output main32-pair1.json
python @probe --binary $prefill --depth 32 --output prefill32-pair1.json
# At depth 64, start with the PR. Reverse both orders in the second pair.
~~~

The [agent replay instructions](README.md#reproduce) use your own session and tokenizer. This report publishes the timings and counters only. The [public fixture](../../../../scripts/semantic_replay.py) reproduces the scheduler counts with generated IDs. For the separate byte audit, adapt both patch headers in [semantic_verify.patch](../../../../scripts/semantic_verify.patch) to `src/models/qwen4/state.cpp` as in the earlier report. Apply it to a disposable copy of #275 and rebuild. Run the agent driver with `--audit --slots 4` for one slot, then `--audit --max-batch 2 --branch-controls` for two. Use `--max-batch 2 --branch-controls` on unmodified main.
