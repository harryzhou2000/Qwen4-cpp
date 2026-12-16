# Seppia prefill and checkpoint results after #289

17 December 2026 · [Public benchmark](rtx4080-289-bench.csv) · [Engine logs](rtx4080-289-perf.txt) · [Branching replay](rtx4080-289-trace.csv) · [Validation, diagnostics and builds](rtx4080-289-checks.json)

Both comparisons use [upstream `fb14b1f`](https://github.com/sfumato-ai/seppia/commit/fb14b1fe5ece5f6c08fb15a93406f3302d5c0ca1). [#223 `682061e`](https://github.com/harryzhou2000/seppia/commit/682061e346070656b662464be94594dcc6f945a2) overlaps host expert transfers during prefill. [#275 `dbf00df`](https://github.com/harryzhou2000/seppia/commit/dbf00dfc93309e77ba814194a6493b6b43dd62d8) lets one active request retain recurrent checkpoints. Each PR was built and measured separately.

## Double-buffered expert staging

The public 32K window yielded 29,380 prompt tokens. Both builds fitted 75 of 256 expert slots per layer on all 40 layers. All first prompts and follow-ups had zero reuse. Four first prompts and four follow-ups per build.

| Metric | Main | #223 |
|---|---:|---:|
| First prefill tok/s | 5,312.5 | 5,649.5 (+6.3%) |
| First TTFT ms | 5,530.5 | 5,200.5 |
| Follow-up TTFT ms | 5,521.5 | 5,209.0 |
| Follow-up decode tok/s | 95.09 | 88.79 (−6.6%) |
| Combined time for both requests, s | 12.0345 | 11.4360 |
| Bench peak MiB | 10,041.5 | 10,041.5 |

The prefill gain held in both process orders. **The short follow-up decode slowed down in both pairs.** The median decode duration moved from 489 to 533 ms on follow-ups and from 496.5 to 494 ms on first requests. The overall pair was 5.0% faster. These are 48-token live generations with unconstrained continuations. We did not replay a fixed decode stream, and these samples cannot establish the cause or a sustained decode rate. The [earlier Django measurements](after-284.md#cached-django) used the older #284 base and DFlash2.

## One active request with four checkpoints

The public 8K window yielded 6,168 prompt tokens and 6,236 on the follow-up. Both builds fitted 37 of 256 expert slots per layer. Six first prompts and six follow-ups per build.

| Metric | Main, auto | #275, four slots |
|---|---:|---:|
| First prefill tok/s | 2,976.9 | 2,911.5 |
| First TTFT ms | 2,072.0 | 2,118.5 |
| Follow-up reused tokens | 0 | 6,160 |
| Follow-up TTFT ms | 2,191.5 | 315.5 (−85.6%) |
| Follow-up decode tok/s | 71.20 | 70.17 |
| Combined time for both requests, s | 5.5480 | 3.7240 |
| Bench peak MiB | 7,071.5 | 7,325.5 |

Four slots cost 254 MiB of extra reported peak memory. First TTFT rose 46.5 ms and follow-up TTFT fell 1,876 ms. The default policy still allocates zero checkpoints at one active slot. Main already supports exact appends and automatic history at higher batch capacity.

On the branching coding trace, four checkpoints recovered 21,824 of 31,834 prompt tokens in all five replays. Median summed first-token wait over eight completed requests fell from **10.647 to 4.858 seconds**. The retry after a disconnect recovered 4,016 tokens. A separate tenant reused zero. The disconnect occurred after seven stream events. The eight complete responses each generated 12 tokens. The timed workload sent requests sequentially and used a new tenant namespace for each replay.

## Correctness and test status

| Compared with a fresh main recording | Top-1 | Mean KL | Max KL |
|---|---:|---:|---:|
| Main | 27/27 | 0.002813 | 0.031824 |
| #223 | 27/27 | 0.002299 | 0.027703 |
| #275 | 27/27 | 0.002251 | 0.029386 |

`validate` uses three prompts with one prefill and eight forced decode positions each. It bypasses the scheduler. Even repeated main had nonzero KL. These checks do not measure HumanEval accuracy.

Separate untimed diagnostics verified **12/12 restores byte for byte** against saved page IDs, packed KV, recurrent state, position and PLE history. The one-slot probe verified ten restores, including the interrupted request. Retry A, return A and return B matched their cold responses. With two simultaneous public code prompts, the diagnostic recorded three packed prefill calls. Editing the final token of each prompt restored 848/849 and 880/885 tokens. Both restores passed the byte check. The [older fresh-tenant probes](after-282.md) also saw greedy output variation with zero reuse. These new controls do not resolve its cause.

- The scheduler fixture matched [the public counters](cpu-278.json) byte for byte. A packed CPU regression now uses 16-token pages and a 32-token state alignment. An explicit split at token 85 saves at 64. After changing token 64, the test verifies a 64-token checkpoint hit and the resulting state digest. A cancelled packed row can report zero processed tokens.
- All three builds passed five focused Windows tests and Linux CPU premerge, including 62 tests and five repetitions of 23 multithreaded tests. Both PRs passed 59/59 with Clang 18 ASan, LSan and UBSan, 59/59 with GCC 13 TSan, and 23 multithreaded tests five times under TSan. Both share [one test-only lock](https://github.com/harryzhou2000/seppia/commit/a104b25fa9cdca469068bc5386f69f2591de7f5b). The separate [intermittent stop-reason failure on #282](after-282.md#build-and-test-status) remains open.
- On #223, SM89 numerical MoE prefill passed for both layouts, cache resizing and graph replay. The focused `--fast` case with 65 misses passed memcheck, synccheck and racecheck.
- **Strict spill checks failed on upstream and both PRs.** SM89 reported one hot spill in `pruned::pass1_plane012_b1_kernel<5120, 2>` across 14,870 entries. All 98 CUDA object hashes matched between main and #223. The three differing DeepSeek objects in #275 passed a separate scan. SM86 with CUDA 13.2 produced byte-identical reports with seven hot spills on all three builds. Neither PR changes CUDA sources. The full GPU suite and CUDA 12.8/13.4 checks remain open. [Linux memory profiles](after-278.md#expert-staging-and-logits) cover earlier A5000 builds.

## Reproduce

Use the [SM89 build, input hashes, prompts, validation and benchmark commands](rtx4080.md#reproduce-on-sm89) with the three commits above. The modified 32 GiB RTX 4080 ran Windows 11 Pro 26300, driver 610.88 and CUDA 13.5. We used Unsloth Qwen4-35B-A3B UD-IQ4_XS, host embeddings, memory-mapped PLE, BF16 dense, FP8 KV, temperature zero, no drafter and no host or disk KV tier. The software placement budgets were 10,752 MiB with 4,096-token chunks at 32K and 8,192 MiB with 2,048-token chunks at 8K. The logs show L2 hints off with runtime 13.3 and batch graph bypass with PLE without UVA.

For each window launch main then the corresponding PR in fresh processes, then reverse the order. Use `--runs 2` at 32K and `--runs 3` at 8K. Use a separate JSON path each time. The summary drops two built-in warm-ups per process, takes medians of per-request prefill and TTFT, and averages the reported follow-up decode rates. Pair duration is the median sum of the two server-reported totals within each trial. CSV order includes the initial four validation processes. Bench peaks and device samples use different counters.

Run `python scripts/seppia_pr_summary.py --after-289` from this checkout to recompute the tables and check reuse against the published logs. The [agent replay](README.md#reproduce) requires a local session and tokenizer. We retained counters and timings only. Run three replays per process with main first, then two per process in reverse order. The public fixture requires no private conversation.

For the one-slot byte check, retarget the two headers in [semantic_verify.patch](../../../../scripts/semantic_verify.patch) from `qwen4/batch_pool.cpp` to `qwen4/state.cpp` and apply it to a disposable copy of #275. Rebuild as `$verify`. For the two-slot diagnostic, apply [semantic_packed.patch](../../../../scripts/semantic_packed.patch) as well and rebuild as `$packed`. The extra log marker is emitted after the packed forward pass. Neither diagnostic participates in timing. These probes use 512-token chunks and `--quant kv=fp8`.

~~~powershell
$probe = @('scripts/semantic_live.py', '--model', $model, '--device', '0', '--budget-mib', '8192')
python @probe --binary $verify --slots 4 --session $session --tokenizer $tokenizer --audit
python @probe --binary $packed --max-batch 2 --slots 4 --packed-smoke --audit
~~~

The second command uses public code prompts and needs no session. To exercise the same requests on a normal build, omit `--audit`. Only the instrumented build confirms that the runtime packed the requests.
