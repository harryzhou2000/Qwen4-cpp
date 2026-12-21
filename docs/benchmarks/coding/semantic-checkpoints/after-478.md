# Seppia checkpoint and prefill checks after #478

21 December 2026 · [Reproduce](reproduce-428.md#elastic-kv-retention-through-478) · [Earlier 4080 and precision results](after-470.md) · [Results by workload](README.md#results-by-workload) · [Code review](audit-428.md)

**Retrying an interrupted prompt is already fast on main. Changing that prompt is where extra history helped.** On the A100 with 4 GiB of host KV parking, both engines took about 89 ms to retry. Editing the last user message took 1.83 s on main and 0.60 s with four device states. Returning to the preceding prompt took 1.32 s and 0.10 s. [The direct test](#what-happens-on-the-first-request-after-cancellation) isolates those cases. In the longer replay the four-state configuration changed two of eleven texts with parking.

**Prefill results were mixed.** In the [public 32K comparison](#host-expert-staging-at-32k), main on the RTX 4080 delivered the first token in 5.56 s and decoded the follow-up at 83.3 tok/s. Double buffering reduced median first-token latency to 5.18 s, but elapsed time rose 6.41% including one slow opening request. It saved 1.96% across eight matched A100 blocks.

The maintainer closed [#223](https://github.com/sfumato-ai/seppia/pull/223#issuecomment-7871493673) after upstream landed expert staging and VMM chunking, and [#275](https://github.com/sfumato-ai/seppia/pull/275#issuecomment-7872740364) after upstream generalized checkpoint handling. Both original PR branches remain unchanged. The independent fork branches below preserve the experiments and their tests. Results on this page use these source versions unless labeled otherwise.

| Build | Change relative to this main |
|---|---|
| [Main `6e69ee9`](https://github.com/sfumato-ai/seppia/commit/6e69ee9e34d5673e378ffaa5eaa654f8dc678abc) | Upstream with [#478](https://github.com/sfumato-ai/seppia/pull/478), which preserves prefix reuse during elastic KV reclaim |
| [Prefill `8f3a3a8`](https://github.com/harryzhou2000/seppia/commit/8f3a3a8ea5b1b9362cdbdd1acb1ec72049915b34) | Double buffering for host expert transfers, stream and event validation, and one-bank sizing where appropriate |
| [Checkpoints `008a033`](https://github.com/harryzhou2000/seppia/commit/008a0335d518ca02a2860d0c109a23dea151e794) | Explicit history depth for recurrent states, fork-aware retention and rollback on failed copies |
| [Rollback alone `f641dbb`](https://github.com/harryzhou2000/seppia/commit/f641dbb8a60263f2ec09642773a4ec96b5a048ce) | Cleanup and regression test for failed checkpoint copies without the history setting |

## What changed upstream

Before #478, a switch away from an idle request could trigger reclamation before the next request got to match its prefix. [The upstream change](https://github.com/sfumato-ai/seppia/commit/6e69ee9e34d5673e378ffaa5eaa654f8dc678abc) gives the request a chance to match first. It can also park checkpoints before shrinking a growing KV allocation. This matters for unrelated long conversations as well as sibling edits in one conversation. To distinguish those cases, we ran two different public workloads on the same A100 PCIe.

### Alternating two long conversations

The [new upstream reuse test](https://github.com/sfumato-ai/seppia/blob/6e69ee9e34d5673e378ffaa5eaa654f8dc678abc/scripts/check_serve_identity.py#L803-L900) first extends one conversation. It then sends A1, B1, A2 and B2 in order. The client requests an approximate 4,096-token input, but the Qwen4 tokenizer produced **10,887 tokens** on each of A1 and B1. Each follow-up has 10,928 tokens. A hit must recover at least half the original prompt and cannot have a reuse mode of `none`.

We fixed the client at #478 for every run and changed the server binary. Each fresh server had one active request slot, a 16,384-token context, elastic growth from 2,048 tokens, and either no host KV storage or a 4 GiB budget. Disk parking was off. The two long prefixes together exceed that context. This experiment tests tiered reuse under capacity pressure. The 4 GiB setting controls KV parking, independently of host expert weights.

With host parking enabled on main, A2 and B2 went from zero reuse on #470 to **10,880 cached tokens each** on #478. The engine reported `parked`. Client wall time for those complete 24-token replies fell from 3.66 and 3.61 seconds to 0.52 and 0.49 seconds. These are individual requests, with one process per configuration. In all eight runs, the 11,133-token follow-up in the single-conversation control reused 11,088 of the original 11,092 tokens.

| Server | Device states | Host parking | A2 / B2 reused tokens | A2 / B2 wall time |
|---|---:|---|---:|---:|
| #470 main | 1 | Off | 0 / 0 | 3.67 / 3.60 s |
| #470 archive | 4 | Off | 0 / 0 | 3.66 / 3.60 s |
| #470 main | 1 | 4 GiB | 0 / 0 | 3.66 / 3.61 s |
| #470 archive | 4 | 4 GiB | 0 / 0 | 3.65 / 3.60 s |
| #478 main | 1 | Off | 0 / 0 | 3.66 / 3.61 s |
| #478 archive | 4 | Off | 0 / 0 | 3.66 / 3.60 s |
| #478 main | 1 | 4 GiB | 10,880 / 10,880 | 0.52 / 0.49 s |
| #478 archive | 4 | 4 GiB | 10,880 / 10,880 | 0.54 / 0.52 s |

**For this workload, #478 and 4 GiB of host KV storage were enough.** Increasing the number of GPU states added no hits. Without host parking, both builds missed on both switches. Each of the six responses had the same text hash across all eight configurations. See the [request counts, hashes and gate results](a100-478-kv.json). This 24-token check does not establish general output equivalence.

### What happens on the first request after cancellation?

**Upstream already handles an exact retry.** With one active slot, both builds recovered 4,800 of the cancelled prompt’s 4,815 tokens. Extra history helped when the very next request changed the interrupted user message or went back to the previous prompt.

We used a [short follow-up probe](../../../../scripts/seppia_cancel_probe.py) to separate these cases. Each case starts in its own tenant with the same 4,078-token code review and a follow-up interrupted after seven stream events. The next request is either an identical retry, an edit with the original conversation history, or a copy of the first prompt. We ran each case twice per process. The table reports **mean TTFT** in milliseconds with 4 GiB host KV parking.

| First request after cancellation | Input tokens | Main reused | Four states reused | Main TTFT | Four states TTFT |
|---|---:|---:|---:|---:|---:|
| Retry the interrupted prompt | 4,815 | 4,800 | 4,800 | 88.7 | 88.5 |
| Edit its last user message | 4,847 | 0 | 4,064 | 1,829.5 | 604.4 |
| Return to the preceding prompt | 4,078 | 0 | 4,064 | 1,323.9 | 103.1 |

The [parking-off controls](a100-478-cancel.json) recovered the same token counts. With four states, editing still needs to prefill 783 tokens, while returning to the prior prompt needs just 14. These are client disconnects followed by fresh requests on a live server. Neither engine was asked to continue from a partial output or to recover after a process restart. We counted stream events, which need not correspond one-to-one with tokens.

### Interrupted coding and sibling edits

The [public coding replay](../../../../scripts/seppia_branch_trace.py) has different reuse opportunities. A client interrupts one stream after seven events, retries, edits an earlier turn, returns to two branches, then switches tenants. Each trial uses fresh tenant names. We fixed all prompt tokens, so a change in one answer cannot change the next prompt. The eight completed requests total 37,993 input tokens and generate 12 tokens each at temperature zero. This test uses tenant isolation. The separate six-request workload above used global sharing in an isolated test server.

![A100 first-token waits for the two main revisions and checkpoint counts](a100-478-parking.svg)

The table reports #478 results at 8,192 MiB placement, a context of 8,192 tokens, 2,048-token chunks, 64 expert slots per layer and a single active request slot. Each time is the median of four replays across two fresh servers. The second block reversed the order of configurations. We sum time to first token over the eight completed requests, excluding the interrupted stream. The [device-only timings](a100-478-public-time.csv) and [host parking timings](a100-478-host-public-time.csv) retain every request.

| Host KV | Build | Device states | Tokens reused per replay | Sum of TTFT | Return to B |
|---|---|---:|---:|---:|---:|
| Off | Main | 1 | 9,600 | 10.648 s | 1,807 ms |
| Off | Archive, automatic | 1 | 9,600 | 10.648 s | 1,807 ms |
| Off | Archive | 2 | 25,856 | 5.776 s | 590 ms |
| Off | Archive | 4 | 27,424 | 4.780 s | 92 ms |
| 4 GiB | Main | 1 | 19,296 | 7.278 s | 115 ms |
| 4 GiB | Archive, automatic | 1 | 19,296 | 7.277 s | 115 ms |
| 4 GiB | Archive | 2 | 23,360 or 27,424 | 5.456 s | 114 ms |
| 4 GiB | Archive | 4 | 27,424 | 4.821 s | 92 ms |

**Main now recovers both returns with host parking.** It reused 4,864 tokens on return to A and 4,832 on return to B. [On #470](a100-470.md#adding-4-gib-of-host-kv-parking) it missed B. Four device states still cut the total wait by **33.8%** with parking and **55.1%** without it. The remaining benefit comes largely from two shorter shared prefixes. On the first visit to B and the redirect to C, four states recovered 4,064 tokens apiece where main recovered zero.

With two states and parking, the first trial in each process missed on C and took 6.060 and 6.063 seconds overall. Both second trials recovered 4,064 tokens on C and took 4.849 and 4.852 seconds. The median lies between those outcomes. These four observations cannot establish why the trial order mattered.

### Text agreement

With one active slot, four states matched main on **8/11** texts [without parking](a100-478-branch.json) and **9/11** [with it](a100-478-host-branch.json). Both configurations differed on the first visit and return to B. The device-only run also differed on the return to A. With two active slots, main automatically fitted five states. Both archive settings matched main on **20/20** texts under each parking policy. The last request after a tenant change never reused tokens.

In the two-slot tests, the warm return to B still differed from the same prompt run cold on both implementations. A [separate #470 experiment](a100-470.md#a-cold-prefill-split-can-reproduce-the-b-difference) reproduced that particular difference by changing only a cold prefill boundary. We did not repeat the split intervention on #478. A matched text count measures agreement. It does not assess which answer is better.

## Full-model checks on the RTX 4080

We ran the three #478 executables separately on the same **modified 32 GiB RTX 4080**, on native Windows with CUDA 13.5. Each used the [canonical Unsloth UD-IQ4_XS shards](reproduce-428.md#builds-and-inputs), `dense=bf16,kv=fp8`, memory-mapped PLE, host embeddings, one active request, and no vision, drafting or KV parking. Four states were requested only on the checkpoint build. Weight placement is a software setting. Peak device memory can exceed it.

### Teacher-forced comparisons

For each suite, we recorded a new reference on main at 27,648 MiB placement with 16,384 context, a 2,048-token prefill chunk and eight decode steps. Main and both archives produced **identical validator files** within each suite. The table counts top tokens that match the single-row recording.

| Inputs | Single row M1 | Eight rows M8 | Wide R20 | R20 mean KL | R20 max KL |
|---|---:|---:|---:|---:|---:|
| Three code reviews | 27/27 | 24/24 | 96/96 | 0.00214 | 0.01573 |
| Sixteen public prompts | 144/144 | 127/128 | 508/512 | 0.00136 | 0.02504 |

All six comparisons passed the gate of at least 99% top-token agreement, mean KL ≤ 0.02 and maximum KL ≤ 0.15 for every shape. The [per-case results](rtx4080-478-checks.json) include the mismatches and recording hashes. The test forces the same input tokens at each position. It cannot predict whether different cache histories will generate the same text. No HumanEval run or production speculative decoding test is implied.

At 8,192 MiB placement, we independently recorded the three review prompts twice on main and once per archive. **All four recording files had the same SHA-256**. Each comparison agreed on all 6,704,640 logits across 27 positions. This offload check exercises the single-row path only. We did not widen the expert remap limit to accommodate a larger verification batch.

### An ordinary append at 8K

At 27,648 MiB placement all 256 experts per layer fit. Main ran first in one block and second in the other. Each process completed three measured pairs after warm-up. Every follow-up reused 6,160 of the 6,168 initial tokens. The [per-process table](rtx4080-478-bench.csv) contains means. TTFT below is the median of six individual measurements per build from the [engine logs](rtx4080-478-perf.txt).

| Build | States | First TTFT | Follow-up TTFT | Mean follow-up tok/s | Engine peak MiB |
|---|---:|---:|---:|---:|---:|
| Main | 1 | 408.5 ms | 48.5 ms | 113.15 | 20,971.5 |
| Checkpoint archive | 4 | 408.0 ms | 47.0 ms | 121.69 | 21,171.5 |

The latest state already served every append. Three extra states cost 200 MiB without increasing reuse. The very first measured cold request on main took 1,542 ms. The other eleven cold requests took 407–411 ms. With two processes per build and different observed GPU clocks, these runs give little evidence that deeper history speeds up ordinary decode. The engine reported a graph bypass for PLE without UVA.

### Host expert staging at 32K

**The prefill archive usually delivered the first token sooner. On the 4080 one slow opening request outweighed those gains.** The A100 repeated the smaller gain in both orders. These results use the public llm-serving-bench v3.3 long suite. Each measured pair prefills 29,380 uncached tokens and then follows up with 29,376 cached and 72 newly processed tokens. Each answer has 48 output tokens. These are separate from the Django 32K cached + 8K experiments with 4,096 output tokens and DFlash2.

For both GPUs we targeted 8,192 MiB placement with a 4,096-token chunk. The 4080 fitted 60 expert slots per layer and the A100 fitted 62. The first three columns of measurements below are medians across measured pairs. The follow-up decode figure is the mean of each process’s reported rate, with two pairs per process. The prefill experiment changes scheduling only. Any decode differences are observations from short replies.

| GPU and build | Pairs | Prefill tok/s | First TTFT | Follow-up TTFT | Follow-up tok/s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| RTX 4080 main | 8 | 5,282.7 | 5,561.5 ms | 222.5 ms | 83.32 | 8,811.5 |
| RTX 4080 prefill | 8 | 5,675.7 | 5,176.5 ms | 224 ms | 82.07 | 8,811.5 |
| A100 PCIe main | 16 | 4,869.6 | 6,033.5 ms | 234 ms | 87.15 | 7,870.5 |
| A100 PCIe prefill | 16 | 4,954.5 | 5,930 ms | 237 ms | 89.29 | 7,884.5 |

The 4080 peak exceeded 8 GiB. This experiment cannot establish fit on a physical 8 GiB GPU. The A100 is an independent Linux test, with different hardware, compiler and driver. Compare each candidate with main on the same machine.

| Series | Main elapsed | Prefill elapsed | Change | Blocks faster |
|---|---:|---:|---:|---:|
| RTX 4080, all requests | 55.115 s | 58.650 s | +6.41% | 3/4 |
| A100, first four blocks | 58.307 s | 57.390 s | −1.57% | 4/4 |
| A100, reversed orders | 58.551 s | 57.175 s | −2.35% | 4/4 |
| A100, all requests | 116.858 s | 114.565 s | −1.96% | 8/8 |

Each block compares one process per build, omitting only the two built-in warm-ups. Elapsed time sums the engine’s `total` across both requests in each measured pair. The [4080 logs](rtx4080-478-perf.txt) show 11.751 seconds to the first token on the first measured prefill-archive request. Its seven remaining cold requests took 5.158–5.195 seconds. All eight main requests took 5.543–5.577 seconds. Counting only the second pair in every process gives a 5.56% saving, while the first pairs cost 18.50% more. We kept both in the primary estimate. These measurements cannot isolate the cause of the opening delay.

The [A100 rows](a100-478-bench.csv) and [engine lines](a100-478-perf.txt) use the same two-pair rule. The first-pair and second-pair savings were 1.67% and 2.25%. The [4080 rows](rtx4080-478-bench.csv) also retain all completed processes. One 8K attempt and three 32K attempts on Windows were interrupted by the host guard. Each was repeated at the same position. No partial attempt supplied timings. The [check record](rtx4080-478-checks.json) reports the free memory at each stop.

## Failure cleanup and review follow-up

In a disposable copy of #478 main we applied only the [failure-injection test](../../../../scripts/seppia_seal_failure_428.patch). Forcing a sealed tail-page copy to throw left one occupied checkpoint slot where the test expected zero. Both [the standalone fix](https://github.com/harryzhou2000/seppia/commit/f641dbb8a60263f2ec09642773a4ec96b5a048ce) and the full checkpoint archive passed `engine_loop` 30 consecutive times. This is a controlled exception-path test. It does not measure how often a device copy fails in production.

The fix [discards the failed checkpoint](https://github.com/harryzhou2000/seppia/blob/008a0335d518ca02a2860d0c109a23dea151e794/src/engine/kv_pool.cpp#L1402-L1413) using the appropriate ownership rules for sealed tails and radix nodes. The old `PendingSlot` type is gone. The archive makes upstream’s [`AdmitSlotGuard`](https://github.com/harryzhou2000/seppia/blob/008a0335d518ca02a2860d0c109a23dea151e794/src/engine/loop.h#L195-L217) noncopyable and nonmovable. Its destructor already catches errors from releasing the KV slot.

The prefill branch drops the unrelated engine-loop edit. It [checks the distinct stream and both events](https://github.com/harryzhou2000/seppia/blob/8f3a3a8ea5b1b9362cdbdd1acb1ec72049915b34/src/nn/moe.cpp#L424-L426) before using the transfer path for at least 512 rows. It [sizes one staging bank](https://github.com/harryzhou2000/seppia/blob/8f3a3a8ea5b1b9362cdbdd1acb1ec72049915b34/src/nn/moe.cpp#L107-L122) when a second batch cannot be needed. Both branches passed the style and performance linters. See the [file-by-file review](audit-428.md).

### Linux CPU checks

Main and both archives each passed the 77-test CPU suite twice and the 39-test multithreaded suite five times on Linux. These included the upstream elastic VMM tests. The [public CPU replay](cpu-428.json) reproduced the earlier output byte for byte. The #478 mock serving client passed 12/12 cases. These are contributor-run checks. No upstream CI job evaluated these fork-only commits.

### GPU memory and compiler checks

On the A100 PCIe we used `profile_mem.py` to launch two independent 8K benchmark processes per build and placement. The table gives the largest increase in total device memory reported by the profiler. It includes allocations outside the placement estimate.

| Weight placement | Main | Prefill archive | Four checkpoints |
|---|---:|---:|---:|
| 8,192 MiB | 7,515.6 MiB | 7,549.6 MiB | 7,715.6 MiB |
| 27,648 MiB | 19,893.6 MiB | 19,893.6 MiB | 20,093.6 MiB |

All 12 benchmark processes exited normally. The [profile records](a100-478-kv.json) showed zero residual device memory, orphan processes or OOM kills. These checks cover process exit. A long-lived server can still accumulate memory while running.

**The strict register spill result depends on the build.** Linux CUDA 13.4 on SM80 reported 29 hot spills in 18,072 entries on each of the three builds. Native Windows CUDA 13.5 on SM89 reported two, in the 2,304 and 5,120 variants of `pass1_plane012_b1_kernel`. The Windows scan used 114 CUDA objects from the checkpoint build. We extracted the 114 device images from each linked Windows executable and verified that the three sets of SHA-256 hashes were identical. These compiler failures are separate from the numerical test verdict.

The six [focused Windows tests](reproduce-428.md#elastic-kv-retention-through-478) passed on every build. The prefill archive also passed `test_nn_moe_prefill` on the 4080. The new Windows tests used no HTTP listeners. HTTP validation ran on Linux.

The [Linux SM89 records](integration-478.json) show zero hot spills, zero newly unreachable kernels and zero stale allowlist entries with CUDA 13.4 for each build. We ran the resulting quantization matrix and Qwen4 MTP batch tests in Ubuntu under WSL2 on the same 4080, plus the archive’s prefill test. All seven passed, including the FP8 split-K invariance check. The Windows and Linux compiler results use different toolchains, so neither identifies a single cause for the discrepancy.

The optional two-process WSL2 memory check on main at 27,648 MiB stopped after loading when a competing job started. The guard recorded 4,620 MiB of free Windows commit at interruption. We have no complete WSL2 memory profile at this pin. The Windows timing runs and the native Linux A100 profiles above completed separately.
