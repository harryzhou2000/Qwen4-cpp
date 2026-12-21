# Seppia on the RTX 4080 after #470

21 December 2026 · [Follow-up on #478](after-478.md) · [Reproduction](reproduce-428.md#sm89-precision-checks-through-470) · [Earlier 35B results](after-457.md) · [Public replay results](README.md#results-by-workload) · [Structural review](audit-428.md)

**At 5,120 MiB placement, the prefill archive improved median cold TTFT by 7.3% but took 6.75% longer overall.** The [opening requests](#low-expert-residency-on-the-4080) explain the difference. The [three-review numerical check](#full-model-numerical-checks) passed on the 4080 for both archives and main. We traced a change in the reference answer to [one FP8 matrix shape](#why-the-bf16-setting-still-exercised-fp8).

The maintainer closed [#223](https://github.com/sfumato-ai/seppia/pull/223#issuecomment-7871493673) and [#275](https://github.com/sfumato-ai/seppia/pull/275#issuecomment-7872740364) as superseded. We left both original branches intact. Each archive now includes upstream [#469](https://github.com/sfumato-ai/seppia/pull/469) and [#470](https://github.com/sfumato-ai/seppia/pull/470). The latter changes FP8 matrix multiplication on SM89, the architecture of our modified 32 GiB RTX 4080. It also changes the solo logprob check for the serving validator.

| Revision | Scope |
|---|---|
| [Main `dc0c076`](https://github.com/sfumato-ai/seppia/commit/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973) | Reference for the checks on this page |
| [Prefill `84c196f`](https://github.com/harryzhou2000/seppia/commit/84c196ffda062fb618eca815214bf5cecb222036) | Stage the next expert batch during projection, with stream, event and sizing checks |
| [Checkpoints `a907916`](https://github.com/harryzhou2000/seppia/commit/a9079161789ed744752b1fe3436c38a7d9214239) | Allow bounded state history independently of request count, with SealKV cleanup |
| [Rollback `9bf1347`](https://github.com/harryzhou2000/seppia/commit/9bf1347a6d93702f8bfc42b2fc266658875a0dd4) | Isolate failed checkpoint creation from the history option |

## Full-model numerical checks

At the 27,648 MiB placement target the three builds produced identical validator JSON within each suite. The runs used the canonical Unsloth UD-IQ4_XS shards, 16,384-token context, 2,048-token prefill chunks, `dense=bf16,kv=fp8`, no drafter and one request slot. We recorded a fresh greedy reference on main, then teacher-forced the same tokens through each executable. The [results](rtx4080-470-checks.json) include the shard and prompt digests, per-case measurements and hashes of the original reports.

| Prompt set | Sequential M1 | Eight-row M8 | Wide R20 | R20 mean KL | R20 max KL | Gate |
|---|---:|---:|---:|---:|---:|---|
| Three code reviews | 27/27 | 24/24 | 96/96 | 0.00214 | 0.01573 | Pass |
| Sixteen public prompts | 144/144 | 127/128 | 508/512 | 0.00136 | 0.02504 | Pass |

The fractions count matching top tokens. The gate requires at least 99% agreement, mean KL at most 0.02 and maximum KL at most 0.15 for **each shape**. The 16-prompt gate allowed four R20 differences. None of these checks scores programming correctness or verifies a live return to a branch. We did not rerun HumanEval.

The three-review R20 result improved from [92/96 on #457](after-457.md#teacher-forced-checks-at-a-27648-mib-placement-target) to **96/96 on #470** for main and both archives. Each revision used its own reference. Its greedy history can change across revisions, so this result alone cannot distinguish a change in verification from a change in the reference.

### Independent single-row recordings with offload

At 8,192 MiB placement we recorded the same three prompts from scratch twice on main, once on prefill and once with four checkpoints. **All four recording files had the same SHA-256 digest.** All 6,704,640 logits over 27 positions agreed exactly in each comparison. The three-review wide-shape gate above ran at 27,648 MiB. This offload check covers the single-row path only.

## An SM89 precision change verified in isolation

[The new upstream test](https://github.com/sfumato-ai/seppia/blob/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973/tests/l0/kernels_quant_matrix.cpp#L1427-L1494) multiplies FP8 inputs with a fixed first row. With N = 272 and K = 8,192 it compares that row’s output at M = 64 against M = 80, 96, 112, 128, 144, 160, 192 and 256. Large positive and negative terms make the result sensitive to the order of partial sums. On SM89 every output in that row must match bit for bit.

We linked the same test object against #467 and then replaced only the BLAS object with [#470’s implementation](https://github.com/sfumato-ai/seppia/blob/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973/src/kernels/blas/blas.cpp). We ran three interleaved pairs, switching the order for the middle pair. All six runs used Linux CUDA 13.4 SM89 binaries under WSL2 with driver 610.88.

| Library combination | Observed result |
|---|---|
| #467 with the new fixture | 3/3 failed at M = 128. In each attempt 266 of 272 first-row outputs differed from M = 64. |
| #467 with the new fixture and #470 BLAS | 3/3 passed all tested sizes and the complete quantization matrix test. |

The [run records](sm89-fp8-470.json) include the input hashes, linked libraries and result markers. On Ada the new BLAS code first requests an FP8 algorithm without a split-K reduction or workspace. It can still fall back when the heuristic finds no match. We then tested whether this shape sensitivity affected the 35B model with the BF16 dense setting.

### The same 35B model with only BLAS changed

The synthetic fixture above raised a separate question. Could an FP8 change affect this model with `dense=bf16`? We relinked the **same #470 checkpoint executable** twice. Both used the same 39 other Seppia static libraries and the same four-state setting. For the first link, only `src/kernels/blas/blas.cpp` came from [the preceding commit](https://github.com/sfumato-ai/seppia/commit/cf962b937fc8726d17662503078ddfbe3f9b09da). For the second, we used #470’s file. Both runs used the native Windows CUDA 13.5 build and identical 35B weights.

| BLAS in validator | Recording used for teacher forcing | M1 | M8 | R20 | Maximum M1 KL | Overall |
|---|---|---:|---:|---:|---:|---|
| Previous | Previous | 27/27 | 24/24 | 92/96 | 0 | Fail R20 |
| #470 | #470 | 27/27 | 24/24 | 96/96 | 0 | Pass |
| Previous | #470 | 26/27 | 24/24 | 96/96 | 0.45022 | Fail M1 |
| #470 | Previous | 26/27 | 24/24 | 96/96 | 0.78044 | Fail M1 |

The previous BLAS reproduced the **entire #457 reference file and validation report byte for byte**. The new BLAS reproduced both #470 files. For the two cross-checks, [the validator](https://github.com/sfumato-ai/seppia/blob/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973/src/cli/validate.cpp#L429-L469) feeds the recorded continuation tokens to each executable. M1 includes the prompt’s last position. M8 and R20 compare steps that follow it.

**The first disagreement occurred at prefill.** We compared the initial logits for each identical prompt before allowing the two continuations to diverge. The 46-token prompt matched exactly. On the 1,481-token prompt, the most likely token changed, with a 0.375 gap between first and second place on both builds. All eight decoded tokens differed between the two free-running recordings. On the 2,977-token prompt the logits changed, but all eight recorded tokens still matched.

This control shows that the BLAS change alone was sufficient to reproduce the different scores here. The reference itself changed, and either validator reached 96/96 when compared to the other reference. That rules out reading the improvement as a general claim about the verifier. The [recordings’ hashes, shape results and first-position comparisons](sm89-model-470.json) contain no model output or token IDs.

#### Why the BF16 setting still exercised FP8

Seppia can read Q8_0 GGUF projections and [convert them for an FP8 prefill multiplication](https://github.com/sfumato-ai/seppia/blob/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973/src/nn/linear.cpp#L70-L119). It [chooses the path by weight format and shape](https://github.com/sfumato-ai/seppia/blob/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973/src/nn/linear.cpp#L705-L724) and [calls cuBLASLt with FP8 inputs](https://github.com/sfumato-ai/seppia/blob/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973/src/nn/linear.cpp#L609-L635). A BF16 dense setting alone cannot tell us what arithmetic the prefill used.

We logged the selected cuBLASLt configurations for 21 distinct FP8 matrix shapes in each validation run. Both instrumented builds reproduced the complete JSON of their respective uninstrumented builds against the same #470 reference. Three configurations differed in the fields logged.

| Padded rows M | Output width N | Input width K | Previous split count | #470 split count |
|---:|---:|---:|---:|---:|
| 1,488 | 272 | 8,192 | 2 | 1 |
| 944 | 272 | 8,192 | 3 | 1 |
| 944 | 512 | 2,048 | 2 | 1 |

The 1,481-token prompt rounds up to 1,488 rows. The 2,977-token prompt uses a 2,048-token chunk followed by 929 rows padded to 944. In the two GGUF shards, the 40 attention and 40 feed-forward hyper-connection `down_inject` matrices in the main model are [Q8_0](https://github.com/sfumato-ai/seppia/blob/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973/src/core/gguf.cpp#L176). Their [8,192 inputs and 260 outputs](https://github.com/sfumato-ai/seppia/blob/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973/src/models/qwen4/load.cpp#L2406-L2426) match the first two shapes after [padding to 272 columns](https://github.com/sfumato-ai/seppia/blob/dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973/src/nn/linear.cpp#L261). Several projections share the third shape. The log records algorithm selections on cache misses, so it cannot count executions or identify an individual layer.

**One shape controlled the 1,481-token result.** In two more recordings we toggled the new heuristic only at `(1488, 272, 8192)` or everywhere except that shape. When only that shape used #470, the second case reproduced #470’s tokens and all nine logit rows exactly. The other cases reproduced the previous implementation. With the inverse switch the results reversed. These are [diagnostic builds](reproduce-428.md#35b-blas-control-on-the-rtx-4080) and were excluded from all performance results.

## What remains after upstream checkpoint support

The [CPU failure injection](../../../../scripts/seppia_seal_failure_428.patch) interrupts a sealed-tail page copy. With that test alone, main still counted one checkpoint as occupied after the exception. The isolated rollback and full history archive each passed 30 consecutive `engine_loop` runs. The experiment checks cleanup after a forced failure. It does not estimate how often such failures occur.

Without the injection, all three Linux builds passed the 77 CPU tests twice and the 39 multithreaded tests five times. The [public CPU replay](cpu-428.json) matched the original output byte for byte. Both archive diffs retained the stable patch IDs from #457. Style, changed-file style and performance lint passed. These are contributor-run checks. The closed PRs have no upstream CI verdict on the archive commits.

## Windows build and GPU checks

The native Release builds used CUDA 13.5 for SM89. Each passed the same five focused CPU tests for the engine loop, options, memory plan, KV pool and Qwen4. The prefill archive also passed `nn_moe_prefill` on the 4080.

**The strict Windows spill check failed.** All three executables contained the same 114 CUDA images when compared by SHA-256 including multiplicities. The scan of the matching CUDA objects reported two hot spills in 18,072 entries, with zero cold spills. Both are instantiations of `pass1_plane012_b1_kernel` in the pruned output head with widths 2,304 and 5,120. These are the same widths that [failed the preceding Windows scan](after-457.md#build-and-profiler-checks). An identical set of CUDA images does not imply identical execution order.

## Linux builds and WSL2 on the RTX 4080

All three Linux CUDA 13.4 SM89 builds passed the strict spill scan and kernel reachability check. In Ubuntu 24.04.2 under WSL2 on the same 4080, all three passed the full `qwen4_mtp_batch` fixture with clean `VramScope` and the full `kernels_quant_matrix` suite with the FP8 check. The prefill build also passed `nn_moe_prefill`. The [seven GPU logs and Linux build receipts](integration-470.json) include binary and source hashes. These targeted GPU fixtures use much less memory than the 35B model.

We also started `profile_mem.py` under WSL2 at 27,648 MiB. The host guard stopped the first profile when a competing job started and free commit fell to 6,875 MiB. It produced no two-process result. Across the native tests, the guard stopped 15 attempts. Those counts include interruptions during model loading. See [the stop records](rtx4080-470-checks.json) and the [separate Linux memory checks on the A100](a100-470.md#process-memory).

### Follow-up at #477

Upstream [#473](https://github.com/sfumato-ai/seppia/pull/473) changed sliced vision and [#477](https://github.com/sfumato-ai/seppia/pull/477) changed tool parsing. Both archive diffs retained the prior stable patch IDs. The [#477 checks](integration-477.json) show all three CPU suites passing twice, the multithreaded tests passing five times, clean Linux SM89 spill and reachability scans, and all seven WSL2 GPU fixtures passing on the 4080. The injected-copy failure still reproduced on stock, and both fixes again passed 30 consecutive engine-loop tests. The timings below use #470. The next [KV retention change](after-478.md) has its own comparison.

## Ordinary 8K append on the 4080

With 27,648 MiB available for placement, all 256 experts per layer were resident. We compared one and four recurrent states with one active request. We ran main then checkpoints and reversed the order in the second block. Each process measured three pairs after warm-up. The first prompt contained 6,168 tokens. Every follow-up reused 6,160. See the [process measurements](rtx4080-470-bench.csv) and [engine performance lines](rtx4080-470-perf.txt).

| Build | States | Median first TTFT | Median follow-up TTFT | Mean follow-up decode tok/s | Peak reported MiB |
|---|---:|---:|---:|---:|---:|
| Main | 1 | 409.5 ms | 51 ms | 111.87 | 20,971.5 |
| Checkpoints | 4 | 409.0 ms | 48 ms | 121.12 | 21,171.5 |

The first main request took 1,283 ms. All other measured cold requests across both builds took 408–411 ms. Keeping that opening request, the mean cold TTFT was 555 ms on main and 409 ms on the archive. These two blocks are too few to attribute a decode gain to the history setting. The additional states cost 200 MiB. A single append can reuse the latest state with either policy.

## Low expert residency on the 4080

**Double buffering reduced median cold TTFT by 7.3%, but the two blocks together took 6.75% longer.** The first measured cold requests were slow on both builds and the prefill archive had the larger outlier. We retained both. This small comparison does not establish an end-to-end speedup.

The 5,120 MiB placement setting left 16 of 256 expert slots on the device per layer. Each build reported a 5,911.5 MiB peak. The test used a modified 32 GiB board and cannot establish that this configuration fits a physical 5 GiB card. Each process measured two pairs after warm-up. Each pair starts with a cold 29,380-token prompt in a 32K window. The follow-up reused 29,376 tokens and processed 72 new tokens. Each generation was 48 tokens. We used 4,096-token prefill chunks.

| Measure | Main | Prefill archive |
|---|---:|---:|
| Median cold TTFT | 6.429 s | 5.963 s |
| Median cold prefill tok/s | 4,570 | 4,928 |
| Median follow-up TTFT | 344 ms | 345 ms |
| Mean follow-up decode tok/s | 55.47 | 54.93 |
| Total across the two blocks | 43.423 s | 46.353 s |
| First pair of each process, summed | 26.458 s | 30.268 s |
| Second pair of each process, summed | 16.965 s | 16.085 s |

The archive ran first in block one and took 14.65% longer than main. It ran second in block two and took 5.76% less time. The first measured request in block one took 20.272 s on the archive and 16.035 s on main. All six other cold requests took 5.95–6.44 s. With the first pair removed from **each** process, elapsed time fell 5.19%. This sensitivity check leaves just two pairs per arm. See the [process table](rtx4080-470-bench.csv) and [per-request logs](rtx4080-470-perf.txt).

We chose the smaller placement after three attempts at 6,144 MiB stopped under host memory pressure. The controller also aborted any native timing process that overlapped a detected compiler or Unreal commandlet. It kept all completed processes, including slow ones. The [run record](rtx4080-470-checks.json) separates interrupted attempts from measured results.

## Independent A100 comparison

The [A100 PCIe comparison](a100-470.md) measured 0.80% less total time for the prefill archive over eight paired 32K blocks. In the 8K append control both builds had the same median follow-up TTFT. During an [interrupted coding replay](a100-470.md#interrupted-coding-sessions) four states cut the median sum of TTFTs from 10.65 to 4.78 seconds. A [cold split control](a100-470.md#a-cold-prefill-split-can-reproduce-the-b-difference) reproduced a warm-versus-cold text difference on main without reading cached tokens. All twelve processes in the completed memory matrix passed after we repeated an initial timeout. All three SM80 builds failed the strict spill gate and exceeded the maximum R20 KL limit on the three code reviews. The A100 has a different architecture, driver and host. We report its results separately.
