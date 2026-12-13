# How verification width affects Seppia on the 4080

[Paired Django measurements](seppia-decode.csv) · [Full HumanEval results](seppia-decode-he.csv) · [Timing by width](seppia-widths.csv) · [Nsight Systems rounds](seppia-verify.csv) · [CUDA calls](seppia-decode-runtime.csv)

**Keep Seppia BF16 dense, FP8 KV and the INT8 DFlash2 draft as the reference.** Pricing speculative prefixes by their measured cost brought the BF16 draft from 325.6–328.4 to 338.1 tok/s. It lost one HumanEval pass. The same policy with an INT8 draft gained one pass and lost 4–5 tok/s. The two changes concern the same problem, HumanEval/132. A one-task difference in a single greedy run gives little evidence of a general accuracy improvement.

## Paired 32K + 8K Django results

The machine has one 32 GiB RTX 4080 used for inference. All cases used the same IQ4_XS target with Q4_K down projections, CPU n-gram table, BF16 dense, FP8 KV, greedy decoding and seven draft slots. Only the draft format and selection policy vary. One warmup per fresh server, context capacity 536,576, thinking enabled for Django. Every measured request reused 32,790 of 40,995 tokens and generated 4,096. HTTP TTFT ends at the first nonempty delta. Output speed counts 4,095 tokens after that delta. The prime is separate.

| Build and draft | TTFT A / B (ms) | Decode A / B (tok/s) | Tokens/round | HumanEval |
|---|---:|---:|---:|---:|
| Release INT4 | 771 / 746 | 334.2 / 334.2 | 3.10 | 152/164 |
| Release INT8 | 767 / 768 | 338.9 / 337.1 | 3.20 | 154/164 |
| Release BF16 | 768 / 741 | 324.4 / 327.7 | 3.27 | 155/164 |
| Local stock INT8 | 764 / 769 | 339.3 / 339.8 | 3.20 | 154/164 |
| Local curve INT8 | 763 / 761 | 335.1 / 335.1 | 3.27 | 155/164 |
| Local curve BF16 | 761 / 765 | 338.1 / 338.1 | 3.47 | 154/164 |
| Local stock BF16 | 765 / 739 | 328.4 / 325.6 | 3.27 | 155/164 |

Within each group we ran top to bottom and then reversed the order. The local stock and curve builds use CUDA 13.5 and the same pinned source. The release uses CUDA 12.8. Each pair repeated its own text hash. Local stock matched the corresponding release for Django and reproduced all 164 [archived release answers](../followup/precision.csv) at each draft precision. Both curve outputs differed from their stock runs. Reported throughput includes the effects of changed continuations.

The same [HumanEval protocol](../followup/README.md) applies to all five new runs. We used one nearly deterministic greedy completion for each of 164 tasks, no thinking, 8,192 context, no prompt reuse and a 512-token cap. We checked all prompt and answer hashes, then looked up the hash of the complete test program. The digest-pinned offline Docker grader ran its five controls and the unseen programs. The repository contains hashes, counters and verdicts only.

| Case | Reference draft | Identical answers | Newly passed | Newly failed | Median TTFT (ms) | Median task tok/s |
|---|---|---:|---|---|---:|---:|
| Release INT4 | INT8 | 121 | 83, 130 | 8, 75, 89, 118 | 68.1 | 687.1 |
| Stock INT8 | INT8 | 164 | — | — | 69.2 | 688.9 |
| Curve INT8 | INT8 | 146 | 132 | — | 70.1 | 687.7 |
| Stock BF16 | BF16 | 164 | — | — | 69.6 | 659.4 |
| Curve BF16 | BF16 | 149 | — | 132 | 70.5 | 659.8 |

## How the selector behaves at longer contexts

The [30-request sweep](seppia-curve-matrix.csv) compares fresh local stock and curve servers with INT8 drafts. Each ran the same nine short HumanEval timing requests and six Django requests in increasing context order. Each depth here has one observation per build. The 32K outputs matched the corresponding A/B hashes. Every cached follow-up reused the full requested prefix plus 22 tokens, leaving 8,205 fresh. At 512K both servers reused 524,310 tokens and generated 4,053 before the context limit. The primes took 51.76 and 51.84 seconds respectively.

| Prefix | Stock TTFT (ms) | Curve TTFT (ms) | Stock tok/s | Curve tok/s | Stock → curve tokens/round |
|---|---:|---:|---:|---:|---:|
| None | 733 | 717 | 307.0 | 460.0 | 2.83 → 4.82 |
| 32K | 772 | 764 | 340.6 | 335.2 | 3.20 → 3.27 |
| 64K | 800 | 792 | 306.0 | 324.6 | 2.88 → 3.19 |
| 128K | 796 | 815 | 302.6 | 286.0 | 2.90 → 2.82 |
| 256K | 891 | 900 | 323.6 | 322.1 | 3.24 → 3.33 |
| 512K | 1,057 | 1,046 | 292.0 | 281.8 | 3.09 → 3.05 |

**The 460 tok/s outlier was unusually repetitive.** Replaying the [uncached comparison](seppia-uncached.csv) reproduced both output hashes and rates of 307 and 466 tok/s. Taking every overlapping 512-character substring of the reasoning and content stream, 99.75% of stock windows were distinct versus 48.00% with the curve. The most frequent 512-character sequence occurred six times with the curve. Repeated text is easier to speculate. This point is weak evidence for a speedup on new code.

The selector gained 6% at 64K and regressed at 32K, 128K, 256K and 512K. TTFT is similar because the changed selector runs after the first target selection. On the nine short timing requests stock and curve recorded median TTFT of 66.8 and 71.2 ms, with aggregate output rates of 615.4 and 621.9 tok/s. None of the long Django replies were executed or scored for correctness.

## The measured cost curve

Width counts the anchor plus the speculative prefix. The [upstream greedy selector](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/common/dflash2_kernels.cu#L1729-L1741) values each additional draft at 9.5% of the one-draft cost. A linear model misses the dispatch change between three and four verifier rows.

| Width | INT8 rounds | INT8 median round (ms) | BF16 rounds | BF16 median round (ms) |
|---:|---:|---:|---:|---:|
| 1 | 31 | 7.15 | 33 | 7.57 |
| 2 | 62 | 8.25 | 57 | 8.61 |
| 3 | 306 | 8.98 | 261 | 9.47 |
| 4 | 316 | 8.99 | 292 | 9.43 |
| 5 | 190 | 9.52 | 208 | 10.01 |
| 6 | 136 | 9.89 | 130 | 10.46 |
| 7 | 61 | 10.28 | 83 | 10.77 |
| 8 | 177 | 10.93 | 187 | 11.45 |

The timing build timestamps two existing CPU synchronization boundaries. The first interval includes the previous round's emission, rollback and draft work until the proposal download completes. The second ends when the CPU has the verifier result. Records are buffered until generation ends. Counts include the first occurrence of each width, medians exclude it to reduce graph capture bias. Each run advances 4,095 tokens across 1,279 or 1,251 rounds after its initial token. These controls reproduced the corresponding stock output. Different widths see different confidence and expert reuse, so their acceptance rates cannot tell us the counterfactual gain from widening a specific prefix.

In the earlier 128-token `s2` Systems capture, 49 rounds issued 147 CUDA graph launches and 98 host stream synchronizations. The latter accumulated 369 ms of CPU waiting that overlaps GPU work. Six graph instantiations used 17.4 ms. We identified each verifier from the first kernel after `selector_walk_kernel` through `argmax_fast_kernel` and read the row count from the GQA grid. Excluding the first occurrence of each width, median GPU spans were 8.143 ms for three rows and 8.002 ms for four. The kernels named `gemv_*dp4a*` fell from 4.318 to 0.061 ms while `gemv_*mma*` grew from 0.141 to 4.034 ms. Routed up/down kernels grew from 2.368 to 2.467 ms. These are sums within each category, then medians across rounds. They explain why a fourth row can cost so little.

The [experimental selector](../../../scripts/build_seppia_decode.py) uses the INT8 round costs above for both draft types, pooling widths three and four at 8.99 ms. It scores all seven prefixes by expected tokens per unit time, including the anchor-only alternative. It retains the original probabilities and actually generates every candidate before it can be selected. Only adaptive, greedy seven-slot selection changes. Fixed and sampled paths retain their original behavior. Seppia continues to verify one chain. qwen4_fast can spread its seven nodes over multiple branches. A choice of prefix length alone did not reproduce its roughly four tokens per round.

The selector passed the 37 upstream CPU tests, the CUDA DFlash2 test including the added width checks, and strict performance lint. The three selector instantiations used 62, 60 and 60 registers with zero stack or local bytes and no local load/store instructions. Both graphs stayed enabled. Logs showed low host pinning capacity and disabled optional host KV parking. L2 hints were unavailable on these runtime versions. These results cover one card and a single Django trajectory per setting.

## Reproduction

Use the [Windows setup and local benchmark inputs](tuned-reproduction.md) in a VS 2022 x64 developer shell with Ninja and CUDA 13.5 available. Use the pinned release and grading image from the [precision study](../followup/precision.md). The controls script prepares a disposable source directory. Its `--ple-only` option also restores the pinned sources after earlier snapshot experiments. The decode builder checks the archive and its edited files and restores those files after each build. Keep GPU 0 exclusive while measuring. Use a fresh local benchmark directory to collect new timings. Existing completed cases are reused on resume.

```powershell
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
$py = '.venv/Scripts/python.exe'
& $py -X utf8 scripts/build_seppia_controls.py --ple-only
& $py -X utf8 scripts/build_seppia_decode.py stock clock
& $py -X utf8 scripts/seppia_decode.py --tag a release-int4 release-int8 release-bf16
& $py -X utf8 scripts/seppia_decode.py --tag b release-bf16 release-int8 release-int4
& $py -X utf8 scripts/seppia_decode.py --tag trace clock-int8 clock-bf16
& $py -X utf8 scripts/build_seppia_decode.py --test curve
& $py -X utf8 scripts/seppia_decode.py --tag a stock-int8 curve-int8 curve-bf16 stock-bf16
& $py -X utf8 scripts/seppia_decode.py --tag b stock-bf16 curve-bf16 curve-int8 stock-int8
& $py -X utf8 scripts/seppia_decode.py --accuracy release-int4 curve-bf16 curve-int8 stock-int8 stock-bf16
& $py -X utf8 scripts/seppia_decode.py --matrix stock-int8 curve-int8
& $py -X utf8 scripts/seppia_decode.py --inspect-zero curve-int8 stock-int8
& $py -X utf8 scripts/seppia_decode.py --inspect-cached 256-5-0-2048-1 stock-int8 curve-int8 256-5-0-2048-1-fp8 256-5-0-2048-1-3-fp8 stock-bf16 curve-bf16
& $py -X utf8 scripts/seppia_widths.py
& $py -I -S scripts/verify_experiments.py
```

The widths export reads the original [s2 capture](profile32.md) in `.runtime/profile32/s2.sqlite`. The last command works offline on the tracked CSVs, including the [projection trials](projection-trials.md).
