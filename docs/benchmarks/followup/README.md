# Qwen4 IQ4 correctness and low-memory performance

[HumanEval results](scores.md) · [All pairs](pairs.csv) · [Quantized paths and online reports](paths.md) · [Reproduction](reproduce.md) · [Original 32 GiB campaign](../coding/README.md)

## 16 GiB placement on a 32 GiB RTX 4080

All 11 profiles completed the [performance matrix](performance.md) on December 12–13 with one active request, host PLE, 8-bit target KV and the original 536,576-token capacity. The 165 primary measurements include 99 HumanEval timings and 66 Django requests. All 55 positive-depth requests reused the intended prefix within 22 template tokens. The maximum sampled board use across accepted runs was 15,369 MiB. This is a software placement experiment under WDDM. No hard partition was available, and sampled memory cannot rule out short spikes or shared-memory paging.

![Decode rates at 64K](budget-64.svg)

![Decode rates at 512K](budget-512.svg)

**For sustained generation, choose qwen4_fast DFlash2.** At 512K plus 8K it retained 59% of its full-memory speed, reaching 192.4 tok/s after a 4.14 s first delta. Seppia DFlash2 started in 2.58 s and reached 170.5 tok/s. Seppia plain had the shortest TTFT at 2.43 s. The time to first generated delta includes reasoning. These are performance windows, not completed solutions.

Strata reached 41–44 tok/s at 512K with the chosen neutral cache ranking. Its conservative placements left about 2.7 GiB unused. llama.cpp plain and MTP reached 40.8 and 43.3 tok/s respectively, ahead of DFlash2 at 25.7. The different CPU layer counts and draft costs preclude attributing that gap to the drafting algorithm alone. No weight or cache precision was reduced to fit the budget.

The [run ledger](attempts.csv) includes startup failures, probes and the discarded 16,460 MiB Seppia run. [Request data](budget.csv) includes 27 extra HumanEval warmup timings from three separate llama.cpp 512K runs. Those repeats are excluded from the summary. See the [memory controls](reproduce.md#memory-controls) for placement, diagnostics and timing limitations.

### Who primes 512K fastest?

Seppia was fastest among the [verified cold primes](cold.csv), with 524,310 prompt tokens, zero reused tokens and one output token. Seconds include the HTTP request on a resident server. Each row uses plain decoding.

| Engine | 16 GiB budget | 32 GiB board |
|---|---:|---:|
| Seppia | 140.77 s, repeat 141.02 s | 51.02 s |
| Strata | 300.07 s | 93.80 s |
| qwen4_fast | unavailable | 116.37 s |
| llama.cpp | 849.21 s | 145.37 s |

The main sweep's 90.35 s qwen4_fast and 113.26 s Strata 16 GiB primes followed 256K requests and could reuse existing work. Strata logged 262,144 reused tokens. Four subsequent qwen4_fast cold starts failed with CUDA `resource already mapped` at the [host expert allocation](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu#L1247). Its earlier runs used hybrid CPU and GPU experts successfully. Host commit headroom varied, and the exact cause remains unverified. The extra cold tests are separate from the main run ledger.

### Was PCIe the bottleneck?

One late trace on the 16 GiB llama.cpp MTP 512K case showed two different regimes on PCIe 4.0 ×16. In 77 late-prime samples the median board receive rate was 19,306 MB/s, transmit was 2,273 MB/s and GPU utilization was 65%. During 91 decode samples these fell to 504 MB/s, 152 MB/s and 34%. Server CPU time per wall second rose from 3.16 to 11.72 logical cores. The prefill shows substantial transfer pressure. Decode points toward CPU expert work and synchronization. Neither observation proves a unique bottleneck. Board counters are sampled across processes and do not distinguish activation, expert and other transfers. [Trace](pcie.csv)

## HumanEval-164

On 12 December 2026 we collected one greedy attempt per task per supported Windows profile, 1,804 in total, on the 32 GiB RTX 4080. All requests used fresh prompts with thinking off. Scores below are original HumanEval tests passed out of 164. The [task data](humaneval.csv) include output and program hashes. No generated code is published.

| Engine | Plain | MTP-3 | DFlash2-7 |
|---|---:|---:|---:|
| qwen4_fast | 152 | unavailable | 152 |
| Seppia | 149 | 149 | 148 |
| Strata | 151 | 153 | 153 |
| llama.cpp | 152 | 150 | 150 |

All 11 profiles passed the same 142 tasks and failed the same nine. The other 13 tasks determined the ranking. A single task moves pass@1 by 0.61 percentage points. Strata recorded the highest observed score, but the differences are too small to establish a general quality advantage.

Greedy decoding here is **nearly deterministic**. There was no repeated accuracy run. Concurrency one still allows different internal verification batch sizes. Relative to plain, qwen4_fast DFlash2 changed five answers and zero verdicts. Seppia MTP changed 47 answers, gained two passes and lost two. Both Strata speculative profiles gained tasks 75 and 83. llama.cpp DFlash2 gained two and lost four. A raw change includes formatting. Each comparison combines the engine's kernels, rounding, packing and verification behavior.

The closest published RTX 3090 IQ4 runs scored 151 for both qwen4_fast and Strata. Local DFlash2 gained four and lost three tasks for qwen4_fast, and gained three and lost one for Strata. See the [published task data](online.csv) and [protocol differences](paths.md#external-results).
