# IQ4 decode on the same Django continuations

**Keep Seppia BF16 dense as the accuracy and first-token reference.** Its INT8 draft scored 154/164 and the [cost-aware selector](verification-cost.md) scored 155/164. For the fastest sustained decode here, qwen4_fast with hybrid scheduling and the [new attention kernel](attention.md) averaged **913 ms to first token and 445 tok/s**. It scored 152/164. The [reproduction guide](replay-reproduction.md) covers the live and diagnostic workers separately.

## How much of the decode gap comes from the text?

![Paired output tokens per second on two supplied token streams](crossed-replay.svg)

When the engines generated their own answers, qwen4_fast wide reached 399.0 tok/s and Seppia 339.9, a **17.4%** gap. With the continuation held fixed the full tree led by **9.0%** on the qwen4_fast answer and **8.6%** on the Seppia answer. Changing the generated text accounts for a substantial part of this comparison. These two continuations come from one prompt and cannot establish a general adjustment factor.

The [34 measurements](crossed-replay.csv) contain two natural captures and two trials per policy on each stream. Every cell below is a mean. Each pair of values follows the order **qwen4_fast text / Seppia text**.

| Verifier | Tokens/s | Tokens per round | ms per round |
|---|---:|---:|---:|
| Seppia, INT8 draft | 365.2 / 340.9 | 3.50 / 3.20 | 9.58 / 9.39 |
| Seppia, wide suffix lookup | 351.1 / 298.7 | 4.10 / 3.41 | 11.67 / 11.42 |
| Seppia, guarded lookup and cost curve | 370.0 / 324.7 | 4.19 / 3.55 | 11.33 / 10.94 |
| qwen4_fast, fixed linear | 358.6 / 328.4 | 3.59 / 3.29 | 10.02 / 10.02 |
| qwen4_fast, adaptive linear | 387.1 / 355.3 | 3.48 / 3.13 | 8.99 / 8.81 |
| qwen4_fast, adaptive tree | 395.7 / 362.6 | 3.61 / 3.24 | 9.11 / 8.93 |
| qwen4_fast, full tree | 398.2 / 370.2 | 3.97 / 3.66 | 9.96 / 9.89 |
| qwen4_fast, full tree and lookup | **445.5 / 391.0** | 4.67 / 3.99 | 10.49 / 10.19 |

* **Branching matters.** At eight target rows, the full tree gains 11–13% over a fixed linear proposal with almost the same round time. The linear control uses `--no-tree --df-conf 0`. Using only `--no-tree` enables the default 0.35 confidence cutoff. Shorter linear rounds recover much of the loss. The adaptive tree uses `--tree-stop-p 0.22` and verifies four, six or eight rows.
* **Lookup can pay for a slower round.** The [qwen4_fast scheduler](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu) indexes four-token sequences. With the tree enabled it can graft a match of six or more tokens onto the draft. It can bypass the tree for a match of at least 12, or six when its lookup window has already grown to at least 16. The target still verifies the candidate. There were 41 and 33 linear lookup rounds respectively. The maximum verifier width on this card is 64 at 536,576 capacity and 128 at 8,192. Hybrid results extend the original seven-draft-node comparison.
* **The main limit in Seppia is the cost of verifying and repairing wide spans.** Matching the tree's average advance alone would leave a gap if each round still took 11 ms. The [earlier profiling](verification-cost.md) also shows why shortening from four verifier rows to three saves so little.

### What replay measures

Each diagnostic binary first captures its own 4,096 native token IDs with ordinary greedy target selection. Both streamed UTF-8 hashes matched the [prior native runs](django-repetition.csv). On each new server the harness re-enters the prime before each request, then supplies continuations in qwen4_fast, Seppia, Seppia, qwen4_fast order. The [instrumentation](../../../scripts/build_replay.py) keeps the real proposal, GPU verifier, acceptance walk, cache updates, recurrent rollback and draft context. At token selection it substitutes the recorded next ID. Seppia's wide verifier performs that substitution inside each logits slice, so a mismatch can still stop the walk early. Proposal networks receive only committed history.

Each replay must reproduce all IDs and emitted bytes. We hash the IDs as little-endian signed 32-bit integers. The first token is the anchor, leaving 4,095 advancement decisions. The reported round cost divides elapsed time after first delta by rounds, including host and streaming overhead. Seppia took 1,279 rounds both naturally and on its own replay. qwen4_fast took 1,031 naturally and 1,032 or 1,033 on replay. The same IDs can produce slightly different tree shapes. The two live captures agree with the ordinary timing range, but the forced trials cannot measure accuracy or free generation speed.

## Live generation and HumanEval

[qwen4_fast pairs](qwen-hybrid.csv) · [HumanEval](hybrid-humaneval.csv) · [Seppia pairs](seppia-suffix.csv) · [HumanEval](seppia-suffix-he.csv) · [Repetition](suffix-repetition.csv)

Every timed follow-up had 40,995 prompt tokens and generated 4,096 tokens with high thinking. qwen4_fast reused 32,768 GPU positions and Seppia reused 32,790. TTFT ends at the first nonempty reasoning or answer delta. Decode rate is 4,095 divided by the rest of the HTTP request in seconds. Startup and prime are excluded. These are normal generations on the local 32 GiB RTX 4080.

| IQ4 policy | TTFT (ms) | tok/s | Total (s) | Distinct 512-char windows | Pass@1 |
|---|---:|---:|---:|---:|---:|
| Seppia BF16 dense, INT8 draft | 766 | 339.5 | 12.83 | 97.31% | 154/164 |
| Seppia cost curve | 762 | 335.1 | 12.98 | 97.45% | 155/164 |
| Seppia wide suffix | 754 | 284.1 | 15.17 | 98.85% | 155/164 |
| Seppia guarded suffix and curve | 753 | 654.6 | 7.01 | **36.35%** | 154/164 |
| qwen4_fast wide, tree | 949 | 398.0 | 11.24 | 90.11% | 152/164 |
| Wide, hybrid | 950 | 444.8 | 10.16 | 90.11% | 152/164 |
| Mixed FP8/BF16, tree | 893 | 372.4 | 11.89 | 100% | 153/164 |
| Mixed FP8/BF16, hybrid | 877 | 392.2 | 11.32 | 100% | 153/164 |

The first two rows use the [matched local builds](seppia-decode.csv). For each qwen4_fast precision, the same worker ran tree, hybrid, hybrid, tree with a new prime each time. Each of those four outputs had the same text hash within its precision. Lookup gained 11.8% on wide and 5.3% on [mixed prefill](projection-trials.md). It acts after the initial token selection, so a difference in TTFT here is weak evidence. The separate full [HumanEval protocol](../followup/README.md) used one nearly deterministic greedy output per task, no thinking, 512 output limit, 8,192 capacity and zero reused tokens. Both hybrid runs preserved every pass/fail decision of their matching tree controls. They reproduced 159 and 161 of 164 answer hashes respectively.

### Why the 655 tok/s result is misleading

The [first Seppia hybrid control](prefill.md) explicitly set `--draft-tokens 7`. That also caps suffix proposals. Omitting the option lets [Seppia](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/common/suffix.h) attempt up to 127 suffix tokens while DFlash2 still has seven slots. Its window starts at 16 and doubles or halves with acceptance. The wide path checkpoints state, runs prefill layers, evaluates logits in slices and may have to rerun the accepted prefix after a mismatch.

The two instrumented builds ran in opposite order across the two passes. The stock policy took 89 wide rounds, accepted 615 of 1,645 proposed tokens and replayed state 69 times. The [guarded experiment](../../../scripts/build_seppia_decode.py) requires a 12-token greedy match for both narrow overrides and wide proposals and uses the cost-aware selector for fallback. It changes both decisions together. It took 30 wide rounds, accepted 2,709 of 2,756 proposals and replayed five times. The mean host intervals around wide verification summed to 2.75 and 1.57 seconds. They include waiting for logits and enqueueing any repair. Asynchronous work can finish later.

**Exclude the guarded 32K speed from recommendations.** Its repeated response contained just 36.35% distinct overlapping 512-character windows, with some windows occurring five times. A third generation matched the hash at 650 tok/s. The fixed-stream tests above show how strongly the result depends on that text. These diagnostics cannot distinguish repeated code from repeated reasoning. Django generations were never graded. On HumanEval, guarded lookup gained task 83 and lost 108 versus stock INT8. The stock wide suffix policy also gained 93. A one-task difference on this development set does not establish better general accuracy.

Strict performance lint, 37 CPU tests and the DFlash2 CUDA test passed on the instrumented suffix, guarded and restored stock builds. The guarded selector instantiations used 62, 60 and 60 registers with no stack or local memory. Runtime telemetry showed both CUDA graphs active. As in the [earlier controls](verification-cost.md), host memory pressure disabled optional KV parking and L2 hints were unavailable. The on-device prefix still hit on every cached request.

## Context sweep

Each cell gives seconds to first delta and tokens/s, one live run per depth. [Wide](hybrid-wide-matrix.csv) and [mixed](hybrid-mixed-matrix.csv) use the original attention kernel. [Guarded Seppia](seppia-suffix-matrix.csv) uses BF16 dense, FP8 KV and the INT8 draft. The first nine requests per server repeat HumanEval tasks 0, 32 and 161 for timing only.

| Cached prefix | Wide hybrid | Mixed hybrid | Guarded Seppia |
|---|---:|---:|---:|
| None | 0.905 / 374.7 | 0.846 / 370.9 | 0.704 / 403.9 |
| 32K | 0.948 / 445.5 | 0.877 / 392.8 | 0.769 / 657.3* |
| 64K | 0.958 / 364.5 | 0.914 / 347.1 | 0.776 / 305.3 |
| 128K | 1.010 / 336.5 | 0.978 / 412.5 | 0.809 / 291.8 |
| 256K | 1.113 / 364.9 | 1.070 / 343.8 | 0.881 / 283.7 |
| 512K | 1.321 / 311.9 | 1.257 / 300.6 | 1.051 / 289.9 |

The starred row reproduced the repetitive hash. Every cached request reused the expected prefix, leaving 8,227 fresh tokens in qwen4_fast and 8,205 in Seppia. At 512K they reused 524,288 and 524,310 positions and produced 4,045 and 4,053 tokens at the context limit. The corresponding primes took 35.20, 33.31 and 51.75 seconds in table order. Against the [wide tree sweep](tuned.md), the wide hybrid gain was small at 64K and 512K, with a slight regression at 128K. These runs cannot isolate speed differences across different completions.
