# Double-buffered expert prefill after Seppia #284

17 December 2026 · [Public benchmark](rtx4080-284-bench.csv) · [Cached Django](rtx4080-284-django.csv) · [Engine timings and warnings](rtx4080-284-perf.txt) · [Validation and build checks](rtx4080-284-checks.json) · [Earlier results including #275](after-282.md)

[Seppia #223](https://github.com/sfumato-ai/seppia/pull/223) improved median prefill by **6.3%** on the public 29,380-token code prompt. Median time to first token fell by **330 ms** at the same peak allocation. The comparison uses [upstream `29b4efb`](https://github.com/sfumato-ai/seppia/commit/29b4efb2f6e26bdbd2d81dad1870d2270db2eb9a) and [PR `ab2f9fb`](https://github.com/harryzhou2000/seppia/commit/ab2f9fb1b2c3a9b26b2cdc0b41794a8bacafcaa0). The rebase kept both upstream’s 64-token W4A4 threshold and the PR’s separate 512-row threshold for overlapping expert transfers. The other three experimental features are absent. Both PRs passed a local conflict check against [#286](https://github.com/sfumato-ai/seppia/commit/39c9e69cd93b4adba4dadad390617c4b6047fa4b), which landed during testing. Its DFlash2 changes are outside these measurements.

## Public 32K window

| Metric | Main `29b4efb` | #223 `ab2f9fb` |
|---|---:|---:|
| First prefill tok/s | 5,304 | 5,640 (+6.3%) |
| First TTFT ms | 5,539.0 | 5,209.0 |
| Follow-up TTFT ms | 5,518.5 | 5,211.5 |
| Short follow-up decode tok/s | 91.15 | 89.93 |
| Peak reported by bench, MiB | 10,041.5 | 10,041.5 |
| Top-1 vs a main recording | 27/27 | 27/27 |
| Mean KL | 0.001839 | 0.001096 |

We launched three pairs of fresh processes, running main first in the first and third pairs and the PR first in the second. Each process ran two first prompts and two follow-ups after the two built-in warm-ups. Prefill and TTFT are medians of six individual measurements per build from the engine logs. Decode uses the mean reported rate. All measured generations reached 48 tokens, with zero prefix reuse. Both builds fitted 75/256 expert slots per layer, with all 40 layers backed by 16.70 GiB of pinned host memory.

The first measured prompt on main took 8.529 s. A CPU-side CUDA object audit was running during the first pair. Its effect is unknown. The two subsequent pairs ran in opposite orders after the audit. Using those four first prompts per build alone gives **5,304 → 5,646 tok/s (+6.4%)**. The table includes all three pairs. Taking the arithmetic mean of all first-prompt rates instead gives +12.8%, which overstates the typical gain.

## Cached Django

On cached Django with DFlash2, median time to first token went from 1,966.5 to 1,848.8 ms at 32K cached and 1,993.2 to 1,869.3 ms at 64K. We ran two fresh process pairs in opposite orders at each depth. All extensions prefilled 8,205 new tokens and generated 48.

| Cached | Prime s, main → #223 | Extension prefill tok/s | Change | Client TTFT ms | Short decode tok/s |
|---|---:|---:|---:|---:|---:|
| 32K | 7.287 → 6.784 | 4,200 → 4,493 | +7.0% | 1,966.5 → 1,848.8 | 63.06 → 63.81 |
| 64K | 14.419 → 13.418 | 4,163 → 4,451 | +6.9% | 1,993.2 → 1,869.3 | 62.49 → 61.39 |

Each fresh server extended its idle sequence with exactly 32,790 or 65,558 cached tokens. Both builds fitted 19/256 expert slots on all 40 layers. These are per-build medians. Prime is client elapsed time for a one-token completion. Extension prefill uses the server timer. Verification graphs replayed with tree verification disabled for memory-mapped PLE. The short live continuations cannot establish a sustained decode gain.

## Correctness and remaining checks

- Both builds passed `validate --compare-logits` on three prompts, one prefill and eight forced decode steps each. Maximum KL was 0.017267 on repeated main and 0.009764 on #223. This probe does not measure HumanEval accuracy.
- On SM89, both builds passed the five focused Windows CPU tests. The full numerical MoE prefill test on #223 passed. The reduced `--fast` workload passed memcheck, synccheck and racecheck with 65 misses and both expert layouts.
- Main, #223 and the local merge of [#275](https://github.com/sfumato-ai/seppia/pull/275) with #284 compiled on Linux and passed CPU premerge, including 61 tests and five repetitions of 22 multithreaded tests. #223 passed 58/58 under each of ASan/UBSan with leak checks and TSan, plus the multithreaded TSan gate. The [test-only mutex change](https://github.com/harryzhou2000/seppia/commit/f8405445b5bd34495aa7f4ec845f97e2efd09a8a) is carried forward from the earlier rebase. The [separate stress failure observed on #282](after-282.md#build-and-test-status) remains unresolved.
- Strict hot spills failed. The Windows builds had identical hashes for all 98 active CUDA objects. CUDA 13.5 SM89 reported one spill in `pruned::pass1_plane012_b1_kernel<5120, 2>` across 14,624 entries. CUDA 13.2 SM86 reported the same nine spills on all three Linux builds. No CUDA source changed in the PR. The full GPU suite and CUDA 12.8/13.4 checks remain open. The Linux-only [memory profiles](after-278.md#expert-staging-and-logits) are from the earlier A5000 comparison.

## Reproduce

Use the [Windows build and public benchmark commands](rtx4080.md#reproduce-on-sm89) at the two source revisions above. Use the 32K long suite and 8K validation commands for main and prefill only. Run the [one-slot Django probe](after-282.md#reproduce) at both depths. Follow the CSV order with fresh output files. To recalculate the tables and the comparison excluding the first pair from the published engine timings, run `python scripts/seppia_pr_summary.py --after-284` from this benchmark checkout.

The modified 32 GiB RTX 4080 ran on Windows 11 Pro 26300 with driver 610.88, MSVC 19.42 and CUDA Toolkit 13.5. Use Unsloth Qwen4-35B-A3B UD-IQ4_XS, BF16 dense, FP8 KV, host embeddings, memory-mapped PLE, one request slot, 4,096-token chunks and a 10,752 MiB software placement budget. The public test used llm-serving-bench v3.3 at temperature zero without a drafter. Django used a context of 81,920 tokens, high reasoning effort, temperature zero, seed 42 and INT8 DFlash2 with seven draft tokens and suffix disabled. The engine reported about 12.6 GiB on the live extensions. The placement budget does not cap total device use.
