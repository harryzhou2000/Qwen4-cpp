# Offloaded Qwen4 decode on the merged #483 planner

**Splitting the expert fills still helped when the expert weights crossed PCIe.** Median output speed rose by 5.95–5.98% at 10,752 MiB and by 4.38–4.52% at 14,848 MiB. With all experts resident the change stayed within 0.1%. With mmap PLE, first-token times in the two constrained-memory cases changed by at most 4 ms. The comparison uses one A100 PCIe 80 GB, one active request and the Unsloth Qwen4-35B-A3B UD-IQ4_XS weights.

[Main `397e7af`](https://github.com/sfumato-ai/seppia/commit/397e7aff410e08659cfe7d29005a45e921172577) · [Decode change `e9b621e`](https://github.com/harryzhou2000/seppia/commit/e9b621ef37a49b967fd2ac4069eac8f10d61d880) · [Measurements](decode-fill-483.json) · [Request telemetry](decode-fill-483-perf.txt) · [Offline verifier](../../../../scripts/seppia_overlap_483.py) · [Original 4080 controls and A100 traces](decode-fill.md)

## One 4,096-token continuation after an 8K addition

The [live Django probe](../../../../scripts/seppia_overlap_live.py) primed 32,790 or 65,558 tokens. The next request reused that entire prefix and added 8,205 fresh tokens. It streamed a real continuation with thinking enabled. The fixed acknowledgement between the prime and the question removes prime-response variation. Time to first token includes the request through the first nonempty reasoning or answer chunk. Output rate is `(generated − 1) / (elapsed − TTFT)`. The first table reports separate medians over the greedy runs for each build. The second shows sampled responses, excluded from the speed claims.

| Budget MiB | Cached | Main tok/s | Split tok/s | Decode change | Main TTFT s | Split TTFT s |
|---:|---:|---:|---:|---:|---:|---:|
| 10,752 | 32K | 169.60 | 179.70 | +5.95% | 1.667 | 1.666 |
| 10,752 | 64K | 167.71 | 177.74 | +5.98% | 1.719 | 1.718 |
| 14,848 | 32K | 272.79 | 284.73 | +4.38% | 1.284 | 1.280 |
| 14,848 | 64K | 269.96 | 282.17 | +4.52% | 1.342 | 1.341 |
| 27,648 | 32K | 370.89 | 371.23 | +0.09% | 0.635 | 0.647 |
| 27,648 | 64K | 366.64 | 366.61 | -0.01% | 0.665 | 0.662 |
| 10,752 pinned | 32K | 163.35 | 173.05 | +5.94% | 1.659 | 1.659 |
| 10,752 pinned | 64K | 161.20 | 170.76 | +5.93% | 1.712 | 1.723 |

| Temperature 1, 10,752 MiB | Run | Main tokens | Split tokens | Same output hash |
|---|---|---:|---:|---|
| 32K | t6 | 4,096 | 4,096 | Yes |
| 32K | t7 | 4,096 | 4,096 | Yes |
| 64K | t6 | 3,154 | 3,154 | Yes |
| 64K | t7 | 3,154 | 3,154 | Yes |

The 16 mmap and four pinned-PLE greedy pairs matched on full streamed text hashes, token count, draft accepts and verification rounds. The longest repeated non-overlapping spans were 705 characters at 32K and 599 at 64K on both builds. This measures emitted text, without comparing raw output token IDs.

For the main comparison we used mmap PLE. Blocks `g3`, `g4` and `g5` cover both constrained placements. In the first block all of main ran before the branch. The other blocks ran each pair consecutively with reversed order between blocks. The first 10,752 MiB runs on main were slower at 146.49 and 149.43 tok/s. The later pairs gave 169.60 and 169.65 at 32K, and 167.71 and 167.78 at 64K. We kept all observations and used medians. The resident control has only the two consecutive-pair blocks, so its median equals the mean.

The separate `u1` and `u2` blocks changed only PLE I/O. Both workers confirmed a 10.73 GiB pinned n-gram table with direct GPU access. This setting preserved the relative improvement of about 5.9%. Absolute rates were lower than the mmap rows on this host. The two sets ran at different times, so we do not attribute that difference solely to the I/O setting.

All four sampled pairs on this revision matched by emitted-text hash. Two trials per depth are too few to establish repeatability. The [earlier sampled experiment](decode-fill.md) also saw variation on resident runs. A fixed seed does not establish equivalent sampling trajectories.

## Accuracy and safety

* Both builds scored **150/164** on one nearly deterministic greedy HumanEval pass with thinking off, a 512-token cap and the 10,752 MiB placement. We ran all 164 tasks on both builds with mmap and again with pinned PLE and checked each prompt, answer and extracted-program hash, finish reason, grade, cached count and output length against the [published task-level CSV](decode-fill-humaneval.csv). All matched. The new file includes the CSV checksum and per-task elapsed seconds for all four runs. The local target is 153, so this remains experimental.
* At 14,848 MiB, both A100 validation reports were byte-identical to the respective first comparison on each KV format. Top choices matched 27/27 M1, 24/24 M8 and 96/96 R20. Seal4 passed. FP8 R20 maximum KL was 0.338935 against the 0.15 threshold on both. The validation shape test is distinct from the expert-fill event tests.
* The merged tree passed the real packed expert cache test, including replay. On this A100 the focused memcheck and synccheck runs reported zero errors and racecheck reported zero hazards. Both SM80 builds reported the same 29 hot spills out of 18,140 entries. The [kernel trace and SM89 checks](decode-fill.md) cover the original parent and branch. On the modified RTX 4080 32 GiB with CUDA 13.5, all six focused Windows tests and both formats passed on both trees. The per-format validator files matched, with R20 maximum KL 0.015735 for FP8 and 0.010658 for Seal4. The integrated SM89 test passed graph replay, memcheck, synccheck and racecheck. The integrated Linux build also passed the full expert-cache test without the fast flag. The [later merge check](../semantic-checkpoints/explicit-limit.md#integration-and-profiling-fixtures) covers #485 on the CPU, independently of the GPU measurements.

## Reproduce

Use the [original commands, hashes and input preparation](decode-fill.md#reproduce) with the revisions below. The integrated executable used the tree produced by merging the fork branch into #483. We checked both tree IDs against the final commits after #483 was squash-merged. The Linux measurements used CUDA 13.4, SM80, seven draft tokens from an eight-token DFlash2 block, INT4 draft projections, INT8 draft context, BF16 dense weights, FP8 KV, an 81,920-token context and 4,096-token prefill chunks.

```bash
python scripts/seppia_overlap_483.py --check
git -C "$SRC" fetch origin codex/overlap-expert-decode
git -C "$SRC" fetch https://github.com/sfumato-ai/seppia.git main
main=397e7aff410e08659cfe7d29005a45e921172577
change=e9b621ef37a49b967fd2ac4069eac8f10d61d880
git -C "$SRC" worktree add --detach "$OUT/stock" "$main"
git -C "$SRC" worktree add --detach "$OUT/split" "$main"
git -C "$OUT/split" merge --no-commit --no-ff "$change"
test "$(git -C "$OUT/stock" rev-parse 'HEAD^{tree}')" = adaee9a7129a90d255eea76a3da6ce664e613fc6
test "$(git -C "$OUT/split" write-tree)" = a5268ee5b0df5b803cfc443eeb2515b4ddd610b1
```

Build the two trees and run the live commands from the linked report. Use `--budget-mib 10752` and `14848` on all three greedy blocks and `27648` for the last two. For the pinned runs use `--ple-io ram` on the live probe at `10752`, repeating each depth twice with reversed engine order. In the original HumanEval launch command substitute `--ple-io ram` for `--ple-io mmap` to run the pinned variant. Use `--sample --seed 42` on two additional 10,752 MiB blocks, reversing engine order in the second. Each invocation starts a new authenticated loopback worker. The budgets are software placement targets on the same GPU. They are not hard memory limits or tests of retail 12 and 16 GiB cards.
