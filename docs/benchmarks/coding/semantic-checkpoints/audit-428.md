# Structural review of the Seppia fork through upstream #478

21 December 2026 · [Latest comparison](after-478.md) · [#470](after-470.md) · [#457](after-457.md) · [Wave B](after-448.md) · [0.8.2](after-451.md) · [#446](after-446.md) · [#442](after-442.md) · [#439](after-439.md) · [#431](after-431.md) · [First comparison](after-428.md) · [Reproduction](reproduce-428.md)

**Contributor self-review · APPROVE for the two source archives.** Of 319 lines added for prefill and 516 for checkpoints, I found no further lines to remove from either diff (0.0%). This assessment covers the code and tests kept in the fork. Both upstream PRs remain closed.

This is a contributor review of the two archived diffs under [the house checklist](https://github.com/sfumato-ai/seppia/blob/416176a706ee3ff415d8b93b4aca75ed336bb930/docs/HOUSE/BIG_CHIEF_UNSLOP.md) and [coding style](https://github.com/sfumato-ai/seppia/blob/416176a706ee3ff415d8b93b4aca75ed336bb930/docs/CODING_STYLE.md). Both PRs are closed. This review covers source structure. The performance, numerical and identity checks have separate outcomes, including failures.

## Findings

Line numbers below refer to the fork after upstream #448 unless specified. Each finding describes a change already made and why it belongs in the diff. At [#457](after-457.md) the sets of changed files and the ordered sequences of added and deleted lines still match Wave B in each archive and the standalone rollback. Context changes in the surrounding code changed the stable prefill patch ID. See the [commit and tree identifiers](reproduce-428.md#placement-and-dispatch-changes-through-457) to compare them.

We checked the same diffs after [#460](reproduce-428.md#compatibility-after-460), [#467](reproduce-428.md#qwen4-vision-changes-through-467) and [#470](reproduce-428.md#sm89-precision-checks-through-470). The two archives retained their respective stable patch IDs from #457. Neither #469 nor #470 edited a file in the two archive diffs. The same ordered additions and deletions remain in the rollback-only patch. In particular, the upstream changes to chunked decode in `src/nn/moe.cpp` and per-slot vision offsets in `src/models/qwen4/state.cpp` are present in both archives. The older text checkpoint diagnostic targets #457. Its context at `copy_slot` does not apply to #467, where the slot copy also transfers `rope_pos_delta`.

At [#477](reproduce-428.md#compatibility-through-477), upstream added a sliced-vision capability method to `include/seppia/engine.h` and `src/engine/live.cpp`. Those files also occur in the history patch. The new virtual method and the live engine’s forwarding call are present in the integrated tree. They leave checkpoint admission, rollback and cache accounting unchanged. Both full patch IDs and the ordered lines of the isolated rollback still match the preceding comparison.

The next upstream change, [#478](reproduce-428.md#elastic-kv-retention-through-478), directly affects branch retention. It moves idle reclamation after a chance to reuse a prefix, parks eligible checkpoints before shrinking and preserves tier entries on temporary restore failures. The history diff touches four of the same files. We verified that both archive trees equal a clean merge of their preceding experiments with this main. The rollback-only commit is based on that same main. The full checkpoint patch ID changed with the surrounding code. All added and removed lines still match in order, including the separate rollback test.

The archived history branch uses upstream’s [`AdmitSlotGuard`](https://github.com/harryzhou2000/seppia/blob/008a0335d518ca02a2860d0c109a23dea151e794/src/engine/loop.h#L195-L217) instead of the old `PendingSlot` type. The upstream destructor already catches exceptions from `kv_pool_.release_slot`. The archive makes the guard noncopyable and nonmovable. A failed sealed copy uses the [sealed checkpoint release path](https://github.com/harryzhou2000/seppia/commit/f641dbb8a60263f2ec09642773a4ec96b5a048ce), which is independent of the number of retained checkpoints.

| Area | Source and style section | Finding and resolution | Further cuts |
|---|---|---|---:|
| Sealed state | `src/engine/kv_pool.cpp:1402` · section 6 | Sealed checkpoints have private tail pages outside the ordinary node-owner table. Dispatch by format, release sealed tails through the existing helper and require a positive owner before indexing radix nodes. Upstream #416 eliminated the need to add a second owner lookup in `match_prefix`. | 0 |
| Failed copies | `src/engine/loop.cpp:614,1036` · sections 3, 6 | A failed save can leave a newly attached state discoverable. Discard it on failure, including a failed tail copy. Discard on failed sealed-tail restore as well. If the initial active-slot copy fails, the saved source is still valid. Keep it for a retry as required by the upstream admission test. | 0 |
| Ownership | `src/engine/loop.h:198` and `src/engine/loop_decode.cpp:161` · sections 3, 6 | Reuse the existing admission guard, which already protects release during unwinding. Delete copy and move operations. The upstream failure path already updates the queue count before notifying the caller. Account for warm-prefix requests on enqueue too. | 0 |
| Capacity | `src/engine/plan.cpp:46,283` · sections 1, 6 | Preserve the first checkpoint when enabled and feasible. Preserve the KV growth reserve before fitting any states. Fit extras only after active slots and verification rows. Automatic sizing retains the upstream policy for checkpoint-capable models. Use the existing ancestry and eviction mechanism. | 0 |
| Transfer handles | `src/nn/moe.cpp:446` · sections 5, 6 | A stream alone is insufficient. Require a second stream and two distinct, valid events before selecting overlap. Otherwise the serial path handles sizing and execution. | 0 |
| Scratch lifetime | `src/nn/moe.cpp:128,142,165` · sections 5, 6 | Sizing uses the expert bound. Execution uses the miss bound. Both bind two banks only for multiple staging batches, so up to 32 experts need just one bank. The fill stream waits before reuse and the main stream waits before reading. | 0 |
| Scope | `src/models/qwen4/forward.cpp:2729` and `tests/l0/nn_moe_prefill.cpp:1` · sections 1, 2 | Qwen4 supplies existing stream resources. The neural layer contains no model predicate. The unrelated CPU-test lock from the closed prefill PR is omitted. Extra measurement hooks remain separate test patches in this benchmark repository. | 0 |

The test-only [SealKV fault injection](../../../../scripts/seppia_seal_failure_428.patch) failed at `tests/cpu/engine_loop.cpp:3402` on the first six upstream revisions and at line 3479 on #448. The [original rollback](https://github.com/harryzhou2000/seppia/commit/e3c12282fecaedf7c5a7643748bded870f76a121) and [Wave B rollback](https://github.com/harryzhou2000/seppia/commit/d3e14448fdb8e96ad198f7b104e79e4d5fe843bd) each include the regression test. The checkpoint fork retains additional tests in the existing scheduler suite to reuse its fake runtime, pool and request fixtures.

## Change size

The closed PRs are compared with their original base `9f4a26f`. The archived diffs are relative to `0b4d348`, `1ae7597`, `e30b16f`, `a22411c` and `94b43c1`. All five bases give the same per-file insertion and deletion counts. The 0.8.2 merges use `ea36f3c`. They preserve the same production changes and add seven lines of tests at `tests/cpu/engine_loop.cpp:751` to check the new growth reserve. The rollback commit is part of the checkpoint series. [Wave B](after-448.md) merged after 0.8.2. Its checkpoint port preserves prompt-end pins and hybrid spacing and covers short replay boundaries.

| Diff | Files | Added | Removed | Net |
|---|---:|---:|---:|---:|
| Closed #223, `9cee00f` | 6 | 286 | 32 | +254 |
| Prefill, `a89cb9d`, `35db6ab`, `0e0fa31`, `f10d77b`, `ba53725`, `0f3b199`, `bacadf1` | 5 | 319 | 47 | +272 |
| Closed #275, `d660fbb` | 17 | 479 | 65 | +414 |
| Rollback alone, `e3c1228` | 6 | 90 | 41 | +49 |
| Checkpoints including rollback, `f24b36b`, `f7b7cb2`, `c452cdc`, `72b50cd`, `8d8cba9` | 16 | 502 | 104 | +398 |
| Checkpoints on 0.8.2, `8d87769` | 16 | 509 | 104 | +405 |
| Rollback only on #448, [`d3e1444`](https://github.com/harryzhou2000/seppia/commit/d3e14448fdb8e96ad198f7b104e79e4d5fe843bd) | 6 | 90 | 41 | +49 |
| Checkpoints on #448, `971c496` | 16 | 516 | 102 | +414 |

The category breakdown below uses #448.

| Branch | Category | Files | Added | Removed | Net | Share of additions |
|---|---|---:|---:|---:|---:|---:|
| Checkpoints | Production kernels | 0 | 0 | 0 | 0 | 0% |
| Checkpoints | Models / nn / lora / edit | 0 | 0 | 0 | 0 | 0% |
| Checkpoints | Loaders / tier / core | 0 | 0 | 0 | 0 | 0% |
| Checkpoints | Engine / serve / CLI / CMake, including public API | 13 | 152 | 93 | +59 | 29.5% |
| Checkpoints | Tests | 2 | 355 | 9 | +346 | 68.8% |
| Checkpoints | Docs / CI | 1 | 9 | 0 | +9 | 1.7% |
| Prefill | Production kernels | 0 | 0 | 0 | 0 | 0% |
| Prefill | Models / nn / lora / edit | 3 | 98 | 47 | +51 | 30.7% |
| Prefill | Loaders / tier / core | 0 | 0 | 0 | 0 | 0% |
| Prefill | Engine / serve / CLI / CMake | 1 | 2 | 0 | +2 | 0.6% |
| Prefill | Tests | 1 | 219 | 0 | +219 | 68.7% |
| Prefill | Docs / CI | 0 | 0 | 0 | 0 | 0% |

| Files touched | Before LOC | After LOC | Target LOC | Further cuts |
|---|---:|---:|---:|---:|
| Checkpoints on #428 or #431 | 16,905 | 17,303 | 17,303 | 0 |
| Prefill on #428 | 6,078 | 6,350 | 6,350 | 0 |
| Prefill on #431 | 6,082 | 6,354 | 6,354 | 0 |
| Checkpoints on #439 | 17,071 | 17,469 | 17,469 | 0 |
| Prefill on #439 | 6,089 | 6,361 | 6,361 | 0 |
| Checkpoints on #442 | 17,109 | 17,507 | 17,507 | 0 |
| Prefill on #442 | 6,096 | 6,368 | 6,368 | 0 |
| Checkpoints on #446 | 17,109 | 17,507 | 17,507 | 0 |
| Prefill on #446 | 6,098 | 6,370 | 6,370 | 0 |
| Checkpoints on 0.8.2 | 17,479 | 17,884 | 17,884 | 0 |
| Prefill on 0.8.2 | 6,118 | 6,390 | 6,390 | 0 |
| Checkpoints on #448 | 17,636 | 18,050 | 18,050 | 0 |
| Prefill on #448 | 6,150 | 6,422 | 6,422 | 0 |

The linked files use #448. Upstream changes to CMake, the public header and engine options and startup code account for shifts in file lengths. Each row uses a diff against the matching upstream commit.


## Review boundaries

The scheduler and GPU layer changes reuse existing owners. Keeping the CLI option with the other engine flags avoids a second parser. Keeping restore and discard with the loop and pool avoids a separate cache manager. The large CPU test file already owns the fake runtime, generation helpers and branch fixtures. Splitting those fixtures here would enlarge the change. The Qwen4 forward pass gains one net line and continues to own the stream handles. Neither branch adds a device kernel.

The review covers the archive diffs against their respective upstream bases. It grants no upstream approval. The [hardware report](after-448.md) records the scratch cost, non-identical completions, common baseline failures and limits of the tested placement.

On both forks we checked all seven bases with the strict full and diff-only style scans including tests, strict performance lint and Git whitespace checks. These checks passed locally.

### Checkpoints · 16/16 files

| Source at #448 | Before | After | Verdict | Inspection |
|---|---:|---:|---|---|
| [`docs/CLI.md:99`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/docs/CLI.md#L99) | 545 | 554 | CLEAN | Gives the option its own heading and explains the fitted count, shared KV pages and SealKV tail copies. |
| [`include/seppia/engine.h:418`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/include/seppia/engine.h#L418) | 473 | 474 | CLEAN | Adds one optional value, unset by default. Public C++ consumers must rebuild against this header. |
| [`src/cli/args.cpp:979`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/cli/args.cpp#L979) | 1,109 | 1,114 | CLEAN | Uses the shared parser only when the advanced option is supplied. |
| [`src/cli/args.h:187`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/cli/args.h#L187) | 330 | 331 | CLEAN | Stores the CLI string separately from the parsed budget. |
| [`src/engine/kv_pool.cpp:1402`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/kv_pool.cpp#L1402) | 1,460 | 1,475 | CLEAN | Discard frees a sealed tail by format. The radix path checks the owner, clears checkpoint image metadata and requeues eligible leaves. |
| [`src/engine/kv_pool.h:169`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/kv_pool.h#L169) | 366 | 368 | CLEAN | Exposes one discard operation on the existing pool. Eviction stays in the pool. |
| [`src/engine/live.cpp:394`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/live.cpp#L394) | 1,032 | 1,041 | CLEAN | Reports a clamp and disables snapshots when cache sharing is off at line 365. |
| [`src/engine/loop.cpp:614`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/loop.cpp#L614) | 1,576 | 1,587 | CLEAN | Keeps the hybrid stride and prompt-end pins. Shares restore across admission and recovery. Line 1036 protects newly attached state from a failed save. |
| [`src/engine/loop.h:198`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/loop.h#L198) | 434 | 443 | CLEAN | Makes the admission guard noncopyable and nonmovable. Retains the existing owner. |
| [`src/engine/loop_decode.cpp:1148`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/loop_decode.cpp#L1148) | 2,012 | 2,004 | CLEAN | Sets the replacement slot before recovery can throw. Line 161 uses the admission guard on idle-slot rebind. |
| [`src/engine/options.cpp:604`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/options.cpp#L604) | 963 | 975 | CLEAN | Checks the integer range for API, environment and CLI inputs. |
| [`src/engine/options.h:25`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/options.h#L25) | 70 | 71 | CLEAN | Declares one parser for both environment and flag readers. |
| [`src/engine/plan.cpp:283`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/plan.cpp#L283) | 516 | 515 | CLEAN | The automatic path fits extras only at multiple active slots. Explicit requests can use remaining space after verification. |
| [`src/engine/plan.h:34`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/src/engine/plan.h#L34) | 101 | 103 | CLEAN | An optional count distinguishes automatic allocation from an explicit zero in both planner inputs. |
| [`tests/cpu/engine_loop.cpp:3761`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/tests/cpu/engine_loop.cpp#L3761) | 4,787 | 5,119 | CLEAN | Injects sealed-tail copy failures on save and restore. Also checks the revised short-prompt boundary, the KV growth budget and one extra byte of overhead. |
| [`tests/cpu/engine_options.cpp:1393`](https://github.com/harryzhou2000/seppia/blob/971c49695930e2cbe960030f33a6fff2de31a117/tests/cpu/engine_options.cpp#L1393) | 1,862 | 1,876 | CLEAN | Exercises range checks through the existing validation suite. |

### Prefill · 5/5 files

| Source at #448 | Before | After | Verdict | Inspection |
|---|---:|---:|---|---|
| [`CMakeLists.txt:1136`](https://github.com/harryzhou2000/seppia/blob/bacadf155c2c024b449ccd548a3cc9ac663770a7/CMakeLists.txt#L1136) | 1,256 | 1,258 | CLEAN | Registers the prefill L0 executable and includes it in the sanitizer selection. |
| [`src/models/qwen4/forward.cpp:2729`](https://github.com/harryzhou2000/seppia/blob/bacadf155c2c024b449ccd548a3cc9ac663770a7/src/models/qwen4/forward.cpp#L2729) | 4,039 | 4,040 | CLEAN | Reuses Qwen4’s existing auxiliary stream and events for cached prefill. |
| [`src/nn/moe.cpp:446`](https://github.com/harryzhou2000/seppia/blob/bacadf155c2c024b449ccd548a3cc9ac663770a7/src/nn/moe.cpp#L446) | 745 | 785 | CLEAN | Checks all three handles during sizing and execution. Lines 128–143 bind a second bank only for multiple staging batches. |
| [`src/nn/moe.h:55`](https://github.com/harryzhou2000/seppia/blob/bacadf155c2c024b449ccd548a3cc9ac663770a7/src/nn/moe.h#L55) | 110 | 120 | CLEAN | Keeps the transfer handles optional and non-owning. Other callers retain the serial path. |
| [`tests/l0/nn_moe_prefill.cpp:1`](https://github.com/harryzhou2000/seppia/blob/bacadf155c2c024b449ccd548a3cc9ac663770a7/tests/l0/nn_moe_prefill.cpp#L1) | 0 | 219 | CLEAN | Tests invalid handles, scratch sizes and finite, nonzero numerical results against the serial version in eager and graph runs. |
