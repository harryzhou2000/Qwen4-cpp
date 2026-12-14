# Why upstream Seppia decodes faster on some Django continuations

The [follow-up study](fork-shortlist.md) tests a FullTree Q4 shortlist and a stricter history policy against a newer upstream main at both budgets. The measurements below use the earlier revisions.

**The answer changes with the memory budget.** On the 32 GiB RTX 4080, about three quarters of the 64K replay gap came from the continuation. Under a 16 GiB software ceiling, the same comparison attributed only one fifth to the continuation. In both cases the original FullTree needed **fewer verification rounds on identical tokens**. Its rounds cost more.

![Decode gap split into continuation, round count and time per round](fork-decode.svg)

## Results on the updated fork

**The guarded policy led live decode at 32K. Upstream main still led at 64K.** The following figures use [the final engine code](https://github.com/harryzhou2000/seppia/commit/a8eb7e60263749b3e9e32a75bc5e7632d1895467). Ordinary FullTree overlaps independent projections. Guarded FullTree also pauses wide history checks after repeated misses. Both use the same serving binary.

Each cell shows **cached TTFT in ms / output tok/s** for the same Django request, with one live trial per cell. Each server ran 32K then 64K, starting each prime with zero cached tokens. These are fresh runs, separate from the [earlier multi-length series](fork.md#long-context-with-a-constrained-board).

| VRAM | Cached + new | Upstream main | Original FullTree | Updated FullTree | Guarded FullTree |
|---|---|---:|---:|---:|---:|
| 32 GiB | 32K + 8K | 804 / 351.0 | 763 / 368.6 | 753 / 372.8 | **757 / 386.4** |
| 32 GiB | 64K + 8K | **816 / 380.7** | 802 / 333.2 | 785 / 336.2 | 775 / 367.2 |
| 16 GiB ceiling | 32K + 8K | 2,463 / 177.2 | 2,430 / 174.9 | 2,430 / 175.6 | **2,419 / 180.2** |
| 16 GiB ceiling | 64K + 8K | **2,409 / 172.7** | 2,385 / 160.6 | 2,381 / 161.3 | 2,369 / 167.6 |

Bold marks the fastest decode. The guarded run changed both continuations. At 64K resident, **0.992 s of the 1.010 s saved in self-replay came from the changed continuation**. The [fixed-output comparison](#same-executable-with-and-without-the-guard) separates this from faster verification. These 4,096-token responses contained reasoning only. The reported TTFT is the first streamed reasoning token. We did not grade Django solutions.

To try the guard on the [fork branch](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce), set both variables before starting the [normal server](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-geforce/docs/QWEN4_GEFORCE.md).

~~~powershell
$env:SEPPIA_QWEN4_TREE = 'fulltree'
$env:SEPPIA_TREE_GUARD_HISTORY = '1'
~~~

Leave the second variable unset to retain the ordinary FullTree output policy. With both variables unset the fork keeps its upstream base policy. **Both FullTree configurations passed 157/164 HumanEval tasks.** The guard never intervened on HumanEval. Its effects on long-context correctness remain unmeasured.

## What was matched

The control is [sfumato-ai/seppia main at 48f951d](https://github.com/sfumato-ai/seppia/commit/48f951d294d93f1acb1d93a2e8ab03cae82e7c53). The December 14 tip [b0491ed](https://github.com/sfumato-ai/seppia/compare/48f951d...b0491ed) changed only `.github/cla-signatures.json`. The fork control is [973629b](https://github.com/harryzhou2000/seppia/commit/973629b90e31354250baa7895b6e56dbeafc5c34). The later test-only commit 2e99ee2 has the same engine code. Both use the Unsloth UD-IQ4_XS GGUF with Q4_K expert down, BF16 dense policy, FP8 KV, host-backed Engram and embeddings, the INT8 DFlash2 setting with seven slots and a 2,048-token ring. DFlash2 and target implementation details differ between builds.

The measured request uses a [Django repository snapshot and a real SWE issue](../../../scripts/coding_inputs.py). The prefix contains source files. The follow-up contains the issue and separate source excerpts. At 64K each engine reused **65,558** prompt tokens, processed **8,205** new tokens, and streamed 4,096 output tokens including thinking. At 32K the cache hit was 32,790. Decode time starts after the first token. Rates include every draft, target pass, repair, host decision, and streaming delay thereafter. The RTX 4080 ran on Windows with driver 610.88. The logs reported CUDA runtime 13.3 and disabled L2 hints, which require 13.4 or later. The RTX 3060 did no inference work in these tests. The smaller budget uses fixed 536,576-token KV, a 14,848 MiB engine budget and 90/256 expert cache slots in each of 40 layers. The cache uses 5.78 GiB of VRAM and 16.70 GiB of pinned host memory for the expert weights. FullTree also disables the three optional packs there. Board peaks include other WDDM allocations. This is a software constraint on a modified 32 GiB board.

[Original live measurements](fork.md#long-context-with-a-constrained-board) at 64K gave 384.8 vs 335.2 tok/s resident and 172.8 vs 161.1 capped, main vs FullTree. We recorded each natural continuation locally with a diagnostic build. Both reproduced the original stream digests for 4,096 tokens. We then replayed each recording on each engine. We excluded capture runs from speed comparisons. The private ID sequences and generated text stay local.

## Crossover at 64K + 8K

Each row below is a separate server launch. The replay hook changes the greedy winner at each accepted depth. The actual drafter proposes tokens, the target computes its logits, and the normal path accepts, repairs and advances. The accepted path and number of verified rows can therefore differ even though the output IDs and bytes match. The upstream tree walk consumes up to eight forced winners as kernel arguments. The fork uses its existing diagnostic host walk. Neither diagnostic binary is used for live generation or accuracy.

| Board | Continuation | Verifier | Rounds | Rows scored | Tokens advanced per round | ms/round | tok/s |
|---|---|---|---:|---:|---:|---:|---:|
| 32 GiB | Main | Main | 1,103 | 8,824 | 3.71 | 9.706 | 382.52 |
| 32 GiB | Main | FullTree | 1,012 | 9,567 | 4.05 | 11.010 | 367.52 |
| 32 GiB | FullTree | Main | 1,238 | 9,904 | 3.31 | 9.618 | 343.92 |
| 32 GiB | FullTree | FullTree | 1,192 | 10,032 | 3.44 | 10.281 | 334.15 |
| 16 GiB | Main | Main | 1,103 | 8,824 | 3.71 | 21.532 | 172.42 |
| 16 GiB | Main | FullTree | 1,012 | 9,567 | 4.05 | 25.040 | 161.60 |
| 16 GiB | FullTree | Main | 1,238 | 9,904 | 3.31 | 19.584 | 168.90 |
| 16 GiB | FullTree | FullTree | 1,192 | 10,032 | 3.44 | 21.401 | 160.53 |

The advance is 4,095 divided by the number of rounds. It includes the correction or bonus token. A verifier may score extra rows that the request never emits. The raw `branched_rounds` fields have different meanings across engines. Main counts active tree verification rounds, while the fork counts proposals containing a non-chain edge.

**How to read the chart.** Decode seconds equal rounds times mean seconds per round. To separate text from engine choice, change the text on each engine and average the two elapsed-time differences. For each fixed text, multiply the difference in round count by the mean cost of a round, and the difference in round cost by the mean count. Average each contribution over both texts. These three signed contributions add exactly to the difference between the two self-replays, up to rounding. This symmetric accounting splits interactions equally. It describes two specific continuations, with one timed sample per cell. It does not estimate a population average.

| FullTree minus main | Continuation | Round count on matched tokens | Cost per round on matched tokens | Total |
|---|---:|---:|---:|---:|
| Resident | +1.157 s | −0.700 s | +1.093 s | +1.550 s |
| Capped | +0.332 s | −1.531 s | +2.959 s | +1.760 s |

### Where the time goes

* **Wide history copies.** On main's text, FullTree tried 31 wide passes and accepted 620 of 1,697 proposed tokens. Thirty required repair. Those passes took 1.212 s resident and 4.917 s capped. Repair itself added only 6.5 and 7.5 ms respectively. On FullTree's own text it accepted only 87 of 567 wide proposals across nine passes. Those passes took 354 ms resident and 1.453 s capped. Main stayed at eight target rows throughout both tapes. Wider batches can touch more cold expert weights. The timings measure the full verification pass and do not isolate PCIe time.
* **Vocabulary pruning.** On the 32K branch-order tape, main took 9.596 ms/round with pruning and 9.796 with `SEPPIA_PRUNED_UNEMBED=0`, two fresh processes per setting in ABBA order. Both took 1,141 rounds and scored 9,128 rows. That isolates about 0.20 ms, or 2% of a round. The fork's older pruned head assumes 2,304 hidden columns. Qwen4 uses 2,048 and a Q6_K head. An upstream transplant would also need to preserve the fork's BF16 winner, tie and checkpoint-logit contracts. This change was left out.
* **GPU tree handoff.** Main's normal serving trace contains `selector_tree_kernel`, `verify_accept_tree_greedy_kernel` and `commit_rec_all_layers_kernel`. The fork-only `off` switch does not disable main's native tree. Its GPU can read the pinned 10.73 GiB Engram table and mapped embedding, even with `--embed-host`. FullTree gathers Engram on the CPU and synchronizes before launching the target. A trial counting potential Windows pagefile growth as available commit registered 16 heads but failed at the next CUDA synchronization during startup. We discarded that change. No system memory settings changed.
* **Target and draft kernels.** Main's cooperative attention, sparse selection and draft attention take less GPU time in these samples. The fork also preserves the branch-specific addition order of expert outputs, a previous [accuracy-sensitive change](branch-order.md). We retained it. With `draft=int8`, [main's loader](https://github.com/sfumato-ai/seppia/blob/48f951d294d93f1acb1d93a2e8ab03cae82e7c53/src/models/common/dflash2.cpp#L1143-L1201) actually converts the draft attention output and MLP gate/up and down to INT4 in groups of 32 for these dimensions. We saw 15 `int4_g32_gemv_bf16_kernel` calls per interval across five layers. A separate [repack](https://github.com/sfumato-ai/seppia/blob/48f951d294d93f1acb1d93a2e8ab03cae82e7c53/src/models/common/dflash2.cpp#L1468-L1482) gives the draft a Q4 shortlist prefix and Q6_K hot tail when space permits. The trace showed both. The original fork keeps those draft projections INT8 and uses a Q6_K shortlist. These choices can change draft ranking and acceptance, so they were not folded into a scheduling experiment. Equal command lines do not imply equal kernel arithmetic.

### Draft and vocabulary controls

On **live 64K**, disabling vocabulary pruning changed the answer hash and raised the round count from 1,103 to 1,169. The rate fell from 380.73 to 355.61 tok/s. The live difference mixes the generated text with the kernel change. The 0.20 ms estimate above comes only from matching the 32K IDs.

On **fixed 64K**, we varied the draft loader in separate upstream diagnostic builds. The target model and tree verifier were unchanged. Each cell lists **rounds / ms per round / tok/s** with resident weights.

| Draft projections | Draft shortlist | Main continuation | Original FullTree continuation |
|---|---|---:|---:|
| INT8 | Q6_K | 1,083 / 10.178 / 371.5 | 1,216 / 10.119 / 332.8 |
| INT4 groups of 32 | Q6_K | 1,098 / 10.063 / 370.6 | 1,236 / 9.971 / 332.3 |
| INT4 groups of 32 | Q4 prefix and Q6_K tail | 1,103 / 9.706 / 382.5 | 1,238 / 9.618 / 343.9 |

With the Q6_K shortlist held fixed, grouped projections saved 0.115–0.148 ms per round but required 15–20 more rounds. Throughput was almost flat. Adding the compact shortlist saved another 0.353–0.357 ms per round, cost two to five more rounds and increased throughput by **3.2% and 3.5%**. Most of the net draft gain in this sequence came from the shortlist. These are single trials within main. We did not test the fourth combination or measure a FullTree port. Both changes affected proposals, so the fork retains its original draft arithmetic.

### Narrow verification profiles

The [Nsight Systems export](fork-decode-profile.csv) samples 64K live decode for about 1.25 s after the first delta. The following means are microseconds per complete narrow interval. We skip the first three selector intervals and require 80 hyperconnection combines. The five phases run from selector end to first kernel, head start, decision end, first repair kernel and next selector end. Kernel-family totals in the CSV can overlap. Node tracing substantially increases launch gaps. Use unprofiled measurements for speed comparisons.

| Trace | Intervals | Input gap | Layers | Head through decision | Gap to repair | Repair and draft |
|---|---:|---:|---:|---:|---:|---:|
| Main | 124 | 389 | 8,015 | 466 | 107 | 898 |
| Original FullTree | 108 | 1,111 | 8,287 | 688 | 97 | 1,015 |
| Overlapped FullTree | 105 | 1,411 | 8,190 | 696 | 122 | 1,050 |

The component means include GQA decode at 217 vs 293 µs, sparse selection at 162 vs 185 µs, routed expert down at 1,238 vs 1,351 µs and draft attention at 78 vs 115 µs, main vs original FullTree. Routed expert up was almost equal at 2,250 vs 2,253 µs. These traces used each engine's natural text. They identify candidate costs and cannot assign a causal speedup to each individual kernel.

## Fork changes and validation

### Overlap independent projections

[The projection change](https://github.com/harryzhou2000/seppia/commit/acce4815981e66c8797c68aea254e88f8954b16b) follows the two-stream schedule in [upstream #107](https://github.com/sfumato-ai/seppia/commit/c1b65fb) for eligible eight-row FullTree verification. It runs the 64-row Q8_0 beta/alpha projection alongside the Q5_K GDN QKVZ projection and convolution, then joins before the recurrent update. It also overlaps direct BF16 index projections with merged QSA QKV and its preparation. Both use the existing auxiliary stream and events. The prefill, off and TreeConv paths retain their previous schedule. No weights, reduction order, acceptance rules, graph buffers or CUDA kernel bodies change in this patch.

Across the complete sampled intervals, the overlap of GDN projections went from zero to 154 µs per round, and the overlap between QSA QKV and its index query went from zero to 222 µs. Running kernels concurrently can make each one take longer. The target layer interval dropped by only 97 µs on average. Tracing also increased the gap before the first kernel, so the overall traced interval grew. Actual speed comparisons below use unprofiled runs.

In a fresh-process 32K old → updated → updated → old comparison, rates were 377.429, 378.245, 379.746 and 377.633 tok/s. That is **377.53 → 379.00 tok/s, +0.39%**. All four had the same IDs, bytes, 1,037 rounds, 9,200 target rows, 17 wide checks and 22 direct copies. At 64K the same schedule took the main continuation from 367.52 to 368.89 tok/s and the FullTree continuation from 334.15 to 335.79. Treat these as small observations. The two new 32K samples alone span 1.50 tok/s.

The intermediate overlap-only build reproduced every original FullTree live response. Its 32K and 64K decode rates were 373.3 and 336.0 tok/s resident, 175.5 and 161.4 capped. The [live table](#results-on-the-updated-fork) instead reports fresh measurements from the final binary with the guard off and on.

The successful capped live trials peaked at 15,385 MiB for main and 15,261 MiB for each fork build. We excluded one original and three final default startup failures when Windows lacked enough memory to pin the final layer's experts. Retrying the original and final ordinary forks with the same budget and cache size succeeded with pageable uploader and decode I/O fallbacks. The overlap-only and guarded capped launches reported neither fallback. Single trials cannot distinguish a sub-percent scheduling effect from host pressure. Each run's diagnostics are in the [public data](fork-runs.json).

The capped fixed-token pairs were similarly close. On the 32K tape the original and overlap-only builds measured 172.87 and 173.34 tok/s, with no pageable staging warnings. The reverse order measured 172.98 updated and 172.57 original with pageable fallbacks. At 64K, main's text went from 161.60 to 161.96 tok/s and FullTree's from 160.53 to 161.00. The two engines still had different per-round costs. Overlap alone did not close the gap.

### History verification

An [intermediate experiment](https://github.com/harryzhou2000/seppia/commit/c9ec929fa607d04ca8324d9897bf153522932ec4) added a way to keep all matched suffixes within the eight-row decode graph. At 64K this gave 373.63 tok/s on the main tape and 338.50 on the FullTree tape. It changed both natural trajectories. Live rates were 373.32 and 351.27 tok/s at 32K and 64K. **It failed the accuracy gate.** Across 164 HumanEval tasks, 42 responses changed. Task 101 started passing and tasks 83 and 130 stopped passing. The score fell from 157 to 156 and aggregate decode fell from 901.7 to 730.5 tok/s. Long, correct copies are particularly valuable when the model repeats a function declaration and docstring.

The overlap-only live runs and resident timing pairs used this intermediate binary with its original wide policy enabled. The traced build and first capped 32K pair used the preceding projection commit. The rejected experiment used `SEPPIA_TREE_WIDE=0` at that revision only. The current branch removes that setting.

### Adaptive history backoff

[The new option](https://github.com/harryzhou2000/seppia/commit/a8eb7e60263749b3e9e32a75bc5e7632d1895467) is `SEPPIA_TREE_GUARD_HISTORY=1`. It preserves the ordinary policy at the beginning of each request. If two successive wide passes each retain fewer than half their rows, history matches temporarily use at most eight rows. Four complete direct copies in a row restore wide eligibility. A missed copy or a round without a direct copy resets that recovery count. There is no extra model call, host synchronization, or device allocation. This policy is opt-in because changing verification width can change generated tokens.

### Same executable with and without the guard

![Live and fixed throughput change when only the guard changes](fork-decode-guard.svg)

The live guard deferred 7 wide checks at 32K and 13 at 64K, restoring eligibility once and four times respectively. Each policy generated the same bytes at both budgets. At 32K, the longest non-overlapping repeated passage was 156 characters for main, 544 for ordinary FullTree and 596 for guarded FullTree. At 64K these lengths were 163, 173 and 295. None of the 64K responses repeated a 512-character window. The [copy detector](../../../scripts/hybrid_copies.py) measures exact repetition and says nothing about code quality.

We captured the guarded 64K output as a third reference and replayed all three 64K outputs on upstream main and on both policies of the final fork binary. The 32K reference is the historical [branch-order continuation](branch-order.md). The following cells are **tok/s** on fixed output IDs. At 32K resident the main entry averages the two pruning-enabled samples. Every other entry is one timed replay.

| VRAM | Output source | Main | Updated FullTree | Guarded FullTree |
|---|---|---:|---:|---:|
| 32 GiB | 32K branch order | 374.01 | 378.74 | 381.10 |
| 32 GiB | 64K main | 382.52 | 369.88 | 373.43 |
| 32 GiB | 64K FullTree | 343.92 | 336.22 | 336.84 |
| 32 GiB | 64K guarded | 375.56 | 366.19 | 366.61 |
| 16 GiB ceiling | 32K branch order | 174.62 | 172.68 | 174.33 |
| 16 GiB ceiling | 64K main | 172.42 | 161.98 | 166.77 |
| 16 GiB ceiling | 64K FullTree | 168.90 | 161.09 | 164.22 |
| 16 GiB ceiling | 64K guarded | 174.47 | 165.56 | 167.27 |

**Main won all six fixed 64K comparisons.** On its own 64K text, the guard reduced FullTree's wide passes from 31 to 16. With expert offload, time spent in those passes fell from 4.926 s to 2.326 s. The guard also increased the total round count from 1,012 to 1,047. Net throughput rose 3.0%. On the original FullTree text, wide passes fell from nine to four and total rounds rose from 1,192 to 1,203. On the guarded text the corresponding counts were 19 to 15 and 1,058 to 1,069. For each policy and recording, both budgets produced identical counts of rounds, target rows, wide passes and accepted wide proposals.

The guard increased measured throughput on every fixed output relative to the same executable with the option off. The gains ranged from 0.11% to 0.96% resident and 0.95% to 2.96% capped. Some are within the spread of repeated baseline trials. At 32K capped the live ranking reversed on fixed output, with only 0.29 tok/s between main and guarded FullTree.

The same [symmetric accounting](#crossover-at-64k--8k) applied to the updated binaries gives the following **seconds for 4,095 tokens**. Each pair uses both engines on the two natural continuations of that pair. Negative numbers favor the guard.

| Guarded minus reference | VRAM | Continuation | Round count | Cost per round | Total |
|---|---|---:|---:|---:|---:|
| Updated FullTree | 32 GiB | −0.992 | +0.114 | −0.131 | −1.010 |
| Updated FullTree | 16 GiB ceiling | −0.571 | +0.243 | −0.611 | −0.939 |
| Upstream main | 32 GiB | +0.201 | −0.594 | +0.857 | +0.465 |
| Upstream main | 16 GiB ceiling | −0.176 | −1.306 | +2.214 | +0.732 |

Compared with ordinary FullTree, the different continuation accounted for **98% of the resident saving and 61% of the capped saving**. The net saving on matched tokens was 0.018 s resident and 0.368 s capped. Against main, the guard still needed fewer rounds on each fixed 64K continuation but spent more time per round. For example, on the guarded text under the cap it ran 1,069 rounds at 22.90 ms against main's 1,131 at 20.75 ms. These numbers include different diagnostic hooks across engines. The on/off comparison within FullTree uses the same hook.

### Accuracy and compatibility

The final serving build matched all 164 original FullTree response hashes with the guard off and on at both budgets. All four trials passed **157/164**. With tree mode off it matched all 164 stock hashes and passed **154/164**. This is a single nearly deterministic greedy pass per setting, with thinking off, 8,192 context and a maximum of 512 output tokens. Only programs with exactly matching hashes reuse earlier isolated verdicts. A changed program is graded inside a resource-limited, network-disabled Docker container if no verdict is cached. The guard did not suppress any proposals on HumanEval. That gate confirms compatibility on these short prompts. It cannot establish long-context correctness when the policy intervenes.

| Final serving configuration | VRAM | HumanEval pass@1 | Changed responses vs respective baseline | Median TTFT | Aggregate decode |
|---|---|---:|---:|---:|---:|
| Tree off | 32 GiB | 154/164 | 0 | 71.8 ms | 644.7 tok/s |
| FullTree | 32 GiB | 157/164 | 0 | 66.2 ms | 896.9 tok/s |
| Guarded FullTree | 32 GiB | 157/164 | 0 | 66.7 ms | 897.9 tok/s |
| FullTree | 16 GiB ceiling | 157/164 | 0 | 147.9 ms | 595.5 tok/s |
| Guarded FullTree | 16 GiB ceiling | 157/164 | 0 | 149.4 ms | 595.2 tok/s |

Tree off references the original v0.6.4 behavior. The [unmodified newer main](fork.md#upstream-main-at-48f951d) independently scored 154/164 with a different set of answers. Both capped FullTree suites peaked at 15,285 MiB with 172/256 expert slots per layer because HumanEval uses the shorter window. Aggregate decode divides total tokens after the first token of each task by total time after those tokens arrived.

The native build passed strict performance lint, 37 CPU tests and six selected GPU suites including Qwen4, draft, GDN, attention and MoE. The [register audit](fork-resources.csv) on 53 SM89 kernel variants was unchanged, with no local storage, stack or SASS spill instructions. The new CPU case checks both the backoff trigger and recovery. The default and guarded live builds used normal serving executables. The replay header is confined to separate test binaries.

## Reproduce the experiment

Check the [redacted rows](fork-runs.json), arithmetic, graph fallbacks and chart without a GPU, weights or private continuations. Add `--render` to the final command to regenerate both SVGs.

~~~powershell
python -I -S scripts/fork_results.py
python -S scripts/fork_evidence.py
python -S scripts/fork_decode.py
~~~

For new measurements, use the [workload and Windows build instructions](fork.md#reproduction) and [branch-order 32K recording](branch-match-reproduction.md#prepare-the-runs). Build separate Release SM89 executables for each revision, one ordinary and one diagnostic. Keep the normal serving executable free of the replay header. Use a fresh process per trial and fresh tags on reruns. Never run two workers on the same tape directory concurrently.

* Build the [unmodified main control](fork.md#reproduce-the-upstream-comparison) at `48f951d`. The script below reads that revision from the local Git history and writes a **new** directory for its diagnostic companion. It validates each insertion site. The pinned upstream checkout and serving binary are untouched.
* Build the old fork at `973629b` and the updated fork at `c9ec929` with the [fork replay header](fork.md#reproduction) in separate trees. The example uses `$old` and `$new` for their respective build roots, with `seppia.exe` in the ordinary build and `test-replay.exe` in the corresponding `-replay` directory.
* Set `$tipSrc` and `$tipExe` to the separate upstream clone and ordinary executable. Start in the benchmark root in an x64 VS 2022 developer shell with CUDA 13.5, Ninja and no experiment overrides.

~~~powershell
$py = '.venv/Scripts/python.exe'
$old = 'C:/build/old-tree'
$new = 'C:/build/new-tree'
$diag = 'C:/build/main-diagnostic'
$mainRev = '48f951d294d93f1acb1d93a2e8ab03cae82e7c53'
$oldRev = '973629b90e31354250baa7895b6e56dbeafc5c34'
$newRev = 'c9ec929fa607d04ca8324d9897bf153522932ec4'
& $py scripts/main_replay.py $tipSrc "$diag-src"
cmake -S "$diag-src" -B $diag -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
cmake --build $diag --target seppia -j 6
$mainTape = "$diag/main-replay.exe"
Copy-Item "$diag/seppia.exe" $mainTape
$oldTape = "$old-replay/test-replay.exe"
$newTape = "$new-replay/test-replay.exe"
& $py scripts/fork_bench.py replay off fork-recm $mainTape --revision $mainRev --record --tape main64
& $py scripts/fork_bench.py replay fulltree fork-recf $oldTape --revision $oldRev --record --tape tree64
~~~

Recording first checks the original live stream hash. Existing tapes must match. Replay checks every emitted ID and the streamed bytes. The exporter additionally checks the ID digest, the exact cache hit and the request and output lengths. We excluded a repeated 32K upstream request that parked 40,991 tokens instead of reusing 32,790. All reported upstream replay cells use fresh servers.

~~~powershell
foreach ($budget in 'resident','cap') {
    $extra = @()
    if ($budget -eq 'cap') { $extra = @('--fixed','--budget','14848') }
    foreach ($tape in 'main64','tree64') {
        & $py scripts/fork_bench.py replay off "fork-m-$budget-$tape" $mainTape --revision $mainRev --tape $tape @extra
    }
    & $py scripts/fork_bench.py live off "fork-m-$budget-live" $tipExe --revision $mainRev --depth 32 64 @extra
    if ($budget -eq 'cap') {
        $env:SEPPIA_TREE_PACK_FP8 = '0'
        $env:SEPPIA_TREE_PACK_GDN = '0'
        $env:SEPPIA_TREE_PACK_HC = '0'
    }
    foreach ($v in 'old','new') {
        $rev, $exe, $test = $oldRev, "$old/seppia.exe", $oldTape
        if ($v -eq 'new') { $rev, $exe, $test = $newRev, "$new/seppia.exe", $newTape }
        & $py scripts/fork_bench.py live fulltree "fork-$v-$budget-live" $exe --revision $rev --depth 32 64 @extra
        foreach ($tape in 'path','main64','tree64') {
            & $py scripts/fork_bench.py replay fulltree "fork-$v-$budget-$tape" $test --revision $rev --tape $tape @extra
        }
    }
    & $py scripts/fork_bench.py he fulltree "fork-updated-$budget-he" "$new/seppia.exe" --revision $newRev @extra
}
~~~

In a clean shell, check the fork's `off` policy with `he off`. For the upstream head comparison, replay `path` on the main diagnostic build in the order default, disabled, disabled, default. Set `SEPPIA_PRUNED_UNEMBED=0` only in the two middle processes. For the projection comparison, replay `path` in the order old, updated, updated, old. Use separate tags for each process. The `fork-x` prefix on the published trials requests the extra direct-copy and wide acceptance counters in the exporter. Use `scripts/fork_results.py --collect TAG ...` on completed local tags. To reproduce the rejected screen at `c9ec929`, set `SEPPIA_TREE_WIDE=0` in a separate process and repeat the two 64K replays, live depths 32 and 64 and the HumanEval run. Use `--experiment` for the last command. The current harness saves the measurement and exits with a failure for scores below 157. The result is excluded from release qualification. Without tags, `--collect` requires **all** of the historical private logs.

To isolate the two draft repacks as a pair, run `scripts/main_replay.py` again with `--plain-draft` and a new destination. Build the separate export exactly as above. Repeat the resident main64 and tree64 replays with this diagnostic executable. Check the loader marker `[replay-draft] projections=int8 shortlist=q6_k`. For the live head control, use the original ordinary upstream serving executable with `SEPPIA_PRUNED_UNEMBED=0` and `--depth 64` in a fresh process. Unset the variable afterwards.

For the intermediate draft control, use `--q6-shortlist` instead of `--plain-draft` in another fresh export. That preserves grouped INT4 projections. The two flags are mutually exclusive. Both controls modify only the draft loader and scratch estimator as needed, in addition to the common replay instrumentation.

For the final branch, build ordinary and replay executables at `a8eb7e60263749b3e9e32a75bc5e7632d1895467` with the same CMake settings in a separate pair of directories. Example commands follow for a fresh shell. The two original 64K tapes and the 32K branch-order tape must already be present. Use different tags for repeats.

~~~powershell
$py = '.venv/Scripts/python.exe'
$mainRev = '48f951d294d93f1acb1d93a2e8ab03cae82e7c53'
$mainTape = 'C:/build/main-diagnostic/main-replay.exe'
$rev = 'a8eb7e60263749b3e9e32a75bc5e7632d1895467'
$serve = 'C:/build/guard/seppia.exe'
$test = 'C:/build/guard-replay/test-replay.exe'
& $py scripts/fork_bench.py he off fork-xrepeat-off $serve --revision $rev
& $py scripts/fork_bench.py he fulltree fork-xrepeat-default $serve --revision $rev
& $py scripts/fork_bench.py live fulltree fork-xrepeat-default-live $serve --revision $rev --depth 32 64
$env:SEPPIA_TREE_GUARD_HISTORY = '1'
& $py scripts/fork_bench.py he fulltree fork-xrepeat-he $serve --revision $rev
& $py scripts/fork_bench.py live fulltree fork-xrepeat-live $serve --revision $rev --depth 32 64
& $py scripts/fork_bench.py replay fulltree fork-xrepeat-record $test --revision $rev --record --tape guard64
foreach ($tape in 'path','tree64','main64','guard64') {
    & $py scripts/fork_bench.py replay fulltree "fork-xrepeat-$tape" $test --revision $rev --tape $tape
}
Remove-Item -LiteralPath Env:SEPPIA_TREE_GUARD_HISTORY
foreach ($tape in 'path','tree64','main64','guard64') {
    & $py scripts/fork_bench.py replay fulltree "fork-xrepeat-default-$tape" $test --revision $rev --tape $tape
}
& $py scripts/fork_bench.py replay off fork-xrepeat-main $mainTape --revision $mainRev --tape guard64
~~~

For constrained repeats use `--fixed --budget 14848` and disable the three packs only on the fork. Record each continuation once, resident. The `guard64` capture must reproduce the published guarded live digest. Verification of the published tags is independent of the private local runs. The [test adapter](../../../scripts/main_replay.py) uses pinned source matches, so other upstream commits need a separate review.

For [Nsight Systems profiling](fork.md#reproduction), use the node trace command there with `--depth 64 --tokens 512 --trace`, a 1.25 s capture after the first streamed delta and `--export=sqlite`. Use stems `fork-xtraceup`, `fork-xtraceft` and `fork-xtracesplit` for the normal main, old fork and [overlap-only build](https://github.com/harryzhou2000/seppia/commit/acce4815981e66c8797c68aea254e88f8954b16b). Run `python -S scripts/fork_decode_profile.py --export <trace-directory>`. The overlap columns intersect execution intervals of corresponding GDN QKVZ and beta/alpha launches in 30 layers, and QSA QKV and index queries in ten layers. They use the kernel names and grid sizes of these pinned binaries. The profiler files, generated text, token IDs, local settings and model files stay outside Git.
