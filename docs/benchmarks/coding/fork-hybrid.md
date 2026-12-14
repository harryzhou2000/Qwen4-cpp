# Seppia hybrid on Qwen4 IQ4 · RTX 4080

**Keep guarded FullTree for the 157/164 HumanEval gate.** Switching upstream main from plain DFlash2 to hybrid closed 95% of the observed resident HumanEval decode gap to guarded FullTree. It raised throughput by 23.3% with resident experts and 6.5% under the 16 GiB ceiling. Both upstream modes passed 154 tasks. Hybrid had the highest resident rate on the fixed 32K Django response among the three baselines. Its live responses were slower than plain main at both depths.

The [experimental branch](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-hybrid) keeps all switches off by default. None of the experiments met the gate. The most promising change preserved every upstream hybrid HumanEval answer and reduced the cost of some 64K verification rounds. Its [481 tok/s live result](#checking-the-live-speedup) included a 2,254-character repetition in both trials.

![HumanEval and Django measurements with resident and cached experts](fork-hybrid.svg)

## Which hybrid did we test?

We used the same upstream [80587d0](https://github.com/sfumato-ai/seppia/commit/80587d00cd27459cfc9cb71cd83437133e5ad1a9) binaries as in the [earlier comparison](fork-shortlist.md). Main here means explicit `--drafter dflash2 --draft-tokens 7`. Hybrid means **`--drafter hybrid` with the DFlash2 checkpoint and no explicit draft length**. The server identified itself as `DFlash2 + Suffix drafter`. We supplied no external corpus. Explicitly requesting seven tokens also [limits suffix proposals to seven](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/common/suffix.h#L175-L178), which disables the wide verification path. Omitting the override keeps seven neural predictions plus the anchor. Upstream's [hybrid policy](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/common/dflash2.cpp#L862-L915) can verify 16, 32, 64 or 128 rows when reusing history.

FullTree means the [10a6419 fork](https://github.com/harryzhou2000/seppia/tree/10a641989de8749d2bea1cf07d1dfa6ad72a118c) with `SEPPIA_QWEN4_TREE=fulltree`, `SEPPIA_TREE_GUARD_HISTORY=1` and the original Q6_K draft shortlist. The separate history probe is off. FullTree includes history matching with `--drafter dflash2`. Its wide passes stop at 64 rows. The three optional weight packs are off under the ceiling. See the [FullTree controls](fork-decode.md) for guard behavior and the earlier experiment without wide passes.

Every baseline used the same Unsloth UD-IQ4_XS GGUF with Q4_K expert down projections, host embeddings, `dense=bf16,kv=fp8,draft=int8`, five draft layers, an eight-row neural block and a 2,048-token ring. The PLE key and value projections use BF16. Both keep the 10.73 GiB IQ4_NL Engram table in host RAM. Upstream reads pinned rows from the GPU via UVA. FullTree gathers them on the CPU. The drafter setting is explicitly INT8. [Upstream repacks](fork-shortlist.md#what-still-costs-more) attention output and MLP projections to grouped INT4 and the shortlist prefix to Q4 with a Q6_K tail. FullTree uses INT8 projections and a Q6_K shortlist. The two upstream baselines isolate the drafter mode. FullTree also changes the execution path and arithmetic.

## HumanEval

Each row uses one nearly deterministic greedy completion per problem, thinking off, a fresh 8,192-token context and at most 512 generated tokens. The [grader](../../../scripts/he_grade.py) reuses matching program hashes and runs new programs in isolated Docker containers. Median TTFT ends at the first streamed token. Aggregate decode counts tokens after the first divided by the corresponding total seconds.

| Budget | Configuration | Pass@1 | Median TTFT ms | Decode tok/s |
|---|---|---:|---:|---:|
| Resident | Main | 154/164 | 75.2 | 723.0 |
| Resident | Hybrid | 154/164 | 72.6 | 891.6 |
| Resident | Guarded FullTree | **157/164** | 68.5 | **901.2** |
| 16 GiB | Main | 154/164 | 147.8 | 554.8 |
| 16 GiB | Hybrid | 154/164 | 150.8 | 590.7 |
| 16 GiB | Guarded FullTree | **157/164** | 147.9 | **598.9** |

All three configurations matched their own 164 response and verdict hashes across budgets. Hybrid gained task 130 and lost 108 compared with plain main. Guarded FullTree gained 12, 83, 108 and 118 and lost 132 compared with hybrid. A three-task difference on this suite does not establish a general accuracy advantage.

Two resident controls used unmodified upstream. Keeping `--draft-tokens 7` with hybrid scored **151/164 at 728.2 tok/s**. Allowing the normal wide policy but disabling target vocabulary pruning with `SEPPIA_PRUNED_UNEMBED=0` scored **154/164 at 879.1 tok/s** and matched all the hybrid responses. Changing speculative batches can change greedy results when logits are close.

## Django 10554

Each cell is **cached TTFT in ms / decode tok/s**. Each fresh prime started at zero hits for live requests. The follow-up reused 32,790 or 65,558 tokens and added 8,205. The [input builder](../../../scripts/coding_inputs.py) uses a SWE-bench Verified issue and repository excerpts. Each 4,096-token live continuation contained only reasoning. We did not grade a Django solution. Each configuration reproduced its live text at both budgets. Hybrid's longest exact non-overlapping repetitions were 131 and 523 characters at 32K and 64K.

| Budget | Request | Main | Hybrid | Guarded FullTree |
|---|---|---:|---:|---:|
| Resident | Live 32K | 794 / 352.87 | 794 / 343.49 | 775 / **385.82** |
| Resident | Live 64K | 801 / **383.81** | 819 / 364.82 | 798 / 368.18 |
| Resident | Fixed 32K | 792 / 375.66 | 810 / **385.14** | 760 / 380.22 |
| Resident | Fixed 64K · main | 842 / **384.30** | 826 / 382.66 | 778 / 372.18 |
| Resident | Fixed 64K · guard | 833 / **376.23** | 829 / 376.04 | 758 / 367.42 |
| 16 GiB | Live 32K | 2,445 / 177.16 | 2,436 / 168.14 | 2,424 / **180.25** |
| 16 GiB | Live 64K | 2,411 / **172.77** | 2,392 / 162.67 | 2,386 / 167.81 |
| 16 GiB | Fixed 32K | 2,477 / 174.50 | 2,452 / 173.87 | 2,410 / **175.22** |
| 16 GiB | Fixed 64K · main | 2,502 / **172.51** | 2,483 / 168.81 | 2,442 / 166.93 |
| 16 GiB | Fixed 64K · guard | 2,469 / **174.58** | 2,455 / 169.91 | 2,440 / 167.74 |

The fixed rows use the [previous 32K branch-order and two 64K continuations](fork-shortlist.md#comparing-identical-outputs). The diagnostic adapters substitute the recorded target winners while the network, acceptance, state commit and streaming still run. We verify every ID and the streamed text hash. Only ordinary binaries served live requests and HumanEval. Branch and upstream replay use the same adapter. FullTree uses a separate host adapter. For guarded FullTree we averaged the two recorded trials on main's 64K output at each budget and on guarded 64K text under the ceiling. The remaining cells are single observations. Small changes in latency and throughput are inconclusive.

### How much does copying save?

The three fixed streams needed the same number of rounds and verified rows at both budgets for each configuration. Each pair below gives **plain main → upstream hybrid**.

| Output | Rounds | Target rows | Wide passes | Resident ms/round | 16 GiB ms/round |
|---|---:|---:|---:|---:|---:|
| 32K | 1,141 → 1,051 | 9,128 → 9,632 | 0 → 31 | 9.55 → 10.12 | 20.57 → 22.41 |
| 64K · main | 1,103 → 1,027 | 8,824 → 9,408 | 0 → 43 | 9.66 → 10.42 | 21.52 → 23.62 |
| 64K · guard | 1,131 → 1,058 | 9,048 → 9,744 | 0 → 36 | 9.62 → 10.29 | 20.74 → 22.78 |

At 32K the 7.9% reduction in rounds outweighed the 5.9% increase in time per round with resident experts. At 64K the two effects nearly canceled. With the ceiling, hybrid was 0.4%, 2.1% and 2.7% slower on the same tokens. A wider pass can require more expert transfers. These timings do not isolate PCIe traffic.

### Hardware and limits

All measurements used one modified 32 GiB RTX 4080 on native Windows with CUDA 13.5 SM89 builds. The servers reported CUDA Graphs enabled for decode and speculation. They disabled L2 hints because the reported runtime was 13.3 and the feature requires 13.4. The 16 GiB test uses `--vram-budget 14848mb --no-kv-grow`. With fixed 536,576-token KV it keeps 90 of 256 expert slots per layer across 40 layers. The shorter HumanEval context permits 172. The largest sampled board usage among the three capped baselines was 15,351 MiB. Sampling can miss short peaks. A software budget cannot reproduce all properties of a physical 16 GiB card. The 3060 did no inference work for this study.

The capped FullTree HumanEval run reported pageable host memory and disabled host parking. Upstream reported host cache eviction on capped HumanEval. The prior FullTree live runs disabled parking and the capped one also reported unpinned uploads. All measured follow-ups had the requested prefix hits. See the [earlier host conditions](fork-shortlist.md#what-was-held-fixed) for reused measurements. We reused 21 runs from the earlier study, including plain main on the same commit. We added 47 runs. The historical and new upstream runs used identical executable hashes within each measurement type.

## Experiments on the upstream base

These resident tests start directly from `80587d0`. We kept upstream's attention, router, tree construction, GPU PLE gather and graph machinery. Each stage has a control with its experimental switches off. All three controls reproduced every upstream hybrid answer, extracted program and verdict. The 32K and 64K fixed controls also reproduced the upstream round and row counts. The [switch reference](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-hybrid/docs/QWEN4_HYBRID.md) gives the exact environment variables.

1. [Copy widths and draft packing](https://github.com/harryzhou2000/seppia/commit/78a52840e49ff4274346f39d015260f959ecd61b). **Fit** takes 7, 15, 31 or 63 available tokens after a match of at least 12, without padding. **Fit + guard** backs off to seven after two wide passes that each keep less than half their rows. Four consecutive complete seven-token copies restore wide eligibility. The two draft precision switches independently retain the Q6_K shortlist and INT8 attention-output and MLP projections. They leave target quantization unchanged.
2. [Branch-local expert sums](https://github.com/harryzhou2000/seppia/commit/b9f8314e476476ed4a1a0dc900b09b0ca9b08ed5). Each eight-row tree verification uses the existing device ancestor mask to sum expert contributions as if each path were run separately. The Q4_K weights and BF16 matrix multiply stay the same. The placement of FP32 additions changes. We tested this alone, with the guarded copy policy, with both draft precision switches and with all three.
3. [Guard alone](https://github.com/harryzhou2000/seppia/commit/2d0aaff058e78f56e57e36e3e1227be317087b5b). **Backoff** keeps upstream's adaptive widths and padding until two poorly accepted wide passes. This separates the cost of continuing to copy from the choice of copy length.

### HumanEval screen

Changed counts compare whole response hashes against unmodified hybrid. Each suite has one greedy completion per task. The fastest rates here come from different outputs. See the fixed continuations below for the cost of generating identical tokens.

| Build | Setting | Pass@1 | Changed | Median TTFT ms | Decode tok/s |
|---|---|---:|---:|---:|---:|
| 78a5284 | Options off | 154 | 0 | 73.8 | 895.9 |
| | Fit | 151 | 35 | 73.1 | 928.2 |
| | Fit + guard | 151 | 35 | 74.6 | 933.8 |
| | Q6_K head | 154 | 15 | 72.8 | 871.4 |
| | INT8 projections | 153 | 10 | 70.4 | 874.4 |
| | Both draft changes | 152 | 16 | 71.6 | 862.1 |
| b9f8314 | Options off | 154 | 0 | 73.9 | 891.9 |
| | Branch sums | 153 | 7 | 74.4 | 888.4 |
| | Branch sums + fit + guard | 152 | 34 | 75.6 | 922.2 |
| | Branch sums + both draft changes | 153 | 17 | 74.6 | 868.3 |
| | Branch sums + both draft changes + fit + guard | 153 | 38 | 74.4 | 894.9 |
| 2d0aaff | Options off | 154 | 0 | 70.7 | 889.9 |
| | Backoff | 154 | 0 | 70.6 | 890.0 |

Fit and fit + guard produced identical answers, losing 75, 130 and 132. Keeping only the Q6_K shortlist regained 108 and lost 132. Branch sums alone lost 130. Combining branch sums and both draft changes regained 108 but lost 130 and 132. The earlier [branch-order result](branch-order.md) came from a different engine base. Matching the summation order and draft precision here did not recover FullTree's score.

### Fixed continuations on the branch

Each cell gives **cached TTFT in ms / decode tok/s** for 4,096 identical output IDs. Compare each change to the control from its own build. The 64K main cells for the first control and fit + guard average two trials in opposite orders. All other cells are single trials. We limited the additional branch experiments to resident experts because no option passed the accuracy gate.

| Build and policy | Fixed 32K | Fixed 64K · main | Fixed 64K · guard |
|---|---:|---:|---:|
| 78a5284 options off | 789 / 380.52 | 817 / 380.77 | 817 / 372.72 |
| Fit | 786 / 378.82 | 837 / 365.49 | — |
| Fit + guard | 812 / 380.62 | 819 / 385.60 | 824 / 379.83 |
| 2d0aaff options off | 790 / 381.78 | 810 / 372.32 | 823 / 372.58 |
| Backoff | 787 / 381.65 | 821 / 380.65 | 825 / 376.63 |

Fit alone verified 10,360 rows on main's 64K text, up from 9,408. With the guard it verified 9,128 rows, cutting wide passes from 43 to 11. The paired gains were 378.90 → 383.82 and 382.63 → 387.39 tok/s. Backoff alone reduced wide passes from 43 to 25 on main's text and 36 to 24 on guarded text. Total rounds rose from 1,027 to 1,061 and 1,058 to 1,080 respectively. The cheaper rounds yielded 2.2% and 1.1% higher throughput in those trials. The main-text controls themselves ranged from 372 to 383 tok/s across branch runs. That variation is large enough to warrant caution. The 32K result was flat.

### Checking the live speedup

We ran two resident pairs in opposite orders on `2d0aaff`. Both settings used `SEPPIA_KV_HOST_BUDGET=off` due to limited Windows commit headroom after resuming the campaign. This disables host parking of inactive requests. The active GPU cache still reused exactly 32,790 and 65,558 tokens. All four settings and depths reproduced their own stream hashes in the reverse run. Both control hashes matched upstream hybrid with automatic parking.

| Cached depth | Policy | Mean TTFT ms | Mean tok/s | Rounds | Longest repeat, characters |
|---|---|---:|---:|---:|---:|
| 32K | Options off | 787 | 341.01 | 1,227 | 131 |
| 32K | Backoff | 789 | 358.51 | 1,196 | 88 |
| 64K | Options off | 809 | 364.94 | 1,073 | 523 |
| 64K | Backoff | 808 | 481.24 | 797 | **2,254** |

At 64K the backoff response contained 3,699 duplicate 512-character windows. None appeared in the input. The [copy detector](../../../scripts/hybrid_copies.py) counts overlapping windows and separately measures the longest non-overlapping repeat. The control had 12 duplicate windows. Different generated text made verification easier, so the 31.9% higher live rate overstates the improvement on equal work. At 32K the 5.1% live increase also disappeared with identical output. Keep backoff experimental. Use guarded FullTree when the gate applies, upstream hybrid for short code generation if 154 passes suffice, and plain upstream DFlash2 for the measured 64K Django case if that same accuracy trade-off is acceptable.

## Reproduction

The [run manifest](fork-runs.json) contains the source revisions, executable hashes, budgets, flags, telemetry, task-level changes and stream digests. The [comparison script](../../../scripts/fork_hybrid.py) reads the historical task hashes, rebuilds each suite digest and checks the matched runs and chart. The following offline commands need Python 3.11 or newer. Omit `--render` for a byte-for-byte check without writing the SVG.

~~~powershell
$py = '.venv/Scripts/python.exe'
& $py -I -S scripts/fork_results.py
& $py -X utf8 -S scripts/fork_hybrid.py --render
& $py -X utf8 -S scripts/fork_hybrid.py
~~~

The 68 entries comprise 21 complete HumanEval suites, 10 live servers with two depths each and 37 fixed continuations. For a GPU repeat, prepare the [model, workload, grader and build environment](fork.md#reproduction), then record [the 32K IDs](branch-match-reproduction.md#prepare-the-runs) and [the two 64K continuations](fork-decode.md#reproduce-the-experiment) from the original sources. The checker rejects mismatched IDs or text. We keep the weights, generated text, ID files and binaries out of Git.

Use a separate clone of [the Seppia fork](https://github.com/harryzhou2000/seppia) containing both `codex/qwen4-hybrid` and `codex/qwen4-geforce`. Build Release with VS 2022, Ninja and CUDA 13.5 targeting SM89. Put each ordinary binary under `<builds>/<full commit>/seppia.exe`. Name its separately built diagnostic companion `test-replay.exe` in that same directory. Only the diagnostic binaries substitute target winners.

| Revision | Ordinary runs | Diagnostic source |
|---|---|---|
| `80587d00cd27459cfc9cb71cd83437133e5ad1a9` | Plain main and upstream hybrid | [main_replay.py](../../../scripts/main_replay.py) |
| `10a641989de8749d2bea1cf07d1dfa6ad72a118c` | Guarded FullTree | [FullTree replay header](fork.md#reproduction) |
| `78a52840e49ff4274346f39d015260f959ecd61b` | Widths, guard and draft packing | main_replay.py |
| `b9f8314e476476ed4a1a0dc900b09b0ca9b08ed5` | Branch-local kernel and combinations | No replays used |
| `2d0aaff058e78f56e57e36e3e1227be317087b5b` | Backoff alone | main_replay.py |

For each row using `main_replay.py`, export a fresh source directory and compile it independently. The script checks the exact edit sites. The local builds reused unchanged compiled objects with matching flags and dependencies. Independent builds may differ in executable hash.

~~~powershell
$src = 'C:/src/seppia'
$bins = 'C:/builds'
$rev = '2d0aaff058e78f56e57e36e3e1227be317087b5b'
$diag = "C:/src/replay-$rev"
& $py scripts/main_replay.py $src $diag --revision $rev
cmake -S $diag -B "$diag/build/sm89" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
cmake --build "$diag/build/sm89" --target seppia -j 6
Copy-Item "$diag/build/sm89/seppia.exe" "$bins/$rev/test-replay.exe"
~~~

The [repeat driver](../../../scripts/repeat_fork.py) clears inherited Seppia options, applies the recorded settings and prints commands by default. The first example lists all study runs. The following examples preserve the paired run order for the 64K interventions. Add `--execute` to the selected command to run it. Give each repeat a fresh suffix. Run one server at a time because the replay adapter shares a request file.

~~~powershell
$tags = & $py -X utf8 -S scripts/fork_hybrid.py --tags
& $py scripts/repeat_fork.py $bins @tags --suffix check
& $py scripts/repeat_fork.py $bins fork-zbmr fork-zomr fork-zomr2 fork-zbmr2 --suffix fixed
& $py scripts/repeat_fork.py $bins fork-zrolr fork-zralr fork-zralr2 fork-zrolr2 --suffix live
~~~

The direct harness saves an experimental HumanEval result before exiting with code 3 below 157. The repeat driver accepts that exit only for a published below-gate experiment with the same reconstructed digest. Upstream reference runs use the separate `--upstream-reference` mode. A repeat reproducing a failed gate remains a failed candidate.

### Kernel checks

The branch passed strict performance lint, all 37 CPU tests and four GPU suites on this 4080. See the [build and test commands](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-hybrid/docs/QWEN4_HYBRID.md#validation). The GPU test matched all 40 path outputs bitwise against separate ancestor batches. A cancellation case ensured the comparison could detect changing the addition order. The [SM89 audit](fork-hybrid-resources.csv) found 127 registers per thread and 44,624 bytes of shared memory for the ordered kernel, versus 119–121 and 44,560 for the standard one. All six variants had 32 static BF16 HMMA instructions and zero stack bytes, local bytes or local load/store instructions. The assembler reported zero spills. These results cover the tested SM89 shapes only.

To regenerate the audit, set `$env:NVCC_APPEND_FLAGS='-Xptxas=-v'` before a clean native build of the last branch revision, save its combined compiler output and run the following from the benchmark repository with `cuobjdump` on PATH.

~~~powershell
& $py -X utf8 -S scripts/fork_hybrid.py --audit C:/src/seppia/build/sm89 C:/builds/sm89.log
~~~
