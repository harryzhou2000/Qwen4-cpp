# Qwen4 on the RTX 4080 · what the draft shortlist saved

**Keep guarded FullTree with its Q6_K draft shortlist.** On this Django case it led live decode at 32K with resident experts. Upstream main still led at 64K under both memory budgets. A new history probe improved some fixed-output results but produced a long repetition at 64K. The faster Q4 draft kernel required more verification rounds for the same tokens. All four new controls are opt-in on the [Seppia fork](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce).

On the same 64K output IDs, the probe changed throughput by **−0.17% to +0.63% resident** and **+1.07% to +2.40% capped** relative to guarded FullTree. It still trailed upstream by 1.6–2.5%. Those small fixed-output gains under the ceiling did not translate into a clear live speedup at 64K.

![Live and fixed-output decode rates at both memory budgets](fork-shortlist.svg)

## Live requests

Each cell shows **cached TTFT in ms / output tok/s**. A fresh server ran 32K then 64K for each setting. Each prime started with zero cache hits and was followed by a separate 8K request. TTFT ends at the first streamed reasoning token. The 4,096-token replies contained reasoning only. No Django solution was graded.

| Budget | Cached + new | Upstream main | Guarded FullTree | Guarded + probe |
|---|---|---:|---:|---:|
| Resident | 32K + 8K | 794 / 352.9 | 775 / **385.8** | 758 / 352.6 |
| Resident | 64K + 8K | 801 / **383.8** | 798 / 368.2 | 777 / 378.1¹ |
| 16 GiB ceiling | 32K + 8K | 2,445 / 177.2 | 2,424 / 180.2 | 2,435 / **181.1** |
| 16 GiB ceiling | 64K + 8K | 2,411 / **172.8** | 2,386 / 167.8 | 2,374 / 167.9 |

¹ The probe's resident 64K answer repeated a **2,081-character** passage, with 1,570 duplicate 512-character windows absent from the input. It accepted 482 of 630 wide proposals. Guarded FullTree repeated at most 295 characters at this depth, upstream 163. The [copy detector](../../../scripts/hybrid_copies.py) finds exact, non-overlapping repeats. The chart flags passages of at least 1,024 characters. This warning cannot establish correctness. Bold marks the highest rate in each row. With one live run per setting, differences such as 167.8 vs 167.9 are too small to interpret.

With cached experts, the probe's longest repeats were 295 and 517 characters at 32K and 64K. The two budgets produced different continuations with the probe. Upstream and guarded FullTree each produced the same bytes at both budgets.

### What changed

[The revised probe](https://github.com/harryzhou2000/seppia/commit/10a641989de8749d2bea1cf07d1dfa6ad72a118c) keeps the original Q6_K draft head and eight-way draft attention. For a suffix matching the response or a source more than 2,048 tokens back, FullTree first verifies seven proposals with their anchor. A rejected proposal or a source discontinuity resets the run. Resident experts permit a 64-row pass once 32 consecutive rows from that source are confirmed. With an expert cache these matches stay narrow. Recent prompt copies keep their original wide eligibility, which matters on HumanEval. The existing history guard still applies.

Set these variables before launching the [normal fork server](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-geforce/docs/QWEN4_GEFORCE.md) to try the probe. Omit the last line for the guarded reference in a fresh shell.

~~~powershell
$env:SEPPIA_QWEN4_TREE = 'fulltree'
$env:SEPPIA_TREE_GUARD_HISTORY = '1'
$env:SEPPIA_TREE_PROBE_HISTORY = '1'
~~~

### What was held fixed

We pinned [sfumato-ai/seppia main at 80587d0](https://github.com/sfumato-ai/seppia/commit/80587d00cd27459cfc9cb71cd83437133e5ad1a9). The fork is based on v0.6.4. Tree-off parity refers to that original base. Main has its own speculative tree. All live and accuracy trials used ordinary serving binaries.

We used a modified 32 GiB RTX 4080, native Windows, CUDA 13.5 builds for SM89, Unsloth UD-IQ4_XS with Q4_K expert down projections, BF16 dense policy, FP8 KV, host embeddings and Engram, DFlash2 with seven predictions and a 2,048-token ring. The servers reported runtime 13.3 and disabled L2 hints. Upstream gathered the pinned 10.73 GiB Engram table through GPU unified virtual addressing. The fork used its ordinary CPU gather. The [Django workload](../../../scripts/coding_inputs.py) uses a real SWE issue, repository files and separate follow-up excerpts. Each live request reused 32,790 or 65,558 tokens and added 8,205. Decode measures the 4,095 tokens following the first over their elapsed streaming time.

The software ceiling uses fixed 536,576-token KV, `--vram-budget 14848mb --no-kv-grow` and disables the three optional FullTree packs. The engine keeps 90 of 256 expert slots per layer across 40 layers and pins 16.70 GiB of host memory for expert weights. HumanEval's 8,192-token window leaves room for 172 slots. The six live runs above peaked at 15,277 MiB capped and 23,589 MiB resident. Across all capped runs in this study the highest sampled usage was 15,393 MiB. This is a software limit on the modified board. Sampling can miss short peaks. These tests used only the 4080.

The capped guard used a pageable uploader for live requests and one reversed replay. Some runs also reported unavailable host KV parking or a pageable shortlist buffer. All measured follow-ups hit the intended prefix and retained the speculative graph. [Thirteen starts](fork-draft-startups.csv) stopped at layers 36–39 when Windows could not pin the next expert tensor while retaining 512 MiB of headroom. We stopped WSL and Docker for the final capped trials, including the 32K guard replay, the capped Q4 throughput tests and the reversed pair on guarded text. One 32K Q4 run was interrupted after priming. We repeated it in a fresh process. We excluded partial runs and kept the same budget, slots and memory checks. Host conditions differed between trials. See [per-run diagnostics](fork-runs.json).

## Comparing identical outputs

Each row fixes a saved 4,096-token continuation. The diagnostic path substitutes a known winner while the draft, target logits, acceptance checks, state repair and streaming still run. All output IDs and streamed bytes must match. The [replay adapters](fork-decode.md#crossover-at-64k--8k) differ between engines, so the cleanest comparisons toggle one option in the same binary.

| Budget | Output source | Upstream tok/s | Guarded tok/s | Probe tok/s | Probe vs guarded |
|---|---|---:|---:|---:|---:|
| Resident | 32K branch order | 375.66 | **380.22** | 376.73 | −0.92% |
| Resident | 64K upstream | **384.30** | 372.18 | 374.54 | +0.63% |
| Resident | 64K guarded | **376.23** | 367.42 | 366.80 | −0.17% |
| 16 GiB ceiling | 32K branch order | 174.50 | 175.22 | **175.95** | +0.42% |
| 16 GiB ceiling | 64K upstream | **172.51** | 166.93 | 168.72 | +1.07% |
| 16 GiB ceiling | 64K guarded | **174.58** | 167.74 | 171.77 | +2.40% |

**Why fewer wide passes sometimes helped.** On upstream's fixed 64K text the guard made 16 wide checks and had to repair 15. The probe required more rounds but evaluated fewer target rows. Under the ceiling it eliminated 2.32 s of wide verification. Extra narrow work consumed most of that saving.

| Budget | Engine | Rounds | Rows scored | Wide passes | ms/round |
|---|---|---:|---:|---:|---:|
| Resident | Upstream | 1,103 | 8,824 | 0 | 9.661 |
| Resident | Guarded | 1,047 | 9,067 | 16 | 10.509 |
| Resident | Probe | 1,082 | 8,811 | 3 | 10.105 |
| 16 GiB ceiling | Upstream | 1,103 | 8,824 | 0 | 21.521 |
| 16 GiB ceiling | Guarded | 1,047 | 9,067 | 16 | 23.430 |
| 16 GiB ceiling | Probe | 1,092 | 8,726 | 0 | 22.226 |

On that text the probe saved **69 ms resident** and **260 ms capped** over the guard. With resident experts, cheaper rounds saved 430 ms and extra rounds cost 361 ms. With the ceiling, those effects were 1,287 ms saved and 1,027 ms spent. The remaining gaps to upstream were about **278 ms** and **534 ms**. Even after dropping all wide passes under the ceiling, the probe needed 0.706 ms more per round than main. The [audit](../../../scripts/fork_shortlist.py) multiplies the difference in round counts by the mean round time and the difference in round times by the mean count. The terms sum to the elapsed-time change.

For the upstream 64K output we reversed the order of the two fork policies in fresh processes. Guarded and probe rates were 371.96–372.40 and 374.36–374.72 resident, 166.83–167.03 and 168.65–168.79 capped. On the capped guarded output the corresponding ranges were 167.23–168.25 and 171.49–172.05. Those cells use the mean of two rates. Each other cell uses a single timed run, including upstream. Round counts, target rows and output hashes matched within repeated configurations. These are small samples on one issue.

## HumanEval

**The primary gate is at least 157 of 164.** We took one greedy, non-thinking completion per task with DFlash2, a fresh prompt, an 8,192-token context and a 512-token generation limit. The [grader](../../../scripts/he_grade.py) reuses identical program hashes and executes unseen programs in isolated disposable containers. Greedy runs are nearly deterministic. Changing the speculative batch or reduction order can change a close decision.

| Build and policy | Budget | Passed | Changed replies | Median TTFT ms | Aggregate decode tok/s |
|---|---|---:|---:|---:|---:|
| Upstream main | Resident | 154 | 59 | 75.2 | 723.0 |
| Final fork, tree off | Resident | 154 | 0 | 71.7 | 646.8 |
| Final fork, ordinary FullTree | Resident | 157 | 0 | 67.1 | 901.2 |
| Final fork, guarded | Resident | 157 | 0 | 68.5 | 901.2 |
| Guarded + revised probe | Resident | **157** | 1 | 64.5 | 903.0 |
| Guarded + revised probe | 16 GiB ceiling | **157** | 1 | 147.4 | 596.1 |
| Guarded + Q4 prefix | Resident | 157 | 20 | 67.5 | 902.5 |
| Guarded + Q4 prefix | 16 GiB ceiling | 157 | 20 | 148.2 | 593.6 |
| Guarded + smaller tiers | Resident | 157 | 7 | 66.6 | 899.7 |
| Guarded + 32 attention splits | Resident | 155 | 11 | 66.8 | 889.8 |
| Guarded + smaller tiers and 32 splits | Resident | 155 | 14 | 65.5 | 887.2 |

Changed replies compare the first two rows with the [old stock responses](seppia-decode-he.csv) and all others with the [FullTree reference](branch-phase-he.csv). Aggregate throughput divides total tokens after each first token by the sum of decode times. Upstream traded two passes for two failures relative to the base. Tree-off, ordinary and guarded FullTree on the final binary each reproduced all 164 respective reference hashes.

The revised probe intervened twice on task 19 and once on task 126. Only 126 changed its text and it still passed. The probe's entire response and verdict digest matched across budgets. The two first-build Q4 runs also matched one another. Both experiments retained the original FullTree pass set. HumanEval cannot rule out long-context repetition. We do not infer accuracy for other flag combinations.

## Draft experiments

The earlier [upstream ablation](fork-decode.md#draft-and-vocabulary-controls) made a Q4 draft prefix look attractive. In those builds, changing just the shortlist improved throughput by 3.2–3.5%. On FullTree the entire Q6_K shortlist took about 224 µs in the traces below. An ordinary unprofiled round took roughly 10 ms.

### Matched Q4 control

[The first implementation](https://github.com/harryzhou2000/seppia/commit/967e79250434381d6d225aa68ea63bf10514659a) takes the idea of a static four-bit prefix and a movable Q6_K tail from [upstream DFlash2](https://github.com/sfumato-ai/seppia/blob/80587d00cd27459cfc9cb71cd83437133e5ad1a9/src/models/common/dflash2.cpp). It packs 97,792 rows at startup in groups of 32 with an FP16 scale. This costs 107.44 MiB of additional VRAM. The first two adaptive tiers read 65,024 or 97,792 packed rows plus 512 recent IDs in the original precision. Wider tiers keep Q6_K. The verifier still scores its full Q6_K vocabulary. The GGUF, IQ4_XS experts, draft projections and KV cache do not change.

The kernel unpacks signed nibbles for SM89 INT8 `m16n8k32` matrix instructions against Q8 activations. A half warp maintains 16 winners in registers. A separate asynchronous-copy kernel scores the mapped tail. The existing merge resolves tied scores by logical row before mapping to a token. We checked the IDs and scores of all 7 × 16 results against a CPU calculation with nonidentity remaps and ties.

Each pair used the same guarded FullTree executable, request, memory placement, output IDs and streamed bytes. The first six rows use resident experts.

| Fixed output | Draft head | Rounds | ms/round | tok/s |
|---|---|---:|---:|---:|
| 64K upstream | Q6_K | 1,047 | 10.460 | 373.93 |
| 64K upstream | Q4 prefix | 1,061 | 10.410 | 370.75 |
| 64K guarded | Q6_K | 1,069 | 10.407 | 368.07 |
| 64K guarded | Q4 prefix | 1,084 | 10.348 | 365.07 |
| 32K branch order | Q6_K | 1,039 | 10.321 | 381.87 |
| 32K branch order | Q4 prefix | 1,059 | 10.237 | 377.74 |
| 64K upstream, capped | Q6_K | 1,047 | 23.341 | 167.57 |
| 64K upstream, capped | Q4 prefix | 1,061 | 23.246 | 166.03 |
| 32K branch order, capped | Q6_K | 1,039 | 22.452 | 175.54 |
| 32K branch order, capped | Q4 prefix | 1,059 | 22.381 | 172.78 |

On upstream's resident continuation the cheaper rounds saved 52 ms and the additional rounds cost 146 ms. On the guarded continuation the figures were 64 and 156 ms. On the final binary a separate Q4 replay used the first tier for all 983 draft calls. It reproduced the 1,061 rounds, 16 wide passes and 62 direct copies at 369.62 tok/s. Its resident HumanEval rerun reproduced the first Q4 response and verdict digest.

**A misleading live result.** Resident Q4 measured 753 ms / 371.6 tok/s at 32K and 781 ms / **580.7 tok/s at 64K**. The latter repeated a 5,139-character passage, with 7,726 duplicate 512-character windows absent from the input. It accepted 2,230 of 2,409 wide proposals. Under the ceiling, Q4 measured 2,438 ms / 176.4 tok/s at 32K and 2,374 ms / **226.9 tok/s at 64K**. The capped replies matched the resident replies byte for byte, including the long repeat. We exclude both 64K Q4 rates from performance claims.

### GPU time by operation

[Nsight Systems](fork-draft-profile.csv) measured means in µs over complete narrow selector-to-selector intervals. They cover all five draft layers. Shortlist includes the row search, hot tail if separate, and merge. Input quantization, transition scoring and target work are separate. Traces used natural 64K requests with 512-token limits. We skipped the first three selector intervals and required all 80 target hyperconnection combines. Use the unprofiled runs to compare throughput.

| Serving binary | Intervals | Static prefix or full tier | Hot tail | Merge | Shortlist total | Draft attention |
|---|---:|---:|---:|---:|---:|---:|
| Upstream main | 116 | 143.2 | 16.7 | 11.4 | 171.3 | 76.3 |
| Guarded FullTree | 104 | 207.7 | included | 16.7 | 224.4 | 115.2 |
| Guarded + Q4 | 106 | 159.6 | 10.1 | 14.4 | 184.2 | 118.7 |

Upstream also runs grouped four-bit draft projections. Its loader placed 123.1 MiB of selector codebooks in pinned host RAM. The fork retains INT8 projections and GPU codebooks. Equal CLI quantization strings alone cannot isolate these differences.

### What still costs more

The same traces show larger differences on the target. Each entry is a mean in µs. The head interval runs from query preparation or the first Q6_K multiply through the decision kernel. Other columns sum 40 routed-expert launches or ten attention launches. GQA excludes split reduction. Columns can overlap and the live continuations differ, so each candidate needs a separate experiment.

| Serving binary | Target head through decision | Expert up | Expert down | GQA decode | Sparse selection |
|---|---:|---:|---:|---:|---:|
| Upstream | 463 | 2,245 | 1,241 | 216 | 164 |
| Guarded FullTree | 700 | 2,271 | 1,355 | 295 | 184 |
| Guarded + Q4 | 689 | 2,180 | 1,334 | 297 | 183 |

The **237 µs** head interval difference is much larger than the **40 µs** saved by the Q4 shortlist. Upstream prunes the target vocabulary and decides acceptance on the GPU. [The earlier upstream control](fork-decode.md#where-the-time-goes) put the value of pruning near 200 µs on fixed 32K output. That makes the target head a promising next experiment if the fork can preserve its BF16 winner, tie handling and checkpoint logits. Cooperative GQA is another candidate. We kept the target unchanged here, including the [accuracy-sensitive expert reduction order](branch-order.md).

### Smaller tiers, split attention and history probes

The [second build](https://github.com/harryzhou2000/seppia/commit/cb2240cb600bac5fdacd418bc7d7efff29be2cb1) exposed independent controls. The smaller policy starts at 32,768 rows and can expand to 65,536, 151,552 or the full vocabulary on misses. It used the first tier for 932 of 978 draft launches on upstream's 64K text. The split option increases draft attention parallelism from eight to 32 splits. The first history probe required seven successful proposals plus the anchor before widening a distant or generated match. Each row used the same binary, fixed upstream IDs and the original Q6_K head.

| Resident screen | Rounds | Wide passes | ms/round | tok/s |
|---|---:|---:|---:|---:|
| Guard only | 1,047 | 16 | 10.473 | 373.45 |
| Smaller tiers | 1,056 | 16 | 10.420 | 372.17 |
| More attention splits | 1,052 | 16 | 10.438 | 372.92 |
| Both draft changes | 1,057 | 16 | 10.385 | 373.05 |
| One history probe | 1,051 | 18 | 10.531 | 369.97 |
| Both draft changes + one probe | 1,060 | 16 | 10.411 | 371.06 |

Both draft changes together saved about 88 µs per round and lost the savings to ten additional rounds. **They also failed the gate at 155/164.** Fourteen responses changed. Task 132 began passing and tasks 130, 134 and 147 stopped passing. Smaller tiers alone retained all 157 passing tasks. The 32-way reduction alone lost tasks 130 and 147 and finished at 155/164. These changes can alter which branch is verified even in greedy mode. We did not trace the first divergent logit.

The first probe admitted 18 wide passes, 17 of which needed repair. They accepted 350 of 878 proposed tokens. A wide pass in this sample took 38.2 ms on average. With cached experts we previously observed [roughly 160 ms per wide pass](fork-decode.md#where-the-time-goes), close to the time for eight narrow steps. That motivated the stricter policy used in the final comparison.

## Reproduction

The [run file](fork-runs.json) stores revisions, executable hashes, options, diagnostic flags, board peaks, stream and ID digests, acceptance and copy counters, and HumanEval differences from the references. These offline checks reconstruct all 164-task digests and the chart without private answers, model files or a GPU. Omit `--render` to check the SVG byte for byte.

~~~powershell
python -I -S scripts/fork_results.py
python -S scripts/fork_draft_profile.py
python -S scripts/fork_shortlist.py --render
python -S scripts/fork_decode.py
python -S scripts/fork_evidence.py
~~~

For GPU repeats, start in the benchmark root with the [workload, model and build prerequisites](fork.md#reproduction). Use the [32K recording instructions](branch-match-reproduction.md#prepare-the-runs) for `path.ids` and the [original recording steps](fork-decode.md#reproduce-the-experiment) for `main64.ids` and `guard64.ids`. Generate these frozen references locally using the original revisions. Replays must match both the recorded integer IDs and the text hash. Use a fresh server for each comparison and run jobs sequentially. Concurrent jobs share a request file.

Create a directory for each full revision below. Put the normal executable at `<builds>/<full revision>/seppia.exe` and the corresponding diagnostic executable beside it as `test-replay.exe`. Compile in separate build directories. Only ordinary builds serve live and HumanEval requests. For each fork diagnostic build follow the [replay header instructions](fork.md#reproduction).

| Source | Revision | Runs |
|---|---|---|
| Upstream main | `80587d00cd27459cfc9cb71cd83437133e5ad1a9` | Upstream reference |
| First Q4 | `967e79250434381d6d225aa68ea63bf10514659a` | Q6_K vs Q4 |
| Independent controls | `cb2240cb600bac5fdacd418bc7d7efff29be2cb1` | Smaller tiers, split attention, first probe |
| Revised probe | `10a641989de8749d2bea1cf07d1dfa6ad72a118c` | Final guarded and probe comparison |

For the upstream diagnostic, export a separate source tree. Build that directory using the ordinary Release SM89 CMake command. The script checks targeted source sites and rejects the earlier upstream draft ablations at this revision.

~~~powershell
$py = '.venv/Scripts/python.exe'
$tip = '80587d00cd27459cfc9cb71cd83437133e5ad1a9'
& $py scripts/main_replay.py C:/src/upstream C:/src/upstream-diagnostic --revision $tip
~~~

[The repeat script](../../../scripts/repeat_fork.py) clears inherited Seppia options for the child and applies recorded flags and budgets. It prints commands by default. Add `--execute` to run sequentially and use a fresh `--suffix` for each repetition. Independent local builds may differ in executable hashes.

~~~powershell
$bins = 'C:/builds'
& $py scripts/repeat_fork.py $bins fork-yuher fork-yoffherparity fork-ydefherparity fork-ycherparity
& $py scripts/repeat_fork.py $bins fork-yhher fork-yhhec
& $py scripts/repeat_fork.py $bins fork-yulr fork-yclr fork-yhlr fork-yulc fork-yclc fork-yhlc
& $py scripts/repeat_fork.py $bins fork-yupr fork-ycpr fork-yhpr fork-yupc fork-yhpc fork-ycpc-retry3
& $py scripts/repeat_fork.py $bins fork-yumr fork-ycmr fork-yhmr fork-yhmrrev fork-ycmrrev
& $py scripts/repeat_fork.py $bins fork-yumc fork-yhmc fork-ycmc fork-ycmcrev fork-yhmcrev
& $py scripts/repeat_fork.py $bins fork-yugr fork-ycgr fork-yhgr fork-yugc fork-ycgc fork-yhgc
& $py scripts/repeat_fork.py $bins fork-yhgc-rev-retry fork-ycgc-rev-retry
~~~

The next commands cover the Q4, tier, attention and first history experiments. The last two suites should exit with a failed gate if they reproduce the published scores. The harness saves each result before rejecting experimental scores below 157. The pinned upstream reference and tree-off parity have separate criteria.

~~~powershell
& $py scripts/repeat_fork.py $bins fork-yoherparity fork-ybherparity fork-yqher fork-yqhec3
& $py scripts/repeat_fork.py $bins fork-ybmr fork-yqmr fork-ybgr fork-yqgr fork-ybmc-retry fork-yqmc-retry
& $py scripts/repeat_fork.py $bins fork-ybpr fork-yqpr fork-yqpc-retry2 fork-ybpc-retry
& $py scripts/repeat_fork.py $bins fork-yqlr fork-yqlc-retry2
& $py scripts/repeat_fork.py $bins fork-yzmr fork-ysmr fork-yamr fork-ysamr fork-ypmr fork-ysapmr
& $py scripts/repeat_fork.py $bins fork-yhqher fork-yhqmr fork-ysher
& $py scripts/repeat_fork.py $bins fork-yaher
& $py scripts/repeat_fork.py $bins fork-ysaher
~~~

Run `scripts/fork_results.py --collect TAG ...` for selected local trials. Regenerate the startup CSV from the private logs with `scripts/fork_shortlist.py --collect-startups`. Use a separate checkout to keep local exports apart from the published data.

For short profiles use [the Nsight Systems node trace command](fork.md#reproduction) with `--trace --depth 64 --tokens 512` and SQLite export. Use stems `fork-yutracer`, `fork-ybtracer`, `fork-yqtracer` for upstream, guarded and guarded + Q4 respectively. Use the upstream and first Q4 revisions. Select `off` for upstream in the harness. This leaves its own tree active. Use `fulltree` and `SEPPIA_TREE_GUARD_HISTORY=1` on the fork. Add `SEPPIA_TREE_DRAFT_Q4=1` only for the Q4 trace. Set `NVCC_APPEND_FLAGS=-Xptxas=-v` before compiling the revised fork from clean sources and save the build log.

~~~powershell
& $py -S scripts/fork_draft_profile.py --traces C:/traces --build C:/build/final --ptxas C:/build/final.log
& $py scripts/tree_resources.py --fork-build C:/build/final
~~~

The tested fork passed strict performance lint, 37 CPU tests and six GPU suites. From the normal fork source tree, validate its Release build with these commands.

~~~powershell
python scripts/perf_lint.py --strict
ctest --test-dir C:/build/final -L cpu --output-on-failure
ctest --test-dir C:/build/final -R '^(kernels_moe_experts|kernels_gqa_qsa|dflash2_kernels|qwen4_tree|qwen4_rounds|kernels_gdn)$' --output-on-failure
~~~

The [20-variant draft audit](fork-draft-resources.csv) covers both attention shapes, Q6_K specializations, Q4 packing, selection and merge. No stack, local memory, spill loads or spill stores were reported. The [53-variant audit](fork-resources.csv) was unchanged. New tests exercise tied and remapped candidates, empty attention splits, ring wraparound and history transitions with and without an expert cache. The generated programs, private IDs, model files, binaries and trace databases stay out of Git.
