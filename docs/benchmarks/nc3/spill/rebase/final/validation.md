# Checks for the NC3 integration

The [engine used for the Windows measurements](https://github.com/harryzhou2000/seppia/tree/340eea7deaa81da63315c00b943b6ae177df3a52) includes [Seppia 0.8.3](https://github.com/sfumato-ai/seppia/tree/2db56b2d330acfe5388029bdbba344bc5858c920). The [review revision](https://github.com/harryzhou2000/seppia/tree/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2) only shortens two comments to satisfy the repository style scan. Linux builds and service checks used the review revision. The [diff between those revisions](https://github.com/harryzhou2000/seppia/compare/340eea7deaa81da63315c00b943b6ae177df3a52...c164f5bfb183d93fd7bdd0193aff32eb3f1324f2) has no executable changes.

## Model and numerical checks

Upstream could not generate with the pinned EXL3 target. Its validator rejected the tokenizer split pattern. There is no upstream NC3 speed or quality baseline. The reference in [summary.json](summary.json) is a resident Seppia target with drafting disabled. All placements use one GPU. The host supplies compressed weight data for misses and staged prefill. It performs no expert projections.

| Test on the 32 GiB RTX 4080 | Result |
|---|---|
| Independent PyTorch comparison with INT8 target KV | 54/54 top choices, mean cosine 0.99276, mean KL 0.00483 |
| Independent PyTorch comparison with BF16 target KV | 54/54 top choices, mean cosine 0.99368, mean KL 0.00480 |
| Graph and eager paths, both KV precisions | 54/54 each, maximum absolute logit difference 0 |
| Full INT8-KV trace with target only | All 54 rows × 131,072 logits byte-identical for resident, 15 GiB with either backing, and 16 GiB window |
| Forced greedy replay, zero allowed gap | 657/657 argmax tokens for those four placements, including the warmup |
| DFlash2 with graphs disabled | Resident and 15 GiB window each matched all 657 tokens with 464 accepted over 182 rounds |
| Full-model state tests | Resident and spill contract tests passed. Six speculative configurations passed. |

[Full-trace hashes and eager comparison](numerical.json) · [INT8 reference](../ref-int8.json) · [BF16 reference](../ref-bf16.json) · [Independent reference code](../../../../../../scripts/nc3_reference.py)

The new traces matched the complete SHA-256 digests of the earlier PyTorch inputs, so the independent comparisons apply to these exact bytes. This checks NC3's interpretation of the EXL3 weights against a separate implementation. It does not measure the quality cost of quantizing NVIDIA's uncompressed model. Long outputs can also diverge across GPUs even when this short test agrees. See [the A5000 cross-check](sm86/README.md).

The [independent DFlash2 reference](../../../../../../scripts/nc3_draft_reference.py) uses target activations at the requested tap layers. Both the [BF16 projections](draft-bf16.json) and [INT8 projections with host selectors](draft-int8.json) matched all seven greedy proposals and 111 of the 112 top-16 entries. Mean total variation on the top-16 distributions was 0.02739 and 0.03200. This is one proposal block. The results retain the scores and matches without generated token sequences.

## Recurrent state, verification and graph capture

For this unpruned drafter, the [static footprint estimate](https://github.com/harryzhou2000/seppia/blob/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2/src/models/nemotronh/probe.cpp#L158-L187) omits the [seven 32-bit metadata fields](https://github.com/harryzhou2000/seppia/blob/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2/src/models/common/dflash2/forward.cpp#L884-L892) per checkpoint. That is 112 bytes for four slots, or 896 bytes at 32 slots. [Live sizing and allocation](https://github.com/harryzhou2000/seppia/blob/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2/src/models/nemotronh/state.cpp#L32-L48) and [tier storage](https://github.com/harryzhou2000/seppia/blob/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2/src/engine/live.cpp#L465-L467) include the metadata.

* The [full-model speculative test](https://github.com/harryzhou2000/seppia/blob/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2/tests/l1/model_spec_nemotronh.cpp) runs the target alone for the upstream 32-token startup warmup. It checks that the attached draft ring is still at position zero. A real tap request still needs a drafter.
* The BF16 probe proposed 217 tokens in 31 rounds and accepted 63. Nine rounds accepted none, 20 accepted a prefix and two accepted the full draft. The verifier recorded 32 warm replays without recapture. At an 8 GiB placement budget, the sweep exercised all eight verifier widths and all seven rollback widths. The observed device memory delta was 76 MiB against the 96 MiB allowance.
* The tests reverse physical page IDs, fragment the transfer across byte boundaries and reject inconsistent saved positions. A delayed read of one checkpoint still returns the correct draft metadata after another slot stages its own. The ordinary host test restored 512 tokens, took a different 24-token branch and matched 32 continuation tokens.
* An 8 GiB run used INT8 draft projections and pinned selector codebooks. After closing and reopening the disk tier, it restored 2,080 tokens across a 2,048-row ring and matched the next 32 output tokens. Changing draft precision caused a cache miss. This test is distinct from the in-memory checkpoint hits in the Django table.
* At the [4,096-token boundary](boundary.json), the resident target, resident DFlash2 and 15 GiB window with DFlash2 each restored 4,064 tokens, appended 16, then matched all 15 generated tokens and the speculative counts from their cold controls.

For an error-path check on the A5000, a private copy of [spec.cpp](https://github.com/harryzhou2000/seppia/blob/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2/src/models/nemotronh/spec.cpp#L45-L56) returned `GraphCaptureResult{GraphReplay::fallback, "forced_rollback_test"}` at the retained-row replay call. It was compiled with the same command and linked before the family archive into a separate executable. The ordinary strict build, forced build with graphs off and forced build allowing eager fallback all matched 657 tokens, 192 rounds and 455 acceptances. The fallback emitted a warning, set `spec_graph=OFF` and failed with strict mode enabled. This simulates the result of failed capture. It does not force the driver to run out of memory. No fault switch is present in the PR.

## Regression checks

Linux host tests ran with CUDA hidden. The CPU premerge gate, CPU workflow, AddressSanitizer workflow, ThreadSanitizer workflow and five repeated multithreaded passes completed. Each full host workflow covered 93 tests. The style and performance linters passed. The measured Windows build used CUDA 13.5, MSVC 19.42, driver 610.88 and SM89. The Linux RTX A5000 used CUDA 13.5.79, driver 610.57.04 and SM86.

[Paired CUDA tests](cuda-tests.csv) · [Compute Sanitizer results](sanitizers.csv) · [Qwen4 release checks](quick.json)

* The A5000 passed 68/70 on the PR and 64/67 on upstream on the first attempt. All three added tests passed. Both builds passed the vision check with a canonical temporary path. A one-off free-VRAM delta in the upstream MLA test also cleared on rerun. The repeatable failure on both builds was `models_expert_tier`. The existing fixture supplied a source rejected by the GPU pointer check at `moe::cache::seed`. Neither the test nor that guard was relaxed.
* The [NC3 window](https://github.com/harryzhou2000/seppia/blob/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2/tests/l0/models_nemotronh_window.cpp), packed MUL1, Mamba, MoE cache and DFlash2 kernel tests ran under memcheck, racecheck and synccheck.
* On Windows the PR passed 67/70 and upstream passed 64/67. Each had two failures and one skip. `vmm_ram_park` skipped its unsupported OS path. `vmm_elastic_roundtrip` passed in the separate `--fast` run on both builds. The full intentional out-of-memory scenario was omitted on this shared Windows desktop.
* `core_dma_batch` and `models_expert_tier` reported `cudaErrorIllegalAddress` at stream synchronization on Windows on **both** revisions. Additional [memcheck reruns](inherited-memcheck.json) reported the same first API error and totals (9 and 29) for each executable. These counts include sticky errors. The diagnostics did not isolate the faulting instruction. The two failures remain open. The separate, focused sanitizer suite passed all 15 checks on each GPU.
* [Raw first-launch logs](perf.txt) retain the final `[seppia:perf]` line for 12 modes and two contexts. Each includes decode and speculation graph counters, prefix hits, generated tokens and the driver's memory reading. Timings in the main report use the full-precision request files.

### Compiler and test commands

The [paired CUDA 13.5 scans](compiler.json) show the same hot functions on the corresponding upstream and PR builds. Both had spills in two pruned head projections. Windows also had one Glimmer kernel with a spill. The new kernels were clean. The unbaselined CUDA 13.5 strict scan is **not green**. The per-build comparison found zero new or worse cases.

| Toolkit and architecture | Inspection | Hot spills |
|---|---|---:|
| Linux CUDA 12.8.93 and 13.4.92, SM86/89/120/120a | Three affected CUDA units, 84 kernel and architecture entries per toolkit | 0 |
| Linux CUDA 13.4.92, SM89 | All 119 targets, 17,997 entries | 0 |
| Linux CUDA 13.2, SM89 and SM80 | Offline compilation against the same baseline | 8 and 29 inherited |
| Linux CUDA 13.5.79, SM86 | 119 targets, 17,997 entries | 2 inherited |
| Windows CUDA 13.5, SM89 | 119 targets, 17,997 entries | 3 inherited |

The three affected units are `dense/mul1.cu`, `moe/cache.cu` and `nemotronh/kernels/mamba.cu`. Only the A5000 and 4080 executed the NC3 tests reported here. Compiling for another architecture does not measure performance or prove runtime correctness on it.

Run these checks from each Seppia checkout with its matching build. Use separate terminal sessions for CPU and GPU work and run GPU tests serially. Run the CPU workflows on Linux. Set `build` to the Release build used for that device. See [the exact build and model commands](reproduce.md) for the L1 cases and how to avoid a skip.

```bash
python3 scripts/perf_lint.py --strict
python3 scripts/style_scan.py . --include-tests --strict
cmake --workflow --preset cpu-tests
cmake --workflow --preset cpu-asan
cmake --workflow --preset cpu-tsan
python3 scripts/check_spills.py "$build" --strict-hot
ctest --test-dir "$build" -L '^l0$' -j 1 --no-tests=error --output-on-failure
python3 scripts/check_cuda_sanitizers.py --build "$build" --fast --timeout 1400 \
  --filter '^(kernels_mul1|kernels_nemotronh_mamba|models_nemotronh_window|kernels_moe_cache|dflash2_kernels)$'
```

For Windows, add `-E '^vmm_elastic_roundtrip$'` to CTest and run `test_vmm_elastic_roundtrip.exe --fast` separately. For the two failing tests use `compute-sanitizer --tool memcheck --error-exitcode 75 --print-limit 4 --show-backtrace no` followed by the test executable. No Windows endpoint was started.

### Paired controls for existing models

On the A5000, each build processed the same four prompts with the existing Qwen4 IQ4_XS and Glimmer 1.5 INT4 targets and their respective DFlash2 drafters. Both [paired controls](sm86/regressions.json) matched every prompt ID, output ID, draft round count and accepted token count. Qwen4 generated 500 tokens with 428 acceptances over 74 rounds. Glimmer generated 731 tokens with 608 acceptances over 115 rounds. These are small, single-slot text checks.

Use the pilot `he.json` from [the Linux runs](sm86/README.md#reproduce) with the appropriate target and draft paths for each family. Add `--ple-io mmap` for Qwen4.

```bash
"$exe" validate "$target" --no-vision --max-batch 1 --ctx 2048 \
  --checkpoint-slots 0 --kv-host-budget off --prefill-chunk 128 --quant kv=int8 \
  --prompts "$work/resident/he.json" --gen-tokens 512 --json "$output" --temperature 0 \
  --drafter dflash2 --drafter-path "$draft" --draft-tokens 7
```

### Qwen4 regression checks

The [quick release suite](quick.json) on the A5000 did **not** pass unconditionally on either revision. The runner used the same Qwen4 IQ4_XS, DFlash2, reference logits and GPU, with only one build loaded at a time. The JSON retains the original failures. The follow-up diagnostics use fresh processes and leave the first result intact.

| Check | Observation |
|---|---|
| A1 and Z1 | Both builds passed INT8 KV reuse and the zero-flag defaults check. |
| A3, 1M Seal2 | Upstream initially missed the checkpoint. The branch hit 99.39% but fell below the acceptance threshold derived from that miss. In the matching reruns both restored 3,888/3,912 tokens and accepted 3.08 per round on turn two. |
| B1, 20 GiB | The branch initially reported a verifier clamp. Two additional launches per build **all** reported `spec_verify_clamped` and fit 12 rows. The server logs carried this warning even when the stats field was empty. |
| C1, three concurrent requests | Both failed the prose identity check at character 121 in the rerun. |
| E1 | Both reported zero maximum KL against the pinned Qwen4 reference, zero VRAM and descriptor leaks and no orphan processes. |

An additional A3 run with a 20 GiB limit failed strict mode with HTTP 500 on both because the planner moved embeddings to host memory. That is a separate diagnostic. The quick suite did not benchmark NC3.

For reproduction, prepare a manifest with `qwen4_iq4xs`, `qwen4_dflash2` and `qwen4_logits_ref` pointing to the first target shard, the drafter folder and an upstream logits file. Run [release_gate_gpu.py](https://github.com/harryzhou2000/seppia/blob/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2/scripts/release_gate_gpu.py) with `--tier quick --bin "$upstream" --manifest "$manifest" --allow-no-baseline --record-baseline "$baseline"` against an empty baseline directory. Run the same suite with the PR binary and `--compare-baseline "$baseline"`. The raw upstream run had failures, so this comparison is diagnostic.

## Windows device memory

Each [device-wide sample series](vram.csv) covers a separate 32K run including load, warmup, primer, cache displacement and follow-up. The prompt IDs, response IDs, draft rounds and accepted counts matched the original timing run for each case. These monitored runs do not contribute to the performance medians.

| Mode | Initial MiB | Maximum observed MiB | Samples | Seppia reading in first timing run, GiB |
|---|---:|---:|---:|---:|
| Resident | 203 | 19,138 | 346 | 19.62 |
| Resident + draft | 203 | 20,364 | 347 | 20.82 |
| 15 GiB window | 203 | 15,122 | 880 | 15.70 |
| 15 GiB window + draft | 203 | 14,412 | 1,209 | 15.01 |
| 16 GiB window | 203 | 16,156 | 749 | 16.71 |
| 16 GiB window + draft | 203 | 15,440 | 1,067 | 16.01 |
| 15 GiB copy | 203 | 15,122 | 585 | 15.70 |
| 15 GiB copy + draft | 203 | 14,412 | 750 | 15.01 |
| 16 GiB copy | 203 | 16,156 | 528 | 16.71 |
| 16 GiB copy + draft | 203 | 15,440 | 682 | 16.01 |

The monitor requested 50 ms between samples of `nvidia-smi memory.used`. Actual elapsed times are in the CSV. The last column is the [cached CUDA total minus free](https://github.com/harryzhou2000/seppia/blob/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2/src/engine/live.cpp#L1019-L1032) during the unmonitored follow-up. Both readings can include other processes. The two APIs differ on this WDDM desktop. Sampling can miss transient peaks. A placement limit is not a guarantee that the process fits a physical card of the same nominal capacity.
