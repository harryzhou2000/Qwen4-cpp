# Why the rebase changed the answers

The original and rebased builds received the same token IDs on the two long Django requests. Both restored the same prefixes. The first generated token changed on each request, even with the drafter disabled. At 64K the new answer ended after 686 tokens. The original answer hit the 1,024-token limit. These are **different live trajectories**.

The [paired evidence](ablation.json) includes build hashes, full-logit hashes, counts of argmax differences, the first differing token per request and the original pilot's strict replay on the rebased engine.

## Performance before and after the rebase

These are medians of three fresh resident runs at each point. The change in latency is small. The shift in HumanEval answers and the length of the 64K completion are reasons to keep the two sets of readings separate. Rates compare the live workload on each build and include the effects of different output tokens. They do not isolate the cost of cuBLAS.

| Mode | Cached prefix | Earlier TTFT ms | PR TTFT ms | Earlier tok/s | PR tok/s | Rate change |
|---|---:|---:|---:|---:|---:|---:|
| Target | 32K | 1,988 | 2,008 | 165.6 | 161.0 | −2.75% |
| Target | 64K | 2,446 | 2,446 | 158.2 | 154.3 | −2.46% |
| DFlash2 | 32K | 2,019 | 2,016 | 165.4 | 165.2 | −0.15% |
| DFlash2 | 64K | 2,469 | 2,474 | 155.2 | 151.5 | −2.39% |

[Before](../summary.json) · [After](summary.json). Rates and relative changes were computed before rounding.

## Isolating the cause

The NC3 model directory has the same Git tree ID in both builds. Upstream [#530](https://github.com/sfumato-ai/seppia/pull/530) changed the shared [cuBLASLt selection code](https://github.com/sfumato-ai/seppia/blob/580619dc32eed3b08d0fc2a359bc3652fd00149a/src/kernels/blas/blas.cpp). In the BF16 path the new search first requests zero workspace, excludes split reductions and looks for a candidate using a 128-row reference shape. The previous search allowed compute-type reductions. The [NC3 gate](https://github.com/harryzhou2000/seppia/blob/ae2c572ec430772a61f46f387023e8c77e1b98e3/src/models/nemotronh/forward.cpp#L81) uses this function to produce FP32 expert scores from BF16 activations and gate weights. The routed experts themselves still use EXL3. Small accumulation changes before the top-six router can change which weights contribute at the next layer.

I compiled the two versions of that one translation unit with the same release flags, relinked each with the same PR objects and left the PR source unchanged. The public branch keeps upstream's selection policy. Each short trace contains six prompts and nine full rows per prompt. All compared input IDs and eight forced decode tokens match.

| Check | INT8 KV | BF16 KV |
|---|---:|---:|
| PR relinked with current BLAS vs PR | Byte-identical | Byte-identical |
| PR relinked with earlier BLAS vs original | Byte-identical | Byte-identical |
| Original vs PR top-1 agreement | 53/54 | 54/54 |
| Original vs PR largest absolute logit change | 2.71485 | 3.10367 |
| PR vs independent PyTorch top-1 agreement | [54/54](ref-int8.json) | [54/54](ref-bf16.json) |
| PR vs PyTorch mean cosine | 0.99276 | 0.99368 |
| PR vs PyTorch mean forward KL, nats | 0.00483 | 0.00480 |

The one INT8 disagreement between the two Seppia builds occurred on the unused ninth row of the 16-token test. Restoring the earlier BLAS also recovered all 40 original responses in the control. In each resident mode this covered 12 responses across the pilot and the two Django jobs. In each 15 GiB mode it covered the eight responses across the two Django jobs. Counts include warmups, priming and eviction. DFlash2 round counts and accepted tokens matched the originals. This isolates the implementation change for these tests. It does not identify the specific layer that first changes expert selection.

A separate check scored the older 650-token pilot on the new engine. It found nine non-argmax tokens at zero margin. The rebased engine's own 657-token pilot passed with zero deviations. The six short logit prompts and the generation pilot are separate tests. The independent reference implements the same quantized weights. It does not measure quantization loss against the uncompressed checkpoint.

## Reproduce the isolated control

Use the [build instructions](../reproduce.md) for the PR. From the engine checkout, create a separate worktree and replace only the BLAS file in that copy. Keep the same compiler, flags, GPU and input files. The earlier BLAS blob is public in the upstream commit immediately before [dae1fc1](https://github.com/sfumato-ai/seppia/commit/dae1fc1). Fetch the full branch history when using a shallow clone.

```powershell
git worktree add --detach ../nc3-prior-blas ae2c572ec430772a61f46f387023e8c77e1b98e3
git -C ../nc3-prior-blas restore --source="dae1fc1^" -- src/kernels/blas/blas.cpp
git -C ../nc3-prior-blas diff --name-only
cmake -S ../nc3-prior-blas -B ../nc3-prior-blas/build/sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build ../nc3-prior-blas/build/sm89 -j 3 --target seppia
```

From the benchmark checkout, run the main and additional blocks in the [reproduction guide](../reproduce.md). Reuse the same prompt generator and `$compare` array. This block adds the four older-BLAS controls to the current results.

```powershell
$before = (Resolve-Path "../nc3-prior-blas/build/sm89/seppia.exe").Path
python scripts/nc3_bench.py proof --only proof int8 --work "$work/old-blas" --bin $before --windows-guard
if ($LASTEXITCODE) { throw "Could not record old-BLAS traces" }
$controls = [ordered]@{
    "old-blas" = "resident"
    "old-blas-dflash" = "dflash"
    "old-blas-spill" = "spill"
    "old-blas-combined" = "combined"
}
foreach ($label in $controls.Keys) {
    $extra = $trials[$controls[$label]]
    $cases = @("branch32","branch64")
    if ($label -in "old-blas","old-blas-dflash") { $cases += "he" }
    python scripts/nc3_bench.py coding --bin $before --kv int8 --windows-guard --resume --work "$work/$label" @extra --only @cases
    if ($LASTEXITCODE) { throw "Incomplete control $label" }
    $compare += @("--arm","$label=$work/$label")
}
python scripts/nc3_compare.py @compare --full resident dflash spill combined cap8 cap8-dflash hybrid
```

In [coding.csv](coding.csv), the `identical` column is relative to **the rebased target**. To verify recovery of the older answers, match each label from the control mapping to its counterpart in the [original table](../coding.csv) by `job` and `name`. Compare `prompt_sha256`, `token_sha256`, `accepted` and `rounds`. The executable built from earlier BLAS is for this control only.
