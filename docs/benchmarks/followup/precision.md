# Seppia precision and speculative decoding

[Paired changes by task](precision-pairs.md) · [Per-task evidence](precision.csv) · [Original cross-engine scores](scores.md)

## Findings

The strongest practical setting here was **BF16 dense with FP8 target KV**. On the release binary, use `--quant dense=bf16,kv=fp8,draft=int8` for the comparison with the original INT8 DFlash2 draft. This keeps the 8-bit cache and gained six passes without losing any. The BF16 draft gained one more pass under that policy and used a 781.1 MiB draft heap versus 446.6 MiB for INT8. See [release performance through 512K](../coding/variants.md).

| Change from FP8 dense, FP8 KV, INT8 DFlash2 | Plain | MTP-3 | DFlash2-7 |
|---|---:|---:|---:|
| Baseline | 149 | 149 | 148 |
| BF16 prefill GEMM path only, diagnostic build | 153 | 151 | 151 |
| BF16 KV only | 153 | 151 | 148 |
| BF16 PLE key and value projections only, diagnostic build | 153 | 152 | 154 |
| BF16 dense only | 153 | 152 | 154 |
| BF16 dense and KV | 153 | 152 | 153 |
| FP32 rollback snapshots only, diagnostic build | — | 151 | 149 |

All scores are out of 164. The local stock build reproduced all 492 original answer hashes. The isolated prefill change improved all three scores. KV alone was mixed, with two gains and two losses on DFlash2. These effects overlap. The six gains for BF16 dense at fixed FP8 KV and INT8 draft give an unadjusted exact paired p of 0.031. With many exploratory comparisons and one sample per task, the ranking needs confirmation on other workloads.

FP32 snapshots changed 35 DFlash2 and 32 MTP answers relative to local stock. Against plain, DFlash2 still differed on 54 answers and MTP on 49. Twelve of the original thirteen early divergences remained in both modes. The CSV flags differences in the first eight re-tokenized output tokens using the local tokenizer without special tokens. This is a text comparison. We did not capture target logits. Verification width and other kernel differences remain plausible.

## What each control tests

The same Unsloth UD-IQ4_XS GGUF, IQ4_XS gate/up, Q4_K down and host IQ4_NL PLE were used throughout. The RTX 4080 had the full 32 GiB available. Each profile used one nearly deterministic greedy attempt per HumanEval task, thinking off, a 512-token generation cap, 8,192 context and concurrency one. We checked prompt hashes, answer hashes, target precision in startup logs and zero cache hits. The isolated [grading protocol](reproduce.md#humaneval) and extraction rules stayed fixed. No generated Python is published. Hash differences include harmless formatting changes.

- **Dense policy.** The [loader](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/qwen4_load.cpp#L561-L607) preserves prequantized GGUF matrices. The policy changes eligible floating-point projections and their execution paths. BF16 cannot restore information already lost in the GGUF.
- **FP8 prefill GEMM.** Even with BF16 dense selected, [eligible quantized projections](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/qwen4_forward.cpp#L201-L265) can use FP8 at 64 or more rows on SM89. Seppia converts weights and activations, calls [E4M3 GEMM](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/kernels/blas/blas.cpp#L406-L426) with FP32 compute and BF16 output, then rescales. The local `bf16prefill` binary disables that eligibility check in Qwen4 and uses the existing BF16 linear fallback. It leaves the loaded dense policy and target KV at FP8. This isolates the prefill path including conversions and scaling. The [FP8 grouped expert kernel](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/kernels/moe/wgemm.cu#L1955-L1965) requires NVFP4 or MXFP8, excluding these IQ4_XS/Q4_K experts.
- **KV.** The CLI change selects target KV storage and corresponding attention kernels. MTP [selects its own KV](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/mtp.cpp#L159) from GPU capability. Short HumanEval samples do not test sparse retrieval at long context. BF16 doubles the nominal payload per KV element.
- **DFlash2.** Release defaults select INT8 draft with FP8 dense and BF16 draft with BF16 dense. The four extra `fixed` rows per task force the opposite draft setting, completing all eight dense × KV × draft combinations. We checked the actual draft format in startup logs.
- **Speculative state.** Verification checks target argmax across several rows. [Recurrent snapshots](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/kernels/gdn/recurrent.cu#L369-L376) normally round FP32 state to half for partial rollback. The local `snap32` build changes snapshot allocation, writes and restore to FP32, keeping stock prefill. This intervention also changes memory layout and compiled code. It cannot identify the first divergent logit or measure batching effects independently.

## BF16 PLE control

**Keeping just the two PLE projections in BF16 reproduced all 492 pass/fail outcomes of BF16 dense.** Raw answer hashes matched for 164/164 plain, 164/164 DFlash2 and 163/164 MTP completions. On HumanEval/132 with MTP, a comment differed and the answers ended at different points in the code. Both hit the 512-token cap and failed. The cause of that text difference is unresolved.

Relative to local stock, PLE alone gained five tasks and lost one in plain mode, gained five and lost two with MTP, and gained six with no losses using DFlash2. These are the same tasks that changed with BF16 dense. This isolates the observed score improvement to the PLE projection setting for this workload. The longest PLE run used 848 prompt plus completion tokens, below the [2,048-token sparse selection budget](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/arch.h#L36). The test cannot establish how FP8 indexer projections affect long-context retrieval.

The `plebf16` diagnostic overrides the [GGUF loader](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/qwen4_load.cpp#L1844-L1853) for `blk.1.ple_key.weight` and `blk.1.ple_value.weight` only. These matrices project the retrieved n-gram embeddings. Their BF16 payload costs about 20 MiB more than FP8 before scales. The CPU lookup table stays IQ4_NL. Startup checks assert the two BF16 projection formats and ten FP8 sparse-indexer Q/K pairs. In the CSV, `build=plebf16` identifies this override of the global `dense=fp8` policy.

The comparison keeps stock prefill arithmetic, FP8 target KV, the original rollback snapshots and the INT8 DFlash2 draft. The matching BF16 dense reference uses `build=fixed` for DFlash2 and `build=release` otherwise. All tasks were generated afresh. Grading reuses a verdict only for an exact match of the extracted program and its tests.

## Reproduce

Start with the three baseline Seppia profiles from [the original run](reproduce.md#humaneval). Use a clean benchmark directory for a new campaign. Completed IDs are reused. The source builds require an x64 MSVC Developer shell with Ninja, CMake and CUDA on PATH. The local builds used CUDA 13.5 and SM89, while the packaged v0.6.4 reported CUDA 12.8. Compare each diagnostic binary with local stock.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 scripts/he_precision.py
& $py -X utf8 scripts/build_seppia_controls.py
& $py -X utf8 scripts/he_controls.py
& $py -X utf8 scripts/he_controls.py --export
& $py -I -S -X utf8 scripts/precision_report.py
```

The last command regenerates the paired tables from the committed CSV alone. The build script extracts a checksum-pinned archive under `.runtime/seppia-ab`, reserved for disposable builds. All controls use separate executables. The normal server and cached source checkout are unchanged.

To add just the PLE control to an existing campaign, run the following in the same developer shell. The full export requires the other profiles above.

```powershell
& $py -X utf8 scripts/build_seppia_controls.py --ple-only
& $py -X utf8 scripts/he_controls.py --ple-only
& $py -X utf8 scripts/he_controls.py --export
& $py -I -S -X utf8 scripts/precision_report.py
& $py -I -S -X utf8 scripts/he_report.py
```
