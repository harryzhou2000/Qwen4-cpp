# ISTA IQ3 and BF16 on the 32 GiB RTX 4080

[Combined scores and timing](tables.md) · [Accuracy details](../followup/scores.md) · [New timed requests](precision-speed.csv) · [qwen4_fast verdicts](../followup/gsq-accuracy.csv) · [Seppia verdicts](../followup/precision.csv)

## Reading the results

**qwen4_fast IQ4 with its stock projection formats** is the stronger decode choice on this 32 GiB card. The original DFlash2 run passed 152/164 and delivered 326 tok/s at 512K. Stock ISTA IQ3 saved 4.9 GiB of sampled board memory at that depth and delivered 307 tok/s with 148 passes. BF16 attention on IQ3 matched the 152 count at 247 tok/s, with a 23,524 MiB board peak.

**Seppia BF16 dense with FP8 KV** had the shortest first-delta times among the new DFlash2 runs at 512K. Its INT8 draft scored 154 with 278 tok/s and its BF16 draft scored 155 with 269 tok/s. The BF16 draft was faster on the three short HumanEval timing tasks. Different accepted lengths and generated answers make this workload dependent.

| qwen4_fast change, same outcome flips in plain and DFlash2 | Recovered tasks | Newly failed tasks | Passes |
|---|---|---|---:|
| ISTA IQ3 → ISTA IQ3 with BF16 attention | 51, 62, 75, 130, 160 | 102 | 148 → 152 |
| Unsloth IQ4 → Unsloth IQ4 with BF16 attention | 12 | 108, 129, 130, 157 | 152 → 149 |

These are small paired differences. The two-sided exact McNemar p-values are 0.219 and 0.375 respectively. Plain and DFlash2 on the same tasks are correlated. Their matching flips do not double the sample size.

## What changed

The downloaded [ISTA-DASLab GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed) has SHA-256 `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` for shard one. Packing with the original qwen4_fast IQ tool produced the same SHA-256 as the existing native IQ3 pack, `6e264dfdf96fd8486e46be767340aece189225e4cbec0c2c1e214ecc32d44215`. We verified both files before hardlinking the duplicate. The packer drops the MTP layer. This worker uses its separate IQ4_NL n-gram table, Q4 DFlash2 and INT8 target KV. The publisher used BF16 n-grams. Seppia v0.6.4 cannot load this expert mix, so every Seppia row uses Unsloth UD-IQ4_XS. Compare the IQ4 rows to hold the source weights constant.

**qwen4_fast BF16 attention.** The pinned worker has no global dense precision switch. Its [dispatcher](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu#L548-L578) selects BF16 kernels by tensor type. For the BF16 controls we changed the packer output for 30 GDN QKV/gate and output pairs plus 10 QSA query and output pairs. These 80 matrices use the worker's native BF16 path for short rows and verification. Large prefill can already [dequantize packed weights to BF16](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu#L714-L750). We left experts, hyper-connections, LM head, drafter and KV unchanged. Expanding quantized values to BF16 cannot recover the original checkpoint. It changes the multiply path, including activation precision.

On ISTA the source projections were 37 Q5_K, 20 IQ4_XS, 14 Q4_K and 9 Q6_K. Three 64-block samples per matrix matched the independent gguf 0.19.0 FP32 dequantizer. The resulting pack was 15.62 GiB, SHA-256 `f69821e0433bdb3498aec83616ac39a18a8f9f14ac2d5fe775974a352438e86a`. Startup changed from 1.15 GiB raw plus 1.68 GiB packed dense to 3.49 plus 0.88 GiB.

On Unsloth IQ4 the same 80 projections came from 50 Q8_0 and 30 Q5_K tensors. The disposable BF16 attention pack had SHA-256 `90b2aa373bb01506a4af3b497ed0ba02377a1a3d634fceb1dc2f1a954953b9bc`.

**Seppia BF16 dense.** These rows use the release binary with `--quant dense=bf16,kv=fp8,draft=int8` or an explicit BF16 draft. This policy affects eligible floating-point layers. The separate FP8 prefill path for already quantized GGUF matrices remains active. The [source-level ablations](../followup/precision.md) isolate that path and rollback precision independently. The two engines implement different controls.

## Protocol

The [original timing protocol](reproduce.md) uses a 536,576-token capacity, three interleaved repetitions of HumanEval 0, 32 and 161, and one Django replay per depth. All positive depths require confirmed cache reuse. Each replay appends the same 8,192-token code excerpt plus framing. First delta includes reasoning. Decode includes all generated tokens after the first. Differences in generated trajectories and speculation acceptance can change rates even at the same token cap. A single replay is a performance sample. We did not evaluate Django correctness. Old and new profiles were run at different times.

Accuracy uses the [first-attempt protocol](../followup/reproduce.md#humaneval) at 8,192-token capacity with thinking off. Greedy output is nearly deterministic. The original Seppia precision study supplies the four matching scores. Docker Desktop stalled during the IQ3 run. We resumed grading saved answers after restarting WSL and passing all five grader controls. Unchanged assembled programs reused verdicts by SHA-256.

## Reproduction

Use the same worker, tokenizer, sidecars, Unsloth IQ4 and frozen inputs as the original campaign. Obtain the native sidecars with the `iq3` downloader choice. Use the [pinned ISTA download](../../../README.md#ista-daslab-gsq-rco-iq3_xxs) and the qwen4_fast tool checkout at `.runtime/qwen4_fast`. Run pack steps once on fresh paths. The IQ4 control uses a disposable system temporary directory with space for a roughly 21 GiB pack. The stock and BF16 IQ3 packs are under `models/gsq-rco/`. The standard engine files are unchanged.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -X utf8 scripts/gsq_pack.py
& $py -X utf8 scripts/gsq_pack.py --bf16
& $py -X utf8 scripts/gsq_bench.py accuracy ista ista-bf16
& $py -X utf8 scripts/gsq_bench.py timing seppia-bf16 seppia-bf16-draft ista ista-bf16
& $py -X utf8 scripts/gsq_bench.py iq4-control
& $py -X utf8 scripts/gsq_export.py
```

Rebuild the combined tables and plots offline using the committed CSVs.

```powershell
& $py -I -S -X utf8 scripts/he_report.py
& $py -I -S -X utf8 scripts/coding_report.py
```
