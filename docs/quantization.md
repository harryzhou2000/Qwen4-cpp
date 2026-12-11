# How closely Qwen4 quants reproduce BF16

**UD-IQ4_XS is a good default for the 4080.** It scored 95.2% against BF16's 95.3% on Unsloth's four-task sample. For closer token probabilities, UD-Q5_K_M raises next-token agreement from 91.83% to 94.00% and cuts mean divergence by 45%, at the cost of another 6.5 GB of main weights. On the 32 GiB 4080, check headroom for the intended context before stepping up. **GSQ-RCO IQ3_XXS is a reasonable 3060 choice** when smaller expert weights reduce offload. Below are publisher measurements for this model. [Unsloth benchmarks](https://unsloth.ai/docs/models/qwen4#quantization-benchmarks) · [qwen4_fast measurements](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/benchmarks/quality/kld_vs_bf16.json)

## Unsloth GGUFs

Top-1 agreement counts how often the quant and BF16 prefer the same next token given an identical prefix. Mean KL divergence measures change in the whole next-token distribution. Zero means identical distributions. Unsloth evaluated token fidelity on 11 sets covering chat, code, math, tool use, multilingual text and documents up to 32K tokens. Task accuracy comes from a separate 300-question sample across GSM8K, MATH-500, CRUXEval-O and MMLU-Pro, with thinking enabled and four samples per question. Accuracy differences of a few tenths of a point on this sample are too small to rank these models confidently. [Method and results](https://unsloth.ai/docs/models/qwen4#quantization-benchmarks)

| Weight recipe | Weights excluding host n-gram table | BF16 top-1 agreement ↑ | Mean KL ↓ | Four-task accuracy ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original BF16 | — | 100% | 0 | 95.3% |
| UD-IQ1_S | 9.8 GB | 80.10% | 0.3008 | 89.6% |
| UD-IQ1_M | 10.8 GB | 81.99% | 0.2458 | 93.4% |
| UD-IQ2_XXS | 11.9 GB | 84.00% | 0.1935 | 93.6% |
| UD-IQ2_XS | 13.0 GB | 85.42% | 0.1616 | 93.8% |
| UD-IQ2_S | 14.0 GB | 86.80% | 0.1312 | 94.7% |
| UD-IQ2_M | 15.1 GB | 88.00% | 0.1084 | 94.3% |
| UD-Q2_K_XL | 16.2 GB | 88.98% | 0.0928 | 94.8% |
| UD-IQ3_XXS | 17.2 GB | 89.96% | 0.0760 | 94.8% |
| UD-IQ3_S | 18.3 GB | 90.66% | 0.0664 | 94.7% |
| UD-Q3_K_XL | 19.4 GB | 91.39% | 0.0569 | 94.0% |
| UD-IQ4_XS | 20.5 GB | 91.83% | 0.0532 | 95.2% |
| UD-IQ4_NL | 21.6 GB | 92.34% | 0.0474 | 95.0% |
| UD-Q4_K_S | 22.7 GB | 92.72% | 0.0429 | 94.5% |
| UD-Q4_K_M | 23.7 GB | 93.20% | 0.0387 | 94.4% |
| UD-Q4_K_XL | 24.7 GB | 93.20% | 0.0375 | 95.0% |
| UD-Q5_K_S | 25.9 GB | 93.78% | 0.0319 | 95.3% |
| UD-Q5_K_M | 27.0 GB | 94.00% | 0.0292 | 95.2% |
| UD-Q5_K_XL | 27.8 GB | 94.20% | 0.0278 | 95.0% |
| UD-Q6_K | 29.2 GB | 94.35% | 0.0259 | 95.3% |
| UD-Q6_K_XL | 30.5 GB | 94.52% | 0.0247 | 94.9% |
| UD-Q8_K_XL | 40.5 GB | 95.49% | 0.0171 | 94.8% |

Weight sizes are the publisher's decimal GB figures. KV cache, recurrent state and workspace need additional memory. The UD-IQ3_XXS row describes Unsloth's recipe. The repo's `iq3` command selects the GSQ-RCO-derived pack below.

**Long context.** UD-IQ4_XS, UD-Q3_K_XL, UD-Q4_K_XL and the UD-Q8_K_XL reference each scored 100% on Unsloth's RULER-style retrieval and variable-tracking tests at 32K, 64K and 128K. This measures specific retrieval tasks. Reasoning over long documents and the effect of changing KV precision require separate evaluations. [Long-context results](https://unsloth.ai/docs/models/qwen4#quantization-benchmarks)

**N-gram table precision.** With UD-Q4_K_XL main weights held fixed, mean KL was 0.0375 with IQ4_NL, 0.0358 with Q5_1, and 0.0352 with either Q8_0 or BF16 at reported precision. Q8_0 costs another 10.24 GB of host storage over IQ4_NL. [N-gram ablation](https://unsloth.ai/docs/models/qwen4)

## qwen4_fast and the 3060 pack

qwen4_fast measured full-vocabulary fidelity against original BF16 on 1,873 assistant-chat positions and 4,088 WikiText-2 positions. UD-Q4_K_M is a common comparison point with Unsloth's study. Comparing the repo's IQ4 and IQ3 percentages directly would mix different prompts and token positions. [Raw results](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/benchmarks/quality/kld_vs_bf16.json)

| Weight recipe | Chat top-1 ↑ | Chat KL ↓ | WikiText top-1 ↑ | WikiText KL ↓ |
| --- | ---: | ---: | ---: | ---: |
| Unsloth UD-Q4_K_M | 97.54% | 0.0214 | 88.75% | 0.0612 |
| NVFP4 + MXFP6 (Blackwell comparison) | 96.32% | 0.0319 | 86.30% | 0.0957 |
| GSQ-RCO IQ3_XXS | 94.77% | 0.0543 | 82.78% | 0.1835 |

DASLab also evaluated its original releases on AIME25, GPQA-Diamond, LiveCodeBench v6, Terminal-Bench 2.1 and DeepSWE 1.1 at `xhigh` reasoning effort. All variants used a BF16 n-gram table, while the repo's 3060 pack ships an IQ4_NL table. Its exact five-task score is therefore unknown. The two agent benchmarks used a single seed. DASLab considers the differences between the two IQ3 builds within benchmark noise. [Evaluation and precision settings](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d0645bfce69cab202c1077fad1243e25bed/README.md)

| Weight recipe | Five-task average ↑ | Difference from BF16 (points) |
| --- | ---: | ---: |
| BF16 | 75.91 | 0.00 |
| GSQ-RCO IQ2_S | 72.31 | −3.60 |
| GSQ-RCO Q2_K_XL | 72.88 | −3.03 |
| GSQ-RCO IQ3_XXS | 76.08 | +0.17 |
| GSQ-RCO IQ3_S | 74.67 | −1.24 |

## Strata alternatives

Strata compared 36 prompts at 160 teacher-forced positions each. Compact matched BF16's top token **89.29%** of the time (mean KL **0.2131**), Balanced **96.79%** (**0.0266**), and Ultra **97.62%** (**0.0134**). Moving from Compact to Balanced accounted for most of the gain on this test. Compare those numbers within Strata's evaluation. [Strata results](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/blob/7075570aadec5c33168c9295521d032bc2b83c48/README.md)
