# Cascade 3 on a single RTX 4080

**[Current PR build, results and exact setup](spill/rebase/final/README.md)** · [0.8.2 integration](spill/rebase/README.md) · [Earlier spill campaign](spill/README.md)

The original experimental Seppia build ran the [4.50 bpw SC-H8 EXL3 target](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8/tree/e776cfd4361a83563554633360e9875053786152) directly. It is an experimental text path for one active request. [Build, test and reproduce](reproduce.md).


**This 4080 has 32 GiB.** The original resident build measured below placed all 52 layers on the GPU and planned 19,057,052,160 bytes (17.75 GiB) of static weights. At revision `4be626a` the planner rejected `--vram-budget 16gb` before upload. The newer branch can keep compressed routed experts in host memory and use the same GPU for all projections.

**Start with `--quant kv=int8` for long-context coding.** It used less memory, decoded faster on both cached requests and passed seven more HumanEval tasks. BF16 is the default and reached the first token sooner on both cached requests. Use BF16 for numerical comparisons.

## What the 4080 did

[Live BF16 results](coding.json) and [INT8 KV repeat](coding-int8.json) use the same prompts, model, 1,024-token prefill chunks and greedy non-thinking sampling. The standalone run reserves 16,384 context tokens. The cached runs reserve 81,920 with four checkpoints. All reported requests used one GPU and one active slot.

| Django prompt | Restored | New input | BF16 prime | BF16 TTFT | BF16 tok/s | INT8 prime | INT8 TTFT | INT8 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Issue only | 0 | 8,073 | — | 1.58 s | 170.3 | — | 1.60 s | 173.0 |
| 32K + 8K | 31,824 | 8,080 | 6.75 s | 1.92 s | 155.1 | 6.86 s | 2.00 s | 165.2 |
| 64K + 8K | 64,240 | 8,079 | 14.62 s | 2.24 s | 141.6 | 15.35 s | 2.45 s | 158.4 |

The runner uses Seppia's native `validate --gen-tokens` path, including the scheduler, sampler and one-row CUDA graph replay. TTFT starts inside the engine, after tokenization. It excludes loading, warming the graph, priming the prefix and transport. Decode throughput is `(generated_tokens − 1) / decode_s`. Each Django row is one live completion capped at 1,024 tokens. The model chose its own output. No continuation was forced.

The [coding prompt hashes](../coding/pilot.json) match the Qwen4 experiments. The nominal lengths refer to Qwen4 tokens. For [SWE-bench Verified task django__django-10554](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) the NC3 tokenizer gives different lengths. The 32K and 64K workloads prime real repository files, generate one token and submit an unrelated question to displace the active sequence. The timed turn includes the same files, an assistant acknowledgement and the issue with selected source excerpts. Runtime counters must confirm `reuse=checkpoint`. The standalone 8K row has a shorter prompt and measures a different workload.

**INT8 KV decoded 6.5% and 11.8% faster** at 32K and 64K in these runs. Time to first token increased by 83 ms and 211 ms. At these lengths BF16 used 19.84 GiB and INT8 19.62 GiB according to the engine. Different KV arithmetic changed the generated text. These are single live samples, so they cannot separate the cost of KV reads from differences in expert routing or host activity.

The INT8 standalone response ended at 962 tokens. All five other Django responses reached the 1,024-token cap. The longest repeated substring in the BF16 64K answer was an **826-character patch fragment**, with 315 repeated 512-character windows absent from the input. INT8's longest 64K repeat was 66 characters. This sample is too small to infer a general repetition rate. No patch was applied or scored on SWE-bench.

## Is it correct?

With BF16 KV the native CLI passed **140/164 (85.37%)** on [HumanEval](humaneval.json) with one greedy completion per task, no thinking or drafting, an 8,192-token context, 128-token prefill chunks and a 512-token generation cap. There were 23 assertion failures and one exception. Tasks 32, 124 and 129 hit the cap. The total was 28,373 generated tokens, median TTFT 69.7 ms and weighted decode throughput 174.6 tokens/s. The final run reproduced every BF16 answer token across the last upstream rebase. Greedy output is nearly deterministic under the same settings.

[INT8 KV](humaneval-int8.json) passed **147/164 (89.63%)** at 174.8 tokens/s with a median TTFT of 69.7 ms. The two runs had 100 identical token sequences and 102 identical extracted programs. Both passed 139 problems and failed 16. INT8 gained tasks 26, 77, 83, 86, 93, 101, 124 and 128, and lost task 95. Tasks 32 and 129 hit the cap. One paired set shows that cache precision can change greedy trajectories. It cannot establish that lower precision generally improves accuracy.

[Thinking-enabled smoke tests](reasoning.json) on HumanEval 0, 32 and 161 used a separate 3,072-token budget. Tasks 0 and 161 reached an answer in 677 and 505 generated tokens. Task 32 exhausted the entire budget in reasoning. The scored runs above used a closed thinking block.

For HumanEval/32, the engine restored 304 of 312 input tokens. Each replay matched its cold, identically split control, with 563 generated tokens for BF16 and 269 for INT8. Without checkpoint splitting the INT8 response was 867 tokens under the same 1,536-token cap. A different split can produce different logits even with greedy sampling. The real-model L1 test independently exercises a branch with edits at token 128, cold regeneration in a different tenant, cancellation during prefill and decode, graph reuse and physical page moves for all three KV formats.

### Independent full-vocabulary check

A separate PyTorch implementation reads the same quantized shards, unpacks the trellis and computes the recurrence and attention from the model equations. It teacher-forces native token IDs. This tests the implementation of the quantized checkpoint. Measuring the accuracy cost of the conversion would require the original NVIDIA weights. Each prompt contributes one prefill row plus eight decode rows of 131,072 logits. The last row predicts a ninth, unused token. The preselected checks were mean cosine above 0.99 and mean KL(reference ∥ native) below 0.10 nats.

| Native KV and prefill chunk | Oracle KV | Next token matches | Mean cosine | Mean KL, nats |
|---|---|---:|---:|---:|
| BF16, 128 | BF16 | 54/54 | 0.99360 | 0.00418 |
| BF16, 1 | BF16 | 54/54 | 0.99288 | 0.00606 |
| INT8, 128 | BF16 | 54/54 | 0.99312 | 0.00242 |
| INT8, 128 | INT8 | 53/54 | 0.99353 | 0.00369 |
| FP8, 128 | BF16 | 53/54 | 0.98205 | 0.01211 |
| FP8, 128 | FP8 | 53/54 | 0.98360 | 0.00973 |
| BF16, 128, longer code | BF16 | 44/45 | 0.99721 | 0.00826 |
| BF16, 2,048, longer code | BF16 | 44/45 | 0.99746 | 0.01035 |

* Native BF16 eager and CUDA graph traces were byte-identical. The two native chunkings on longer code selected the same top token on [45/45 rows](edges.json) across 511, 512, 513, 1,024 and 2,048-token inputs. Both differed from the independent reference at the unused row for the 513-token case.
* INT8 passed both mean checks. The discrepancy with the INT8 oracle was the unused row for a 16-token prompt, where the top two reference logits were 0.0285 apart. FP8 missed the cosine criterion against both references. Keep BF16 as the default. These short checks do not establish long-context accuracy.
* [BF16 reference results](ref-bf16.json), [INT8](ref-int8.json), [FP8](ref-fp8.json) and [longer code](ref-edges.json) include trace hashes, minima, maxima and disagreement positions. The independent short calculations were reused only after a SHA-256 match of all five traces. The longer code reference also matched both final trace hashes. The native eager replay reported zero KL over all 54 short rows and all 657 generated pilot tokens matched greedy argmax.

## Memory, tests and limits

Six full attention layers store paged KV at 6,144 bytes per token for BF16, 3,264 for INT8 and 3,168 for FP8 including scales. The 81,920-token BF16 run maps 5,120 pages, or 480 MiB. The 23 Mamba-2 layers add convolution history and FP32 recurrent state. Together with the last logits these use 47.31 MiB per active or saved state. Four GPU checkpoints add about 189 MiB and share eligible KV pages. The observed maximum prompt length was 72,319 tokens. The model config's 1,048,576-token ceiling was not tested.

The local Seppia revision is `4be626a4f1f80c10f6e3768f0a90f9e6f96c8442` on [upstream `aef0558`](https://github.com/sfumato-ai/seppia/commit/aef0558d5412fc1a8506f88827121b3abcf812da). The NC3 commits add a family-specific loader, Mamba-2 state, graph-enabled decode, EXL3 `mul1` projections, tokenizer support and test coverage. The tested executable SHA-256 is `1ea6cb99e9db253e54e44cd84d6fdf0eed50a526334e6aeef8e691ee2153e9e3`.

The final change pins the host buffer for KV page IDs, fences writes independently from token uploads and skips unchanged page IDs. The preceding Seppia revision `1744830` measured 153.8/141.9 tokens/s with BF16 and 165.0/158.4 with INT8 on the two cached cases. Those measurements are preserved in this repository at `9141bbb` and the BF16 numbers appear in the engine's in-tree guide. The two measurements per configuration do not establish a speedup from staging.

The new binary reproduced all 46 coding and 328 HumanEval token streams and all seven logit traces. The grader reused the container verdicts after matching the full program hashes and grading image, and reran its five controls. A separate run with `SEPPIA_HOST_PIN_LIMIT_MB=0` reported `nemotronh_pageable_io(x1)` and preserved the warmup and three pilot responses.

* On Windows, 23 focused CPU tests, two CUDA kernel suites and the model-backed L1 test passed. The kernel tests include independent CPU calculations. Compute Sanitizer memcheck, synccheck and racecheck on the same kernels in fast mode reported zero errors or hazards. The Unsloth IQ4 Qwen4 plan at 8,192 tokens was identical across the last upstream rebase. No other model's full generation suite was run.
* On Linux, 91 CPU tests and the full lint gate passed without a GPU. The latter ran in an isolated PID namespace with a reaping init. On the busy host the process monitor missed several short-lived test processes. Windows failed two unrelated Linux filesystem mock checks. The Linux SM89 CLI also built. The dead-kernel check found no new or stale entries. Spill checks found no local spill traffic in the two new CUDA modules across SM86, SM89, SM120 and SM120a. Only SM89 was executed.
* The 4080 was the sole inference device. Generated programs were graded in Linux containers. The workload ran alongside unrelated Windows applications. The guard stopped only the benchmark process when system commit ran low, and those incomplete groups were rerun from the start. The recorded times describe this host and workload.
