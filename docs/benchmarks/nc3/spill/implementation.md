# NC3 execution and validation

## What the engine does

The target is the pinned 4.50 bpw SC-H8 EXL3 conversion of Nemotron-Labs Cascade 3 30B-A3B. The draft is the corresponding 8.0 bpw EXL3 DFlash2 conversion. No model files were modified. See [weight and execution hashes](summary.json) and [reproduction commands](reproduce.md).

| Capability | NC3 behavior |
|---|---|
| Expert placement | All 23×128 routed experts can reside on one GPU. The planner can retain only some slots per layer and fetch compressed misses from host memory. Dense weights, the shared experts, the router, all expert arithmetic, recurrent state and attention stay on the GPU. |
| Host backing | The full mirror pins the compressed weights of spilled layers. The low-commit alternative maps the source files and reuses a 790 MiB pinned transfer window. It stages only missed experts during decoding and whole layer banks during grouped prefill. Host copies add latency. The OS may cache much more than 790 MiB. |
| Linear speculative decoding | Five target taps feed a five-layer DFlash2 with a 2,048-token sliding ring. Target verification uses up to eight rows, including the anchor. On rejection the runtime restores Mamba state and replays the committed rows from the saved inputs to the mixers. The target excludes discarded rows from its visible KV length. |
| Draft choices | DFlash2, suffix matching and DFlash2 plus suffix are available. EXL3 drafter projections expand once on the GPU. Choose BF16 or INT8 for the live projections. The selectors can stay on device or use pinned host RAM. |
| Cache tiers | Paged GQA KV with BF16, INT8 or experimental FP8. State checkpoints support prefix branches, interruption, RAM parking and disk reopen. A snapshot holds 47.31 MiB of Mamba state and logits, plus 10 MiB for the neural ring and a small metadata record. INT8 KV adds 3,264 bytes per token, or 255 MiB for 81,920 tokens. |
| Sampling | Greedy and sampled verification. Constraints, forced tokens, logprobs and logit modifiers use the single-row sampler. The real-model suite also checks a biased request followed by a clean request, cancellation, stop conditions and a synthetic token mask. |
| Execution limits | One active request, one GPU, fixed KV reservation and prefill chunks up to 2,048 tokens. The shared elastic memory controller can reclaim expert slots that this loader cannot safely release. No tree verifier, MTP, CPU expert math, TP, EP, vision or PLE. |

The primary runs use the engine's adaptive linear proposal policy with a maximum of seven tokens. In this revision the default uses step-cost ratio 0.095 and zero-proposal cost ratio 0.80. A fixed-width control passes `--min-confidence 0`. The statistics count rounds with at least one proposal. Accepted tokens per round should not be read as a fraction of all draft positions.

## Correctness evidence

The [independent INT8-KV target check](../ref-int8.json) matched 53 of 54 top tokens against a PyTorch implementation of the same EXL3 checkpoint, with mean cosine 0.99353 and KL 0.00369 nats. The new placement probes compare the **entire** archived float32 trace, including the final unused next-token row. Each trace contains 54 × 131,072 finite logits. This measures implementation fidelity to a quantized target. It does not estimate the original model's quantization loss.

At identical prefill splits the real-model test compares 96 speculative outputs against serial target argmax and compares the full next-token vector. The BF16 draft produced 199 proposals and 66 accepted tokens in 29 nonempty rounds, including 6 zero, 21 partial and 2 full acceptances. INT8 produced 192 proposals and 67 accepted tokens in 28 rounds, including 5 zero, 21 partial and 2 full acceptances. On a second identical pass the verifier needed zero new captures. The test explicitly disables adaptive shortening to exercise rollback.

Independent draft probes use one 24-token question, five independently computed BF16 target taps and a seven-token draft block. The top-16 comparison uses the union of the native and reference supports. The same-predecessor check controls for an earlier difference propagating through the candidate selector. Moving the codebooks between GPU and host gave identical probe results at each precision.

| Draft projections | Free-running top-1 | Same predecessor top-1 | Top-16 overlap | Mean total variation |
|---|---:|---:|---:|---:|
| [BF16](draft-bf16.json) | 7/7 | 7/7 | 112/112 | 0.02663 |
| [INT8](draft-int8.json) | 3/7 | 6/7 | 111/112 | 0.02800 |

The discrepant aligned INT8 choice had a reference margin of 0.077. The target verifier decides what reaches the user. Proposal differences can change how many tokens it accepts. These probe sizes are too small to rank draft quality in general.

A wrong positive draft position now fails validation even when every other field is well formed. Copying or repacking an active slot immediately after restore uses the pending checkpoint buffer. Previously the live drafter could overwrite it before adoption. The tests also restore a 2,080-token prefix after the ring wraps, compare 32 continuation tokens and acceptance counts after RAM and disk reuse, and require a miss after changing projection precision.

## Why cache more than four graphs?

NC3 has one ordinary decode shape, eight target verification widths and seven replay lengths after a partial acceptance. The previous four-entry cache discarded useful graphs and synchronized the stream to free them. The new family-local cache retains at most 16 and creates them on demand. Rebuilding the page pool clears them. Other families keep their existing limits.

The Nsight Systems pair uses the same two HumanEval inputs, one 48-token warmup followed by 96 tokens of HumanEval/32. Both use an 8 GiB placement target with the bounded expert transfer window, INT8 draft projections and host selectors. The two speculative builds differ in one production line. The profiler followed every CUDA graph node and the per-process host pin limit was 900 MiB. Both logs warned that the cold uploader fell back to pageable memory. No such limit applies to the main throughput trials.

| Measured during 95 decode intervals | [Four entries](nsight-4.json) | [Sixteen entries](nsight-16.json) |
|---|---:|---:|
| Verification rounds / accepted proposals | 23 / 72 | 23 / 72 |
| CUDA graph instantiations | 26 | 2 |
| Graph executable destructions | 26 | 0 |
| Time in instantiate and destroy calls | 86.8 ms | 1.8 ms |
| Host graph nodes | 858 | 858 |
| Time in host graph nodes | 1,650 ms | 1,592 ms |
| GPU cache-fill kernels | 1,325 ms | 1,325 ms |
| End of first through end of last sampling kernel | 3,558 ms | 3,360 ms |

The trace confirms that evictions disappeared. It also shows that staging varied between runs. The time saved in API calls is only one part of the measured difference. Device and host time can overlap. The sum of host node and fill durations is a useful indication of transfer pressure, particularly when the target cache is small. Neural verification can reduce the number of rounds while increasing the distinct expert IDs needed in each round. On a tight budget it also displaces some target experts.

In an unprofiled control at the same 8 GiB placement, using the default BF16 draft and GPU selectors, the weighted pilot rates in four-entry, sixteen-entry, sixteen-entry, four-entry order were **23.34, 23.73, 23.73 and 23.58 tok/s**. Each trial accepted 430 draft tokens in 204 rounds across the three scored prompts and generated the same tokens. Mean decode rose 1.16% and summed prompt-plus-decode time fell about 0.8%. Reported VRAM rose from 8.61 to 8.64 GiB. Treat this small difference as a local observation.

A forced sweep of all 16 graph shapes showed 74 MiB cold-to-warm device growth, compared with 36 MiB in the four-entry control. These deltas include other first-use costs. On the final runtime the repeat of a 192-token trajectory replayed 45 verifier rounds with zero new verifier captures. The planner now reserves 96 MiB when drafting and 64 MiB for ordinary generation. The main matrix uses the larger reserve. The profiler and short pilot isolate the cache-size change before the reserve adjustment.

## Validation boundary

* Native Windows SM89 used MSVC 19.42 and CUDA 13.5. Linux on a separate host ran CPU tests and CUDA cross-compiles with GPUs hidden. The modified GeForce RTX 4080 was the only device used for inference. Windows queueing checked commit pressure and retried incomplete jobs while unrelated work continued.
* The targeted CUDA tests include the compressed expert cache, host transfer window, EXL3 projection and expansion, Mamba recurrence, DFlash2 and the load plan. Compute Sanitizer reported zero errors or hazards in memory, synchronization and race checks for the first four kernel suites. These are focused checks. They do not establish a release gate for every GPU or model family.
* The Linux build passed all 91 CPU tests in regular, AddressSanitizer plus UndefinedBehaviorSanitizer, and ThreadSanitizer builds. All 50 multithreaded tests passed five repeats in the regular and ThreadSanitizer runs. CUDA 12.8.93 and 13.4.92 cross-compilation for SM86, SM89, SM120 and SM120a found zero local-memory spills in 84 kernel and architecture combinations per toolkit for EXL3, expert caching and Mamba. Only SM89 ran on hardware.
* The independent draft reference uses PyTorch on CUDA for the target and neural projections. The seven sparse proposal distributions are compared after matching the sampled predecessor and aligning support. CUDA memory and KV shape tests include BF16, INT8 and FP8. The [earlier FP8 numerical result](../ref-fp8.json) fell short of the target similarity threshold. Therefore the performance matrix uses INT8 KV.
* HumanEval counts one greedy completion per problem. Its score is a nearly deterministic point estimate with a fixed extractor, a 512-token limit and public tests. It is sensitive to prompt formatting, chunking and execution paths. The Django measurements cover performance only.
