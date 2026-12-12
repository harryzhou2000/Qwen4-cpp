# What limits Qwen4 on the RTX 4080?

For a single conversation with long cached history, **Seppia IQ4 DFlash2 gave the quickest 128-token responses**. At 512K cached plus 8K new tokens, code and books averaged 1.67 s end to end. Patched qwen4_fast IQ4 DFlash2 took 3.60 s, yet decoded at 253 tok/s versus Seppia's 209. Its IQ3 DFlash2 run reached 269 tok/s and finished in 3.73 s. The extra wait for the first token dominated these short replies. [Chart](2026-12-12-unsloth.md) · [Measurements](2026-12-12-unsloth.csv)

## What was measured

The combined CSV contains 48 earlier IQ4 follow-ups at 32K, 64K and 128K, plus 40 IQ3 follow-ups and 16 IQ4 follow-ups at 512K in the new campaign. Each cell averages two independent inputs, one code review and one reading task, with one request per task. All 104 rows include confirmed prefix reuse, 8K new user input and 128 generated tokens. Priming time is excluded. The 512K tests use a 536,576-token capacity, up from 143,360. The extended excerpts also change content, so depth, memory pressure and answer predictability can all influence results.

TTFT measures client time to first visible text, including HTTP handling, templates, tokenization and cache restoration. Decode speed divides 127 by the interval between first and last visible chunks. Several tokens can arrive together. The CSV includes measured wall time in `elapsed_s` and llama.cpp's proposed and accepted draft counts where available. The term check is a literal string check on a truncated answer. [Protocol and prompts](2026-12-12-cached-iq4.md)

### Prefill versus decode

The engine logs also support the prefill ranking. For the IQ4 DFlash2 512K follow-ups, Seppia processed 8,204 and 8,206 fresh tokens in 0.980 and 0.979 s (about 8,380 tok/s). qwen4_fast reported 3,802 and 4,004 fresh tok/s, and llama.cpp reported 1,642 and 1,775 tok/s. The engines time different internal boundaries. Seppia used FP8 KV, qwen4_fast INT8, and llama.cpp F16. Draft weights used INT8, Q4 and BF16 respectively. These are comparisons of deployed configurations.

The decode advantage depends on speculation. At 32K, plain IQ4 averaged 165 tok/s on Seppia and 164 on qwen4_fast. With DFlash2 those rates rose to 277 and 311. At 128K the plain rates were again within 2 tok/s, while DFlash2 reached 228 and 306. Different proposal quality, verification kernels and settings can all contribute.

### Why llama.cpp sometimes lost speed with DFlash2

A round needs to save more target decode time than the draft, verification and state updates consume. On IQ4 at 512K, llama.cpp b13171 proposed up to seven tokens per round. It accepted 64 of 425 proposals for code and 56 of 478 for books. The server logged 2.03 and 1.80 tokens advanced per round including the anchor. The 128-token decode phases took 2.014 and 2.133 s, versus 1.936 and 1.886 s with plain decoding. The cost of the longer speculative rounds outweighed the work saved. Profiling would be needed to assign the loss to individual kernels.

At 64K on IQ4 code, 75 of 355 proposals were accepted and DFlash2 reached 128 tok/s versus 115 plain. On books at the same depth it fell to 105 versus 117. The two-token MTP profile was a better fit through 128K. At 512K, llama.cpp's memory fitter reported six overflowing layers for both plain and DFlash2 IQ4. The larger F16 cache and changed placement complicate cross-engine comparisons at this depth. [llama.cpp speculation implementation](https://github.com/ggml-org/llama.cpp/blob/b13171/common/speculative.cpp)

## IQ3 and IQ4 in the actual files

Unsloth Dynamic (UD) chooses formats per tensor. The following counts come from reading both GGUF shard-one headers for the 40 backbone layers, excluding the separate MTP head. Both keep the ten full-attention query matrices in Q8_0 and share a byte-identical 10.73 GiB host IQ4_NL n-gram table. [Pinned GGUFs](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad)

| Tensor | UD-IQ4_XS | UD-IQ3_XXS |
|---|---|---|
| Routed gate and up, each | 40 IQ4_XS | 24 IQ3_XXS, 8 IQ3_S, 8 IQ4_XS |
| Routed down | 40 Q4_K | 24 IQ3_S, 8 IQ4_XS, 8 Q4_K |
| Token embedding | Q5_K | IQ4_NL |
| Main shard size | 20.52 GB | 17.21 GB |

**IQ4_XS** uses 4-bit indices into 16 nonlinear signed levels, with a block multiplier and eight signed group scales. A 256-weight block uses 136 bytes, or 4.25 bits per weight including metadata. **IQ3_XXS** uses indices into a grid of four-weight magnitude patterns, compressed sign patterns and scales. It uses 98 bytes per 256 weights (3.0625 bits each). **IQ3_S** spends more on grid indices and signs, reaching 110 bytes (3.4375 bits each). Q4_K uses grouped scales and minima with linear 4-bit codes, 144 bytes per 256 weights. [Block definitions and CUDA dot products](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/csrc/ggml_iq_common.cuh)

IQ3 can reduce memory traffic and avoid host spill. Its grid lookups, sign reconstruction and mixed kernel dispatch can cost extra work. With qwen4_fast at 512K, all 10,240 experts fit on the card for both packs, occupying 13.20 GiB for IQ3 and 16.25 GiB for IQ4. Plain decode averaged 133 and 142 tok/s respectively. The IQ3 advantage with drafting varied by prompt, so these results support a memory saving more strongly than a general speedup. Unsloth reported BF16 top-1 agreement of 89.96% for IQ3 and 91.83% for IQ4. [Fidelity study and methodology](../quantization.md)

**Seppia v0.6.4** rejected `blk.0.ffn_gate_exps.weight` with unsupported GGML type 18 (IQ3_XXS) on all six attempted IQ3 jobs. Its GGUF mapping also lacks type 21 (IQ3_S). Even with the mapping added, both types would need compatible tensor layout, decoding and expert compute paths or a conversion at load. The failure occurs during tensor parsing, before a VRAM fit test. [Pinned loader](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/core/host/gguf.cpp#L167-L187)

## External RTX 4080 evidence

I found no directly matched public benchmark for this 32 GiB 4080, the same target and draft packs, and a verified 32K–512K prefix plus 8K fresh input. Public reference points include the following.

- The qwen4_fast authors measured a 16 GB 4080 with IQ3_XXS, reporting 151.4 tok/s plain and 614.8 tok/s speculative on HumanEval. Their model pack, task and speculative protocol differ, and the host had an unusually slow PCIe connection. Locally, Unsloth IQ3 plain reached 154 tok/s at 32K. The similar plain rates are a rough sanity check. [Upstream hardware and measurements](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/docs/BENCHMARKS.md)
- Ares reported 40–52 tok/s and 0.35–0.97 s on a cached turn with an RTX 4080, UD-Q4_K_M, Q8 KV, a 90,112-token window and plain decoding. The report gives no matched 8K suffix. [Ares test](https://github.com/prometheion/ares/pull/204)
- A Strata community test used a 16 GB 4080 SUPER with Q4_0 KV, different weight recipes and DFlash2. Its long-context accuracy tests and decode benchmarks are separate measurements. [Strata comparison](https://github.com/Niko1221/Strata/pull/9243)
