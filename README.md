# Qwen4 on GeForce

**[Nemotron-Labs Cascade 3 on Seppia 0.8.3 and ExLlamaV3](docs/benchmarks/nc3/spill/rebase/final/README.md)** · On a modified 32 GiB RTX 4080, hybrid drafting led at 32K cached Django with 177.7 tok/s. At 64K, the resident target alone led Seppia at 154.6 tok/s. With a 15 GiB placement budget and a full pinned copy of spilled experts, that target reached 82.9 and 82.2 tok/s. On HumanEval, DFlash2 raised resident throughput from 170.9 to 325.4 tok/s. All six Seppia runs scored 144/164. [Reproduce](docs/benchmarks/nc3/spill/rebase/final/reproduce.md) · [A5000 cross-check](docs/benchmarks/nc3/spill/rebase/final/sm86/README.md) · [Original KV comparison](docs/benchmarks/nc3/README.md)

**[Muse Glimmer 1.5 on the same coding tasks](docs/benchmarks/coding/glimmer-1.5.md)** · The RTX 4080 runner uses a separate llama.cpp build, Meta's INT4 GGUF and the official DFlash2 drafter. It checks prompt hashes, GPU placement, cache reuse and speculative decoding.

## Seppia follow-ups

[Reproduce all 21 Linux checks on #486](docs/benchmarks/coding/semantic-checkpoints/after-486.md). The performance reports below pin the builds measured on the RTX 4080 and A100 PCIe.

| Independent change | Finding |
|---|---|
| [#484 · Failed saves](https://github.com/sfumato-ai/seppia/pull/484) | [Fault injection](docs/benchmarks/coding/semantic-checkpoints/checkpoint-fixes.md#save-failure-proof) showed that a failed copy could leave an incomplete checkpoint visible. The patch releases it. |
| [#487 · Checkpoint limit](https://github.com/sfumato-ai/seppia/pull/487) | Four states [cut FP8 edit TTFT by 43%](docs/benchmarks/coding/semantic-checkpoints/explicit-limit.md) on the A100. Seal4 lost the hit when its private tail pages were evicted. |
| [#488 · Expert transfers](https://github.com/sfumato-ai/seppia/pull/488) | [Matched Django decode](docs/benchmarks/coding/offload/decode-fill-483.md) gained 4.4–6.0% with constrained placement on the A100 and stayed flat when resident. Both builds scored 150/164 on HumanEval. [4080 controls and Nsight traces](docs/benchmarks/coding/offload/decode-fill.md) |

## Earlier comparisons

**[Seppia #478 and KV reuse](docs/benchmarks/coding/semantic-checkpoints/after-478.md)** · [#470 on the RTX 4080](docs/benchmarks/coding/semantic-checkpoints/after-470.md) · [Results by workload](docs/benchmarks/coding/semantic-checkpoints/README.md#results-by-workload) · [#457](docs/benchmarks/coding/semantic-checkpoints/after-457.md) · [Wave B](docs/benchmarks/coding/semantic-checkpoints/after-448.md) · [0.8.2 release](docs/benchmarks/coding/semantic-checkpoints/after-451.md) · [Reproduce the public tests](docs/benchmarks/coding/semantic-checkpoints/reproduce-428.md) · The maintainers closed both PRs as superseded. Two separate fork branches test extra history for a single coding agent, rollback on copy failure and overlapped expert transfers.

Earlier comparisons in the same series cover [#446](docs/benchmarks/coding/semantic-checkpoints/after-446.md), [#442](docs/benchmarks/coding/semantic-checkpoints/after-442.md), [#439](docs/benchmarks/coding/semantic-checkpoints/after-439.md), [#431](docs/benchmarks/coding/semantic-checkpoints/after-431.md) and [#428](docs/benchmarks/coding/semantic-checkpoints/after-428.md). The last two include 14,848 MiB placement runs.

**[Seppia PRs after upstream #307](docs/benchmarks/coding/semantic-checkpoints/after-307.md)** · With an 8,192 MiB placement target on the RTX 4080, [#223](https://github.com/sfumato-ai/seppia/pull/223) improved median 32K prefill by **7.6%**. Four checkpoints in [#275](https://github.com/sfumato-ai/seppia/pull/275) cut 8K follow-up TTFT from **2,199.5 to 312.5 ms**. All three builds missed the new four-slot verification threshold at 92/96.

**[Seppia PRs after upstream #289](docs/benchmarks/coding/semantic-checkpoints/after-289.md)** · On the RTX 4080, the narrowed [#223](https://github.com/sfumato-ai/seppia/pull/223) improved median prefill by **6.3%** in the 32K window. Short follow-up decode was 6.6% slower. With one active request, [#275](https://github.com/sfumato-ai/seppia/pull/275) cut median 8K follow-up TTFT from **2,191.5 to 315.5 ms** using four recurrent checkpoints and 254 MiB more reported peak memory.

**[Seppia expert offload against upstream `40ce074`](docs/benchmarks/coding/offload/submission/README.md)** · On matched Django continuations with 32K / 64K cached, the [original submission of PR #223](https://github.com/sfumato-ai/seppia/pull/223) improved median paired decode by **18.3% / 18.4% at 12 GiB** and **8.6% / 9.4% at 16 GiB**. These are software placement targets on a modified 32 GiB RTX 4080. All four HumanEval runs produced identical answers and scored **152/164**, one short of the study threshold. [Public benchmark](docs/benchmarks/coding/offload/submission/README.md#public-benchmark) · [Reproduce](docs/benchmarks/coding/offload/reproduce.md#reproduce-the-submission-series) · [Earlier series](docs/benchmarks/coding/offload/README.md)

**[RTX 4080 coding benchmarks with packed experts](docs/benchmarks/coding/fork-4080-packed.md)** · On Unsloth UD-IQ4_XS, the [opt-in Seppia fork](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-moe89/docs/QWEN4_CODING.md) reproduced all 164 upstream `b144227` HumanEval answers, with **153 passes**. On matched 4,096-token Django continuations with 32K / 64K cached and 8K new input, the fork improved decode by **9.2% / 6.3%** with growing KV under a software 16 GiB ceiling and **2.0% / 1.0%** with resident experts. See the [component comparisons](docs/benchmarks/coding/fork-4080-packed.md#which-changes-helped-under-the-16-gib-ceiling) and [earlier results against `df833db`](docs/benchmarks/coding/fork-4080.md).

[Independent 64K requests](docs/benchmarks/coding/fork-4080.md#independent-64k-requests) · [HumanEval changes](docs/benchmarks/coding/fork-4080-numerics.md) · [Reproduce the results](docs/benchmarks/coding/fork-4080-reproduction.md) · [Why parked prefixes miss](docs/benchmarks/coding/fork-4080-parking.md) · [Checkpoint storage](docs/prefix-storage.md) · [Turn checkpoints on Seppia main and the fork](docs/benchmarks/coding/semantic-checkpoints/after-274.md)

**[Earlier Seppia coding decode on the 4080](docs/benchmarks/coding/fork-coding.md)** · The [opt-in fork](https://github.com/harryzhou2000/seppia/blob/codex/qwen4-hybrid/docs/QWEN4_CODING.md) retained **154/164 HumanEval** and the plain upstream Django replies. At 32K / 64K cached plus 8K new input, greedy live decode reached **359 / 391 tok/s** with resident experts. Under a software 16 GiB ceiling, reserving the entire 536,576-token context gave **235 / 232 tok/s** against upstream's 178 / 173. Bounded growth gave **329 / 353 tok/s** while keeping 512K available. [Decode comparison](docs/benchmarks/coding/fork-coding.svg) · [Prefill](docs/benchmarks/coding/fork-coding-prefill.svg) · [Memory through 512K](docs/benchmarks/coding/fork-coding-depth.svg) · [Reproduce](docs/benchmarks/coding/fork-coding-reproduction.md)

**[How Qwen4 looks up n-grams](docs/ple.md)** · Both Unsloth GGUF pairs keep the 10.73 GiB Engram table in IQ4_NL and its key and value projections in BF16. The original ISTA IQ3 table is BF16 and occupies 38.15 GiB. The [header and row reader](scripts/ple_lookup.py) reproduces the hash and decodes a selected row from disk.

**[Upstream DFlash2 hybrid vs guarded FullTree](docs/benchmarks/coding/fork-hybrid.md)** · On the RTX 4080, upstream hybrid raised HumanEval decode from **723 to 892 tok/s** resident and **555 to 591** under a 16 GiB ceiling. Both upstream modes scored **154/164**. Guarded FullTree reached **157/164** at **901 and 599 tok/s**. Hybrid took fewer verification rounds on fixed Django responses, but the wider batches cost more per round. [Results at both budgets](docs/benchmarks/coding/fork-hybrid.svg) · [Isolated experiments on upstream main](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-hybrid).

**[FullTree draft shortlist and history experiments](docs/benchmarks/coding/fork-shortlist.md)** · The Q4 shortlist cut measured GPU time from 224 to 184 µs, but took more rounds on both fixed 64K outputs. On the upstream continuation the new history probe improved guarded FullTree from **372.2 to 374.5 tok/s** resident and **166.9 to 168.7** with a 16 GiB ceiling. Upstream reached **384.3 and 172.5**. The probe passed **157/164 HumanEval** at both budgets and repeated 2,081 characters on live 64K resident. The experiments remain off by default. [Live and fixed results](docs/benchmarks/coding/fork-shortlist.svg) · [Reproduce](docs/benchmarks/coding/fork-shortlist.md#reproduction).

**[Updated FullTree](docs/benchmarks/coding/fork-decode.md#results-on-the-updated-fork)** · The optional history guard passed **157/164 HumanEval** and reached **386.4 / 367.2 live tok/s** at 32K / 64K cached + 8K on Django. Under the 16 GiB ceiling it reached **180.2 / 167.6**. It led main at 32K and trailed at 64K. The guard changed the generated text on Django and never intervened on HumanEval. [Live vs fixed outputs](docs/benchmarks/coding/fork-decode.md#same-executable-with-and-without-the-guard).

**[Why main led at 64K](docs/benchmarks/coding/fork-decode.md)** · Replaying each engine's 4,096 tokens on both engines shows that the continuation accounted for 1.16 s of a 1.55 s resident decode gap. With a 16 GiB ceiling it accounted for 0.33 s of 1.76 s. FullTree took fewer rounds on either fixed text, but each round cost more. [Breakdown](docs/benchmarks/coding/fork-decode.svg) · [Reproduction](docs/benchmarks/coding/fork-decode.md#reproduce-the-experiment).

**[Upstream Seppia and FullTree](docs/benchmarks/coding/fork.md#upstream-and-fork-comparison)** · At 32K cached + 8K Django on the 32 GiB RTX 4080, [FullTree](https://github.com/harryzhou2000/seppia/tree/codex/qwen4-geforce) averaged **372.9 live tok/s**, [upstream main at 48f951d](docs/benchmarks/coding/fork.md#upstream-main-at-48f951d) **356.4**, and the original v0.6.4 base **331.6**. HumanEval scored 157/164 for FullTree and 154/164 for both upstream builds. Main led live decode at 64K, 128K and 512K on the 32 GiB card. [All context lengths and 16 GiB results](docs/benchmarks/coding/fork.md#long-context-with-a-constrained-board) · [Fork plan](docs/plans/2026-12-13-seppia-fork.md).

**[FullTree on the fixed 4,096-token branch-order continuation](docs/benchmarks/coding/branch-carry.md)** · On the modified 32 GiB RTX 4080, Seppia FullTree averaged **380.64 tok/s**, ahead of qwen4_fast hybrid at **376.65** and Lattice at **348.99** in all eight matched positions. FullTree passed **157/164 HumanEval** and reached the first live token in **742–776 ms** on cached 32K + 8K Django. Live generation remained slower at 373.9 tok/s versus hybrid's 436.6, with shorter repeated passages. [Build, serve and reproduce](docs/benchmarks/coding/branch-phase-reproduction.md) · [Earlier Strided comparison](docs/benchmarks/coding/branch-phase.md).

**[Seppia IQ4 hybrid decoding on the 32 GiB RTX 4080](docs/benchmarks/coding/hybrid.md)** averaged **760 ms TTFT and 404.5 live tok/s** across six paired runs on 32K cached + 8K Django. It scored **157/164 on HumanEval**. The 4,096-token reasoning stream repeated a 2,818-character passage. On two fixed continuations the gain over the branch control was 7.5% and 2.3%. The 425 and 445 tok/s targets remain open. [Reproduce the measurements or serve the opt-in worker](docs/benchmarks/coding/hybrid-reproduction.md).

**[Earlier IQ4 controls on the same card](docs/benchmarks/coding/branch-order.md)** · At 32K cached + 8K Django, two-stream Seppia reached 754 ms TTFT, 367.4 tok/s and 155/164 HumanEval. The branch-specific expert reduction reached 754 ms, 343.5 tok/s and 156/164. qwen4_fast led decode at 445.2 tok/s and 152/164. [Reproduce the runs](docs/benchmarks/coding/branch-order-reproduction.md) or [inspect the profiling overhead](docs/benchmarks/coding/graph-overhead.md).

**[Seppia DFlash2 tree verification](docs/benchmarks/coding/tree.md)** scored 155/164 on HumanEval. Branching gained 3.0–3.6% on matched continuations but lost 4.0% on live Django. The [state tests](docs/benchmarks/coding/tree.md#implementation-and-state-checks) show how expert addition order can change a greedy answer.

Seppia and its modifications are covered by the [Seppia Business Source License 1.1](scripts/Seppia-LICENSE.txt), copyright © 2026 ScrapeGraphAI Inc. See its terms for limits on production use.

**[Seppia rollback fix and two-stream decode](docs/benchmarks/coding/qsa-tail.md)** reached 0.76 s to first token and 367 tok/s on cached 32K + 8K Django with 155/164 HumanEval. The stream change gained 2.9% on identical live output. The [new tests](docs/benchmarks/coding/qsa-tail-test.csv) cover a sparse indexer state error after rejecting speculative tokens. [Build and serve the opt-in worker](docs/benchmarks/coding/qsa-reproduction.md).

**[qwen4_fast IQ4 results on the 32 GiB RTX 4080](docs/benchmarks/coding/attention.md)** combine matrix loads in sparse attention with hybrid decoding. On 32K cached + 8K Django, qwen4_fast reached 0.91 s to first token and 445 tok/s at 152/164 HumanEval. Mixed prefill reached 0.86 s and 393 tok/s at 153/164. Seppia BF16 dense remains the reference at 0.77 s, 340 tok/s and 154/164. [Compare identical continuations](docs/benchmarks/coding/crossed-replay.md) or [build, serve and reproduce](docs/benchmarks/coding/replay-reproduction.md).

**[FP8 projection trials](docs/benchmarks/coding/projection-trials.md)** compare FP8 prefill on qwen4_fast with [measured DFlash2 verification costs on Seppia](docs/benchmarks/coding/verification-cost.md). The experimental Seppia INT8 draft policy reached 155/164 on HumanEval, 0.76 s to first token and 335 tok/s on 32K cached + 8K Django.

**[IQ4 on the RTX 4080](docs/benchmarks/coding/prefill.md)** reached 0.94 s to first token and about 400 tok/s on cached 32K + 8K Django with the new wide expert kernels. It reproduced all 164 stock qwen4_fast answers and scored 152/164 against 154/164 for Seppia BF16 dense with an INT8 draft. [Compare the full sweep](docs/benchmarks/coding/tuned.md) or [build and serve the opt-in profile](docs/benchmarks/coding/tuned-reproduction.md).

**[Combined accuracy and speed](docs/benchmarks/coding/tables.md)** now covers 21 profiles, including [ISTA GSQ-RCO IQ3, qwen4_fast BF16 attention and Seppia BF16 dense](docs/benchmarks/coding/variants.md). All added rows use the full 32 GiB card.

**[Full HumanEval correctness and 16 GiB trials](docs/benchmarks/followup/README.md)** compare the IQ4 paths across all four engines. [Review task-level differences](docs/benchmarks/followup/scores.md).

**[IQ4 coding benchmarks](docs/benchmarks/coding/README.md)** cover four engines, HumanEval, cached SWE-bench Verified inputs through 512K + 8K, and native Windows versus WSL2. [Rebuild the tables and charts](docs/benchmarks/coding/reproduce.md) with Python alone.

Start with **Qwen4-35B-A3B, Unsloth UD-IQ4_XS GGUF, and Seppia on the RTX 4080**. The 4080 in this machine reports 32 GiB. The model's main shard is 19.11 GiB and its 10.73 GiB n-gram lookup table can live in host memory. This leaves room on an idle card for the context cache, recurrent state and prefill workspace. The same download works as a llama.cpp reference and for a two-GPU layer split. Start with text chat and one active sequence. [Model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Seppia](https://github.com/sfumato-ai/seppia/tree/v0.6.4)

## Rebuild the charts

[View the cached results](docs/benchmarks/2026-12-12-unsloth.md) · [Read the performance analysis](docs/benchmarks/analysis.md) · [Download the 104 measurements](docs/benchmarks/2026-12-12-unsloth.csv)

From the repository root, use Python 3.13 with Matplotlib. The plotting script runs offline once dependencies are installed. All input data is in Git. No model files or GPU are needed.

```sh
python -m pip install matplotlib==3.11.2 numpy==2.5.5
python scripts/plot_results.py
```

The script writes the tracked Markdown overview, a PNG heatmap and a three-page PDF (mean, code, books) in `docs/benchmarks/`, all named `2026-12-12-unsloth` with the corresponding extension. The two large figures are local build outputs.

## Download

Run from the repo root in PowerShell. Python 3.10+ and an internet connection are required. The script pins the model revision, fetches only the selected files, and uses the Hub client's local download metadata for retries. All packs go under the Git-ignored `models/` directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install huggingface_hub==1.33.0
.\.venv\Scripts\python scripts/download_model.py --dry-run
.\.venv\Scripts\python scripts/download_model.py
```

| Argument | Download | Use |
| --- | ---: | --- |
| `iq4` (default) | 29.84 GiB | Two Unsloth UD-IQ4_XS GGUF shards. Shard 1 contains the main model and built-in MTP. Keep shard 2 beside it for n-gram lookups. Open shard 1. |
| `dflash2` | 0.74 GiB | [RadixArk five-layer draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) for Seppia, with its config in `models/dflash2`. |
| `tokenizer` | 23 MiB | The five `tokenizer-compat` files used to construct the Django inputs. This subset is also in the `iq3` pack. |
| `iq3` | 25.15 GiB | qwen4_fast's packed GSQ-RCO-IQ3_XXS main weights, IQ4_NL lookup table, DFlash2 drafter, routing profile and tokenizer. Use on the 3060 when preserving VRAM matters. |
| `gsq-iq3` | 52.62 GiB | ISTA-DASLab GSQ-RCO IQ3_XXS GGUF with the recommended BF16 n-gram table. |
| `gsq-iq3-q8` | 34.74 GiB | Same trunk with the smaller Q8_0 n-gram table. |
| `sc117-iq4` | 29.84 GiB | SC117 abliterated UD-IQ4_XS, two GGUF shards in `models/sc117/UD-IQ4_XS`. |
| `huihui-iq3` | 26.76 GiB | Huihui abliterated UD-IQ3_XXS, two GGUF shards in `models/huihui/unsloth/UD-IQ3_XXS`. |
| `huihui-iq4` | 29.84 GiB | Huihui abliterated UD-IQ4_XS, two GGUF shards in `models/huihui/unsloth/UD-IQ4_XS`. |
| `vision-bf16` | 861 MiB | Optional [Qwen4 vision encoder and merger](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/mmproj-BF16.gguf). Add `--vision models/vision/mmproj-BF16.gguf --quant vision=bf16` to a compatible Seppia IQ4 launch. |
| `glimmer-1.5-int4` | 17.91 GiB | [Meta Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) INT4 Q4_K GGUF, DFlash2 drafter and INT4 vision projector in `models/muse-glimmer-1.5-30b/`. |
| `nc3` | 18.33 GiB | Both Nemotron-Labs Cascade 3 30B-A3B packs below for ExLlamaV3 or TabbyAPI. |
| `nc3-exl3` | 17.78 GiB | [leventct EXL3 4.50 bpw SC H8](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8/tree/e776cfd4361a83563554633360e9875053786152), three target shards, index, quantization metadata, tokenizer and chat template. |
| `nc3-dflash2` | 0.56 GiB | [leventct DFlash2 EXL3 8.0 bpw](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw/tree/1db54525569d42d426526d58fb274b5eda44338e), the matching community drafter and its configs. |

For Cascade 3, the combined command checks both pinned inventories before downloading. TabbyAPI can use `models/nc3/targets` as its model directory and `models/nc3/drafts` as its draft directory. Each subdirectory keeps the model name from the Hub. The [drafter's published recipe](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2-EXL3-8.0bpw/blob/1db54525569d42d426526d58fb274b5eda44338e/README.md) uses up to seven proposals with dynamic drafting and a confidence threshold of 0.25.

```powershell
.\.venv\Scripts\python scripts/download_model.py nc3 --dry-run
.\.venv\Scripts\python scripts/download_model.py nc3
.\.venv\Scripts\python scripts/download_model.py nc3 --verify
```

To download all three Glimmer files together and verify their SHA-256 hashes, run these commands. The separate `dflash2` and `vision-bf16` packs above are for Qwen4.

```powershell
.\.venv\Scripts\python scripts/download_model.py glimmer-1.5-int4
.\.venv\Scripts\python scripts/download_model.py glimmer-1.5-int4 --verify
```

Select a variant with e.g. `.\.venv\Scripts\python scripts/download_model.py huihui-iq3`. Keep both shards together and open shard 1 in a GGUF engine. Use `--verify` to hash existing files against the pinned Hub inventory. This reads local files and remote metadata without downloading weights. [SC117 pinned inventory](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/tree/4506910f25535c114bb2139213518677e6c1335e/UD-IQ4_XS) · [Huihui pinned inventory](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF/tree/c80969426b9e0715ff2a35c19eed74fa55d7b6e5/unsloth)

Download the optional 3060 pack with `scripts/download_model.py iq3` using the same Python interpreter. A dry run checks the pinned remote inventory and prints file sizes without fetching weights. The base iq4 and iq3 packs together occupy about 55 GiB on disk. The native pack and GGUF have different loaders. [IQ4 files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS) · [IQ3 files](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast/tree/19470ce0e2f23c891123b288879d9396980a437e)

The default endpoint is Hugging Face. Direct requests intermittently timed out from this host. Both inventories and a small tokenizer-file transfer succeeded with `$env:HF_ENDPOINT = 'https://hf-mirror.com'` set for the PowerShell session.

## Run the prepared Windows engines

From this checkout, start one foreground server. Use Ctrl+C to stop it. Binaries and DLLs live under the ignored `.runtime/` directory. The launcher selects GPUs in PCI bus order and binds to loopback.

| Command | GPU | Weights | Port |
| --- | --- | --- | ---: |
| `.\scripts\serve.ps1 llama` | 4080 | UD-IQ4_XS GGUF | 8005 |
| `.\scripts\serve.ps1 llama -Gpu both` | 4080 + 3060, 3:1 layer split | Same GGUF | 8005 |
| `.\scripts\serve.ps1 seppia` | 4080 | Same GGUF | 8003 |
| `.\scripts\serve.ps1 qwen4_fast` | 3060 | GSQ-RCO IQ3_XXS native pack | 8004 |

Start with 4,096 tokens and plain decode. Set `-Context 32768` to test a larger window, `-Gpu 0` or `-Gpu 1` to target one card, and `-Port` to change the listener. `-Speculative` selects built-in MTP for the GGUF engines and hybrid drafting for qwen4_fast. The llama.cpp profile uses one slot and lazy n-gram reads. Seppia keeps embeddings on the host. Our default is now `dense=bf16,kv=fp8,draft=int8` following the [PLE accuracy test](docs/benchmarks/followup/precision.md). See [32K profiling and qwen4_fast chunk controls](docs/benchmarks/coding/profile32.md) for the throughput tradeoffs. Its v0.6.4 Qwen4 runtime maps an INT8 KV request to FP8. qwen4_fast uses INT8 KV and chooses an expert residency profile based on the selected GPU. [Seppia KV format resolution](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/arch.h#L79)

To send a smoke request from a second PowerShell window, set the port for the running engine. All three implement `/v1/models` and `/v1/chat/completions`.

```powershell
$base = 'http://127.0.0.1:8005/v1'
$model = (Invoke-RestMethod "$base/models").data[0].id
$body = @{
    model = $model
    messages = @(@{role='user'; content='What is 2 + 2? Answer with the single digit only.'})
    temperature = 0
    max_tokens = 32
    reasoning_effort = 'off'
    chat_template_kwargs = @{enable_thinking=$false; reasoning_effort='off'}
} | ConvertTo-Json -Depth 5
(Invoke-RestMethod "$base/chat/completions" -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

### Installed builds

| Engine | Local runtime layout | Release |
| --- | --- | --- |
| llama.cpp | `.runtime/llama/llama-server.exe` with the matching x64 CUDA 12.4 runtime ZIP extracted beside it | [b13171](https://github.com/ggml-org/llama.cpp/releases/tag/b13171) |
| Seppia | `.runtime/seppia/bin/seppia.exe` from the Windows x64 cu128 ZIP | [v0.6.4](https://github.com/sfumato-ai/seppia/releases/tag/v0.6.4) |
| qwen4_fast | `.runtime/qwen4_fast/tools/serve.py` from the tagged checkout, its Windows x64 IQ executable and DLLs at the checkout root, and `tokenizers` and `jinja2` in the repo's Python venv | [v0.4.0](https://github.com/chenwainuo/qwen4_fast/releases/tag/v0.4.0) |

All four launch configurations above returned `4` to the smoke request at a 4,096-token context setting. Single-GPU speculative mode also passed on each engine. In the dual-card run, llama.cpp reported 14,611 MiB of model buffers on the 4080 and 4,045 MiB on the 3060. qwen4_fast kept 6,886 of 10,240 experts on the 3060. Seppia reported that it could not allocate RAM for optional host KV parking. The [RTX 4080 benchmark](docs/benchmarks/2026-12-12-rtx4080.md) covers first-token latency and decode speed through 128K input tokens, plus two simultaneous clients. The local logs are in `.runtime/*-smoke.log` and `.runtime/*-spec.log`.

The [engine survey and placement plan](docs/inference.md) gives the benchmark evidence, memory budget and scheduling policy for using the GPUs and CPU together.

The [matched IQ4 follow-up benchmark](docs/benchmarks/2026-12-12-cached-iq4.md) compares real code and book excerpts at 32K, 64K and 128K prefix depths plus 8K new input. Use `-Method dflash2` on any prepared engine, adding `-Track ud_iq4_xs -Gpu 0` for qwen4_fast.

## ISTA-DASLab GSQ-RCO IQ3_XXS

Run `.\.venv\Scripts\python scripts/download_model.py gsq-iq3` or select `gsq-iq3-q8`. Add `--dry-run` for the pinned inventory. On NTFS the downloader hardlinks the two correctly named shards under `models/gsq-rco/<choice>/`, sharing the main download across both layouts. Keep the linked files read-only in use. The [model card](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d0645bfce69cab202c1077fad1243e25bed/README.md) reports 3.25 bpw excluding token embedding, n-gram table and MTP. Only three of 40 gate/up pairs use IQ3_XXS. The rest include IQ1_M, IQ2 variants and IQ3_S. Published scores use BF16 PLE.

| Pinned engine | Intake based on source and upstream inventory |
|---|---|
| llama.cpp b13171 | Open shard 1 in the chosen layout. Both tables and the updated integrated MTP are supported by the upstream recipe. |
| Strata CUDA 0.1.77 | [Explicit support since 0.1.76](https://github.com/Niko1221/Strata/blob/84b1e8307f54/terminal/strata_control/qwen4_family.py#L894-L899). Use the split, IQ pack and MTP tools in a separate output directory with Q8_0 or BF16 PLE. Strata's catalog pins the earlier shard hash `187f5736…`. Our December 7 MTP update has hash `6c9edd5e…`, so automatic catalog matching may fail. |
| qwen4_fast IQ | [Repack shard 1](https://github.com/chenwainuo/qwen4_fast/blob/a44fa901c0f0b97e86931e35d5fd399c8128d4fd/tools/pack_gguf_iq.py) into .q4iq. This strips MTP. Use the separate IQ4_NL PLE from `iq3` with this runtime. The existing native pack is already in this model family, with different PLE precision from ISTA's evaluation. |
| Seppia v0.6.4 | Unsupported. Even IQ3_XXS (GGML type 18) failed intake in the Unsloth run, and the ISTA trunk also needs mixed IQ1 and IQ2 support. |

## Matched Unsloth IQ3 and 512K campaign

At 512K cached plus 8K new input, Seppia IQ4 DFlash2 finished the 128-token responses fastest (1.67 s mean). Patched qwen4_fast IQ3 DFlash2 had the fastest output (269 tok/s mean). All 104 plotted requests had confirmed cache hits, with one code and one reading sample per configuration. Seppia v0.6.4 rejected IQ3 at load time (GGML type 18). The 32K–128K IQ4 points come from the earlier matched run. [Results chart](docs/benchmarks/2026-12-12-unsloth.md) · [Analysis and external comparisons](docs/benchmarks/analysis.md) · [Combined measurements](docs/benchmarks/2026-12-12-unsloth.csv)

The `unsloth-iq3` downloader choice selects the two UD-IQ3_XXS GGUF shards at the same pinned Unsloth revision as the original IQ4. The `iq3` choice selects the separate GSQ-RCO native pack. Repack Unsloth shard one for the qwen4_fast worker using the upstream packer. In this checkout both quantizations share the same IQ4_NL PLE data. [Unsloth IQ3 files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS)

```powershell
.\.venv\Scripts\python scripts/download_model.py unsloth-iq3
.\.venv\Scripts\python .runtime/qwen4_fast/tools/pack_gguf_iq.py --gguf (Get-Item models/UD-IQ3_XXS/*00001*.gguf).FullName --out models/UD-IQ3_XXS/canonical.q4iq
.\.venv\Scripts\python scripts/campaign_4080.py .runtime/unsloth-campaign-new
```

The runner measures IQ3 at 32K, 64K, 128K and 512K prefix depths, plus IQ4 at 512K. It uses an 8K follow-up, 128 output tokens, real code and book excerpts, and the single 4080. Short-depth jobs use the previous 143,360-token context setting. The 512K jobs use 536,576. At 512K the code corpus extends into additional Seppia and qwen4_fast source files. The books continue into *War and Peace* after *Pride and Prejudice*. Put the Gutenberg UTF-8 text in `models/benchmark-text/war-and-peace.txt` (SHA-256 `2d5bb2ad5f422765e714617e21fa31bbaf8958aa79682c86fca6660fcc5d1b2b`). [Book source](https://www.gutenberg.org/cache/epub/2600/pg2600.txt)

Use a new output directory for each campaign. It receives per-job server logs, board-memory samples and streamed request measurements. The runner appends timings and reported reuse counts to `measurements.csv` and outcomes to `jobs.jsonl` as each job finishes. It attempts plain and DFlash2 on all three engines and native MTP on llama.cpp and Seppia. An engine error is recorded and the queue continues. The comparison uses the earlier KV formats (F16 llama.cpp, FP8 Seppia, INT8 qwen4_fast) and the cached qwen4_fast build. A cache hit in the CSV requires reuse within one 2,048-token checkpoint of the target depth.
