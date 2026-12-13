# Why Seppia prefills faster on the RTX 4080

**Follow-up.** The [completed index, expert, KV and decode experiments](prefill.md) include paired runs against Seppia BF16 dense and a new HumanEval gate.

[Request counters](profile32.csv) · [Nsight kernel counts and durations](profile32-kernels.csv) · [Full coding matrix](tables.md) · [PLE accuracy control](../followup/precision.md)

**Start with qwen4_fast's existing 2,048-token prefill path and keep its DFlash2 tree.** A one-line change to the prefill chunk policy cut time to first delta by 27% on the cached Django request. Seppia still wins on first-token latency. The modified qwen4_fast finished 4,096 generated tokens fastest at full capacity.

## Timed runs without profiling

One 32 GiB SM89 RTX 4080 on Windows, Unsloth UD-IQ4_XS, one request at a time, high thinking, greedy, DFlash2 with seven draft slots. Each trial starts a new server, warms it with a tiny request, primes 32K with one output token and appends the same 8K [Django issue and code](pilot.json). The prime is excluded from TTFT and total time. Both engines report 40,995 prompt tokens. Seppia reuses 32,790 and qwen4_fast reuses 32,768. The remaining 22-token difference is 0.27% of the new input. All timed continuations reached the 4,096-token cap.

| Full 536,576-token capacity | Runs | TTFT (s) | Decode (tok/s) | Tokens advanced per round | Total (s) |
|---|---:|---:|---:|---:|---:|
| Seppia v0.6.4, BF16 dense, FP8 KV, INT8 draft | 3 | **0.760–0.939** | 309–337 | 3.20 | 12.90–14.18 |
| qwen4_fast, stock 512, tree | 2 | 1.639–1.646 | 374–375 | 3.73 | 12.55–12.59 |
| qwen4_fast, 2,048, tree | 2 | 1.191–1.203 | **397.3–397.5** | 3.96–3.97 | **11.50–11.51** |
| qwen4_fast, stock 512, linear draft | 1 | 1.626 | 328 | 3.31 | 14.11 |

The full-capacity qwen4_fast change reduced mean backend prefill from 1.542 to 1.103 s and mean HTTP TTFT from 1.643 to 1.197 s. It also reduced the 32K prime from 6.07 to 4.35 s. Peak sampled board use rose from 27,193 to 27,775 MiB. All 10,240 experts stayed resident. Memory includes other board activity. The test exercised a 41K prompt at full configured capacity. It does not establish safety or performance at a populated 512K cache, on a 16 GiB card or with many simultaneous requests.

Seppia's three release runs had prime times of 6.06, 5.61 and 2.83 s. The fastest followed two runs using the same GGUF. File residency and host pressure may matter, but the logs do not identify a single cause. We keep all three. Seppia uses a growing KV allocation. Its 21,041 MiB board peak here does not represent the fully populated cache.

## Where the GPU time went

![Prefill kernel time by engine and chunk size](profile32.svg)

Numbers next to engine names are tokens per prefill chunk. The chart uses Nsight Systems traces q1, q2 and s2. Durations are summed GPU kernel milliseconds from request start through the first target token selection. The chart combines the GEMM and conversion rows. These sums exclude CPU gaps, memory copies and streaming. Profiling affects timing and kernels can overlap. Use the uninstrumented table above for latency and throughput.

| Kernel family | qwen4_fast 512 | qwen4_fast 2,048 | Seppia 2,048 |
|---|---:|---:|---:|
| Routed expert gate/up and down | 773 | 447 | 299 |
| GEMM and split-K kernels | 260 | 245 | 169 |
| Projection conversions and scaling | 125 | 59 | 74 |
| Sparse attention | 216 | 202 | 168 |
| Index scoring and selection | 108 | 112 | 23 |
| GDN WY preparation and scan | 71 | 76 | 61 |
| Other kernels | 116 | 159 | 144 |
| Total kernel ms | 1,670 | 1,299 | 937 |
| Kernel launches | 48,961 | 20,285 | 12,346 |

1. **Routed experts account for the largest gap.** The [qwen4_fast capacity policy](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu#L816-L825) selects 512 above 524,544 tokens. Seppia uses [up to 2,048](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/qwen4_forward.cpp#L121-L128). With eight routes and 256 experts, the average assignments per expert per full chunk rise from 16 to 64. That makes better use of [qwen4_fast's 64-token tiles](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/kernels_iq_w4.cuh#L5320-L5390) and amortizes weight unpacking. The full gate/up launches dropped from 640 to 160. Both use signed INT8 tensor-core operations for these IQ4_XS/Q4_K experts. Seppia's [grouped kernel](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/kernels/moe/wgemm.cu#L1882-L1918) dispatched 128-row gate/up and 64-row down variants for full chunks, then 32-row variants for the tail. Remaining differences include tiling, layout and routing. We did not isolate each one.
2. **The sparse indexer still costs about 90 ms extra in the equal-chunk traces.** qwen4_fast [batches 16 queries](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu#L1547-L1549) at this capacity and [launches score and top-k separately](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu#L2131-L2146). That produced 5,150 launches each. Seppia issued 120 score and 130 selection launches. At 131,072 capacity qwen4_fast uses batches of 64. Its stock TTFT was 1.119 s versus 1.227 s at 262,144 and 1.319 s at 524,288. Capacity changes other buffers and policies too. A fixed-capacity index batch test is the next clean control.
3. **FP8 contributes to dense prefill.** Seppia's [eligible quantized projections](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/qwen4_forward.cpp#L201-L265) still use E4M3 GEMM under BF16 dense. [qwen4_fast](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu#L682-L714) unpacks many projections to FP16, converts activations and uses cuBLAS FP16, with separate BF16 paths. Its FP16 weight unpack launches fell from 4,820 to 1,205 with larger chunks. On matched local Seppia builds, the stock path took 739 ms of backend prefill versus 794 ms with the BF16 fallback. That 55 ms difference includes conversion, scaling and BLAS selection. The fallback logged a rejected pinned algorithm. This is one pair, independent of the release timing range.

## Retaining fast decode

qwen4_fast's [tree verifier](https://github.com/boxabirds/qwen4_fast/blob/9f4f8e7915a6c1ba014269e7958241ff3fecb8ea/csrc/engine_iq.cu#L3159-L3243) can commit an alternate branch. Seppia's [verification loop](https://github.com/sfumato-ai/seppia/blob/a0e33c296326dffbea5f23d7e76ab29b635fe69f/src/models/qwen4/qwen4_spec.cpp#L407-L463) accepts a prefix and emits the next target token. Seppia logs accepted draft tokens, so we add one for comparable progress. qwen4_fast already counts the whole advance. Using `--no-tree --df-conf 0` in DFlash2 mode, with prompt lookup off in both qwen4_fast runs, reduced progress from 3.73 to 3.31 and speed from 374–375 to 328 tok/s. Both are close to 10 ms per round. The tree explains much of the advantage here. Draft weights and generated trajectories also differ. Faster decode at 2,048 coincided with greater progress per round and does not establish faster decode kernels or equal accuracy.

Keep a single engine and its verification state. The practical next targets in qwen4_fast are index batching, then grouped expert tiling and projection conversions. A cross-engine handoff would need to reconcile FP8 versus INT8 KV, sparse-index pools, GDN and convolution state, PLE history, position and draft context. The two measured full-capacity processes also exceed 32 GiB together. A shared-state implementation would need independent correctness and latency tests.

## Reproduction

Use the [coding setup](reproduce.md), [source controls](../followup/precision.md#reproduce) and a fresh `.runtime/profile32` directory. Run in an x64 MSVC developer shell with CUDA 13.5 and the x64 Nsight Systems CLI on PATH. The separate worker requires the patched source from `scripts/build-qwen4-cache.ps1`. The original executable stays in place. Use `python -I -S scripts/profile_32k_plot.py` to rebuild the chart from the public CSV alone.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install nvtx==0.2.17
& $py scripts/build_profile_chunk.py
& $py scripts/profile_32k.py seppia --tag s536
& $py scripts/profile_32k.py qwen4_fast --tag q536
& $py scripts/profile_32k.py qwen4_fast --tag q262 --ctx 262144
& $py scripts/profile_32k.py qwen4_fast --tag q524 --ctx 524288
& $py scripts/profile_32k.py seppia --tag s262 --ctx 262144
& $py scripts/profile_32k.py qwen4_fast --tag qbig --chunk2048
& $py scripts/profile_32k.py qwen4_fast --tag qline --linear
& $py scripts/profile_32k.py seppia --tag swarm
& $py scripts/profile_32k.py seppia --tag sstock --seppia-build stock
& $py scripts/profile_32k.py seppia --tag sbf16prefill --seppia-build bf16prefill
& $py scripts/profile_32k.py seppia --tag srepeat
& $py scripts/profile_32k.py qwen4_fast --tag q131 --ctx 131072
& $py scripts/profile_32k.py qwen4_fast --tag qbig2 --chunk2048
& $py scripts/profile_32k.py qwen4_fast --tag qrepeat
foreach ($tag in 's1','s2','q1','q2') {
    $engine = if ($tag.StartsWith('s')) { 'seppia' } else { 'qwen4_fast' }
    $extra = @()
    if ($tag -eq 'q2') { $extra += '--chunk2048' }
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=nvtx '--nvtx-capture=capture32@*' --capture-range-end=stop --export=sqlite --output=.runtime/profile32/$tag $py -X utf8 scripts/profile_32k.py $engine --trace --tokens 128 --tag $tag @extra
}
& $py -I -S scripts/profile_32k_export.py
& $py -I -S scripts/profile_32k_plot.py
```

Nsight Systems 2026.5.2 traces use NVTX around the cached request only. The exporter stops at the first target `argmax_fast_kernel` or `k_logits_topk64_stage2` because HTTP can buffer part of decode. Groups use kernel names. Generic BLAS names such as `Kernel2` cannot identify specific layers. The first Seppia trace s1 had long GPU idle gaps, including a 539 ms gap, and 2.14 s TTFT. We kept it in the CSV and used the second trace s2 in the chart. Expert kernels took 273 ms in s1 and 299 ms in s2. The trace-only 128-token decodes are excluded from speed comparisons. Repeated runs can see different file cache and host memory conditions.
