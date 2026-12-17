# Seppia prefill and checkpoint results after #307

17 December 2026 · [Public benchmark](rtx4080-307-bench.csv) · [Engine timings and warnings](rtx4080-307-perf.txt) · [Branching replay](rtx4080-307-trace.csv) · [Validation and diagnostics](rtx4080-307-checks.json)

We compared [upstream `9f594ce`](https://github.com/sfumato-ai/seppia/commit/9f594ce98023bbde043e0a923708b8b7c68b2006) separately with [#223 `3dbb644`](https://github.com/harryzhou2000/seppia/commit/3dbb644ab799a9d44c56b6110f14935db88f2650) and [#275 `9a03c66`](https://github.com/harryzhou2000/seppia/commit/9a03c6639f20f656d0689f90edd0dad2d504edda). Both PRs build on the upstream Qwen4 forward refactor. The [previous measurements](after-289.md) used a different base and a larger expert cache at 32K.

## Overlapping expert transfers during prefill

The public 32K window contained 29,380 prompt tokens. Both builds used 35 of 256 expert slots per layer across 40 layers. Each build ran four first prompts and four follow-ups. All eight requests per build had zero prefix reuse.

| Metric | Main | #223 |
|---|---:|---:|
| First prefill tok/s | 4,644.1 | 4,996.2 (+7.6%) |
| First TTFT ms | 6,326.5 | 5,880.5 |
| Follow-up TTFT ms | 6,336.5 | 5,900.5 |
| Short follow-up decode tok/s | 65.22 | 69.33 |
| Time for both requests, s | 14.1175 | 13.1680 |
| Bench peak MiB | 7,617.5 | 7,617.5 |

**The prefill gain held in both process orders.** Main's first measured prompt took 11.742 seconds. We retained it and used medians. In the reversed pair alone, prefill went from 4,676.1 to 5,000.4 tok/s (+6.9%) and first TTFT fell from 6,283.0 to 5,875.5 ms. The short follow-up decode rates were much closer in that pair, 69.07 and 69.64 tok/s. #223 changes prefill only. The live 48-token generations do not establish a sustained decode gain.

## Keeping branch history with one active request

The public 8K window contained 6,168 prompt tokens and 6,236 on the follow-up. Both builds used 37 of 256 expert slots per layer. Six first prompts and six follow-ups per build.

| Metric | Main, auto | #275, four checkpoints |
|---|---:|---:|
| First prefill tok/s | 2,966.8 | 2,904.0 |
| First TTFT ms | 2,079.0 | 2,124.0 |
| Follow-up tokens reused | 0 | 6,160 |
| Follow-up TTFT ms | 2,199.5 | 312.5 (−85.8%) |
| Short follow-up decode tok/s | 63.93 | 66.31 |
| Time for both requests, s | 5.6935 | 3.8220 |
| Bench peak MiB | 7,237.5 | 7,503.5 |

Four recurrent checkpoints added 266 MiB to reported peak memory and 45 ms to first TTFT. They saved 1,887 ms on a follow-up with a shared prefix. The automatic policy still allocates zero checkpoints at one active slot. Main already handles exact appends and can allocate checkpoints at higher batch capacity.

On a branching coding trace, four checkpoints recovered **21,824 of 31,834 prompt tokens** in all three replays. Median summed first-token wait over eight completed requests fell from **10.680 to 4.906 seconds**. The client disconnected after seven stream events. Its retry reused 4,016 tokens, and a separate tenant reused zero. Each completed request generated 12 tokens.

Separate untimed diagnostics verified **12/12 restores byte for byte** against saved page IDs, packed KV, recurrent state, position and PLE history. Ten restores used a single active slot, including one on the interrupted request. Retry A, return A and return B matched their cold responses. With two simultaneous public code prompts the diagnostic recorded three packed prefill calls. Editing the final token restored 848/849 and 880/885 tokens. Both restores passed the byte check.

## Correctness and release checks

The new multi-shape `validate --compare-logits` gate **failed on all three builds**. Each cell shows top-1 matches and mean KL against the same fresh main recording. No thresholds were changed.

| Build | M=1 | M=8 | R=20, four slots × five rows |
|---|---:|---:|---:|
| Main | 27/27 · 0.001082 | 24/24 · 0.002945 | 92/96 · 0.003218 |
| #223 | 27/27 · 0.002008 | 24/24 · 0.002792 | 92/96 · 0.002819 |
| #275 | 27/27 · 0.000848 | 24/24 · 0.002178 | 92/96 · 0.003318 |

All shapes met both KL thresholds. R=20 missed the 99% top-1 requirement on main and both PRs. The same count does not establish identical mismatching positions. The validator tested two rounds with 36 second-round rows. It bypasses the scheduler and sets checkpoint count to zero. It does not measure branching correctness or HumanEval.

At the benchmark placement, upstream main stopped during comparison with `moe::cache::remap: active set may exceed slot pool` and 37 expert slots. We repeated the full three-way comparison with a 27,648 MiB budget so the experts were resident. The 16,384-token context has room for four copies of the longest validation prompt. This run does not exercise #223's transfer overlap.

### RTX A5000 cross-checks

To exercise offloaded weights directly, we recorded four independent M=1 runs with a 16,384-token context, an 8,192 MiB budget and 45 expert slots per layer. [The comparison script](../../../../scripts/seppia_record_parity.py) checks that prompt IDs, vocabulary size and the entire greedy decode history match before calculating KL across the full vocabulary. Repeated main, #223 and #275 each matched **27/27** top choices against the first main recording. Mean KL was 0.000666, 0.001347 and 0.002320 respectively. This sequential check leaves the R=20 failure open.

**Linux memory profiles passed.** Two full-model 8K benchmark processes per build reported zero MiB of VRAM leakage after exit. Peak process VRAM was 6,630 MiB on main, 6,664 MiB on #223 and 6,896 MiB on #275. Only #275 reused the 6,160-token prefix in both follow-ups.

**Serve identity failed on main and both PRs.** All four concurrent requests returned responses on each build. Each response differed from that build’s solo output. Back-to-back solo, solo after a batch and the 3,970-token long prompt passed. The PRs matched main on all four solo prompts and the long prompt. Comparing concurrent outputs with the first main burst, each PR matched one of four. A second fresh main process also matched only one of four. This is evidence of variation on upstream, and does not prove that all three builds diverged for the same reason. A Windows trial had stopped at the commit safeguard before returning a full result.

**The strict Nsight Systems decode check passed** for the last 32 graph launches of the code prompt. GPU kernel time per round was 11.039 ms on main, 11.014 on #223 and 11.009 on #275. There were no forbidden kernels, eager launches, live graph instantiations or device synchronizations in the selected windows. Each still included 32 stream synchronizations. Neither branch exceeded the 3% per-category regression budget. This check used pinned PLE to exercise graph replay. It does not profile the memory-mapped performance runs.

### Focused tests

- **Forced response endings.** The #275 rebase keeps #301's `!prefill_notified` condition. With one checkpoint and a 70-token prompt, an explicit split saves at 64. The test forces a closing suffix that reaches position 80, then changes the final prompt token. The sibling still recovers 64 tokens. Removing just the guard in an isolated build made the test fail with two copies instead of one.
- **CPU.** The public scheduler fixture matched [the reference](cpu-278.json) byte for byte. All three builds passed five focused Windows tests and the Linux CPU premerge gate, including 62 tests and 23 multithreaded tests repeated five times. Both PRs passed 59/59 with Clang 18 ASan, LSan and UBSan and 59/59 with GCC 13 TSan. Both include [the same test-only synchronization fix](https://github.com/harryzhou2000/seppia/commit/9880216ac45adb2f4e81359fe1845b4312e8d9ec).
- **Extra TSan stress.** The first five-repeat suite hit an HTTP 404 in `serve_admin` on #223 and a `listen_fd` data race in `serve_async_sse` on #275. Both five-repeat suites passed on rerun with separate temporary directories. Several admin tests share fixed temporary paths. We did not establish the cause of the 404. On unmodified main, `serve_admin` passed 40/40 and the same race reproduced on attempt 13 in `serve_async_sse` between [`accept_pending`](https://github.com/sfumato-ai/seppia/blob/9f594ce98023bbde043e0a923708b8b7c68b2006/src/serve/reactor.cpp#L875) and [`stop`](https://github.com/sfumato-ai/seppia/blob/9f594ce98023bbde043e0a923708b8b7c68b2006/src/serve/reactor.cpp#L1128). Neither PR edits the HTTP reactor.
- **#223 on SM89.** The numerical MoE prefill test passed both layouts, cache resizing and graph replay. The `--fast` case with 65 misses passed CUDA memcheck, synccheck and racecheck.
- **Strict spill checks failed on main and both branches.** CUDA 13.5 on SM89 reported three hot spills over 16,048 entries. All 101 CUDA object hashes matched between main and #223. Only three DeepSeek objects changed on #275 and their separate scan found no spills. CUDA 13.2 on SM86 gave byte-identical reports with 19 hot spills. Neither PR edits CUDA sources. CUDA 12.8 and 13.4, the full GPU suite, and fresh Linux full-model memory profiles remain open. See the [earlier A5000 results](after-278.md#expert-staging-and-logits) for historical context.

## Reproduce

Use the [SM89 build and input instructions](rtx4080.md#reproduce-on-sm89) with the three commits above. The modified 32 GiB RTX 4080 ran Windows 11 Pro 26300, driver 610.88 and CUDA 13.5. We used Unsloth Qwen4-35B-A3B UD-IQ4_XS, llm-serving-bench v3.3, host embeddings, memory-mapped PLE, BF16 dense, FP8 KV, temperature zero, no drafter and no host or disk KV tier. The engine logged L2 hints off with runtime 13.3 and batch graph bypass with PLE without UVA.

A Windows commit safeguard stopped the initial 10,752 MiB main process before it produced a result. We used an 8,192 MiB software placement target on both sides of both comparisons. This setting does not emulate every constraint of a physical 8 GiB card.

~~~powershell
$env:SEPPIA_PLE_PREFAULT = '0'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$common = @('--embed-host','--no-vision','--kv-host-budget','off','--kv-disk','off',
            '--drafter','none','--ple-io','mmap','--quant','dense=bf16,kv=fp8',
            '--no-qcache','--max-batch','1')
$suite = @('--suite','long','--bench-dir',$data,'--tokens','48','--temperature','0','--vram-budget','8192mb')
& $main bench $model @common @suite --ctx 8192 --prefill-chunk 2048 --lengths 8K --runs 3 --json main8.json
& $ckpt bench $model @common @suite --ctx 8192 --prefill-chunk 2048 --lengths 8K --runs 3 --checkpoint-slots 4 --json ckpt8.json
& $main bench $model @common @suite --ctx 32768 --prefill-chunk 4096 --lengths 32K --runs 2 --json main32.json
& $prefill bench $model @common @suite --ctx 32768 --prefill-chunk 4096 --lengths 32K --runs 2 --json prefill32.json
~~~

For each window, repeat the pair in reverse order using new JSON paths. Run each command in a fresh process. Exclude the two built-in warm-ups. Compute median first prefill as the median of prompt tokens divided by each server prefill time. TTFT and combined pair durations are medians, and follow-up decode is the mean of the reported process rates. The CSV's device samples and the engine's peak memory estimates use different counters.

~~~powershell
python scripts/seppia_validation_prompts.py $upstream prompts.json
$val = @('--ctx','16384','--prefill-chunk','2048')
$record = @('--prompts','prompts.json','--decode-steps','8')
& $main validate $model @common @val @record --vram-budget 27648mb --record-logits main.bin
& $main validate $model @common @val --vram-budget 27648mb --compare-logits main.bin --json main.json
& $prefill validate $model @common @val --vram-budget 27648mb --compare-logits main.bin --json prefill.json
& $ckpt validate $model @common @val --vram-budget 27648mb --checkpoint-slots 4 --compare-logits main.bin --json ckpt.json
# Run on the A5000 with the Linux binaries and the same public inputs.
& $main validate $model @common @val @record --vram-budget 8192mb --record-logits ref.bin
& $main validate $model @common @val @record --vram-budget 8192mb --record-logits repeat.bin
& $prefill validate $model @common @val @record --vram-budget 8192mb --record-logits prefill.bin
& $ckpt validate $model @common @val @record --vram-budget 8192mb --checkpoint-slots 4 --record-logits ckpt.bin
foreach ($file in 'repeat.bin','prefill.bin','ckpt.bin') {
    python scripts/seppia_record_parity.py ref.bin $file
}
~~~

Run `python scripts/seppia_pr_summary.py --after-307` from the benchmark checkout to recompute the tables and cross-check reuse, per-request timings and validation thresholds. The [agent replay](README.md#reproduce) requires a local session and tokenizer. Only counters and timings are published. Use two replays per process with main first and one per process in reverse order. A new tenant namespace separates replays. The public scheduler fixture requires no private prompts.

For the untimed restore probes use [the earlier instructions](after-289.md#reproduce) with [semantic_verify.patch](../../../../scripts/semantic_verify.patch) retargeted to `src/models/qwen4/state.cpp`. For the packed probe also apply [semantic_packed_307.patch](../../../../scripts/semantic_packed_307.patch), which logs completion of the new shared forward pass. Neither diagnostic was used for timing.

### Linux smoke checks

We built the same revisions for SM86 with CUDA 13.2 and ran them on Ubuntu 24.04 with the CUDA 13.5 runtime and driver 610.57.04. Use the same model, dataset, environment and 8K flags above. Run the following from the corresponding Seppia checkout.

- For the memory test, prefix the 8K command with `python3 scripts/profile_mem.py --gpu-index 0 --repeat 2 --max-vram-leak-mb 0 --timeout-s 150 --json mem.json --` and use `--runs 1`. Include `--checkpoint-slots 4` only on #275.
- For serving, use `serve` with the 8K model flags, `--max-batch 4 --host 127.0.0.1 --port 8080 --stats-history 0 --no-banner`, a temporary API key and no bench options. Main and #223 fitted 32 automatic checkpoint slots. #275 requested and fitted four. Run `python3 scripts/check_serve_identity.py --url http://127.0.0.1:8080 --api-key "$SEPPIA_API_KEY" --concurrency 4 --long-prompt --save-ref main.json`. For each PR and a fresh main server, replace `--save-ref main.json` with `--compare-ref main.json --json result.json`. The upstream reference check compares solo and long prompts. We also compared the concurrent `text` and `finish_reason` fields by prompt name.
- For Nsight Systems 2026.5.2, switch to `--ple-io ram` and `--max-batch 1`. Prefix `seppia bench` with `nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --export=sqlite -o trace`. Use `--suite smoke --runs 1 --tokens 64 --temperature 0` in place of the long suite. All three captures had 126 graph launches. Set `start` to one nanosecond before the 32nd-last CUDA runtime `cudaGraphLaunch*` start, relative to the first GPU kernel start, in seconds. Run `python3 scripts/check_nsys_budget.py --sqlite trace.sqlite --window-start-s "$start" --expect-pruned-head --strict --json base.json`. For each PR use a separate output file and add `--baseline base.json --max-regress-pct 3.0`. This excludes both prefills and the earlier decode rounds.
