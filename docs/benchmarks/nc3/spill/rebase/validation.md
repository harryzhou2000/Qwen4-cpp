# NC3 validation on Seppia

The tested [PR revision](https://github.com/harryzhou2000/seppia/tree/ae2c572ec430772a61f46f387023e8c77e1b98e3) is based on [580619d](https://github.com/sfumato-ai/seppia/tree/580619dc32eed3b08d0fc2a359bc3652fd00149a). Inference used GPU 0 of the same Windows machine for both builds. The modified GeForce RTX 4080 has 31.99 GiB and compute capability 8.9. Native Release binaries used MSVC 19.42, CUDA 13.5 and driver 610.88.

## What the baseline does

A successful plan alone is misleading. For `plan MODEL --ctx 8192 --quant kv=int8 --max-batch 1`, upstream labels the plan feasible but reports **zero expert slots**. Attempting to generate from the pilot instead stops with `tokenizer.json: unsupported pre_tokenizer.Split`. Upstream therefore supplies no NC3 latency, throughput, accuracy or peak-memory baseline. On the same files the PR reports 2.39 GiB static, 15.35 GiB experts with 2,944 slots, 25.5 MiB initial KV, 969.5 MiB scratch and 1,280 MiB floor. See [measurements](README.md) for running values and [the router comparison](router.md) for an earlier experimental build.

## Host tests and compiler checks

Linux checks ran from source archives with CUDA devices hidden. The CPU, AddressSanitizer and ThreadSanitizer workflows each passed 92/92 tests. The 51 multithreaded tests passed five repeats under TSan. The host used an isolated PID namespace for process accounting and disabled ASLR for the TSan process only. An initial lint run in the shared PID namespace missed short-lived process-accounting test cases. The isolated full CPU premerge gate passed, including strict performance lint and style checks. The two MoE mask test edits described below affect CUDA test targets only. The final revision passed the CPU premerge gate again.

| Inspection | Targets | Kernel and architecture entries | Hot spills |
|---|---:|---:|---|
| CUDA 12.8.93 Linux, SM86/89/120/120a | 3 | 84 | 0 |
| CUDA 13.4.92 Linux, SM86/89/120/120a | 3 | 84 | 0 |
| CUDA 13.4.92 Linux, SM89 | 119 | 18,067 | 0 |
| CUDA 13.2 Linux, SM89 | 119 | 18,067 | 8 also present upstream, 0 new, 0 worse |
| CUDA 13.5 Windows, SM89 | 119 | 18,067 | 3 also present upstream, 0 new, 0 worse |

The three translation units are `dense/mul1.cu`, `moe/cache.cu` with the changed table header, and `nemotronh/kernels/mamba.cu`. The Linux 13.4 full scan replayed the Release compilation database with that toolkit's nvcc, headers and cuobjdump. Only SM89 ran on hardware. The 13.2 and 13.5 scans fail the unqualified strict spill check. With a baseline generated from the same compiler on main, `check_spills.py --strict-hot --baseline` reports no new or worsened cases. No allowlist in Seppia was changed. Both Linux builds have one stale dead-kernel allowlist entry for `copy_strided_bf16_kernel` and zero new dead groups.

## Native CUDA tests

[All 70 L0 results and matched upstream reruns](cuda-tests.csv) · [Compute Sanitizer runs including the timeout](sanitizers.csv)

The PR passed 64 tests, skipped one and failed five. All new NC3 tests passed. The five failing test targets also failed on main. To run the two affected MoE tests at all, the detached upstream test checkout received the same [test-only 64-bit mask fixes](https://github.com/harryzhou2000/seppia/commit/ae2c572ec430772a61f46f387023e8c77e1b98e3). Without them both builds had seven MSVC C2664 errors. Production code in the upstream control was untouched.

| Test | Observation on both builds |
|---|---|
| `core_dma_batch`, `models_expert_tier` | Device illegal address at stream synchronization. The NC3 pinned and staged transfers have separate full-model checks. |
| `vmm_elastic_roundtrip` | An intentional oversize map expected an exception and did not get one. Main stopped at line 316 and the PR at line 367. The failing allocation differs. |
| `kernels_dense_gemv` | The fused S8TC epilogue rejected more than 16 rows. |
| `kernels_moe_experts` | Five S8TC numerical failures, including 0.00522 relative L2 in the 40-layer test. |
| `vmm_ram_park` | Skipped by the harness. |

The upstream CUDA build's separate `models_dflash2` host test rejected width 65 even though the kernel accepts up to 128. The PR's [fixture change](https://github.com/harryzhou2000/seppia/commit/897c69c) covers the accepted boundary and the next rejected width. No runtime capacity was increased by the test change.

The targeted sanitizer set contains 15 combinations of five tests and three tools. Memory, synchronization and race checks all passed. DFlash2 racecheck exceeded the original 180-second harness timeout, then finished in 302 seconds at a longer timeout with zero hazards. These are targeted checks, and the wider L0 suite still has the failures above.

```powershell
ctest --test-dir build/sm89 -L '^l0$' -j 1 --no-tests=error --output-on-failure
python scripts/check_cuda_sanitizers.py --build build/sm89 --filter '^(kernels_mul1|kernels_nemotronh_mamba|models_nemotronh_window|kernels_moe_cache|dflash2_kernels)$' --fast --timeout 1400
python scripts/check_spills.py build/sm89 --strict-hot --json build/spills.json
```

## Local Linux cross-check

Eleven CUDA 13.2 test executables also ran under Ubuntu on WSL2, on the same RTX 4080. The MoE LoRA, DFlash2 model and kernel tests, EXL3, Mamba, expert staging window and MoE cache tests passed. The two device-address failures and two S8TC failures above reproduced. The oversize VMM tests were excluded from this subset.

The VMM test deliberately tries allocations larger than device memory. Windows commit can change sharply during that test. Run it separately from timings. [Reproduction instructions](../reproduce.md) cover the pinned weights, raw logits, replay, cache and draft checks.
