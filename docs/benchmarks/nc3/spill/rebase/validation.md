# NC3 validation on Seppia

The [revision used for the full matrix](https://github.com/harryzhou2000/seppia/tree/ae2c572ec430772a61f46f387023e8c77e1b98e3) is based on [580619d](https://github.com/sfumato-ai/seppia/tree/580619dc32eed3b08d0fc2a359bc3652fd00149a). Inference used GPU 0 of the same Windows machine for both builds. The modified GeForce RTX 4080 has 31.99 GiB and compute capability 8.9. Native Release binaries used MSVC 19.42, CUDA 13.5 and driver 610.88.

See [the 0.8.3 tests](final/validation.md) for the follow-up build. The results here describe the 0.8.2 integration only.

## What the baseline does

A successful plan alone is misleading. For `plan MODEL --ctx 8192 --quant kv=int8 --max-batch 1`, upstream labels the plan feasible but reports **zero expert slots**. Attempting to generate from the pilot instead stops with `tokenizer.json: unsupported pre_tokenizer.Split`. Upstream therefore supplies no NC3 latency, throughput, accuracy or peak-memory baseline. On the same files the PR reports 2.39 GiB static, 15.35 GiB experts with 2,944 slots, 25.5 MiB initial KV, 969.5 MiB scratch and 1,280 MiB floor. See [measurements](README.md) for running values and [the router comparison](router.md) for an earlier experimental build.

## Memory readings

The [50 ms sampling runs](vram.csv) were separate `branch32` processes. Each retained the exact IDs and speculative counters from its unmonitored control. The samples span startup and all four turns. The longest gap between samples was 65 ms. Peaks between samples can be missed.

| Mode | First sample MiB | Maximum sampled MiB | Samples | CUDA reading after scored turn |
|---|---:|---:|---:|---:|
| Resident | 114 | 19,049 | 355 | 19.62 GiB |
| Resident with DFlash2 | 114 | 20,275 | 348 | 20.82 GiB |
| 15 GiB placement | 114 | 15,033 | 897 | 15.70 GiB |
| 15 GiB with DFlash2 | 114 | 15,097 | 1,112 | 15.76 GiB |

The first three numeric columns use `nvidia-smi memory.used`. The final column comes from Seppia's [cached CUDA total minus free](https://github.com/harryzhou2000/seppia/blob/ae2c572ec430772a61f46f387023e8c77e1b98e3/src/engine/live.cpp#L928-L940) in the [first timing runs](telemetry.md). Both are device-wide readings. They differ by about 1 GiB on this WDDM machine. A 15 GiB planner setting is a useful starting point for a 16 GiB board. It cannot guarantee an allocation will fit on a physical 16 GiB device.

## Existing-model regression probes

The PR changes tokenizer, planning and draft code shared with other families. Both binaries therefore ran the same four-request pilot on two other local models. All eight prompt and output ID sequences matched main, including each request's accepted draft count and number of rounds. [Per-request hashes and counters](shared-paths.json) record both sides.

| Target | Drafter | Output tokens | Rounds | Accepted |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | DFlash2 | 486 | 71 | 418 |
| Muse Glimmer 1.5 30B Q4_K | Official Q4_K DFlash2 | 731 | 115 | 610 |

These are text-only smoke tests. Run `python scripts/download_model.py` with each of `iq4`, `dflash2` and `glimmer-1.5-int4` in the benchmark checkout. The [NC3 commands](../reproduce.md) create `$work/resident/he.json`. Use separate output directories for the two executables.

```powershell
$flags = @("--no-vision","--max-batch","1","--ctx","2048","--checkpoint-slots","0","--kv-host-budget","off","--prefill-chunk","128","--quant","kv=int8","--prompts","$work/resident/he.json","--gen-tokens","512","--temperature","0","--drafter","dflash2","--draft-tokens","7")
$gl = "models/muse-glimmer-1.5-30b"
& $exe validate "$gl/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" @flags --drafter-path "$gl/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" --json "$out/glimmer.json"
& $exe validate "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" @flags --drafter-path models/dflash2 --ple-io mmap --json "$out/qwen.json"
```

## Host tests and compiler checks

Linux CPU and offline compiler checks ran from source archives with CUDA devices hidden. The CPU, AddressSanitizer and ThreadSanitizer workflows each passed 92/92 tests. The 51 multithreaded tests passed five repeats under TSan. The host used an isolated PID namespace for process accounting and disabled ASLR for the TSan process only. An initial lint run in the shared PID namespace missed short-lived process-accounting test cases. The isolated full CPU premerge gate passed, including strict performance lint and style checks. The two MoE mask test edits described below affect CUDA test targets only. The final revision passed the CPU premerge gate again.

| Inspection | Targets | Kernel and architecture entries | Hot spills |
|---|---:|---:|---|
| CUDA 12.8.93 Linux, SM86/89/120/120a | 3 | 84 | 0 |
| CUDA 13.4.92 Linux, SM86/89/120/120a | 3 | 84 | 0 |
| CUDA 13.4.92 Linux, SM89 | 119 | 18,067 | 0 |
| CUDA 13.2 Linux, SM89 | 119 | 18,067 | 8 also present upstream, 0 new, 0 worse |
| CUDA 13.5 Windows, SM89 | 119 | 18,067 | 3 also present upstream, 0 new, 0 worse |

The three translation units are `dense/mul1.cu`, `moe/cache.cu` with the changed table header, and `nemotronh/kernels/mamba.cu`. The Linux 13.4 full scan replayed the Release compilation database with that toolkit's nvcc, headers and cuobjdump. Of the architectures in this scan, only SM89 ran on hardware. A separate SM80 build ran the A100 checks below. The 13.2 and 13.5 scans fail the unqualified strict spill check. With a baseline generated from the same compiler on main, `check_spills.py --strict-hot --baseline` reports no new or worsened cases. No allowlist in Seppia was changed. Both Linux builds have one stale dead-kernel allowlist entry for `copy_strided_bf16_kernel` and zero new dead groups.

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

## Linux service checks on SM80

A separate A100 80 GB PCIe ran release checks for shared code in **Qwen4**. All NC3 inference timings and accuracy measurements in the [report](README.md) use the RTX 4080. Linux used CUDA 13.2, driver 620.70.06 and `80-real` builds from the same two revisions. The six selected CTest targets passed on the PR. Five were L0 tests and one was a CPU test. All 60 changed files in the Linux source archive matched the Git objects for the PR by SHA-256.

Both builds passed five of the six `--tier quick` cases. Each invocation still returned exit code 1. Only the A3 slot count was missing. The comparison emitted a second error for that same field. None of the measured performance or acceptance thresholds regressed. This is one run per build with a short two-turn prompt.

| Quick case | Main | PR |
|---|---|---|
| A1, INT8 KV with 64K capacity | 99.39% restored, 331.21 tok/s | 99.39% restored, 337.66 tok/s |
| A3, SEAL2 with 1M capacity | Missing slot count, 99.39% restored | Missing slot count, 99.39% restored |
| B1, 20 GiB placement | 245/256 slots, 317.07 tok/s | 245/256 slots, 320.99 tok/s |
| C1, three simultaneous slots | Request identity passed | Request identity passed |
| E1, memory and logits | 0 MiB leak, KL 0 | 0 MiB leak, KL 0 |
| Z1, default settings | Plan and service agree | Plan and service agree |

**Why A3 failed.** This case sets a 1,048,576-token context capacity and checks two short requests. The [test script](https://github.com/sfumato-ai/seppia/blob/580619dc32eed3b08d0fc2a359bc3652fd00149a/scripts/release_gate_gpu.py#L1247-L1285) tries to find the number of resident expert slots in a `moe-cache X/Y slots` message. [The loader](https://github.com/sfumato-ai/seppia/blob/580619dc32eed3b08d0fc2a359bc3652fd00149a/src/models/qwen4/load.cpp#L2657-L2692) returns before printing it when there are no host-backed layers using the cache. The script treats an absent count as a failed 200-slot minimum. On a second run of the same A3 arguments, both plans placed 256/256 experts on the GPU in all 40 layers. Both live services reported spill inactive, zero cache slots and 99.39% prompt reuse. Fully resident experts needed no spill cache. We kept the upstream check unchanged.

The [receipts](quick.json) retain the gate metrics and the binary and checkpoint hashes. To reproduce, stage the two Unsloth IQ4_XS shards, the pinned `dflash2` Safetensors directory and `he.json` from the [pilot](../reproduce.md). Run in a fresh shell with a single idle GPU, a free loopback port and separate build directories. The measurements ran in a temporary network namespace containing only loopback. No HTTP listener was launched on Windows.

```bash
# Set BASE and PR to the two source roots and BENCH to this repository.
for src in "$BASE" "$PR"; do
    cmake -S "$src" -B "$src/build/sm80" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEPPIA_ENABLE_CUDA=ON -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=80-real
    cmake --build "$src/build/sm80" -j 6 --target seppia
done
cmake --build "$PR/build/sm80" -j 6 --target test_kernels_mul1 test_kernels_nemotronh_mamba test_models_nemotronh_window test_dflash2_kernels test_models_dflash2 test_kernels_moe_cache
ctest --test-dir "$PR/build/sm80" -R '^(kernels_mul1|kernels_nemotronh_mamba|models_nemotronh_window|dflash2_kernels|models_dflash2|kernels_moe_cache)$' -j 1 --no-tests=error --output-on-failure
q="$BENCH/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
"$BASE/build/sm80/seppia" validate "$q" --prompts "$BENCH/.runtime/nc3-spill/resident/he.json" --record-logits "$PWD/quick-ref.bin"
python3 - "$q" "$BENCH/models/dflash2" "$PWD/quick-ref.bin" <<'PY'
import json, sys
with open("manifest.json", "w") as out:
    json.dump(dict(zip(("qwen4_iq4xs", "qwen4_dflash2", "qwen4_logits_ref"), sys.argv[1:])), out)
PY
python3 "$BASE/scripts/release_gate_gpu.py" --bin "$BASE/build/sm80/seppia" --manifest "$PWD/manifest.json" --tier quick --port 51837 --out "$PWD/main.json"
python3 "$PR/scripts/release_gate_gpu.py" --bin "$PR/build/sm80/seppia" --manifest "$PWD/manifest.json" --tier quick --port 51837 --out "$PWD/pr.json" --compare-baseline "$PWD/main.json"
```

To inspect the A3 failure separately, set `$src` to the build being tested and run this from the directory containing the manifest.

```bash
python3 - "$src" <<'PY'
from pathlib import Path
import json, subprocess, sys
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "scripts"))
import release_gate_gpu as gate

models = gate.load_and_resolve_manifest(Path("manifest.json"))
target = models["qwen4_iq4xs"]
exe = root / "build/sm80/seppia"
args = ["--drafter", "dflash2", "--drafter-path", str(models["qwen4_dflash2"]),
        "--quant", "kv=seal2", "--ctx", "1048576", "--kv-grow", "on", "--strict-fastpath"]
plan = json.loads(subprocess.check_output([exe, "plan", target, *args, "--json"]))
print(plan["resident_layers"], plan["has_spilled_experts"])
print({row["primary_vram_slots"] for row in plan["expert_layers"]})
with gate.managed_server(exe, target, args, 51837) as (url, log):
    text = gate.make_reuse_prompt(2048)
    for query in [text, text + "\nConfirm again concisely."]:
        gate._chat_completion(url, query, max_tokens=64)
    stats = gate._http_json(url + "/v1/stats", None, timeout_s=10.0)
    print(gate.parse_server_stats(stats)["spill_active"], stats.get("moe_cache"))
    output = log.read_text(encoding="utf-8", errors="replace")
    print(gate.parse_perf_lines(output)["records"][-1]["reused_pct"])
    print(gate.parse_engine_telemetry(output).get("moe_resident_slots"))
PY
```
