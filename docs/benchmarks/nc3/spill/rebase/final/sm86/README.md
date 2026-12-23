# NC3 cross-check on an RTX A5000

Linux, one RTX A5000 (SM86, 23,028 MiB reported), driver 610.57.04, CUDA 13.5.79, [Seppia c164f5b](https://github.com/harryzhou2000/seppia/tree/c164f5bfb183d93fd7bdd0193aff32eb3f1324f2). The [RTX 4080 report](../README.md) contains the primary measurements. The two machines ran separate processes. Each used one GPU for all expert math.

## Cached Django

One observation per cell. TTFT in seconds / decode in tokens per second. Both follow-ups reached the 1,024-token output cap. The 32K case restored 31,824 tokens and appended 8,080. The 64K case restored 64,240 and appended 8,079.

| Placement | 32K + 8K | 64K + 8K | Expert slots | Pinned expert GiB |
|---|---:|---:|---:|---:|
| Resident | 4.43 / 100.9 | 5.45 / 95.5 | 2,944 | 0 |
| Resident + DFlash2 | 4.46 / 84.1 | 5.43 / 78.5 | 2,944 | 0 |
| 15 GiB, full copy | 5.93 / 66.6 | 7.12 / 63.3 | 2,024 | 4.71 |
| 15 GiB, full copy + DFlash2 | 6.93 / 50.8 | 8.16 / 47.2 | 1,637 | 7.80 |
| 15 GiB, window | 10.15 / 31.6 | 10.40 / 35.2 | 2,024 | 0.77 |
| 15 GiB, window + DFlash2 | 13.04 / 26.3 | 13.73 / 23.9 | 1,637 | 0.77 |

The two host backings produced the same expert slot counts and the same cache hit and miss counts per job. The full copy keeps the spilled weights pinned. The 1 GiB host budget uses a 790 MiB staging window over mapped files. DFlash2 accepted 539 tokens in 461 rounds and 531 in 455 rounds on the two follow-ups. Both the verifier and the drafter ran. The target alone was faster on these requests.

All **72/72** pilot and Django requests across the six modes matched the local resident output IDs. This includes warmups, primers and cache displacement. All six modes also reproduced a 750-character non-overlapping repeat in the 64K answer. A longer continuation here is a throughput observation, not a quality win.

[Summary](summary.json) · [Requests](coding.csv) · [Placement](placement.csv) · [Cross-device and error-path checks](evidence.json)

## Accuracy and serving

The resident target and resident DFlash2 both scored **144/164** on [HumanEval](tasks.csv). Their token sequences matched on every task. DFlash2 accepted 23,179 draft tokens in 6,063 rounds. Seven sequences differed from the 4080 (tasks 32, 68, 81, 119, 129, 132 and 141). All 164 task grades agreed across devices. The A5000 was shared during the accuracy run. Use these rows for output comparisons only.

Two temporary, authenticated loopback servers ran the resident target and the 15 GiB window plus DFlash2. Both returned HTTP 401 on an unauthenticated model lookup and 200 with a key. Each accepted HumanEval/0, then HumanEval/161, then HumanEval/0 twice. The first three requests used greedy decoding. The repeated answer matched the CLI and reused 160 of 171 prompt tokens. A fourth request at temperature 0.6 completed on each server. The [HTTP counters](http.json) show speculative replays and accepted tokens on the combined path. The servers were stopped after the checks.

## Process memory

The [memory profile](profile.json) used `scripts/profile_mem.py --gpu-index 0 --repeat 2 --max-vram-leak-mb 0 --forbid-nonzero --forbid-oom --forbid-orphans` around the four-request pilot. Peak **per-process** VRAM was 18,398 MiB resident and 14,028 MiB for the 15 GiB window plus DFlash2. The context was 4,096 tokens. The peak figures do not apply to the Django context.

The first resident pair failed the zero-delta check on its first launch. The monitor saw a device-wide increase of 248.1 MiB and no surviving children. A separate GPU process was active during observation. Retrying after the card became idle gave zero post-exit VRAM delta, zero orphans and normal exit on both launches in both modes. All observations are included. These short process-lifetime checks do not measure long-running server growth.

## Why the replay shape matters

The 54-row, 131,072-column INT8-KV trace was byte-identical on the A5000 and the 4080. In the pilot and the two Django runs, the first cross-device answer differences occurred at zero-based positions 278 (HumanEval/32), 112 (Django 32K) and 10 (Django 64K). A short logit trace cannot establish identity on long sequences.

The following table counts forced choices that differ from the A5000 resident target's argmax, with zero tolerance. Each step feeds the recorded continuation back to the target, even after a mismatch. This isolates local decisions from divergences that would compound in free generation.

| Forced continuation | Pilot | Cold Django | Cold Django with matched prefill boundaries |
|---|---:|---:|---:|
| A5000 resident | 0 / 657 | 28 / 2,048 | **0 / 2,048** |
| RTX 4080 resident | 6 / 657 | 35 / 1,710 | 26 / 1,710 |

In the first cold check, the validator supplied the full prompt in one request. The model split it internally at the configured chunk size. In the second, a separate diagnostic binary fed the **same IDs from position zero**, without loading any saved model state, through the prefill calls observed for the original primer up to the hit and the continuation after the hit. All 2,048 local tokens matched. This supports a prefill-shape explanation for the initial discrepancy in these two cases. It leaves a cross-device difference. The test does not identify a particular kernel or promise equality under arbitrary batching.

A tracing build logged the starting position, chunk length and logits flag immediately before the NC3 prefill step. It reproduced the uninstrumented prompt and output IDs. There were 41 calls for 39,904 tokens and 73 for 72,319, each requesting logits. See `partial_chunks` in [evidence.json](evidence.json) for the non-1,024 spans and `forced_choices` for the per-case gaps.

## Reproduce

Run from the benchmark repository root after preparing the [pinned weights, prompts and dependencies](../../../../reproduce.md). Set `engine` to a separate checkout of the linked Seppia commit. Use a fresh work directory. The harness runs a new CLI process per input file.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
engine="$(realpath ../seppia-nc3)"
build="$engine/build/sm86"
cmake -S "$engine" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "$build" -j 4 --target seppia test_model_contract_nemotronh test_model_spec_nemotronh
work="$PWD/.runtime/nc3-a5000"
model="$PWD/models/nc3/targets/Nemotron-Labs-Cascade-3-30B-A3B-EXL3-4.50bpw-SC-H8"
exe="$build/seppia"
args=(--reference "$work/resident" --output "$work/results")
for label in resident dflash mirror mirror-dflash spill combined; do
  mode=()
  case "$label" in
    mirror*) mode+=(--vram-mib 15360) ;;
    spill|combined) mode+=(--vram-mib 15360 --host-mib 1024) ;;
  esac
  case "$label" in dflash|mirror-dflash|combined) mode+=(--draft dflash2) ;; esac
  python scripts/nc3_bench.py coding --bin "$exe" --kv int8 --work "$work/$label" \
    "${mode[@]}" --only he branch32 branch64
  if [[ "$label" == resident || "$label" == dflash ]]; then
    python scripts/nc3_bench.py humaneval --bin "$exe" --kv int8 --work "$work/$label" "${mode[@]}"
    python scripts/nc3_bench.py grade --work "$work/$label" --controls --grade-cache "$work/grades"
  fi
  args+=(--arm "$label=$work/$label")
done
python scripts/nc3_compare.py "${args[@]}"
```

For the HTTP check, launch `seppia serve` with the same model paths and placement flags as the two trials. Use fresh private `SEPPIA_API_KEY` and `SEPPIA_ADMIN_API_KEY` values, bind to loopback and pass `--model-id nc3-smoke --max-batch 1 --ctx 8192 --prefill-chunk 128 --quant kv=int8 --checkpoint-slots 4 --cache-isolation tenant --kv-disk off`. Send the prompt strings from `resident/he.json` as individual user messages to `/v1/chat/completions`. Use `reasoning_effort=none`, `stream=false` and the caps in [http.json](http.json).

For the forced-choice check, extract the last request from each of the two resident Django output files. For the second row of the comparison, set the input directory to the corresponding Windows resident files. Keep the verification executable on the A5000.

```bash
python - "$work/resident" "$work/path.json" <<'PY'
from pathlib import Path
import json, sys
rows = []
for tag in ("branch32", "branch64"):
    case = json.loads((Path(sys.argv[1]) / (tag + "-out.json")).read_bytes())["items"][-1]
    rows.append({k: case[k] for k in ("name", "prompt_ids", "token_ids")})
Path(sys.argv[2]).write_text(json.dumps({"items": rows}))
PY
verify=(validate "$model" --ctx 81920 --prefill-chunk 1024 --quant kv=int8
        --verify-path "$work/path.json" --tie-margin 0)
# The default cold replay may return exit 1 for a mismatch. Inspect the JSON.
"$exe" "${verify[@]}" --json "$work/cold.json" || test "$?" = 1
test -s "$work/cold.json"
```

[The diagnostic patch](cold-replay.patch) changes only the two-prompt validator in a disposable checkout. The timing runs used the unmodified binary. This patch deliberately rejects other prompt lengths. Apply it only to reproduce the last column, and verify that the input hashes, restored prefix lengths and chunk geometry match.

```bash
probe="$work/probe"
git -C "$engine" worktree add --detach "$probe" c164f5bfb183d93fd7bdd0193aff32eb3f1324f2
git -C "$probe" apply "$PWD/docs/benchmarks/nc3/spill/rebase/final/sm86/cold-replay.patch"
cmake -S "$probe" -B "$work/probe-build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build "$work/probe-build" -j 4 --target seppia
"$work/probe-build/seppia" "${verify[@]}" --json "$work/aligned.json"
```

For the recorded diagnostic, the changed translation unit was compiled using its compile database entry and linked ahead of the engine archive. Building a disposable checkout as above avoids replacing any files in the timing build. The archived hashes describe the binaries actually used.
