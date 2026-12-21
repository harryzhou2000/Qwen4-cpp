# Seppia integration checks after #486

21 December 2026 · [Upstream `5d16c0a`](https://github.com/sfumato-ai/seppia/commit/5d16c0a67aa07d3b4d80f6d636ebdf2f50637556)

All three patches merged independently into the same upstream checkout. Each merge passed all seven focused CPU tests below. These checks cover the change to `serve_stats_http` in [#486](https://github.com/sfumato-ai/seppia/pull/486). The linked performance reports name the exact earlier GPU trees. We did not time a combined engine.

| Patch | Pinned PR commit | Merge tree | Related evidence |
|---|---|---|---|
| [#484 · Discard incomplete saves](https://github.com/sfumato-ai/seppia/pull/484) | [`48ba699`](https://github.com/harryzhou2000/seppia/commit/48ba6990fc2a5cf058f51b4837097ed36884acbd) | `10291a9` | [Fault injection and numerical checks](checkpoint-fixes.md#save-failure-proof) |
| [#487 · Explicit checkpoint limit](https://github.com/sfumato-ai/seppia/pull/487) | [`43c9961`](https://github.com/harryzhou2000/seppia/commit/43c9961a58bf361c8882623419fbab7c84e469ff) | `adc62a5` | [Edited prompts, memory and Seal4](explicit-limit.md) |
| [#488 · Overlap expert transfers](https://github.com/sfumato-ai/seppia/pull/488) | [`e9b621e`](https://github.com/harryzhou2000/seppia/commit/e9b621ef37a49b967fd2ac4069eac8f10d61d880) | `693a77c` | [Matched and sampled continuations](../offload/decode-fill-483.md) |

## Linux CPU test results

Values are CTest wall times in seconds for passing tests. CUDA devices were hidden. We used the CPU preset with GCC 13 and warnings treated as errors. The final test exercises a local HTTP fixture.

| Test | #484 | #487 | #488 |
|---|---:|---:|---:|
| `gpu_memory_plan` | 0.04 | 0.04 | 0.04 |
| `models_qwen4` | 0.05 | 0.05 | 0.04 |
| `engine_options` | 0.04 | 0.04 | 0.04 |
| `engine_loop` | 0.10 | 0.10 | 0.10 |
| `elastic_vmm_invariants` | 0.95 | 0.96 | 0.94 |
| `models_kv_pool` | 0.03 | 0.04 | 0.04 |
| `serve_stats_http` | 1.10 | 1.10 | 1.10 |

The [earlier profiler checks](explicit-limit.md#integration-and-profiling-fixtures) exercise the original patch heads. Those checks remain separate from these seven tests. The [closed prefill and checkpoint experiments](after-478.md) remain available with their own baselines.

## Reproduce

Set `SRC` to a clean Seppia Git checkout and `OUT` to a new absolute directory. The commands fetch direct PR refs and create detached worktrees. They check both the pinned head and the complete merge tree before compiling. Run inside Bash on Linux.

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" CMAKE_GENERATOR=Ninja
mkdir -p "$OUT"
url=https://github.com/sfumato-ai/seppia.git
base=5d16c0a67aa07d3b4d80f6d636ebdf2f50637556
git -C "$SRC" fetch "$url" main
for row in \
  "484 48ba6990fc2a5cf058f51b4837097ed36884acbd 10291a9a59ba18a79bb37f213f82bbdd7812a0ad" \
  "487 43c9961a58bf361c8882623419fbab7c84e469ff adc62a5c63a2df855a190cd73a6d8b1eefaab43b" \
  "488 e9b621ef37a49b967fd2ac4069eac8f10d61d880 693a77caa9a3d09f49836afe9fedccd225303b1b"
do
  read -r pr head tree <<< "$row"
  git -C "$SRC" fetch "$url" "refs/pull/$pr/head"
  test "$(git -C "$SRC" rev-parse FETCH_HEAD)" = "$head"
  git -C "$SRC" worktree add --detach "$OUT/$pr" "$base"
  (
    cd "$OUT/$pr"
    git merge --no-commit --no-ff "$head"
    test "$(git write-tree)" = "$tree"
    cmake --preset cpu-tests -DSEPPIA_WARNINGS_AS_ERRORS=ON
    cmake --build build-cpu --parallel 6 --target test_engine_loop test_engine_options \
      test_models_qwen4 test_models_kv_pool test_elastic_vmm_invariants \
      test_gpu_memory_plan test_serve_stats_http
    ctest --test-dir build-cpu --no-tests=error --output-on-failure \
      -R '^(engine_loop|engine_options|models_qwen4|models_kv_pool|elastic_vmm_invariants|gpu_memory_plan|serve_stats_http)$'
  )
done
```
