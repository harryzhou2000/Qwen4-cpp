# Reproduce the Seppia comparisons through #478

[#478 results](after-478.md) · [#470 results](after-470.md) · [#457 results](after-457.md) · [Wave B results](after-448.md) · [0.8.2 results](after-451.md) · [#446 results](after-446.md) · [#442 results](after-442.md) · [#439 results](after-439.md) · [#431 results](after-431.md) · [#428 results](after-428.md) · [Structural review](audit-428.md)

## Builds and inputs

For the latest integration, use the [#478 pins](#elastic-kv-retention-through-478). The [#470 comparison](#sm89-precision-checks-through-470), [Wave B](#wave-b-builds) and [0.8.2](#seppia-082-builds) each have separate pins. Follow the [SM89 build commands](rtx4080.md#reproduce-on-sm89) for each build in a single group. The first group below covers #428. Keep the source and output for each separate. All three include #393, #398, #409, #416, #417, #418 and #428. The two fork branches are independent.

| PowerShell variable | Repository | Commit |
|---|---|---|
| `$main` | sfumato-ai/seppia | `0b4d348fcf89b02a20c17bfd5d24c70996f830f1` |
| `$ckpt` | harryzhou2000/seppia | `f24b36bc2d28fd8e5b75044e7fd46271a54f4488` |
| `$prefill` | harryzhou2000/seppia | `a89cb9deb5063193434042f77d5eb273ba4fa191` |

Set these variables to the executable paths. Set `$upstream`, `$checkpointSource` and `$prefillSource` to the corresponding source directories. Run the PowerShell examples from this benchmark repository. Set `$model` to the first [Unsloth IQ4_XS shard](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS) with the second beside it. Set `$data` to the directory containing [llm-serving-bench v3.3 long.jsonl](https://huggingface.co/datasets/Francesco/llm-serving-bench/tree/v3.3). Its SHA-256 must be `f94127c127fc07db0b63a84e8ba312cbe02c62577804f0193d286c2edf79859b`.

We checked both local shards against the download metadata at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`.

| Shard | Bytes | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | 20516282464 | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| `Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf` | 11520258240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

We reused a detached Ninja build tree, saved the executable before switching revisions and checked its SHA-256 at launch. The [checks file](rtx4080-428-checks.json) identifies the binaries. Compiler versions, local paths and linker timestamps can change executable hashes.

### Repeating on upstream #431

The [second comparison](after-431.md) uses the same commands, inputs and tokenizer at the three commits below. The two merge commits retain the #428 experiments as first parents. Check with `git diff <main> <candidate> | git patch-id --stable` on each pair of commits. The prefill patch ID is `ac79f0e6527daea5d87107741df73c4b5b5ee3a9` and the checkpoint patch ID is `3bb25edeb0e0fb010d6e70e676da311e61a84963` on both bases. Use the matching release of the upstream tools for each run.

| Build | #431 commit | Source tree |
|---|---|---|
| Main | `1ae7597219f459bd95e2ba18705456f90a54471e` | `fd613bec992cc18fd77179fdc94770a18bff589c` |
| Checkpoints | `f7b7cb2ef3a1f71523cd57b2309da167186d1cbc` | `8518f92ca4869d32b7950a0ca74ed9ef454b51fe` |
| Prefill | `35db6ab360c689391ac3470b0053ac413fcec582` | `73f2c62f1b666198d97786069b5ba10a3351d7ba` |

For #431 use PM, MP, MP, PM at 8,192 MiB and PM, MP at 14,848 MiB for the 32K tests. The latter had two complete blocks before we stopped for host memory pressure. The remaining unpaired main process is retained separately. Keep the order below for 8K and the coding replays. Re-record the logits using the new main. Reuse the original `kv_pool.cpp` excerpt as input. The script extracts it by commit, independently of the current checkout. The isolated projection sweeps belong to the #428 study.

The Windows replay environment used CMake 3.31.6, the x64 MSVC 2022 tools, NVCC 13.5.79, Python 3.13.7, tokenizers 0.23.3 and NumPy 2.5.5. The Windows [runtime probe](https://github.com/sfumato-ai/seppia/blob/416176a706ee3ff415d8b93b4aca75ed336bb930/src/gpu/device.cpp#L77-L78) reported CUDA 13.3. The native timing records show `l2_hints=OFF(runtime 13.3, needs 13.4+)`. Recheck this flag when comparing a build that loads another runtime. Native and WSL results are separate. On Linux we built from `git archive` snapshots, passing the commit or the tree ID. No working-tree edits are required for release measurements.

### Checking the integration at #439

The [#439 integration](after-439.md) retains the two #431 commits as first parents. Both stable patch IDs above still match. Rebuild each executable and record new references on this main. The timed prefill test uses the same four blocks as #431 at 8,192 MiB placement. The coding traces, KV precision and interruption are unchanged.

| Build | #439 commit | Source tree |
|---|---|---|
| Main | `e30b16f0354c9141ac6065c5751d5572e1adaf44` | `9f7379de3eb0401d21c6f1b0fe88da2e716433b4` |
| Checkpoints | `c452cdc362e3b3214c30d5bb0c8b5c17129a8a5d` | `69bf0898c02d288a18cd39cddd109c8802135db5` |
| Prefill | `0e0fa315e1df474adcecd6b895a12e7514c71c3b` | `19c8612c3bcf7e2050a5bb6b17fdf5050b616ce5` |

To repeat the injected failure on #439 use the same clean test patch and CPU-only configuration as #431. The standalone fix on the newer base is the tree `670730ef46279622f7dbd032cec5017e8047e1d4` from `git merge-tree --write-tree e30b16f0354c9141ac6065c5751d5572e1adaf44 e3c12282fecaedf7c5a7643748bded870f76a121`.

### Checking the integration at #442

Upstream [#442](https://github.com/sfumato-ai/seppia/pull/442) changed the startup report and the calculation of residency and speculative settings. Both fork heads keep the #439 experiment as first parent and add this upstream revision as second parent. The two stable patch IDs are unchanged. Use fresh binaries and record a fresh main reference for every placement. The #442 run uses the same input, generation limits and placement as #439.

| Build | #442 commit | Source tree |
|---|---|---|
| Main | `a22411c035c3abda21e8bdedc2f34fa5d4a08ffb` | `27553f3c495ea39ecf7f7af26418004e1c807eaf` |
| Prefill | `f10d77bb570aa126cb1da42ad6eada2829ad859f` | `6ac0d640486f9273069f6fa6fc8be19d0de51f7b` |
| Checkpoints | `72b50cd5bd5883c55631bcca246d2ee5603f7971` | `cb16671bd4e24775a5598c9c8e3b00000312abf6` |

The standalone rollback experiment uses tree `cf7664040fb2d51b1d14306b6f5d231df810751d`. Recreate it with `git merge-tree --write-tree a22411c035c3abda21e8bdedc2f34fa5d4a08ffb e3c12282fecaedf7c5a7643748bded870f76a121`.

### CPU compatibility with #443

The supplemental check uses [`d7bd46d`](https://github.com/sfumato-ai/seppia/commit/d7bd46de8cd375ee76b61941c51c320937b793d2) and the measured #442 heads. In a Seppia clone containing both fork branches and upstream, record `git merge-tree --write-tree <fork-commit> d7bd46de8cd375ee76b61941c51c320937b793d2`. Export each tree to a separate directory with `git archive`.

| Build | Source tree |
|---|---|
| Upstream | `ab935f0dc932261b504af7e9977677a3586ae246` |
| Prefill | `0c591c593fb87a1d4543325a9c461df1f72f92f4` |
| Checkpoints | `724812e1a1c7ccbd5cdde7c331b0db5f93edcc87` |
| Standalone rollback | `815f67c31ccb9d5fa3b0a619a9cd7aef51f3a79a` |

Run the [Linux CPU workflow](#local-build-and-test-gates), `ctest-cpu` step and `ctest-mt --repeat 5` step on the first three trees. Repeat the [fixture and fault injection](#cpu-controls-and-injected-failures) with all four. Keep the injected main separate from clean main. The standalone tree needs only `test_engine_loop`. Preserve the first failed attempt and clean retries. For the interleaved control, run `./test_engine_loop` once in each `build-cpu` directory, sequentially. Start in the order main, standalone, checkpoints, prefill. Rotate left one place after each round and keep every result over 50 rounds. The recorded digests and counts are in `builds.compatibility_443` in the [#442 checks](rtx4080-442-checks.json).

### Checking the newer parser and gate at #446

The next compatibility check uses [`94b43c1`](https://github.com/sfumato-ai/seppia/commit/94b43c111577b9deec82a5f330e56fcc105b7a5b). Repeat the merge-tree and Linux CPU steps from [#443](#cpu-compatibility-with-443) with this upstream commit and the same three fork commits. The 50-round interleaved control was specific to #443. Run `python3 scripts/test_check_serve_identity.py` and `python3 scripts/test_release_gate_gpu.py` from the #446 source to test the updated gate logic.

| Build | Source tree |
|---|---|
| Upstream | `2c91682eb700ed3e7302e6effabc40d18059671f` |
| Prefill | `5222af0a5bf6175a17af39842a572331e1e87a7f` |
| Checkpoints | `f7f0f9be2e64a0a53c34a82840c22b723faf0996` |
| Standalone rollback | `d0c9f9588d01d20b7f35c375ef58f3e5bc1a23a6` |

The [full #446 comparison](after-446.md) uses release builds of the following commits. Verify each tree with `git rev-parse <commit>^{tree}`. The first parent of each archive merge is the corresponding #442 experiment. The second parent is upstream `94b43c1`. The trees match the CPU integrations above and both stable patch IDs are unchanged.

| Build | #446 commit | Source tree |
|---|---|---|
| Main | `94b43c111577b9deec82a5f330e56fcc105b7a5b` | `2c91682eb700ed3e7302e6effabc40d18059671f` |
| Prefill | `ba5372564cc8547ba827af99b771ed4aa5971f06` | `5222af0a5bf6175a17af39842a572331e1e87a7f` |
| Checkpoints | `8d8cba9b5c0b45075faf4116312e1687996678ec` | `f7f0f9be2e64a0a53c34a82840c22b723faf0996` |

Fetch both branches in an upstream Seppia checkout. Use an unmodified worktree and a separate build for each executable. The example below checks out the three #446 source trees at fixed commits.

~~~powershell
git fetch https://github.com/harryzhou2000/seppia.git refs/heads/codex/qwen4-prefill-archive:refs/remotes/archive/prefill refs/heads/codex/qwen4-checkpoint-archive:refs/remotes/archive/checkpoints
git worktree add --detach ../main446 94b43c111577b9deec82a5f330e56fcc105b7a5b
git worktree add --detach ../prefill446 ba5372564cc8547ba827af99b771ed4aa5971f06
git worktree add --detach ../checkpoints446 8d8cba9b5c0b45075faf4116312e1687996678ec
~~~

Use the same tests and block order as #439. Request `dense=bf16,kv=fp8` explicitly, even though [#443](https://github.com/sfumato-ai/seppia/pull/443) changed the default KV precision. Re-record main logits and the main server response for each binary set. The [same-wave check](#same-wave-comparison-with-the-446-client) uses the new client twice, first on the #442 executables and then on the full #446 builds. Keep those two experiments separate.

### Seppia 0.8.2 builds

The label `451` means [v0.8.2](https://github.com/sfumato-ai/seppia/tree/v0.8.2) at the release commit immediately after [#451](https://github.com/sfumato-ai/seppia/pull/451). This is a distinct measurement set. Each archive merge has the corresponding #446 fork as first parent and the release as second parent.

| Build | Release or archive commit | Source tree |
|---|---|---|
| Main | `ea36f3c35904ffc8603fcc630f0da66388678e55` | `7e5999ed2606bd9872c89cf2ccf6942fab26dfbe` |
| Prefill | `0f3b199238f00188b736f02985dd20eed2a18d82` | `9f89911bd6c686a765f6226e03d280c0232999ae` |
| Checkpoints | `8d877697f1be75c10565ba00a9277851fa701dbb` | `1038f706aedc1114a6f0b8ea27ea4aff2399c0d1` |

~~~powershell
git fetch https://github.com/harryzhou2000/seppia.git refs/heads/codex/qwen4-prefill-archive:refs/remotes/archive/prefill refs/heads/codex/qwen4-checkpoint-archive:refs/remotes/archive/checkpoints
git worktree add --detach ../main451 ea36f3c35904ffc8603fcc630f0da66388678e55
git worktree add --detach ../prefill451 0f3b199238f00188b736f02985dd20eed2a18d82
git worktree add --detach ../checkpoints451 8d877697f1be75c10565ba00a9277851fa701dbb
~~~

Relative to the release, `git diff <base> <tip> | git patch-id --stable` gives `8190afb85e7a12414118de1f2be5343c53bb2394` for prefill and `7a82e43543b296cfa1225694aa8db9db1bd05281` for checkpoints. The full IDs change because of upstream context and an additional seven lines of checkpoint tests. To compare production changes only, use `git diff -U0 <base> <tip> -- . ':(exclude)tests' | git patch-id --stable`. This gives `ba4f509a493130a039fd51e92ae995cc0b825793` and `d5dbfda4013800cf2113bed7514647ce556f42ed` respectively on both #446 and 0.8.2.

Run the same lower-placement timing blocks, code replays, validation and serving client as #446. The standalone rollback on 0.8.2 is `git merge-tree --write-tree ea36f3c35904ffc8603fcc630f0da66388678e55 e3c12282fecaedf7c5a7643748bded870f76a121`, tree `efacfe9cfa0549e9b08bb138026e3d94d611b165`. Use the CPU-only configuration for that comparison.

Two diagnostic details changed with #451. Apply `seppia_validate_scratch_428.patch` with `git apply -C2` to match the new scratch grid loop. For both split and page probes use [`seppia_boundary_451.patch`](../../../../scripts/seppia_boundary_451.patch) in place of the earlier split patch. It accounts for a new header include. The official timings use clean builds.

### Wave B builds

[#448](after-448.md) merged after #451 and the 0.8.2 tag. Use all three pins from the same group for one comparison. The prefill merge has the 0.8.2 prefill archive as its first parent and Wave B as its second. The checkpoint merge has the 0.8.2 checkpoint archive as first parent and the Wave B rollback as second parent. That rollback commit has only the Wave B upstream commit as its parent.

| Build | Commit | Tree |
|---|---|---|
| Main | `416176a706ee3ff415d8b93b4aca75ed336bb930` | `13a74f7dd957966762df4ef0087a02a4d164ed2e` |
| Prefill | `bacadf155c2c024b449ccd548a3cc9ac663770a7` | `f10afe2d217e47358adf32bf5c994a1cd2819be7` |
| Checkpoints | `971c49695930e2cbe960030f33a6fff2de31a117` | `53ac673d8c003ed8c1f29845a4f4b615391d33e2` |
| Rollback only | `d3e14448fdb8e96ad198f7b104e79e4d5fe843bd` | `21b8db06ff7c84f2c37c055a4562023bdd5cc7f1` |

Against `416176a` the stable patch IDs are `8190afb85e7a12414118de1f2be5343c53bb2394` for prefill and `676dbdb6fea17b0003e36ddc61731d9ac51719c1` for checkpoints. Use the same scratch patch application and boundary patch as on 0.8.2. For the isolated rollback comparison, use the commit above directly. The test-only patch still applies to clean main. The injected failure is now at `engine_loop.cpp:3479`.

### Placement and dispatch changes through #457

The active comparison uses [#457](after-457.md). Fetch the two archive branches before checking out the commits below. Each archive merge preserves its Wave B branch as first parent. The second parent is main for prefill and the rollback commit for checkpoints. The rollback commit applies to main alone.

| Build | Commit | Tree |
|---|---|---|
| Main | `a122cad538c247b7bd4ed5f39ed6c37edcec627e` | `3a80595bd4a7bd864b89434efe7ab33031474cf4` |
| Prefill | `27709cec4dddc8ce07b99285913a4f01c7908e38` | `3ca08f3e00811bcdac8d4abcd3b1c9e4341ea8a0` |
| Checkpoints | `4361e40d7178e4b0ff04fd218e37d9b7523ee84c` | `a9f341a6cc6cb1b907782d9a3e492f9ef9fc9d12` |
| Rollback only | `78b96464219cd534f31d9841fe741aad0049b32c` | `3861d0d8ecc591dfef7cfcc7700f46da4601a540` |

The stable patch IDs against `a122cad` are `fb44ee7a44c7bfa0689bfa2494f0979172e78026` for prefill and `676dbdb6fea17b0003e36ddc61731d9ac51719c1` for checkpoints. Use the 0.8.2 scratch and boundary instructions. The injected failed-copy assertion remains at `engine_loop.cpp:3479`. Use the same Qwen4 quick gate with `--tier quick` and a separate `--cases B2_tight_12g_qwen4` run. Record a new main baseline for each. Only the #448 study includes the diagnostic changes to KV reclamation.

For the additional Linux SM89 check, run `python3 scripts/check_dead_kernels.py --build build/cu13-4-sm89 --json dead.json` inside each matching checkout after building. It reads the compiled objects. Keep the CUDA bin directory on `PATH`. The Windows #457 comparison uses the CPU preset, the focused tests and the two context tests on each build. Broader Windows L0 and Windows 12.8 checks apply to the earlier versions only.

### Compatibility after #460

The Linux compatibility check updates each #457 archive independently. The standalone rollback commit is based directly on main. The public fixture, failure injection and archive deltas are the same as for #457. We kept the performance measurements pinned to their original revisions.

| Build | Commit | Tree |
|---|---|---|
| Main | `b2058dd24c2c3bd8d37b8bd2d22c2f3c53e31dae` | `19572736195822be93cb757195c5b11c040d327b` |
| Prefill | `345d5661beba561bb7ccc689b9e1934181b19525` | `a0ee5c26ce26943c73c3921424495f5efbeb12d2` |
| Checkpoints | `6a27a1a118cc120f53f936e9a996a90974ae8fe3` | `444ab3c25f1475982aaa749fcda7bd0b6f627cc1` |
| Rollback only | `ecd452969783e04fe4c14c4f606ae3795377f3fe` | `1f7201028a7e24a65649efb1226a8ba77a21c616` |

For each of the first three checkouts, use the CPU workflow followed by a second CTest run of the CPU label. Repeat the multithreaded label five times. Use the separate rollback-only checkout for the 30 repetitions of `engine_loop`. Apply the injected-failure patch to a disposable copy of main. Use the same CPU replay command for main and checkpoints. For CUDA, build the CLI on Linux with CUDA 13.4 and SM89 and run both the strict spill and dead-kernel checks. This is a compile check. The Linux builds here do not run on the 4080.

### Qwen4 vision changes through #467

Repeat the #460 CPU and Linux SM89 checks on the following pins. For this build enable tests with `-DSEPPIA_BUILD_TESTS=ON`. Build `test_qwen4_mtp_batch` alongside `seppia` on all three trees. On the prefill tree, also build `test_nn_moe_prefill`. The first test writes temporary miniature GGUF files, so it needs no 35B weights. The second uses the standalone expert fixtures. Both tests require a CUDA device to run.

| Build | Commit | Tree |
|---|---|---|
| Main | `743ed3d83f34f0b94be972e41ea3ef09f09411d9` | `a6102ffdbaeefe7cc6983f4f4dfed12d2f8ab6d7` |
| Prefill | `925bf32bb2323ea37d6ad53afb5ed9480ea18394` | `7991e1f6fe9d5133c20a75cf5c3baace35087b68` |
| Checkpoints | `139ed7bc258656bf6a17335acc46d730535c2e3e` | `cf82bca06a950c165660f38e323aef4387eac77f` |
| Rollback only | `45a66766d724474e09de613e15b284da17b2a402` | `83d7269e451dee8202a63c66d3bc030956b25cd5` |

~~~bash
# In each Linux checkout, with a CUDA 13.4 release build for SM89
cmake --build build/cu13-4-sm89 --target seppia test_qwen4_mtp_batch
CUDA_VISIBLE_DEVICES=0 build/cu13-4-sm89/test_qwen4_mtp_batch
# Prefill checkout only
cmake --build build/cu13-4-sm89 --target test_nn_moe_prefill
CUDA_VISIBLE_DEVICES=0 build/cu13-4-sm89/test_nn_moe_prefill
~~~

Keep the default full arguments. Require exit code zero and the corresponding PASS marker. For Qwen4 verify that `fast=0` and `VramScope clean` appear together. A skip due to missing CUDA is an unexecuted test.

### SM89 precision checks through #470

These four pins incorporate the NVFP4 loader changes in [#469](https://github.com/sfumato-ai/seppia/pull/469) and the Ada FP8 and logprob fixes in [#470](https://github.com/sfumato-ai/seppia/pull/470). Repeat the #467 CPU, CUDA 13.4 SM89 and GPU checks with these pins. Also build and run `test_kernels_quant_matrix` without `--fast` on all three GPU builds. The SM89-specific line must say `PASS blas::fp8_gemm splitk invariance (272x8192, cc=89)`. The rollback-only tree is a CPU control.

| Build | Commit | Tree |
|---|---|---|
| Main | `dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973` | `dc601d00f1d73787606794da3c69b33387fa094c` |
| Prefill | `84c196ffda062fb618eca815214bf5cecb222036` | `53926dbaa48fc2fde97a77c0e9029bb46c2dfdf1` |
| Checkpoints | `a9079161789ed744752b1fe3436c38a7d9214239` | `7b7a235395446ac7cfa8b4a89cbbe75e99fba293` |
| Rollback only | `9bf1347a6d93702f8bfc42b2fc266658875a0dd4` | `3a64c1edca7f44d665cc8d190b5f6ef39a6fde7b` |

#### Isolate the BLAS change

The [six runs](sm89-fp8-470.json) use the new `tests/l0/kernels_quant_matrix.cpp` fixture against #467. In the second version we also replaced `src/kernels/blas/blas.cpp`. Both executables use the same test object and 20 identical static libraries. The one different library is `libseppia_kernels_blas.a`. We verified this by hashing each linked library. To repeat the source-level comparison, start at the root of a Seppia clone with both upstream commits available and use a new temporary worktree. Use CUDA 13.4 and an SM89 GPU. The first executable is expected to fail at M=128 on our driver. The exact count may differ with a different cuBLASLt build or GPU.

~~~bash
set -eu
old=743ed3d83f34f0b94be972e41ea3ef09f09411d9
new=dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973
work=$(mktemp -d)
git worktree add --detach "$work/source" "$old"
(
    cd "$work/source"
    git restore --source "$new" -- tests/l0/kernels_quant_matrix.cpp
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
    cmake --build build --target test_kernels_quant_matrix
    cp build/test_kernels_quant_matrix "$work/control"
    git restore --source "$new" -- src/kernels/blas/blas.cpp
    cmake --build build --target test_kernels_quant_matrix
    cp build/test_kernels_quant_matrix "$work/blas"
)
for test in control blas blas control control blas; do
    rc=0
    CUDA_VISIBLE_DEVICES=0 "$work/$test" || rc=$?
    printf '%s exit %d\n' "$test" "$rc"
done
~~~

Our actual link reused the #467 library build. The procedure above builds the same two source combinations without needing private build artifacts. It leaves the temporary worktree and binaries in `$work` for inspection.

#### 35B BLAS control on the RTX 4080

Use a Visual Studio 2022 x64 developer PowerShell session, CUDA 13.5 and Ninja. Start at the benchmark repository. Set `$upstream` to the path of a Seppia clone with both archive branches fetched and `$model` to the first GGUF shard. Define `$common` and the three CUDA and PLE environment variables in [the public comparison](#public-performance-comparison). The commands create a fresh detached worktree. Only that disposable worktree receives source substitutions.

~~~powershell
$prior = 'cf962b937fc8726d17662503078ddfbe3f9b09da'
$head = 'a9079161789ed744752b1fe3436c38a7d9214239'
$work = Join-Path ([IO.Path]::GetTempPath()) ("sm89-" + [guid]::NewGuid())
$src = Join-Path $work source
$build = Join-Path $src build/sm89
$patch = (Resolve-Path scripts/seppia_fp8_plan_470.patch).Path
git -C $upstream -c core.autocrlf=false worktree add --detach $src $head
if ($LASTEXITCODE) { throw 'Use a clone with the checkpoint archive fetched' }
$env:NVCC_APPEND_FLAGS = '-Xptxas=-v'
cmake -S $src -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
if ($LASTEXITCODE) { throw 'Configure failed' }
foreach ($arm in 'oldblas','newblas','newplan','oldplan') {
    $pin = if ($arm.StartsWith('old')) { $prior } else { $head }
    git -C $src -c core.autocrlf=false restore --source $pin -- src/kernels/blas/blas.cpp
    if ($LASTEXITCODE) { throw 'Could not select BLAS source' }
    if ($arm.EndsWith('plan')) {
        git -C $src -c core.autocrlf=false apply $patch
        if ($LASTEXITCODE) { throw 'FP8 diagnostic patch failed' }
    }
    cmake --build $build --target seppia -j 2
    if ($LASTEXITCODE) { throw "Build failed for $arm" }
    Copy-Item "$build/seppia.exe" "$work/$arm.exe"
    Get-ChildItem "$build/seppia_*.lib" | Sort-Object Name | Get-FileHash |
        Export-Csv "$work/$arm-libs.csv" -NoTypeInformation
}
python scripts/seppia_validation_prompts.py $src "$work/review.json"
$shape = @('--ctx','16384','--prefill-chunk','2048','--vram-budget','27648mb','--checkpoint-slots','4')
foreach ($arm in 'oldblas','newblas') {
    & "$work/$arm.exe" validate $model @common @shape --prompts "$work/review.json" `
        --decode-steps 8 --record-logits "$work/$arm.bin"
    if ($LASTEXITCODE) { throw "Recording failed for $arm" }
}
foreach ($arm in 'oldblas','newblas','oldplan','newplan') {
    foreach ($ref in 'oldblas','newblas') {
        if ($arm.EndsWith('plan') -and $ref -eq 'oldblas') { continue }
        $tag = "$work/$arm-$ref"
        & "$work/$arm.exe" validate $model @common @shape --compare-logits "$work/$ref.bin" `
            --json "$tag.json" *> "$tag.log"
        $rc = $LASTEXITCODE
        if (!(Test-Path "$tag.json")) { throw "No report for $tag" }
        $report = Get-Content "$tag.json" -Raw | ConvertFrom-Json
        if ($rc -ne [int](-not $report.pass)) { throw "Unexpected exit for $tag" }
        "$arm vs $ref, exit $rc"
    }
}
python scripts/seppia_record_parity.py "$work/oldblas.bin" "$work/newblas.bin" --prefill-only
Select-String -Path "$work/*plan-newblas.log" -Pattern 'fp8-plan '
~~~

Our runs reused the Ninja compile, archive and link commands with separate output paths for the BLAS object, library and executable. We verified the 39 other linked Seppia libraries by SHA-256. The `newblas` recording matched main’s #470 file byte for byte, so the reproduction uses it in place of the separate main recording. The previous implementation matched both the #457 recording and report. In the two diagnostic builds the [patch](../../../../scripts/seppia_fp8_plan_470.patch) logs selected cuBLASLt configurations on cache misses. Compare each diagnostic report with the corresponding uninstrumented JSON. Keep diagnostic binaries out of timings.

The [prefill reader](../../../../scripts/seppia_record_parity.py) checks names, prompt IDs, decode lengths and vocabulary size and compares only the first logit row of each prompt when `--prefill-only` is present. Its default full-record mode rejects different token histories. Both modes leave token IDs out of the output.

To isolate the 1,488-row shape, start from the uninstrumented #470 BLAS file. Restrict the existing `ada_fp8_no_splitk` condition to this shape for one build, then take its complement for the other. Run from the same developer PowerShell session, using the variables above.

~~~powershell
$blas = Join-Path $src src/kernels/blas/blas.cpp
$oldCondition = '(cc == 89) && g.ab_type == CUDA_R_8F_E4M3 && g.block_scale == BlockScaleMode::none'
$shapeMatch = '(g.m == 1488 && g.n == 272 && g.k == 8192)'
foreach ($arm in 'onlyhc','otherhc') {
    git -C $src -c core.autocrlf=false restore --source $head -- src/kernels/blas/blas.cpp
    if ($LASTEXITCODE) { throw 'Restore failed' }
    $code = [IO.File]::ReadAllText($blas)
    $test = if ($arm -eq 'onlyhc') { $shapeMatch } else { '!' + $shapeMatch }
    if ([regex]::Matches($code,[regex]::Escape($oldCondition)).Count -ne 1) { throw 'Wrong pin' }
    $code = $code.Replace($oldCondition, $oldCondition + ' && ' + $test)
    [IO.File]::WriteAllText($blas, $code, [Text.UTF8Encoding]::new($false))
    cmake --build $build --target seppia -j 2
    if ($LASTEXITCODE) { throw "Build failed for $arm" }
    & "$build/seppia.exe" validate $model @common @shape --prompts "$work/review.json" `
        --decode-steps 8 --record-logits "$work/$arm.bin"
    if ($LASTEXITCODE) { throw "Recording failed for $arm" }
}
~~~

To check the per-case hashes, run this from the benchmark root using Python with NumPy and `$work` as the first argument. Bytes cover each case’s initial FP32 logits and the next eight rows. Compare the case headers separately to ensure the token histories match between the expected pairs.

~~~python
from hashlib import sha256
from pathlib import Path
import sys
from scripts.seppia_record_parity import read_record

def split_record(path):
    header, logits = read_record(path)
    start = 0
    parts = []
    for case in header["cases"]:
        end = start + 1 + len(case["decode_tokens"])
        parts.append((case, sha256(logits[start:end].tobytes()).hexdigest()))
        start = end
    return parts

old, new, only, other = [
    split_record(Path(sys.argv[1]) / (name + ".bin"))
    for name in ("oldblas", "newblas", "onlyhc", "otherhc")
]
assert only == [old[0], new[1], old[2]]
assert other == [new[0], old[1], new[2]]
~~~

To check the stored formats, enumerate the tensor headers in both Unsloth shards. Filter `blk.*.hc_attn_down_inject.weight` and `blk.*.hc_ffn_down_inject.weight` by GGUF type 8 and dimensions `[8192,260]` in GGUF order. Each filter selects 40 tensors. Exclude the separate MTP block, which uses type 13 for those weights.

### Compatibility through #477

After the 35B measurements were under way, [#473](https://github.com/sfumato-ai/seppia/pull/473) changed the engine interface for sliced vision and [#477](https://github.com/sfumato-ai/seppia/pull/477) changed the tool parser. Two files in the checkpoint diff received upstream edits. We integrated the changes and checked the resulting trees separately. Use the same CPU and CUDA 13.4 SM89 instructions as for #470. Both fork commits keep the earlier experiments reachable. The benchmark data labeled #470 stays pinned to those executables.

| Build | Commit | Tree |
|---|---|---|
| Main | `33e6a23fb61c0d43adaedc42c73e4f18ffd86563` | `bf64af5f9bd700093ce7cea44c7e552aee9ad481` |
| Prefill | `728c04f57e9f37ed75f109963772695134a53ef5` | `cd7beb9053cfc2b39c96b2869fa9d0355fe3eade` |
| Checkpoints | `d37073303b48ab5165dca9c33e44f9a4c8f0be76` | `63e400921aa660dc40d244ddf5c101e7095f26db` |
| Rollback only | `5002d7a5bd91a1491c917f90a6cc2ffcf1e62e99` | `2ac46a4214c654a9e8201d6f742989286e918ece` |

Run `git diff <main> <archive> | git patch-id --stable` using each integration’s own main. The prefill patch ID is `fb44ee7a44c7bfa0689bfa2494f0979172e78026` and the checkpoint patch ID is `676dbdb6fea17b0003e36ddc61731d9ac51719c1` on #457, #470 and #477. The automated checks also compared the added and removed lines across the integrations.

### Elastic KV retention through #478

[Upstream #478](https://github.com/sfumato-ai/seppia/pull/478) changed how the engine matches, parks and reclaims KV pages above the initially mapped allocation. It touched four scheduler and pool files in the history patch. We merged the new code into the two archives independently, retaining the preceding source pins. The standalone rollback has main as its sole parent.

| Build | Commit | Tree |
|---|---|---|
| Main | `6e69ee9e34d5673e378ffaa5eaa654f8dc678abc` | `db2cdd1ead6ece95073695bef6033efe8fec7b0b` |
| Prefill | `8f3a3a8ea5b1b9362cdbdd1acb1ec72049915b34` | `3ebcf7e1364a5d6c31df9439fce6108b6f3781f4` |
| Checkpoints | `008a0335d518ca02a2860d0c109a23dea151e794` | `e44cfecaf583459455a2df02e558473039a727ea` |
| Rollback only | `f641dbb8a60263f2ec09642773a4ec96b5a048ce` | `51521873c3a2522b949287c22cb4e220ef23fc5f` |

Use the same Linux CPU and CUDA checks as #477. The stable prefill patch ID stays `fb44ee7a44c7bfa0689bfa2494f0979172e78026`. Context changes move the checkpoint patch ID to `76eeb6b3a55d893a6021108e5c37e76f615ecf2a`. With `git diff -U0 <main> <archive> -- src include | git patch-id --stable` the production patch IDs remain `c1855d9e5676c1dd53efd807c23ca26630035da3` for prefill and `1c4bc3d1b198ced99b5f67c99aa859b7e00d1831` for history. To compare the actual code, also compare the ordered added and removed lines, omitting the diff headers. Run `python3 scripts/test_check_serve_identity.py` inside the #478 Linux checkout for the mock server checks. The new upstream fixture `elastic_vmm_invariants` is part of the CPU suite.

Use the native Windows CUDA 13.5 Release build for each #478 pin. Build `seppia` and the following six CTest targets. Add `test_nn_moe_prefill` on the prefill checkout. The selected tests neither start an HTTP server on Windows nor require inbound firewall access. All HTTP tests in the new #478 comparison ran on Linux.

~~~powershell
cmake --build build/sm89 --parallel 2 --target seppia test_elastic_vmm_invariants test_engine_loop test_models_kv_pool test_engine_options test_gpu_memory_plan test_models_qwen4
ctest --test-dir build/sm89 -R '^(elastic_vmm_invariants|engine_loop|engine_options|models_kv_pool|gpu_memory_plan|models_qwen4)$' --output-on-failure --no-tests=error
~~~

For the SM89 Linux builds, enable `SEPPIA_BUILD_TESTS` and select the same three GPU targets as on #470. In the #478 runs, the CLI was built and scanned for spills first. Reconfiguring for the GPU tests in that build directory left the CLI digest unchanged. We used a separate build directory for SM80.

## Public performance comparison

Use one idle GPU. The placement budget influences weight placement on the modified 32 GiB RTX 4080. Pools may use additional free memory. This experiment cannot establish whether the configuration fits a physical 8 GiB board.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:SEPPIA_PLE_PREFAULT = '0'
$common = @('--embed-host','--no-vision','--kv-host-budget','off','--kv-disk','off',
            '--drafter','none','--ple-io','mmap','--quant','dense=bf16,kv=fp8',
            '--no-qcache','--max-batch','1','--spill-mode','gpu')
$bench = @('--vram-budget','8192mb','--suite','long','--bench-dir',$data,
           '--tokens','48','--temperature','0')
$short = @('--ctx','8192','--prefill-chunk','2048','--lengths','8K','--runs','3')
$long = @('--ctx','32768','--prefill-chunk','4096','--lengths','32K','--runs','2')
& $main bench $model @common @bench @short --json main8.json *> main8.log
& $ckpt bench $model @common @bench @short --checkpoint-slots 4 --json ckpt8.json *> ckpt8.log
& $main bench $model @common @bench @long --json main32.json *> main32.log
& $prefill bench $model @common @bench @long --json prefill32.json *> prefill32.log
~~~

The command order below applies to the #428 study. From #431 through 0.8.2, use the same two 8K blocks and **PM, MP, MP, PM** for the four 32K blocks at 8,192 MiB. Only #428 and #431 included the higher 14,848 MiB timing placement.

For #470 the 8K placement was `27648mb` in main/checkpoint, checkpoint/main order. The completed 32K comparison used `5120mb` in prefill/main, main/prefill order. In the PowerShell example, replace the value following `--vram-budget` before each series. Both settings retain the requested chunk size. The 6,144 MiB attempts stopped before a complete measurement.

For #478, first run the two [logit checks](#logits-and-serving) at `27648mb`. Start with the three code reviews and then the 16 public prompts. For each suite, record on main, then compare main, prefill and checkpoints in that order. Set `--checkpoint-slots 4` only on the checkpoint executable. Continue with these independent processes on the RTX 4080.

| Series | Placement | Process order | Samples after warm-up |
|---|---:|---|---|
| 8K public timing | 27,648 MiB | Main then checkpoints, then checkpoints then main | Three request pairs per process |
| 16K context, three review prompts, single-row logits | 8,192 MiB | Main, main, prefill, checkpoints | Eight decode steps per prompt, no timings |
| 32K public timing | 8,192 MiB | PM, MP, MP, PM | Two request pairs per process |

Here M denotes main and P denotes prefill. The single-row recording keeps the 2,048-token chunk. For the timing series, use the `$short` and `$long` arguments above. We watched Windows commit and competing builds during every run. When a process was interrupted we kept the attempt count, discarded its partial timing data and repeated that same position in the sequence.

Each command starts a fresh process. Use unique output paths in subsequent blocks. At 8K run main then checkpoints, then reverse the order. At 32K on #428 use MP, PM, PM, MP, MP, where M is main and P is the prefill experiment. Use the per-request `[seppia:perf]` lines after the two built-in warm-ups. The benchmark’s 8K and 32K labels describe windows. Neither label is a cached prompt length. At 14,848 MiB on #428, change just the placement value in `$bench` and run the 32K comparison in MP, PM, PM, MP order. Start from an idle machine for every process and retain the raw logs even for slow outliers.

The upper offload target leaves a nominal 1,536 MiB for pools and other allocations on a 16 GiB card. On our 32 GiB board the 16,384 MiB **weight placement** trial reached the Windows commit safeguard before producing reference logits in three attempts. We excluded those attempts and used the same smaller placement on both sides. The 16,384-token validation context is unchanged.

### Reading the GPU samples

For the 8,192 MiB placement and 32K window, collect a separate `nvidia-smi` CSV for each process. Start it immediately before the engine and stop it after the process exits. For example, name the first prefill log `b-8192-4096-32K-1-prefill.csv`. Substitute the block number and `main` or `prefill` on other runs. The [reader](../../../../scripts/seppia_gpu_samples.py) uses the names and ordering from each benchmark CSV. It removes calendar times and aligns each process to its own first sample.

~~~powershell
nvidia-smi -i 0 --query-gpu=timestamp,memory.used,temperature.gpu,power.draw,clocks.sm,utilization.gpu,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits -lms 200
# Example export for one base using its matching benchmark CSV in $tables
python scripts/seppia_gpu_samples.py --root $tables --export "457=$rawLogs" > "$tables/rtx4080-8192-activity.csv"
python scripts/seppia_gpu_samples.py --root $tables
~~~

The reader checks peak GPU memory and temperature, the number of samples with at least 85% GPU activity and power over 80 W, and the median SM frequency and power in that subset. The separate diagnostic for slow blocks considers samples with device memory at least 97% of that process’s observed peak. It counts how often GPU utilization was at most 10%. It repeats the count at 95% and 100% of peak memory. These thresholds were chosen after looking at the runs to reduce the contribution from setup and teardown. They do not affect timing or inclusion in the comparison. GPU telemetry is device-wide, sampled and unsynchronized with individual requests. A count of low-activity samples cannot be converted directly into a duration spent waiting on the CPU, PCIe or disk.

### Placement and runtime counts

Compare the placement JSON with the engine startup lines for the same 8K benchmark. The [placement estimate](https://github.com/sfumato-ai/seppia/blob/94b43c111577b9deec82a5f330e56fcc105b7a5b/src/gpu/memory_plan.cpp#L1363) reports one state when the model supports checkpoints. The [runtime pool](https://github.com/harryzhou2000/seppia/blob/8d8cba9b5c0b45075faf4116312e1687996678ec/src/engine/live.cpp#L363-L380) applies the requested limit and logs the fitted count. Use the latter to interpret reuse.

~~~powershell
$placement = @('--vram-budget','8192mb','--ctx','8192','--prefill-chunk','2048','--json')
& $main plan $model @common @placement
& $ckpt plan $model @common @placement --checkpoint-slots 4
Select-String -Path main8.log,ckpt8.log -Pattern 'engine: batch pool slots='
~~~

For each recorded pair, divide the first prompt’s token count by its prefill seconds and sum the two `total` times. Report medians of those quantities and the two TTFTs separately. Decode uses the mean of the benchmark’s process-level follow-up rates, with equal run counts per process. Engine peak allocation and the sampled whole-device peak are separate measurements. Keep the first pair in the primary comparison. The summary also reports sensitivity to excluding the first 32K block on both builds.

## Logits and serving

Use both prompt files. Use the same three executables as in the timing runs. The 16 public defaults come from upstream `scripts/check_serve_identity.py`. The three review prompts come from the pinned `scripts/profile_mem.py`. These are teacher-forced shape tests. They do not exercise scheduler restores or score the instructional quality of a response.

~~~powershell
python scripts/seppia_validation_prompts.py $upstream public.json --identity
python scripts/seppia_validation_prompts.py $upstream review.json
$val = @('--ctx','16384','--prefill-chunk','2048','--vram-budget','27648mb')
foreach ($suite in 'public','review') {
    & $main validate $model @common @val --prompts "$suite.json" --decode-steps 8 --record-logits "$suite.bin"
    & $main validate $model @common @val --compare-logits "$suite.bin" --json "$suite-main.json"
    & $ckpt validate $model @common @val --checkpoint-slots 4 --compare-logits "$suite.bin" --json "$suite-ckpt.json"
    & $prefill validate $model @common @val --compare-logits "$suite.bin" --json "$suite-prefill.json"
}
~~~

Retain failing JSON and exit codes. The stock shape gate requires at least 99% top-1 agreement, mean KL at most 0.02 and maximum KL at most 0.15. For the offloaded sequential comparison use the same review prompts, chunk and context with `--vram-budget 8192mb`. Record fresh logits on main twice and once on each candidate. Compare the second main and each candidate with the first main using `python scripts/seppia_record_parity.py REFERENCE.bin CANDIDATE.bin`. Loading the same one-slot placement for the wider validator can exceed the expert remap capacity. We leave that safety check intact.

To locate R20 mistakes, apply [the diagnostic patch](../../../../scripts/seppia_validate_scratch_428.patch) to a separate copy of each revision using `git apply` and rebuild. Compare the review recording twice, reversing the order on pass two. The patch logs reference and candidate margins at every mismatch. It also reports the initial scratch estimate. Use `--spill-mode auto` in place of `gpu`, `--ctx 32768 --prefill-chunk 4096 --suite smoke --runs 1 --tokens 8 --temperature 0` and placement budgets of 6,144 and 8,192 MiB for the scratch check. Look for any chunk clamp. Keep diagnostic builds out of all timings.

Repeat both suites with `--vram-budget 14848mb` and `--vram-budget 8192mb`. Record a new main reference at each placement. At 8,192 MiB use the first M1 review recording for the corresponding wide comparison. Retain any remap guard. A run stopped by this guard has no top-1 score.

### Live identity gate

Run the upstream `scripts/check_serve_identity.py` suite on loopback, using each of the three unmodified binaries. Use the same serving flags as above with `--ctx 8192 --prefill-chunk 2048 --vram-budget 8192mb --max-batch 4 --host 127.0.0.1 --port 61891 --no-banner --stats-history 0`. Replace the earlier `--max-batch 1`. Use `--checkpoint-slots 4` only for the checkpoint arm. Assign a fresh random credential to both `SEPPIA_API_KEY` and `SEPPIA_ADMIN_API_KEY` for each test process. Do not use a production credential.

The following Python calls mirror the harness without passing a credential in a command line. Run the client with the same temporary environment as its server, from an empty private working directory. Set `SOURCE` to the absolute source root and `ARM` to `main`, `prefill` or `checkpoints`. Stop each server after the check. The main reference contains generated text. Keep it local.

~~~python
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(os.environ["SOURCE"]) / "scripts"))
from check_serve_identity import run_identity_suite, _http_json

url = "http://127.0.0.1:61891"
key, arm = os.environ["SEPPIA_API_KEY"], os.environ["ARM"]
models, _ = _http_json(url + "/v1/models", None, key, 5)
path = Path("main-identity.json")
baseline = None if arm == "main" else json.loads(path.read_bytes())
report = run_identity_suite(
    url, model=models["data"][0]["id"], api_key=key, concurrency=4,
    run_long_prompt=True, compare_ref=baseline,
)
if arm == "main":
    path.write_text(json.dumps(report))
print(report["checks"])
for group in ["solo", "batch"]:
    if baseline:
        print(group, sum(r["text"] == baseline[group][k]["text"]
                         for k, r in report[group].items()), len(report[group]))
~~~

An unsuccessful `batch` result compares batched text against the same server's solo output. `compare_ref` and the per-group counts compare separate builds. Record these independently.

### Same-wave comparison with the #446 client

Repeat the preceding test with the same #442 binaries and a fresh main reference, setting `SOURCE` to the #446 checkout for **all three clients**. Check that [`scripts/check_serve_identity.py`](https://github.com/sfumato-ai/seppia/blob/94b43c111577b9deec82a5f330e56fcc105b7a5b/scripts/check_serve_identity.py) has SHA-256 `bb4aa1001af9cd1872a91d8847d7107204787294fe1701e484ee6d61a8e3e333`. Keep the default `strict_batch_exact=False` and `max_logprob_gap=0.15`. Compute the strict count on the same four responses as follows.

~~~python
strict = {
    slot: all(report["solo"][slot][k] == response[k] for k in ("text", "finish_reason"))
    for slot, response in report["batch"].items()
}
print("Exact", sum(strict.values()), "of", len(strict))
print("Accepted margins", [r["gap_nats"] for r in report["near_tie_details"]])
print("Batch", report["checks"]["batch"], "overall", report["passed"])
~~~

Even a near tie at a single token can change the rest of the completion. This gate tests the first differing decision under the solo distribution. Do not interpret it as byte identity or a measure of correctness. Run `--strict-batch-exact` to require exact responses on a new wave. The same-wave calculation avoids the between-wave variability measured on #431.

### Repeating the concurrent wave on #431

Use six blocks with one new server for each build per block. The first is the original identity run. Use the following build orders, with M for main, P for prefill and C for checkpoints.

~~~text
MPC  CPM  PCM  MCP  CMP  PMC
~~~

Save the first main report separately and keep it as the solo and long-prompt reference for both forks. The upstream [reference comparison](https://github.com/sfumato-ai/seppia/blob/1ae7597219f459bd95e2ba18705456f90a54471e/scripts/check_serve_identity.py#L421-L440) does not compare concurrent outputs between builds. Compare `batch` separately for each prompt key, pairing each candidate with main from the same block.

The published `identity_repeats` table uses a four-letter pattern. Sort the four prompt keys. Assign `A` to the first main solo text for each key, then `B`, `C` and so on to previously unseen exact texts **within that column**. Traverse blocks in the order above, comparing solo first and the concurrent wave second. This records the equality of outputs without publishing generated text. Count matches column by column. A pattern repeated across launches means all four answers agree for their corresponding prompts.

## Branching, cancellation and isolation

The [public code replay](../../../../scripts/seppia_branch_trace.py) uses a pinned revision of `src/engine/kv_pool.cpp` and short authored review turns. It reads the same Git objects on every checkout, including a fork checkout. Install `tokenizers` and provide the Qwen4 `models/tokenizer-compat/tokenizer.json` from the download script. Its SHA-256 is checked. The nine requests include an SSE disconnect at event seven, a retry, sibling branches, a redirect, a return to B and the same prompt in a second tenant. Use a separate loopback server for each command. The harness starts and stops it automatically with a random credential.

~~~powershell
$client = @('--model',$model,'--device','0','--budget-mib','8192','--spill-mode','gpu',
            '--prefill-chunk','2048','--bf16-dense','--trace-stdin')
python scripts/seppia_branch_trace.py $upstream | python scripts/semantic_live.py @client --binary $ckpt --compare-with $main --max-batch 2 --branch-controls
python scripts/seppia_branch_trace.py $upstream | python scripts/semantic_live.py @client --binary $ckpt --compare-with $main --max-batch 2 --branch-controls --slots 4
python scripts/seppia_branch_trace.py $upstream | python scripts/semantic_live.py @client --binary $ckpt --compare-with $main --max-batch 1 --slots 4
~~~

The generator checks the SHA-256 of the compact JSON before writing to stdout, excluding the final newline. It must match `public_branches.trace_sha256` in both published checks files. This catches changes in the tokenizer or conversation format before they alter a comparison.

`--compare-with` runs the reference and candidate separately on identical tokens. It compares the actual text in memory, including fresh-session controls, then discards the text. The reference uses its own automatic checkpoint setting.

On Windows `--min-commit-mib 32300` can wait for headroom before each launch, even between reference and candidate. The option is off by default. In the later paired tests we used 30,000 MiB between the reference and candidate launches. Our outer driver sampled Windows commit and physical memory and stopped its own process tree if free commit fell below 1,800 MiB or available RAM below 720 MiB. After the #431 paired runs, we raised these thresholds to 2,400 and 1,024 MiB for subsequent native checks. An allocation between samples can take free memory below either threshold. Retried jobs started from scratch. The #431 higher-placement series stopped after two complete blocks. Waiting, process launch and termination are outside the reported TTFTs.

To verify restores, apply [the snapshot patch](../../../../scripts/semantic_verify_428.patch) to a clean checkpoint checkout and rebuild. Set `$verify` to the resulting binary. Repeat the one-slot and two-slot commands without `--compare-with` and with `--binary $verify --audit --slots 4`, specifying each option only once. For the packed two-request test also apply [the packed-call counter](../../../../scripts/semantic_packed_307.patch) to that diagnostic tree and rebuild as `$packed`.

~~~powershell
python scripts/semantic_live.py --binary $packed --model $model --device 0 --budget-mib 8192 --spill-mode gpu --max-batch 2 --slots 4 --prefill-chunk 512 --audit --packed-smoke
~~~

The separate timing trace uses a real private coding conversation. Only counters, comparisons and timings are published. To run your own, replace the input pipe and `--trace-stdin` with `--session SESSION.jsonl --tokenizer TOKENIZER.json`. Use `--timed-replays 2`, one active slot, the same main/checkpoint order as at 8K and four checkpoint slots on the candidate. Timing sums cover the eight completed requests. The interrupted request changes history but contributes no recorded duration.

For controls use `--branch-controls` with two active slots, both automatic sizing and an explicit four slots. Repeat automatic sizing at a 512-token chunk with the default dense format by dropping `--bf16-dense`. At that chunk also run an explicit zero-slot control. Use the diagnostic build without `--branch-controls` for one-slot FP8 at chunk 512 and for all four SealKV formats at batch two, BF16 dense and chunk 2048. Use `--kv seal4`, `seal42`, `seal3` or `seal2`. Client and server times vary. For the private paired comparisons, use `--compare-with $main` on the candidate. At FP8 and 2,048-token chunks, run one active slot with auto and four states, then two active slots with four states. At 512 tokens, omit `--bf16-dense` and run one slot with zero states and two slots with auto. Use `--branch-controls` on these FP8 runs. For SealKV, use two active slots with four states, a 2,048-token chunk and BF16 dense, omitting `--branch-controls`.

### Public timing run

Use the same public code replay and run two timed replays per process without `--branch-controls` or `--compare-with`. Each process sends one untimed warm-up to a separate tenant. Run main, fork auto, fork two, fork four, then reverse the order. Each call below emits one JSON document. Give each its own output filename.

~~~powershell
$timing = @('--model',$model,'--device','0','--budget-mib','8192','--spill-mode','gpu',
            '--max-batch','1','--timed-replays','2','--trace-stdin')
python scripts/seppia_branch_trace.py $upstream | python scripts/semantic_live.py @timing --binary $main
python scripts/seppia_branch_trace.py $upstream | python scripts/semantic_live.py @timing --binary $ckpt
python scripts/seppia_branch_trace.py $upstream | python scripts/semantic_live.py @timing --binary $ckpt --slots 2
python scripts/seppia_branch_trace.py $upstream | python scripts/semantic_live.py @timing --binary $ckpt --slots 4
~~~

The seven-event disconnect has no TTFT sample. For each replay sum the eight completed waits and, separately, the six intermediate waits. Take the median of each sum across four replays. The public trace has 37,993 input tokens across the eight completed requests.

### Separate recurrent snapshots from KV sharing

On the checkpoint build, use `--max-batch 2 --slots 0 --branch-controls`, first with `--cache-isolation tenant` and then `--cache-isolation off`. Repeat at a 512-token chunk with default dense precision and a 2,048-token chunk with `--bf16-dense`. The latter pair changes two settings, so compare sharing modes **within** each pair. The live CLI applies each setting to a fresh server. The zero-slot test can still substitute existing KV pages during prefill when tenant sharing is enabled. The isolation-off run prevents that substitution as well as prefix admission. Look at `return_B_controls` and `independent_B_controls` separately from the full trajectory.

To count page substitutions, apply [the split and page diagnostic](../../../../scripts/seppia_boundary_428.patch) to a clean **checkpoint** build as well. Set `$pageProbe` to this executable. Use `--replay-boundary 0` to enable logging while leaving the scheduler free to pick boundaries. The example runs against public code. The reported 512-token page counts used the private input in place of the first command in the pipe.

~~~powershell
foreach ($mode in 'tenant','off') {
    python scripts/seppia_branch_trace.py $upstream |
        python scripts/semantic_live.py --model $model --binary $pageProbe --trace-stdin `
            --device 0 --budget-mib 8192 --spill-mode gpu --kv fp8 --max-batch 2 `
            --prefill-chunk 512 --slots 0 --branch-controls --cache-isolation $mode `
            --replay-boundary 0
}
~~~

Each `prefill_splits` row records the chunk range, admission hits and pages deduplicated during sealing. Sum `deduplicated_pages` over the rows to count page substitutions across requests with B's length. That total counts events. A physical page may be shared more than once.

### Change the split without reading the cache

Apply [the split diagnostic](../../../../scripts/seppia_boundary_428.patch) to a fresh **upstream** checkout and rebuild the CLI. Set `$splitProbe` to that executable. This is a test-only hook for raw token prompts. It supplies an explicit split through the existing scheduler and logs processed token boundaries. Both sides use that same diagnostic binary. The reference runs with normal scheduling and the second run requests a split at the original branch's 4,064-token prefix. All other serving flags match.

~~~powershell
python scripts/seppia_branch_trace.py $upstream |
    python scripts/semantic_live.py @client --max-batch 2 --branch-controls `
        --binary $splitProbe --compare-with $splitProbe --replay-boundary 4064
~~~

Check `prefill_splits` for the original and modified cold requests with `reused=0`. Compare the isolated completion with both warmed B returns in `return_B_controls`. Check `same_as_reference` for changes in each warm or cold response. The private comparison used a boundary of 3,200 instead. The hook selects the length of B, so other requests with the same length must also be B. This is true of these two traces. Do not use this diagnostic for timing or as a serving policy.

## CPU controls and injected failures

The [CPU fixture](cpu-428.json) uses synthetic token IDs. Use Linux Ninja build directories with `CMAKE_EXPORT_COMPILE_COMMANDS=ON` and tests enabled. The fixture compiles against the actual `test_engine_loop` link commands. It checks auto against main, including the solo state added in #417, explicit zero at both batch sizes, four positive budgets and the tenant boundary.

~~~bash
export CUDA_VISIBLE_DEVICES=''
python3 scripts/semantic_replay.py --fixture --after-428 \
  --stock "$MAIN_BUILD" --feature "$CHECKPOINT_BUILD" > recovered.json
diff -u docs/benchmarks/coding/semantic-checkpoints/cpu-428.json recovered.json
~~~

Use a disposable main checkout for [the test-only patch](../../../../scripts/seppia_seal_failure_428.patch). The added test forces an exception while copying a sealed tail. A partial checkpoint must never remain discoverable. Run the same test on the [rollback-only commit](https://github.com/harryzhou2000/seppia/commit/e3c12282fecaedf7c5a7643748bded870f76a121) and on the checkpoint branch. Both already include the test.

~~~bash
patch="$PWD/scripts/seppia_seal_failure_428.patch"
git -C "$MAIN_TEST" apply "$patch"
for src in "$MAIN_TEST" "$FIX_ONLY" "$CHECKPOINT_SRC"; do
    cmake -S "$src" -B "$src/build/proof" -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=86-real
    cmake --build "$src/build/proof" --target test_engine_loop
    ctest --test-dir "$src/build/proof" -R '^engine_loop$' --output-on-failure --repeat until-fail:30
done
~~~

The patched main run should stop at the failed checkpoint count assertion. The other two should finish all 30 repetitions.

For #431 the test-only patch still applies to stock. To reconstruct the standalone rollback on this base, run `git merge-tree --write-tree 1ae7597219f459bd95e2ba18705456f90a54471e e3c12282fecaedf7c5a7643748bded870f76a121` from the checkpoint fork. The merged tree is `c1cf7ace99d3dfc9040853ab20ade6591833972d`. Export it into an empty directory with `git archive`. For the #431 regression and CPU replay we used the CPU-only Ninja configuration below, including `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` for the replay. The #428 regression used the CUDA-enabled SM86 configuration with GPUs hidden.

## Local build and test gates

Run from each Seppia checkout. The following tests reproduce the coverage locally. The upstream workflows trigger on pull requests and pushes to `main`, so a push to an archival branch has no equivalent upstream CI run.

~~~bash
export CUDA_VISIBLE_DEVICES='' CMAKE_GENERATOR=Ninja
export CC=gcc-13 CXX=g++-13
cmake --preset cpu-tests -DSEPPIA_WARNINGS_AS_ERRORS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --workflow --preset cpu-tests
python3 scripts/premerge_gate.py --step ctest-cpu --build build-cpu
python3 scripts/premerge_gate.py --mode cpu --build build-cpu
~~~

For the #428 Linux premerge gate we specified the CUDA-enabled build directory with the CPU targets built. For #431 we used `build-cpu`. The two configurations register different numbers of tests. For each fork also use separate sanitizer builds on Linux.

~~~bash
export LSAN_OPTIONS="suppressions=$PWD/scripts/lsan.supp"
CC=clang-18 CXX=clang++-18 cmake --preset cpu-asan -B build/cpu-asan-ci -DSEPPIA_WARNINGS_AS_ERRORS=ON
cmake --build build/cpu-asan-ci --parallel 6
python3 scripts/premerge_gate.py --step ctest-cpu --build build/cpu-asan-ci
cmake --preset cpu-tsan -B build/cpu-tsan-ci -DSEPPIA_WARNINGS_AS_ERRORS=ON
cmake --build build/cpu-tsan-ci --parallel 6
setarch x86_64 -R python3 scripts/premerge_gate.py --step ctest-cpu --build build/cpu-tsan-ci
setarch x86_64 -R python3 scripts/premerge_gate.py --step ctest-mt --build build/cpu-tsan-ci --repeat 5
~~~

The Linux host used Ubuntu 24.04.5, CMake 3.28.3, GCC 13.4 for CPU workflows, Clang 18.1.3 for ASan and GCC 13.3 as CUDA host compiler. The `setarch` calls apply to these test processes only. Use the locally supported TSan launch method if address layout restrictions differ.

For Linux NVCC 13.4.92, point `CUDA_HOME` at the toolkit. For the additional #431, #439, #442, #446 and 0.8.2 NVCC 12.8.93 checks, repeat with the 12.8 toolkit and only architecture 89, using a new build directory. These compile checks require no GPU.

~~~bash
export CUDAHOSTCXX=g++-13 CC=gcc-13 CXX=g++-13
export PATH="$CUDA_HOME/bin:$PATH" CUDACXX="$CUDA_HOME/bin/nvcc"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"
for arch in 86 89 120; do
    b=build/cu13-4-sm$arch
    cmake -S . -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT="$CUDA_HOME" \
        -DCMAKE_CUDA_ARCHITECTURES="$arch" -DSEPPIA_WARNINGS_AS_ERRORS=ON \
        -DSEPPIA_BUILD_TESTS=OFF -DSEPPIA_BUILD_CLI=ON
    cmake --build "$b" --target seppia --parallel 8
    python3 scripts/check_spills.py "$b" --strict-hot --jobs 2 --json "$b/spills.json"
done
~~~

For Windows CPU checks use the x64 Visual Studio 2022 Developer shell with `CC=cl`, `CXX=cl`, `CMAKE_GENERATOR=Ninja`, run the CPU configure and workflow above, then the `ctest-cpu` step. Use a clean x64 developer shell for the CUDA 12.8 build, set `CUDA_PATH` and `CUDACXX` to the selected toolkit root and NVCC executable, and put its `bin` first on `PATH`. Use the Linux CLI build flags with `-DCMAKE_CUDA_ARCHITECTURES=89` and a separate directory. Keep the 13.5 test-enabled build separate.

For the native L0 checks, build the executable targets listed under `ctest --test-dir build/sm89 -N -L l0`. For builds through #446, run `ctest --test-dir build/sm89 -L l0 --output-on-failure --no-tests=error -j 1`.

For 0.8.2, build `test_nn_ctx` and `test_nn_ctx_exactness_invariants` as well. On this shared Windows desktop we used the upstream `--fast` mode of `vmm_elastic_roundtrip` separately. The unrestricted test deliberately requests more than the physical VRAM. The fast run omits the out-of-memory injections. The remaining L0 cases still use their ordinary CTest arguments.

~~~powershell
$env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE = 'named-pipes'
ctest --test-dir build/sm89 -R '^nn_ctx(_exactness_invariants)?$' --output-on-failure --no-tests=error
& ./build/sm89/test_vmm_elastic_roundtrip.exe --fast
ctest --test-dir build/sm89 -L l0 -E '^vmm_elastic_roundtrip$' --output-on-failure --no-tests=error -j 1
~~~

For binary comparison, run `cuobjdump --extract-elf all PATH_TO_CLI` in a separate empty directory for each executable. Compare sorted SHA-256 digests of all `*.cubin` files, preserving duplicates. This checks device code. Host launch order, memory ownership and synchronization can still differ.

On Windows set the [Compute Sanitizer transport](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html#environment-variables) to named pipes in the PowerShell session that runs each sanitizer command. This keeps the instrumented programs from opening a TCP listener for the sanitizer. It requires no inbound firewall rules. We stopped the first broad #431 scan after 20 tests when Windows prompted for network access. We checked the replacement transport on a real `nn_moe_prefill --fast` memcheck before continuing. The profiler and target showed no TCP listeners in that check, and no new firewall events appeared.

For the #431, #439, #442, #446 and 0.8.2 prefill builds, use these additional checks from the Seppia checkout. The focused run covers the unchanged cache, spill ring and expert kernels. The separate `nn_moe_prefill` invocation below checks the new path with all three tools.

~~~powershell
$env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE = 'named-pipes'
python scripts/check_cuda_sanitizers.py --build build/sm89 --timeout 360 --tools memcheck
python scripts/check_cuda_sanitizers.py --build build/sm89 --timeout 360 `
    --tools 'synccheck,racecheck' --filter '^kernels_moe_(cache|spill_ring|experts)$'
~~~

Record failures and skips separately from the CPU counts. A native executable containing the same CUDA images can still call them in different orders.

### Isolating the Windows DMA failures

Use a separate copy of stock `a22411c` for this diagnostic. Keep all release and timing binaries unchanged. Both failing tests call [`DmaBatch::copy_async`](https://github.com/sfumato-ai/seppia/blob/a22411c035c3abda21e8bdedc2f34fa5d4a08ffb/src/core/dma_batch.cpp#L24-L88). We built three variants from the same source, each with a single choice in `src/core/dma_batch.cpp`. Changes are relative to stock and do not accumulate.

| Variant | Change |
|---|---|
| `stock` | Leave the code unchanged |
| `default` | Replace `cudaMemcpyFlagPreferOverlapWithCompute` with `cudaMemcpyFlagDefault` |
| `individual` | In the early per-operation fallback condition replace `\|\| batch_disabled_)` with `\|\| batch_disabled_ \|\| !force_fail_)` |

The third variant routes normal copies through the existing `cudaMemcpyAsync` loop. The test that deliberately forces a batch failure still exercises the original fallback and telemetry. Run each executable in a fresh process three times without `--fast`. The two tests exercise small buffers and a synthetic expert tier. They do not load a 35B model.

~~~powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:NVCC_APPEND_FLAGS = '-Xptxas=-v'
cmake -S . -B build/sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/sm89 -j 2 --target test_core_dma_batch test_models_expert_tier
foreach ($test in 'test_core_dma_batch','test_models_expert_tier') {
    foreach ($trial in 1..3) {
        & "./build/sm89/$test.exe"
        "$test run $trial returned $LASTEXITCODE"
    }
}
~~~

### Isolating the overlap test

Use a disposable checkout of `416176a`. Record the absolute path to [the test-only patch](../../../../scripts/seppia_overlap_order_448.patch) before entering the checkout. Use the GCC 13.4 ThreadSanitizer environment from above. For each variant, build `test_engine_loop` with `cmake --preset cpu-tsan -B build/cpu-tsan-ci -DSEPPIA_WARNINGS_AS_ERRORS=ON` and `cmake --build build/cpu-tsan-ci --target test_engine_loop`.

Start with stock main, the checkpoint fork and a third copy of main. In the third copy only, insert `runtime.allow_solo_logits_override = false;` immediately before `runtime.poison_tag = 44;` in `tests/cpu/engine_loop.cpp`. Run 100 independent launches on each, counting failures explicitly. The failure rate varies with scheduling.

~~~bash
cd build/cpu-tsan-ci
export TSAN_OPTIONS=halt_on_error=1:second_deadlock_stack=1
for i in $(seq 1 100); do
  rc=0
  setarch x86_64 -R ./test_engine_loop >"trial-$i.log" 2>&1 || rc=$?
  printf '%s %s\n' "$i" "$rc"
done
~~~

Next apply the patch with `git apply` to a clean copy of stock main and rebuild. The patch delays the first three submissions by 20 ms, logs the fourth request entering the solo path and prints the exception flag after joining the threads. Run this from the new build directory.

~~~bash
for i in $(seq 1 10); do
  for mode in auto disabled; do
    unset TEST_DISABLE_SOLO_LOGITS
    if [ "$mode" = disabled ]; then export TEST_DISABLE_SOLO_LOGITS=1; fi
    rc=0
    setarch x86_64 -R ./test_engine_loop >"order-$mode-$i.log" 2>&1 || rc=$?
    printf '%s %s %s\n' "$i" "$mode" "$rc"
  done
done
unset TEST_DISABLE_SOLO_LOGITS
~~~

The [recorded diagnostic](rtx4080-448-checks.json) is under `builds.linux.checkpoints.overlap_fixture`. The probe leaves the original assertions in place. Do not apply it to any timing build.

### Diagnosing the B14 profiler self-test

B14 checks whether the Linux sampler catches 12,000 individual one-byte writes by a short-lived child. A full process scan can exceed the sampling interval and miss the child. This self-test runs as part of the CPU gate, before its CTest steps. The gate and the repeated full-model GPU memory test have different inputs and acceptance criteria.

To run the CPU and multithreaded suites independently after a profiler failure, use the unmodified release build from above.

~~~bash
python3 scripts/premerge_gate.py --step ctest-cpu --build build-cpu
python3 scripts/premerge_gate.py --step ctest-mt --build build-cpu --repeat 5
~~~

Run this optional diagnostic from a #442 source checkout on Linux. Both commands exercise the same B14 fixture and profiler. The second uses a short-lived private PID namespace if the host allows unprivileged user namespaces. It changes the number of processes visible under `/proc`. Only use the namespace for this B14 diagnostic. Some other self-tests require the host's systemd scopes.

~~~bash
probe=$(mktemp)
cat > "$probe" <<'PY'
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

import profile_mem as p
import test_profile_mem as t

with tempfile.TemporaryDirectory(dir=t.pick_disk_tmp()) as root:
    case = next(c for c in t.build_host_cases(Path(root)) if c.cid == "B14")
    ms, writes = [], []
    for _ in range(10):
        start = time.perf_counter()
        p.discover_tree(os.getpid(), {}, None)
        ms.append((time.perf_counter() - start) * 1000)
        rc, data, _ = t.run_prof(case.flags, case.code, Path(root))
        assert rc in {0, 1} and data["runs"][0]["exit_code"] == 0
        writes.append(data["runs"][0]["syscw"])
        assert (rc == 1) == (writes[-1] > 3000)
    print(json.dumps({"pids": sum(s.isdigit() for s in os.listdir("/proc")),
                      "scan_ms": round(statistics.median(ms), 3), "writes": writes}))
PY
PYTHONPATH="$PWD/scripts" python3 "$probe"
PYTHONPATH="$PWD/scripts" unshare --user --map-current-user --pid --fork --mount-proc python3 "$probe"
rm -- "$probe"
~~~

The 15 ms poll interval is a requested sleep time. A scan itself can take longer. The output reports the median of ten `discover_tree` calls, the visible PID count and all ten `syscw` measurements. A recorded count of zero means the profiler did not see the writes. The full premerge result remains a failure whenever the self-test misses them.

### Checking both I/O fixtures on 0.8.2

Run this second diagnostic from the 0.8.2 main checkout. It preserves each fixture’s original pass condition and removes the fixture file after each trial. B11 must exceed **both** the volume and write-call limits. The output tuples record detection, observed write calls and MiB written. The [recorded samples](rtx4080-451-checks.json) are under `builds.io_fixture_diagnostics`.

~~~bash
probe=$(mktemp)
cat > "$probe" <<'PY'
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

import profile_mem as p
import test_profile_mem as t

with tempfile.TemporaryDirectory(dir=t.pick_disk_tmp()) as root:
    cases = {c.cid: c for c in t.build_host_cases(Path(root)) if c.cid in ("B11", "B14")}
    assert set(cases) == {"B11", "B14"}
    ms, results = [], {cid: [] for cid in cases}
    for _ in range(10):
        start = time.perf_counter()
        p.discover_tree(os.getpid(), {}, None)
        ms.append((time.perf_counter() - start) * 1000)
        for cid, case in cases.items():
            rc, data, _ = t.run_prof(case.flags, case.code, Path(root))
            run = data["runs"][0]
            assert rc in {0, 1} and run["exit_code"] == 0
            detected = rc == 1 and all(t.has_fail(data, tag) for tag in case.expect)
            results[cid].append([detected, run["syscw"], run["write_mb"]])
            (Path(root) / f"{cid}.bin").unlink(missing_ok=True)
    print(json.dumps({"pids": sum(s.isdigit() for s in os.listdir("/proc")),
                      "scan_ms": round(statistics.median(ms), 3), **results}))
PY
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/scripts" nice -n 14 python3 "$probe"
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/scripts" nice -n 14 \
  unshare --user --map-current-user --pid --fork --mount-proc python3 "$probe"
rm -- "$probe"
~~~

### Repeating six short profiler cases

We ran the original combined CPU gate twice on all three revisions of #446, 0.8.2 and #448. We kept the first and second outcomes even when the sets of missed cases changed. On #448 we measured the six affected fixtures separately using the stock scripts. The commands below reproduce the two process views without changing cgroup or service settings. Run them from the stock Wave B checkout on Linux with unprivileged user namespaces available. Use an empty temporary directory for the script.

~~~bash
probe=$(mktemp --suffix=.py)
cat >"$probe" <<'PY'
import json
import os
from pathlib import Path
import statistics
import tempfile
import time

import profile_mem as p
import test_profile_mem as t

with tempfile.TemporaryDirectory(dir=t.pick_disk_tmp()) as root:
    cases = {c.cid: c for c in t.build_host_cases(Path(root)) if c.cid in ("B11", "B14", "D24", "D25", "D26", "D27")}
    assert set(cases) == {"B11", "B14", "D24", "D25", "D26", "D27"}
    ms, results = [], {cid: [] for cid in cases}
    for _ in range(10):
        start = time.perf_counter()
        p.discover_tree(os.getpid(), {}, None)
        ms.append((time.perf_counter() - start) * 1000)
        for cid, case in cases.items():
            rc, data, _ = t.run_prof(case.flags, case.code, Path(root))
            run = data["runs"][0]
            assert rc in {0, 1} and run["exit_code"] == 0
            detected = rc == 1 and all(t.has_fail(data, tag) for tag in case.expect)
            counter = "syscw" if cid.startswith("B") else "peak_vmas" if cid == "D27" else "peak_fds"
            results[cid].append([detected, run[counter]])
            (Path(root) / f"{cid}.bin").unlink(missing_ok=True)
    print(json.dumps({"pids": sum(s.isdigit() for s in os.listdir("/proc")),
                      "scan_ms": round(statistics.median(ms), 3), **results}))
PY
sha256sum "$probe"
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
nice -n 14 python3 "$probe"
nice -n 14 unshare --user --map-current-user --pid --fork --mount-proc python3 "$probe"
~~~

The script records a detection flag and a counter per trial. B11 and B14 use write calls. D24–D26 use peak descriptors. D27 uses peak virtual memory areas. The inputs and result checks come from `test_profile_mem.py`. The isolated measurements purposely omit cases that need a user systemd instance or normal orphan handling.

### Adding the thread fixture on #457

The combined CPU gate first runs a profiler self-test. A missed injection stops the gate before CTest. Save its status, then run the CTest steps directly. On #457 we ran one combined gate per build and repeated the short sampling experiment on main with a seventh case. To repeat the experiment, create the `$probe` file above inside a disposable work area, apply the following edit to that probe only and repeat both Python invocations from the #457 main checkout. D28 starts 64 threads and the probe records the peak thread count.

```bash
python3 - "$probe" <<'PY'
from pathlib import Path
import sys

p = Path(sys.argv[1])
s = p.read_text()
assert s.count('"D26", "D27"') == 2 and s.count('else "peak_fds"') == 1
s = s.replace('"D26", "D27"', '"D26", "D27", "D28"')
s = s.replace('else "peak_fds"', 'else "peak_threads" if cid == "D28" else "peak_fds"')
p.write_text(s)
PY
PYTHONPATH="$PWD/scripts" python3 "$probe"
PYTHONPATH="$PWD/scripts" unshare --user --map-current-user --pid --fork --mount-proc python3 "$probe"
```

## Separate A100 quick gate

[Upstream #453](https://github.com/sfumato-ai/seppia/pull/453) added verification guidance after Wave B. Its seven changed files are Markdown. Both archive heads merge cleanly with `2c790f73d80a312dd96139c5c2b4ce55c9f370a8`, and the resulting trees differ from the measured sources only in those seven files. The quick gate script has SHA-256 `1cc39b92205e9beab0c413153081766f6529ede6383797a36f370fe3375916e4` on all three builds.

Use a Linux A100 80 GB PCIe with CUDA 13.4. Build each Wave B revision with `-DCMAKE_CUDA_ARCHITECTURES=80`, `-DSEPPIA_WARNINGS_AS_ERRORS=ON`, `-DSEPPIA_BUILD_CLI=ON` and `-DSEPPIA_BUILD_TESTS=OFF` in Release mode. Run from each corresponding Seppia checkout. Set `MODEL` to the absolute path of the first IQ4_XS shard and `DRAFT` to the directory containing the two [RadixArk DFlash2 files](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8). These are the files downloaded by the benchmark repository’s `dflash2` option.

| File | SHA-256 |
|---|---|
| `model.safetensors` | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| `config.json` | `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f` |

Set `OUT` to one shared output directory, `ARM` to `main`, `prefill` or `checkpoints`, and `EXE` to its absolute binary path. Run main first on an idle GPU. The gate starts a temporary server on loopback and uses the default checkpoint policy on every arm. This tests the engine defaults separately from the four-slot history experiment.

~~~bash
mkdir -p "$OUT"
export MODEL DRAFT CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export NO_PROXY=localhost,127.0.0.1
python3 - "$OUT/weights.json" <<'PY'
import json, os, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "qwen4_iq4xs": os.environ["MODEL"],
    "qwen4_dflash2": os.environ["DRAFT"],
}))
PY
opts=(--bin "$EXE" --manifest "$OUT/weights.json" --tier quick --port 18080)
python3 scripts/release_gate_gpu.py "${opts[@]}" --dry-run
base=(--record-baseline "$OUT/quick-reference.json")
if [ "$ARM" != main ]; then
    base=(--compare-baseline "$OUT/quick-main.json")
fi
python3 scripts/release_gate_gpu.py "${opts[@]}" --tag "$(git rev-parse HEAD)" \
    --out "$OUT/quick-$ARM.json" "${base[@]}"
~~~

The quick tier selects A1, A3, B1, C1 and E1. Run `--cases B2_tight_12g_qwen4` as a separate check using a distinct `extra` prefix for every receipt and reference. Preserve failed receipts. The gate compares speed with a 5% tolerance by default. That differs from the 3% per-category budget for the separate Nsight Systems checks.

### Reproduce the KV reclamation controls

See the [A100 observations](a100-448.md) for the two-turn failure. Use separate worktrees at `416176a706ee3ff415d8b93b4aca75ed336bb930`. Leave one completely stock. Set `BENCH` to this benchmark checkout. From each fresh Seppia worktree, apply exactly one row of the table, then build the CPU tests. The first two modified rows deliberately fail their respective CPU suites.

| Variant | Patches, in order, relative to `$BENCH/scripts/` |
|---|---|
| Stock | None |
| Sibling regression on stock | `seppia_reuse_regression_448.patch` |
| Respect the idle timer on all misses | `seppia_reclaim_448.patch` |
| Match before reclaim, original tests | `seppia_reuse_first_448.patch` |
| Match before reclaim, extended tests | `seppia_reuse_first_448.patch` then `seppia_reuse_regression_448.patch` |

~~~bash
# Example for the last row. Use a different clean worktree for each row.
for name in reuse_first reuse_regression; do
    patch="$BENCH/scripts/seppia_${name}_448.patch"
    git apply --check "$patch" && git apply "$patch" || exit 1
done
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DSEPPIA_BUILD_TESTS=ON -DSEPPIA_ENABLE_CUDA=OFF
cmake --build build-cpu --target test_elastic_vmm_invariants test_engine_loop test_models_kv_pool
mkdir -p "$OUT/$ARM"
for i in $(seq 1 30); do
    build-cpu/test_elastic_vmm_invariants >"$OUT/$ARM/elastic-$i.log" 2>&1 || echo "failed $ARM $i"
done
build-cpu/test_engine_loop
build-cpu/test_models_kv_pool
~~~

The measurements reused stock CUDA objects. We compiled the changed host files with the original Ninja commands, replaced those objects in a copy of the static library, then relinked in separate directories. A normal independent build of each variant is sufficient for reproduction. Run the same quick and B2 GPU gates on the match-first variant using stock as its reference.

Set `UPSTREAM` to the absolute path of the stock Seppia source and `EXE` to each server binary. Keep the manifest above, disable any inherited `SEPPIA_*` overrides and run one server at a time. Each invocation starts a fresh loopback process and issues both requests. The optional pause is between requests within the same process.

~~~bash
python3 "$BENCH/scripts/seppia_reuse_probe.py" --source "$UPSTREAM" \
    --bin "$EXE" --manifest "$OUT/weights.json" --budget 20
~~~

* For each of `--budget 20` and `--budget 12`, test stock, the checkpoint archive with `--checkpoint-slots 4`, the timer variant and match-first. Repeat the 20 GiB match-first case and the timer variant with `--pause-seconds 7` to observe the idle worker.
* For the independent timing pairs, omit the pause and any explicit checkpoint count. Run four blocks. Order stock before match-first in blocks 1 and 4 and reverse the order in blocks 2 and 3. Run 20 GiB first in odd blocks, 12 GiB first in even blocks. The script hashes the text returned by the gate client, which includes reasoning where present.
* For a separate C1 diagnosis, start stock with `serve "$MODEL" --host 127.0.0.1 --port 18080 --drafter dflash2 --drafter-path "$DRAFT" --max-batch 3 --kv-grow on --vram-budget 20gb --ctx 65536`. Run `python3 scripts/check_serve_identity.py --url http://127.0.0.1:18080 --concurrency 3 --long-prompt --strict-perf --json "$OUT/identity.json"` from the stock checkout. Stop that server after the client exits. Keep raw replies private.
* Verify the published counters and compute timing statistics from the benchmark checkout with `python3 scripts/seppia_pr_summary.py --a100-448`.

### Separate the effect of the drafter

The two extra blocks at each budget used the same probe with only the server’s drafter arguments replaced. The gate does not expose a no-draft switch for B1 and B2. To repeat the control on Linux, save this wrapper under `$OUT`. It inherits the process environment and uses `execv` so the client still owns the actual server process.

~~~bash
cat >"$OUT/no-draft.py" <<'PY'
#!/usr/bin/env python3
from pathlib import Path
import os,sys
args=sys.argv[1:]
i=args.index('--drafter')
assert args[i:i+3]==['--drafter','dflash2','--drafter-path']
args[i:i+4]=['--drafter','none']
exe=Path(os.environ['SEPP_TEST_BINARY']).resolve(strict=True)
os.execv(exe,[str(exe),*args])
PY
chmod 700 "$OUT/no-draft.py"
SEPP_TEST_BINARY="$EXE" python3 "$BENCH/scripts/seppia_reuse_probe.py" \
    --source "$UPSTREAM" --bin "$OUT/no-draft.py" \
    --manifest "$OUT/weights.json" --budget 20
~~~

Repeat the first two matched blocks at 20 and 12 GiB in the same order as above. Let the planner pick the number of active slots, resident experts and checkpoints afresh. Only compare stock against match-first inside one drafter setting and placement.

For the SM80 compiler check run `python3 scripts/check_spills.py build/cu13-4-sm80 --strict-hot --jobs 2 --json spills.json` from each matching checkout. Capture the exit code immediately. If logging from a shell, save `rc=$?` before running a command substitution for the time. Compare the reported spill counts as well as the exit codes.

### A100 checks on #457

Use the three [#457 builds](#placement-and-dispatch-changes-through-457) targeting SM80 and run the two stock-gate commands above for each binary. Keep the gate’s checkpoint policy unchanged. For the [additional event probes](a100-457.md#tight-budgets-with-dflash2), set `EXTRA=()` on main and `EXTRA=(--checkpoint-slots 4)` on the checkpoint archive. Run each command with a fresh server on an otherwise idle A100. In the example, `SRC` is the current Seppia checkout, `EXE` its SM80 binary and `ARM` is `main` or `checkpoints`.

~~~bash
for b in 20 12; do
  python3 "$BENCH/scripts/seppia_reuse_probe.py" --source "$SRC" --bin "$EXE" \
    --manifest "$MANIFEST" --budget "$b" "${EXTRA[@]}" >"$OUT/reuse-$ARM-$b.json"
done
~~~

For the separate A100 timing run use the same public input, initial order and sizes as the [Windows commands](#public-performance-comparison), including 8K main/checkpoints in MC, CM order and 32K prefill/main in PM, MP, MP, PM order. Start a new process for each build in each block. Set `SEPPIA_PLE_PREFAULT=0`, use `--max-batch 1`, and keep `--spill-mode gpu`. Each invocation below is one process. Run it at `W=8` or `W=32` as specified by the order. Set `EXTRA=()` for main and prefill. Set `EXTRA=(--checkpoint-slots 4)` for checkpoints. `RUN` must be unique per process.

~~~bash
if [ "$W" = 8 ]; then chunk=2048; repeats=3; else chunk=4096; repeats=2; fi
SEPPIA_PLE_PREFAULT=0 "$EXE" bench "$MODEL" --ctx "$((W * 1024))" \
  --prefill-chunk "$chunk" --embed-host --no-vision --kv-host-budget off --kv-disk off \
  --drafter none --ple-io mmap --quant dense=bf16,kv=fp8 --vram-budget 8192mb \
  --no-qcache --max-batch 1 --spill-mode gpu "${EXTRA[@]}" --suite long \
  --bench-dir "$DATA" --lengths "${W}K" --runs "$repeats" --tokens 48 --temperature 0 \
  --json "$OUT/$RUN.json" >"$OUT/$RUN.log" 2>&1
~~~

To recompute the metrics use `python3 scripts/seppia_pr_summary.py --a100-457` from the benchmark repository. The summary checks prompt lengths and matched build IDs, removes the warm-ups and reports each block separately.

### A100 checks on #470

The [#470 pins](#sm89-precision-checks-through-470) apply here too. Set `CMAKE_CUDA_ARCHITECTURES=80`. Use Linux CUDA 13.4, Release, and the A100 PCIe. Select GPU 0 by PCI order and keep other tasks off that GPU. We bound the successful trials to CPUs on the GPU’s local NUMA node. On our host we used `taskset -c 0-15,32-47` before each program. Check `nvidia-smi topo -m` on your machine for the corresponding set. The first unbound main memory trial timed out after 400 s at 8,192 MiB. We retained that failure separately, then repeated the pair. The timing data excludes startup.

- Run the [memory check](#linux-memory-check) at 8,192 and 27,648 MiB on each build, with the two runs in separate processes. Save each output JSON before starting the next trial.
- Record both [prompt sets](#logits-and-serving) on the SM80 main binary and compare all three binaries at 27,648 MiB. Use these SM80 recordings only on this machine. Retain JSON when a numerical gate fails.
- Repeat the public `bench` command from [the #457 A100 section](#a100-checks-on-457) with these new binaries. Use 8K first with three measured pairs per process, in main/checkpoints then checkpoints/main order. Follow with 32K, two measured pairs per process. In the first four blocks put prefill first, second, second and first. Reverse those four orders for the second series. Each block runs both arms in separate processes.
- Run the [public branching controls](#branching-cancellation-and-isolation) against the checkpoint binary and main at 8,192 MiB. Run two slots with automatic state counts, two slots with four states, and a single slot with four states. Follow with the two [timed blocks](#public-timing-run) on the same card. Use `--spill-mode gpu`, `--bf16-dense` and `--prefill-chunk 2048`. Generate the input with `scripts/seppia_branch_trace.py`, piping only that public trace into each client. No drafting or vision is active in these runs.

For the A100 boundary control, use [the small #451 patch](../../../../scripts/seppia_boundary_451.patch) on the #470 main source and rebuild only the diagnostic executable. Follow [the cold split procedure](#change-the-split-without-reading-the-cache) with the public trace and 2,048-token chunks, `--max-batch 2`, `--spill-mode gpu`, `--budget-mib 8192`, `--bf16-dense`, `--branch-controls` and no slot override. Set both `--binary` and `--compare-with` to that same diagnostic executable. Run `--replay-boundary 4064` then `--replay-boundary 3072`. The comparison side uses zero to preserve natural chunking.

The summary command is `python scripts/seppia_pr_summary.py --a100-470`. This comparison did not repeat the DFlash2 release gate or the KV reclamation patches.

### A100 KV reuse and public replay at #478

Use the two Unsloth UD-IQ4_XS shards identified above and Linux CUDA 13.4 SM80 builds. The two main binaries come from #470 and #478, with each history build taken from the matching archive. Use the upstream **#478** version of [`check_serve_identity.py`](https://github.com/sfumato-ai/seppia/blob/6e69ee9e34d5673e378ffaa5eaa654f8dc678abc/scripts/check_serve_identity.py#L803-L900) as the client on both revisions. The [wrapper](../../../../scripts/seppia_kv_reuse.py) calls its six-request KV test on a fresh authenticated loopback server and records counts, timings, cache sources and answer hashes. A failed hit threshold returns 1 with a JSON report. Other failures, such as a startup error, invalidate the trial.

Set `SRC478` to that checkout and `MODEL` to the first shard, and provide executable paths as shown. Use an idle GPU. On our host we selected GPU 0 and ran the client and worker on CPUs local to that GPU. The timings in these checks include client overhead and are separate from the 4080 performance tables.

~~~bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
for revision in 470 478; do
    if [ "$revision" = 470 ]; then
        main="$MAIN470"
        history="$CK470"
    else
        main="$MAIN478"
        history="$CK478"
    fi
    for host in off 4G; do
        modes=(main history)
        if [ "$revision" = 478 ] && [ "$host" = 4G ]; then
            modes=(history main)
        fi
        for mode in "${modes[@]}"; do
            opts=()
            binary="$main"
            if [ "$mode" = history ]; then
                opts=(--slots 4)
                binary="$history"
            fi
            output="kv-$revision-$mode-$host.json"
            rc=0
            python3 scripts/seppia_kv_reuse.py --source "$SRC478" --model "$MODEL" \
                --binary "$binary" --host-budget "$host" "${opts[@]}" > "$output" || rc=$?
            python3 -c 'import json,sys
r = json.load(open(sys.argv[1]))
assert len(r["turns"]) == 6 and int(sys.argv[2]) == int(not r["passed"])' "$output" "$rc" || exit 1
        done
    done
done
~~~

For the edited-code comparison use the same public branching and timing commands as [#470](#a100-checks-on-470) with the #478 binaries. Use 8,192 MiB placement, 8,192 context, 2,048-token chunks, BF16 dense setting, FP8 KV and no host or disk parking. Use the natural split. The separate split diagnostic was only run on #470. Recompute the tables with `python scripts/seppia_pr_summary.py --a100-478`.

To cross-check the prefill change on the same A100, run the 32K [public benchmark](#public-performance-comparison) with the #478 main and prefill binaries at 8,192 MiB placement. Keep `--prefill-chunk 4096` and `--runs 2`. Use eight two-process blocks, PM, MP, MP, PM followed by MP, PM, PM, MP. Bind to the GPU-local CPU set as on #470. Check that the two runs of each process both have 29,380 cold prompt tokens and that both follow-ups reuse 29,376. Compare [the rows](a100-478-bench.csv) with [the engine lines](a100-478-perf.txt). The separate 8K probes on the A100 at #478 measure memory only.

#### Public replay with host parking

We repeated the #470 and #478 edited-code runs with a 4 GiB host KV budget. Use the same trace, clients, revision pairs, shot counts and command order as the corresponding no-parking runs. Make a temporary copy of the client next to `semantic_replay.py` and change **only** its `--kv-host-budget` value. The following command makes the test copy in a separate directory. Substitute `"$probe/semantic_live.py"` for `scripts/semantic_live.py` in the public replay commands.

~~~bash
probe=$(mktemp -d)
cp scripts/semantic_replay.py "$probe/"
python3 - "$probe/semantic_live.py" <<'PY'
import hashlib, sys
from pathlib import Path
src = Path("scripts/semantic_live.py").read_text(encoding="utf-8")
key = '        "--kv-host-budget",\n        "off",'
assert src.count(key) == 1
src = src.replace(key, key.replace('"off"', '"4G"'))
assert hashlib.sha256(src.encode()).hexdigest() == "9d6462295ee51d4a5b13406836ceb090dddd5ef092ee508291cd3b2192e685b0"
Path(sys.argv[1]).write_bytes(src.encode())
PY
~~~

Both cases use independent servers and an empty initial cache. Keep the same tenant namespaces on every replay, including the final tenant change. Host parking and expert offload have separate budgets.

#### Immediate retry, edit and return

Run this after creating the temporary host-parking client above. The probe reads the same [public code trajectory](../../../../scripts/seppia_branch_trace.py) as the nine-step comparison and checks its SHA-256 before contacting the worker. Set `SRC478` to a full Seppia checkout containing commit `0b4d348`. Use the same pinned tokenizer and model shards as above.

~~~bash
cp scripts/seppia_cancel_probe.py scripts/seppia_branch_trace.py "$probe/"
python3 scripts/seppia_branch_trace.py "$SRC478" > "$probe/input.json"
for mode in off 4G; do
    client=scripts
    arms=(main checkpoints)
    if [ "$mode" = 4G ]; then
        client="$probe"
        arms=(checkpoints main)
    fi
    for arm in "${arms[@]}"; do
        exe="$MAIN478"
        opts=()
        if [ "$arm" = checkpoints ]; then
            exe="$CK478"
            opts=(--slots 4)
        fi
        python3 "$client/seppia_cancel_probe.py" --model "$MODEL" --binary "$exe" \
            "${opts[@]}" < "$probe/input.json" > "immediate-$mode-$arm.json" || exit 1
    done
done
~~~

The [client](../../../../scripts/seppia_cancel_probe.py) starts a separate loopback server per configuration. It warms up in a throwaway namespace and runs the three alternatives twice, each in a new namespace. For each alternative it sends `seed`, disconnects `interrupt_A` after seven events and immediately sends one of `retry_A`, `branch_B` or `seed`. Check that the first seed in each namespace and the final unrelated tenant report zero reuse. The [records](a100-478-cancel.json) include only timing, counts and digests. The interrupted response is excluded from the means.

## Linux memory check

To reproduce the optional WSL2 process checks, use Ubuntu 24.04 on the SM89 GPU with Linux CUDA 13.4 Release builds. Our first 27,648 MiB attempt on #457 stopped under Windows commit pressure while another build was running. It produced no two-process result. The summaries report only complete profiles. Set `MODEL` and `DATA` to the Linux paths and `EXE` to the selected binary. Run from the corresponding Seppia source with no other GPU test running. Use `EXTRA=()` for main and prefill, or `EXTRA=(--checkpoint-slots 4)` on the checkpoint revision. Use a unique JSON path per build and placement.

For [#457](after-457.md) we also ran these checks on native Linux with an A100 and matching CUDA 13.4 SM80 binaries. There we ran 8,192 MiB first and 27,648 MiB second. The A100’s memory, process reporting and PCIe traffic differ from those of the 4080 under WSL2. Keep the results separate.

For #478 on the A100, run the same command below at 8,192 and 27,648 MiB, in that order, on main, the checkpoint archive and the prefill archive. Bind to the [GPU-local CPU set](#a100-checks-on-470). Each of the six profiles contains two fresh processes. The [profiles](a100-478-kv.json) use the same public long input as the native Windows runs. The branch and parking probes have separate processes and record reuse counters.

For WSL2, run the 27,648 MiB placement first. For the offload check, change `--vram-budget 27648mb` to `--vram-budget 8192mb` with the remaining arguments unchanged. Each call runs two separate processes on one GPU.

~~~bash
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID SEPPIA_PLE_PREFAULT=0
python3 scripts/profile_mem.py --gpu-index 0 --repeat 2 --max-vram-leak-mb 0 \
  --forbid-orphans --forbid-oom --forbid-nonzero --timeout-s 400 --json "$OUT" -- \
  "$EXE" bench "$MODEL" --ctx 8192 --prefill-chunk 2048 --embed-host --no-vision \
  --kv-host-budget off --kv-disk off --drafter none --ple-io mmap \
  --quant dense=bf16,kv=fp8 --vram-budget 27648mb --no-qcache --max-batch 1 \
  --spill-mode gpu "${EXTRA[@]}" --suite long --bench-dir "$DATA" --lengths 8K \
  --runs 1 --tokens 48 --temperature 0
~~~

Use the reported `peak_gpu_delta_mb` for whole-device change. Process-specific VRAM counters may be unavailable in WSL. The zero residual threshold concerns memory after process exit. It cannot detect growth hidden inside a long-lived server that eventually exits.

## Prefill overlap

On Windows first set `$env:NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE = 'named-pipes'`. Run `test_nn_moe_prefill` on the prefill checkout before applying any diagnostics. Run `python scripts/check_cuda_sanitizers.py --build build/sm89 --filter "^nn_moe_prefill$" --timeout 360` from that checkout. The full numerical test includes graph resize. The sanitizer driver uses its shorter `--fast` path. For an extra #417 regression, apply [this separate test patch](../../../../scripts/seppia_elastic_428.patch) to that checkout, rebuild the same test and rerun it. The packed IQ4_XS/Q4_K case starts completely resident with zero fetch slots, drops from 256 to 223 and then 31 live experts, then grows back to 256.

For Nsight Systems 2026.5.2, use the original Windows binaries with the same host, precision, cache and drafter options. Replace only the spill selector with `auto`. The IQ4_XS placement plan selected GPU miss compute. Profile an 8K window with a 4,096-token chunk and one measured repetition. The two warm-up requests are deliberately included in the whole-trace kernel analysis.

~~~powershell
$auto = $common -replace '^gpu$','auto'
foreach ($arm in 'main','prefill') {
    $binary = if ($arm -eq 'main') { $main } else { $prefill }
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node `
        --export=sqlite --output "trace-$arm" $binary bench $model @auto `
        --vram-budget 8192mb --ctx 8192 --prefill-chunk 4096 --suite long `
        --bench-dir $data --lengths 8K --runs 1 --tokens 8 --temperature 0
    python scripts/seppia_stage_overlap.py "trace-$arm.sqlite"
}
~~~

The script first merges all intervals within each family on one device, then takes the intersection. It counts time occupied by at least one fill or GEMM once. Other kernels, I/O, CPU work and idle time are outside this measure. The SQLite exports are local because they include paths and process metadata.

### Strict decode budget

Keep the unmodified `scripts/check_nsys_budget.py` limits. Running it directly on the overlap trace above lets later prefills enter the inferred decode window. For a separate single-request trace use the built-in B-tree prompt without the multi-request suite. Keep `--spill-mode gpu` and the original `$common` arguments, with four explicit states only on the checkpoint binary. Repeat for 8,192 and 27,648 MiB, recording a fresh baseline for each placement and revision set.

~~~powershell
foreach ($budget in '8192mb','27648mb') {
    foreach ($arm in 'main','prefill','ckpt') {
        $exe = Get-Variable -Name $arm -ValueOnly
        $extra = if ($arm -eq 'ckpt') { @('--checkpoint-slots','4') } else { @() }
        $output = "decode-$budget-$arm"
        nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node `
            --export=sqlite --output $output $exe bench $model @common @extra `
            --ctx 8192 --prefill-chunk 2048 --vram-budget $budget --concurrency 1 `
            --requests 1 --tokens 128 --temperature 0 --json "$output.json"
        $ref = if ($arm -eq 'main') { '--save-baseline' } else { '--baseline' }
        python "$upstream/scripts/check_nsys_budget.py" --sqlite "$output.sqlite" `
            --expect-pruned-head $ref "baseline-$budget.json" --max-regress-pct 3.0 `
            --strict --json "$output-gate.json"
    }
}
~~~

Record the exit status and JSON even for a failed gate. The baseline diff covers individual kernel categories as well as the aggregate. Trace overhead and a single sample limit timing conclusions. The unprofiled paired benchmark is the timing reference.

To recover the captured PLE placement and request counters on Windows, run `python scripts/seppia_stage_overlap.py --request-log "$output.sqlite"`. Nsight stores the executable’s stdout and stderr in the SQLite `ProcessStreams` table. These logs can be absent from the outer profiler’s console output. The standalone workload’s JSON should show one request, 128 generated tokens and zero speculative rounds.

For an optional pinned-table control, repeat the 27,648 MiB comparison with `--ple-io ram` instead of `--ple-io mmap`. We left this extra test out after hitting the Windows commit safeguard. Use a new output prefix and a new main baseline. Check the placement log for a successful UVA pin. The engine can fall back to staging. Leave the 8,192 MiB and 14,848 MiB performance tests unchanged.

### Projection microbenchmark

For the isolated routed-prefill probe, emit each source from the prefill checkout. Use the **corresponding** binary's compiler include paths and libraries. In a disposable checkout use the compile and link rules from `ninja -C build/sm89 -t commands test_nn_primitives`, replace its test source with the generated file, add `tests/l0` to the include path, and give the probe its own object and executable names. Use a fresh process in M, P, P, M order. For each comparison collect the five repetitions of all nine combinations of rows and misses from every process. The probe compares with a reference before measuring.

~~~powershell
python scripts/seppia_stage_probe.py emit $prefillSource main probe-main.cpp --routed
python scripts/seppia_stage_probe.py emit $prefillSource prefill probe-prefill.cpp --routed
~~~

For the other three comparisons add `--high-priority`, `--eager`, or both to both generation commands. Only the probe changes stream priority. Each output row starts with `stage,`. Replace that prefix with the block number and arm, for example `1,main,`. Use columns `block,arm,rows,misses,sample,arena_bytes,us`.

## Recompute the published tables

The [comparison chart](rtx4080-refresh.svg) covers #428, #431 and #439. Those builds completed both the public branch replay and repeated 32K blocks. It uses 8,192 MiB placement in merge order. Its left panel compares aggregate elapsed time and the median percentage change per matched block. Its right panel shows public replay waits in seconds. Each fork has its own upstream baseline on the same revision.

The [A100 chart](a100-478-parking.svg) uses the four public timing CSV files for #470 and #478 with host parking off and with a 4 GiB budget. Each bar reports the median of four sums. Each sum includes the eight completed requests in one single-slot replay. Run `python scripts/seppia_refresh_chart.py` to regenerate both SVGs.

The per-version summary also groups elapsed time by the order of each pair within its process. For example, the second-pair comparison uses the second measured cold request and its follow-up on each build in every matched process block. We added this check after seeing unusually slow first samples. The primary comparison keeps both measured pairs.

The cross-version summary checks the nine-step public replay including the interruption. It reports the median sum of time to first token over eight completed requests, comparing each checkpoint configuration with main on its own base.

For prefill, the summary adds elapsed times of all measured 32K request pairs within each placement, then reports the change in the sum and the median change across matched process blocks. The number of blocks differs across bases. The aggregate weights each block by its baseline elapsed time. The comparison excludes the unpaired #431 process from both calculations. The individual summaries check the narrower results for each later build, including the first completed 32K block on #457.

The [GPU activity CSV](rtx4080-8192-activity.csv) covers matched 32K processes at 8,192 MiB placement. The [sampling notes](#reading-the-gpu-samples) explain the thresholds. To regenerate the sanitized file from new raw device logs, place one CSV per process in each run directory, for example `b-8192-4096-32K-1-main.csv`. Run `python scripts/seppia_gpu_samples.py --export 428=DIR428 431=DIR431 439=DIR439 457=DIR457` and redirect standard output to a UTF-8 file. The default command below checks the published file without the original logs.

~~~powershell
python scripts/seppia_pr_summary.py --after-428
python scripts/seppia_pr_summary.py --after-431
python scripts/seppia_pr_summary.py --after-439
python scripts/seppia_pr_summary.py --after-442
python scripts/seppia_pr_summary.py --after-446
python scripts/seppia_pr_summary.py --after-451
python scripts/seppia_pr_summary.py --after-448
python scripts/seppia_pr_summary.py --after-457
python scripts/seppia_pr_summary.py --after-470
python scripts/seppia_pr_summary.py --after-478
python scripts/seppia_pr_summary.py --a100-448
python scripts/seppia_pr_summary.py --a100-457
python scripts/seppia_pr_summary.py --a100-470
python scripts/seppia_pr_summary.py --a100-478
python scripts/seppia_pr_summary.py --integration
python scripts/seppia_pr_summary.py --across-refresh
python scripts/seppia_refresh_chart.py
python scripts/seppia_gpu_samples.py
Get-ChildItem docs/benchmarks/coding/semantic-checkpoints/rtx4080-428-*staging.csv |
    ForEach-Object { python scripts/seppia_stage_probe.py summary $_.FullName }
~~~
