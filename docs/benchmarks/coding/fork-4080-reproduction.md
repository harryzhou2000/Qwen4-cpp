# Reproduce the RTX 4080 comparisons

[Packed expert results](fork-4080-packed.md) · [Earlier results](fork-4080.md) · [Single-request records](fork-runs.json) · [Concurrent records](fork-4080-clients.json) · [Workload hashes](pilot.json)

## Check the public records

From the benchmark repository root, run these with Python 3.10 or later. The offline checks use the standard library. Keep assertions enabled. No CUDA device, GGUF, generated program, Docker image or profiler trace is needed.

~~~powershell
python -X utf8 -S scripts/fork_results.py
python -X utf8 -S scripts/fork_packed.py --check
python -X utf8 -S scripts/fork_coding.py --check
python -X utf8 -S scripts/fork_4080.py --check
python -X utf8 -S scripts/fork_samples.py --check
python -X utf8 -S scripts/fork_bursts.py --check
python -X utf8 -S scripts/fork_slots.py --check
python -X utf8 -S scripts/fork_probes.py --check
python -X utf8 -S scripts/fork_sparse.py --check
python -X utf8 -S scripts/fork_sparse.py --check --updated
python -X utf8 -S scripts/fork_sparse.py --check --integrated
python -X utf8 -S scripts/fork_cache_mode.py --check
python -X utf8 -S scripts/fork_cache_mode.py --check --ordered
python -X utf8 -S scripts/fork_cache_mode.py --check --grouped
python -X utf8 -S scripts/fork_cache_mode.py --check --hc
python -X utf8 -S scripts/fork_cache_screen.py --check
python -X utf8 -S scripts/fork_prefix.py --check
python -X utf8 -S scripts/fork_rank.py --check
python -X utf8 -S scripts/moe_up_probe.py --check
python -X utf8 -S scripts/fork_hc.py --check
python -X utf8 -S scripts/fork_hc.py --check --four-warps
python -X utf8 -S scripts/fork_gdn.py --check
python -X utf8 -S scripts/fork_charts.py --check
~~~

Omit `--check` on the table and chart generators to rewrite their outputs. The first command validates the redacted trial manifest, including reconstructed 164-task suite digests, replay hashes, precision and memory limits. It checks that each task used the same prompt, identical answers produced the same extracted program and each program hash has one consistent grader verdict across builds. The second command checks the complete packed expert matrix and regenerates its comparisons in memory. The other commands cover earlier comparisons, sampling settings, gates, queue times, client reports and separate diagnostics. The [older study](fork-coding-reproduction.md) has its own offline checker and charts.

## Prepare binaries and inputs

The measurements used native Windows 11 Pro build 26300, NVIDIA driver 610.88, a modified 32 GiB RTX 4080 (SM89, 320 W limit), a Ryzen 9 7900X and 64 GiB of installed RAM. We did not lock clocks. Run one benchmark server at a time. The [downloader](../../../scripts/download_model.py) can fetch the three inputs for this study independently of the IQ3 engine pack. Install `huggingface_hub` as in the [root setup](../../../README.md#download). To check existing files, run only the second command in the loop.

We compiled with CUDA 13.5.79. The running server reported `decode_graph=ON spec_graph=ON l2_hints=OFF(runtime 13.3, needs 13.4+)`. A standalone program using `cudaRuntimeGetVersion` and `cudaDriverGetVersion` returned 13030 for both calls with 13050 headers. The results were the same for nvcc's default, hybrid, static and legacy shared runtime configurations. We left Seppia's [runtime capability check](https://github.com/sfumato-ai/seppia/blob/9123773462f7c851f601300179e1ef72cfe14e52/src/gpu/device.cpp#L82-L87) in place. A machine where evict-first is enabled may give different results.

~~~powershell
foreach ($pack in 'iq4', 'dflash2', 'tokenizer') {
    & .venv/Scripts/python.exe scripts/download_model.py $pack
    & .venv/Scripts/python.exe scripts/download_model.py $pack --verify
    if ($LASTEXITCODE) { throw "Invalid pack $pack" }
}
~~~

The verifier reads the whole file and compares its SHA-256 for Git LFS objects or Git blob ID for small files with the metadata at the pinned revision. This check needs Hub access. The offline report checks above do not.

The local files matched all nine objects in the pinned inventories. The large LFS objects below identify the weights and the tokenizer used for the token counts.

| Local file under `models/` | SHA-256 |
|---|---|
| `UD-IQ4_XS/…-00001-of-00002.gguf` | `9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832` |
| `UD-IQ4_XS/…-00002-of-00002.gguf` | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `dflash2/model.safetensors` | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| `tokenizer-compat/tokenizer.json` | `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e` |

Use the [native Windows build and data instructions](fork-coding-reproduction.md#prepare-the-measurements), including the `Build-SeppiaBenchmark` function. Fetch branch `codex/qwen4-moe89` from the [fork](https://github.com/harryzhou2000/seppia). Its history includes the upstream commits and the earlier `codex/qwen4-hybrid` comparison. Use an empty directory on an SSD. The commands below assume `$py`, `$src` and `$bins` from the linked instructions. The [revision definitions](../../../scripts/fork_results.py) contain every full commit ID.

**For packed experts, build just two revisions.** The default loop below produces the live and instrumented executables for both. For the previous comparison set `$revisions = @($stacked, $reduction)` before the loop. Include `$history` only to rebuild earlier comparisons and diagnostic programs. Check the [recording instructions](fork-decode.md#reproduce-the-experiment) for the original two builds needed to create missing token tapes.

~~~powershell
$both = '37ee4f5438f241bf30e46017b31a88f1da3bd529'
$stock = 'affaaa734dd0f97520c36217207f9d1e2d784b68'
$opt = 'db03a3fe209145eeb1c4ceb2be12af65f7f22c70'
$gdn = 'a6af8e60ddd299731595009cd28ec717bf28f015'
$merged = '423d63f8700e5255fdf20d2f9fd5bfe1dcdb39d1'
$single = '37e5438071ec36f60a3eb72a734c56ba2003c4d8'
$ordered = '2a89d48ce2ab2daf35d0a2aedae8ecd4761fb7e2'
$wy = '9123773462f7c851f601300179e1ef72cfe14e52'
$update = '4172a7a24c5a37a4be8f875bb993bb14155e5857'
$native = 'bfb216e9b404b3c668897a6315e27d534f518f62'
$grouped = '17d4bc39260bbb04cb35a129b06c0e489593073b'
$slots = '781159547d1b28022ebc224b204a4f71bf7b94ea'
$stacked = 'df833db2a4e416a7a6d2bf4391ae23c2732a1a23'
$stackedFork = '29de24e607a09b6a090d5b8b3d8fdaa826bb2da2'
$stackedHC = 'a804d768d95ee37a360ca90c25240a8a64298257'
$reduction = 'cc7301875669f8c4f7e547fe7c2b65e4b10bf5ec'
$packedMain = 'b1442270268de1f419895c15f7dd8edd03e02ba9'
$packedFork = 'd717334e7f50fa70a7faf5e9e254408e2bec55d8'
$revisions = @($packedMain, $packedFork)
$history = @($both, $stock, $opt, $gdn, $merged, $single, $ordered, $wy, $update, $native, $grouped, $slots, $stackedFork, $stackedHC)
foreach ($rev in $revisions) {
    $dir = "$bins/$rev"
    New-Item -ItemType Directory -Path $dir | Out-Null
    git -C $src archive --format=zip --output="$dir/source.zip" $rev
    if ($LASTEXITCODE) { throw 'Export failed' }
    Expand-Archive -LiteralPath "$dir/source.zip" -DestinationPath "$dir/normal"
    Build-SeppiaBenchmark "$dir/normal" "$dir/seppia.exe"
    if ($rev -eq $slots) { continue }
    & $py -S scripts/main_replay.py $src "$dir/replay" --revision $rev
    if ($LASTEXITCODE) { throw 'Replay export failed' }
    Build-SeppiaBenchmark "$dir/replay" "$dir/test-replay.exe"
}
& $py -X utf8 scripts/coding_inputs.py
& $py -X utf8 scripts/fork_bursts.py --check --verify-inputs
~~~

The final check reconstructs the eight distinct 65,536-token Django prefixes and the common 8,192-token user message with the local tokenizer. The original Django checkout is `14d026cccb144c6877294ba4cd4e03ebf0842498` from SWE-bench Verified issue `django__django-10554`. Client zero uses the standard 64K snapshot. The other seven use disjoint source regions from the 512K snapshot, with a common heading and boundaries fitted to the requested token count. They share a codebase and task. Do not interpret eight clients as eight independent accuracy examples.

Recreate the `path.ids` and `main64.ids` continuations using the [recording procedure](fork-decode.md#reproduce-the-experiment) before running replay. A replay executable forces target choices and is unsuitable for serving or grading. Its prompt, token IDs, response digest and speculation counts are checked separately from free generation. Keep other GPU processes idle. The 16 GiB measurements were made with a placement input of 14,848 MiB on a modified 32 GiB 4080. The runner rejects sampled board peaks over 16,384 MiB. Memory use between samples may be higher.

## Repeat selected trials

[repeat_fork.py](../../../scripts/repeat_fork.py) prints the commands and environment by default. Add `--execute` to start one server at a time. Supply a new suffix on every repetition. Generate model answers locally and grade programs only with the [isolated grader](../followup/reproduce.md#humaneval). Keep the Docker image pinned as in the grader. The harness reuses verdicts for identical program hashes.

### Packed expert comparison

Start with the upstream control and the fork with its experiments disabled. The replay process checks a single extension. Each live process checks both depths. These commands print the build, flags and arguments.

~~~powershell
& $py -S scripts/repeat_fork.py $bins fork-m89-r-main-h fork-m89-r-off-h fork-m89-r-speed-h --suffix parity
& $py -S scripts/repeat_fork.py $bins fork-m89-r-main-p fork-m89-r-speed-p fork-m89-r-speed-m fork-m89-r-main-m --suffix resident
& $py -S scripts/repeat_fork.py $bins fork-m89-r-main-s42 fork-m89-r-speed-s42 --suffix sampled
& $py -S scripts/repeat_fork.py $bins fork-m89-e-main-h fork-m89-e-spipe-h --suffix capped
& $py -S scripts/repeat_fork.py $bins fork-m89-e-spipe-p2 fork-m89-e-main-p2 fork-m89-e-main-m2 fork-m89-e-spipe-m2 --suffix capped
& $py -S scripts/repeat_fork.py $bins fork-m89-f-main-h fork-m89-f-spipe-h fork-m89-f-spipe-p fork-m89-f-main-p --suffix fixed
& $py -S scripts/fork_packed.py --tags
~~~

Tags have the form `fork-m89-{placement}-{arm}-{trial}`. Use `r` for resident, `e` for growing KV and `f` for fixed KV. The two cache size checks use `g` for 13,312 MiB and `a` for 15,498 MiB. Trials are `h` for HumanEval, `p` and `m` for matched 32K and 64K, `l` for live greedy and `s` plus a seed for sampling. A trailing 2 or 3 on the replay names identifies a later block. The `b42` requests cap thinking at 2,048 tokens. See the [packed report](fork-4080-packed.md) for arm definitions and sample counts.

The following loop prints the commands in their original order. Add `--execute` to the `repeat_fork.py` line to repeat the campaign. Repetitions generate new local files and leave published runs intact.

~~~powershell
$blocks = & $py -X utf8 -S scripts/fork_packed.py --blocks
if ($LASTEXITCODE) { throw 'Invalid packed campaign' }
foreach ($line in $blocks) {
    $tags = $line.Split(' ')
    & $py -X utf8 -S scripts/repeat_fork.py $bins @tags --suffix rerun
    if ($LASTEXITCODE) { throw "Failed to repeat $line" }
}
~~~

On Windows check free **commit** as well as available RAM. Expert offload keeps 16.70 GiB of packed weights in pinned host memory in addition to the 10.73 GiB n-gram table. GPU mappings can consume substantial Windows commit. Run only one server at a time, allow for other applications and let memory return between runs. Keep all runs with a sampled peak above the ceiling out of the comparison.

### Previous comparison on the two stacked builds

The first three commands cover both resident HumanEval scores, both matched depths, both greedy depths and one sampled pair. The live trials run 32K and 64K in one process. To include Control, add the matching `cr-gdn` tags. These commands print dry runs and can be checked before loading either model.

~~~powershell
& $py -S scripts/repeat_fork.py $bins fork-r89-xr-stock-h fork-r89-cr-fast-h --suffix score
& $py -S scripts/repeat_fork.py $bins fork-r89-cr-fastpbb1 fork-r89-cr-stockpbb1 fork-r89-cr-fastmbb1 fork-r89-cr-stockmbb1 --suffix replay
& $py -S scripts/repeat_fork.py $bins fork-r89-cr-stocklbb1 fork-r89-cr-fastlbb1 fork-s89-xr-stock-42 fork-s89-cr-fast-42 --suffix live
~~~

For **16 GiB with growing KV**, use the following subset. Both builds use 4,096-row prefill and the same placement budget. Change `ce` to `cf` in the tags to preallocate the full context instead.

~~~powershell
& $py -S scripts/repeat_fork.py $bins fork-r89-ce-stock-h fork-r89-ce-gdn-h fork-r89-ce-fast-h --suffix capscore
& $py -S scripts/repeat_fork.py $bins fork-r89-ce-fastpbb1 fork-r89-ce-stockpbb1 fork-r89-ce-fastmbb1 fork-r89-ce-stockmbb1 --suffix capreplay
& $py -S scripts/repeat_fork.py $bins fork-r89-ce-stocklbb1 fork-r89-ce-fastlbb1 fork-s89-ce-stock-42 fork-s89-ce-fast-42 --suffix caplive
~~~

To run all rotated blocks on the two primary builds, use the printed launch order for each workload. This includes Control, both GPU budgets and the single fixed-reservation block.

~~~powershell
$orders = & $py -S scripts/fork_gdn.py --blocks
foreach ($line in $orders) {
    if ($line -match '^fork-r89-c[ref]-') {
        $tags = $line.Split(' ')
        & $py -S scripts/repeat_fork.py $bins @tags --suffix rotated
        if ($LASTEXITCODE) { throw "Failed to repeat $line" }
    }
}
~~~

### Historical builds and diagnostic controls

~~~powershell
& $py -S scripts/repeat_fork.py $bins fork-r89-au1-h fork-r89-db1-h fork-r89-dboff-h --suffix inspect
& $py -S scripts/repeat_fork.py $bins fork-r89-occ1-h fork-r89-och1-h --suffix inspect
& $py -S scripts/repeat_fork.py $bins fork-r89-na1-h fork-r89-mg1-h --suffix inspect
& $py -S scripts/repeat_fork.py $bins fork-r89-qsoff-h fork-r89-qsbase-h fork-r89-qsfast-h --suffix check
& $py -S scripts/repeat_fork.py $bins fork-r89-wr-stock-h fork-r89-wr-off-h fork-r89-wr-gdn-h fork-r89-wr-fast-h --suffix check
& $py -S scripts/repeat_fork.py $bins fork-r89-wr-hybrid-h fork-r89-mr-hybrid-h fork-r89-mr-hyfast-h --suffix check
& $py -S scripts/repeat_fork.py $bins fork-r89-xr-stock-h fork-r89-xr-hybrid-h fork-r89-xr-off-h fork-r89-xr-gdn-h fork-r89-xr-fast-h --suffix gate
& $py -S scripts/repeat_fork.py $bins fork-r89-zr-off-h fork-r89-zr-gdn-h fork-r89-zr-fast-h --suffix gate
& $py -S scripts/repeat_fork.py $bins fork-r89-cr-off-h fork-r89-cr-eight-h fork-r89-cr-eightfast-h fork-r89-cr-four-h fork-r89-cr-gdn-h fork-r89-cr-fast-h fork-r89-cr-hyfast-h --suffix gate
& $py -S scripts/repeat_fork.py $bins fork-r89-mr-stock-h fork-r89-mr-off-h fork-r89-mr-gdn-h fork-r89-mr-fast-h --suffix gate
foreach ($placement in 'ce','cf') {
    foreach ($arm in 'stock','gdn','fast') {
        & $py -S scripts/repeat_fork.py $bins "fork-r89-$placement-$arm-h" --suffix gate
        if ($LASTEXITCODE) { throw "Failed $placement $arm" }
    }
}
& $py -S scripts/repeat_fork.py $bins fork-r89-xr-hybrid-l fork-r89-xr-hybrid-p fork-r89-xr-hybrid-m --suffix hybrid
& $py -S scripts/repeat_fork.py $bins fork-s89-na-42 fork-s89-qsbase-42 fork-s89-qsfast-42 --suffix current
& $py -S scripts/repeat_fork.py $bins fork-s89-au-42 fork-s89-db-42 --suffix think
& $py -S scripts/repeat_fork.py $bins fork-s89-na-long-42 fork-s89-qsbase-long-42 fork-s89-qsfast-long-42 --suffix throughstop
foreach ($line in (& $py -S scripts/fork_4080.py --blocks)) {
    $tags = $line.Split(' ')
    & $py -S scripts/repeat_fork.py $bins @tags --suffix balanced
}
foreach ($line in (& $py -S scripts/fork_gdn.py --blocks)) {
    $tags = $line.Split(' ')
    & $py -S scripts/repeat_fork.py $bins @tags --suffix current
}
~~~

Each of three configurations runs first, second and third once per workload on the resident and growing-cache comparisons. A live process runs 32K then 64K. Each matched depth has a separate process. The fixed 16 GiB reservation gets a single block as a capacity check. Percent changes divide rates within each block before taking the median. In the [paired summary](fork-4080-stacked.csv) positive seconds saved means the Fast request finished sooner, counting TTFT. The live records include the client elapsed time. For replay the script reconstructs it from rounded TTFT and decode tok/s, so small rounding differences are possible. The [grouped table](fork-4080.csv) also contains screening trials. Use `--tags` on `fork_4080.py` and `fork_samples.py` for the complete lists.

The [individual live samples](fork-4080-seeds.csv) record the output budgets and seeds. Each sample tag covers both context depths. Suffixes `r`, `e` and `f` indicate resident, growing with a budget and fixed with a budget. In each comparison `gdn` is the arithmetic control and `fast` adds the performance switches. The first two comparisons used single-query ordered sparse attention. The two most recent used four-query ordered groups.

| Series | Upstream | Fork | Purpose |
|---|---|---|---|
| `g` | `a6af8e6` | `2a89d48` | Isolate single-stage Gated DeltaNet and ordered attention |
| `w` | `9123773` | `4172a7a` | Repeat after upstream prefill pipelining |
| `m` | `bfb216e` | `17d4bc3` | Test ordered query groups and native projection fusion |
| `c` | `df833db` | `cc73018` | Test four-warp hyper-connection reductions on the new base |

For the last series, `xr-stock` supplies the resident upstream HumanEval and sampled baselines. The `xr` fork trials use the initial merge, `zr` tests the specialization with eight warps, and `cr` independently controls the width on one binary. In `cr`, `eight` and `eightfast` leave the upstream width in effect, `four` changes only the width, and `gdn` and `fast` combine four warps with the two prefill controls. The extra `xr-hybrid` check runs the upstream hybrid drafter once per workload. Its HumanEval score was below the qualification threshold.

~~~powershell
$blocks = Import-Csv docs/benchmarks/coding/fork-4080-current-blocks.csv,docs/benchmarks/coding/fork-4080-update-blocks.csv,docs/benchmarks/coding/fork-4080-native-blocks.csv,docs/benchmarks/coding/fork-4080-stacked-blocks.csv
$sampleTags = foreach ($row in $blocks) {
    if ($row.mode -like 'sample-*' -and $row.test -eq 'live32') {
        $row.main_tag
        $row.control_tag
        $row.fast_tag
    }
}
foreach ($tag in $sampleTags) {
    & $py -S scripts/repeat_fork.py $bins $tag --suffix sampled
    if ($LASTEXITCODE) { throw "Failed to reproduce $tag" }
}
foreach ($seed in 42, 97, 1234, 123, 4096, 17, 79, 101) {
    & $py -S scripts/repeat_fork.py $bins "fork-b89-wr-stock-$seed" "fork-b89-wr-gdn-$seed" "fork-b89-wr-fast-$seed" --suffix budgeted
}
foreach ($seed in 42, 97, 1234) {
    & $py -S scripts/repeat_fork.py $bins "fork-b89-cr-stock-$seed" "fork-b89-cr-gdn-$seed" "fork-b89-cr-fast-$seed" --suffix budgeted
}
~~~

The [earlier answer study](fork-4080-answers.csv) and the [latest answer study](fork-4080-stacked-answers.csv) add `thinking_budget_tokens=2048` inside the 4,096-token limit. Seppia [forces the closing token](https://github.com/sfumato-ai/seppia/blob/9123773462f7c851f601300179e1ef72cfe14e52/src/text/grammar.cpp#L328-L394) if the model has not left thinking mode. These are live generations with a different stopping constraint. Keep their timing, content visibility and repetition measurements separate.

The production-like live request sets thinking effort to high, temperature 1, top-p 0.95, top-k 20, min-p 0, repetition penalty 1, and frequency and presence penalties 0. The single-request seed is in the tag. Cached TTFT counts the first streamed reasoning or answer text. The [answer summary](fork-4080-answer-summary.csv) measures first non-whitespace content only for requests that produced it, and counts tool calls and length stops separately. The nearly deterministic HumanEval request uses temperature zero, thinking off, speculation on, context 8,192 and at most 512 new tokens. Greedy coding controls also use temperature zero, with thinking enabled. Neither coding test grades the generated fix.

## Run the simultaneous clients

Read the exact burst tags from [fork-4080-service.csv](fork-4080-service.csv). This example selects the temperature-one comparisons on the two primary builds with resident experts (`cr`) and a 16 GiB budget (`ce`). Both use SSD parking. Earlier `mr` bursts use 7 GiB of pinned host parking, adding SSD overflow at eight clients. For disk trials use an empty directory per tag with enough free space for the 16 GiB disk tier.

~~~powershell
$bursts = Import-Csv docs/benchmarks/coding/fork-4080-service.csv
foreach ($row in $bursts) {
    if ($row.temperature -eq '1' -and $row.tag -match '^multi-c[re]-') {
        & $py -S scripts/repeat_fork.py $bins $row.tag --suffix clients --disk-root "$bins/kv"
        if ($LASTEXITCODE) { throw "Failed to repeat $($row.tag)" }
    }
}
~~~

Each server primes its N independent prompts and switches to another short conversation to park the last one. A thread barrier releases the N streaming extensions. Their seeds are 42 plus the zero-based client index. Arrival order can change. Compare text and speculation by client index. The server log and API timings must agree on park hits and token counts. The client script records no request IDs or response text in the published JSON. Prefix caches on disk can contain sensitive data. Keep them outside the repository.

Include the one-client parked control. The ordinary single-request experiment extends a live prefix of 65,558 tokens. Parking stores 65,554 tokens before the four-token assistant header. The follow-up therefore processes 8,209 fresh tokens in the service test and 8,205 in the live-extension test. Both reach 73,763 prompt tokens.

### Reproduce the parking diagnostic

The [parking study](fork-4080-parking.md) uses a separate run with host RAM only. A miss causes the benchmark runner to return a nonzero status after writing its diagnostic. For an exact replay of queue order independent of HTTP timing, build the [CPU probe](../../../scripts/fork_slot_probe.cpp) in a Visual Studio x64 developer shell. It links the same allocator as the server. The two byte lengths come from [prefix_storage.py](../../../scripts/prefix_storage.py). The check compares the full histogram for all 40,320 orders at each of eight minimum sizes.

~~~powershell
$tier = "$bins/$slots/normal"
cl /nologo /std:c++20 /W4 /O2 /EHsc "/I$tier/src" "/I$tier/include" "/Fo$bins\" "/Fe$bins/slot-probe.exe" scripts/fork_slot_probe.cpp "$tier/src/tier/slab.cpp"
if ($LASTEXITCODE) { throw 'Slab build failed' }
& $py -S scripts/fork_slots.py --probe "$bins/slot-probe.exe" --check --orders-only
~~~

The queue-order experiment tests the actual allocator using the measured sizes. It omits the payload copies. The [parking study](fork-4080-parking.md) distinguishes CPU allocation results from timed server requests.

## Isolate numerical changes

The [diagnostic exporter](../../../scripts/prefill_control.py) creates new source directories from a pinned archive. Run the following commands in addition to the ordinary builds. `onepart` forces the existing unsplit S8TC-to-FP8 prefill conversion. `rounded` uses the same unsplit kernel and rounds the row scale before inversion for every shape. `selective` rounds it only when the unmodified dispatch would split the conversion over multiple blocks. `chunk32` selects the existing one-stage Gated DeltaNet prefill path by requesting zero bytes of WY workspace.

~~~powershell
foreach ($rev in $stock, $gdn, $wy) {
    $kinds = if ($rev -eq $stock) { 'onepart','rounded','selective' } elseif ($rev -eq $gdn) { 'onepart','chunk32' } else { 'chunk32' }
    foreach ($kind in $kinds) {
        $dir = "$bins/$rev"
        & $py -S scripts/prefill_control.py $src "$dir/$kind" --revision $rev --kind $kind
        if ($LASTEXITCODE) { throw 'Control export failed' }
        Build-SeppiaBenchmark "$dir/$kind" "$dir/$kind.exe"
    }
}
& $py -S scripts/repeat_fork.py $bins fork-onepart-aup-h fork-rounded-aup-h fork-selective-aup-h fork-chunk32-nap-h --suffix isolate
& $py -S scripts/repeat_fork.py $bins fork-chunk32-nwp-h fork-chunk32-nwh-h fork-chunk32-nwp-l fork-chunk32-nwh-l --suffix isolate
~~~

The [GDN probe](../../../scripts/gdn_probe.cpp) is a standalone test executable. It exercises the GGUF tiled head mapping with 16 key heads, 32 value heads, 128 channels, BF16 inputs and outputs, FP32 recurrent state, and seeded synthetic inputs. It compares each mode with token-by-token recurrence. It alternates timing order for six CUDA Graph samples of 30 calls apiece. These are warm, repeated inputs. The reported microseconds are per call. Use server measurements for end-to-end TTFT.

~~~powershell
foreach ($rev in $gdn, $wy) {
    $probe = "$bins/$rev/gdn-probe"
    Expand-Archive -LiteralPath "$bins/$rev/source.zip" -DestinationPath $probe
    Copy-Item -LiteralPath scripts/gdn_probe.cpp -Destination "$probe/tests/l0/kernels_gdn.cpp" -Force
    cmake -S $probe -B "$probe/build/sm89" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
    cmake --build "$probe/build/sm89" --target test_kernels_gdn -j 6
    & "$probe/build/sm89/test_kernels_gdn.exe" | Set-Content -Encoding ascii "$probe/gdnprobe.out"
    if ($LASTEXITCODE) { throw 'GDN probe failed' }
}
& $py -S scripts/fork_probes.py --collect-updated "$bins/$wy/gdn-probe/gdnprobe.out"
$probe = "$bins/$gdn/gdn-probe"
& $py scripts/fork_top1.py "$bins/$gdn/seppia.exe" --report "$probe/top1-na-0.csv"
& $py scripts/fork_top1.py "$bins/$merged/seppia.exe" --report "$probe/top1-mg-0.csv"
& $py scripts/fork_top1.py "$bins/$merged/seppia.exe" --greedy-top1 --report "$probe/top1-mg-1.csv"
~~~

The [top-1 test](../../../scripts/fork_top1.py) compares short Python responses at temperature zero, positive temperature with top-k 1, and normal top-k 20 sampling. It runs with and without DFlash2. A mismatch with greedy returns a nonzero status after the report is saved. The option under test is separate from the speed switches. The original probe filenames and executable hashes are checked with `fork_probes.py --collect $probe` against the corresponding locally collected suites. A different build may have different hashes. Keep reproduction data in a separate checkout.

## Repeat identical attention inputs

The [sparse prefill probe](../../../scripts/gqa_probe.cpp) uses the native test suite’s FP8 KV packer. It runs 256 BF16 query rows after a 32K or 64K prefix. Each query selects 512 four-token blocks. Groups of four rows share 0, 384 or 512 blocks. For each overlap level, the probe repeats the same inputs with permuted and then sorted IDs. Production prefill uses sorted IDs. The grouped build uses the original dispatch. The ordered build directs FP8 through the existing per-query implementation. Both use `test_kernels_gqa_qsa` in separate exported trees.

~~~powershell
foreach ($rev in $gdn, $wy) {
    $sparse = "$bins/$rev/sparse"
    $switches = @()
    if ($rev -eq $wy) { $switches = @('--updated') }
    & $py -S scripts/fork_sparse.py @switches --prepare $src $sparse
    foreach ($path in 'grouped','ordered') {
        $dir = "$sparse/$path"
        cmake -S $dir -B "$dir/build/sm89" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
        cmake --build "$dir/build/sm89" --target test_kernels_gqa_qsa -j 6
        & "$dir/build/sm89/test_kernels_gqa_qsa.exe" | Set-Content -Encoding ascii "$sparse/$path.out"
        if ($LASTEXITCODE) { throw 'Sparse probe failed' }
    }
    & $py -S scripts/fork_sparse.py @switches --collect $sparse
}
~~~

The test compares the raw BF16 words from the last launch in each timed graph against an eager reference from the same executable. Each of eight measurements times 20 calls with CUDA events. The table reports differences within each path, without assuming two different reduction orders must agree bit for bit. These synthetic tests isolate arithmetic order. They measure neither model accuracy nor sustained service throughput.

The [integrated test](fork-4080-grouped.csv) rotates the native, single-query and ordered grouped schedules inside one executable. Across nine measurements each schedule goes first, second and third three times. It checks that permuting the selected blocks leaves every ordered grouped output word unchanged. The separate `--collisions` test on the ordinary fork includes wraparound collisions and incomplete groups. Run these commands in a Visual Studio developer shell with Ninja and CUDA on PATH.

~~~powershell
$probe = "$bins/$grouped/probe"
& $py -S scripts/fork_sparse.py --integrated --prepare $src $probe
$dir = "$probe/integrated"
cmake -S $dir -B "$dir/build/sm89" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DSEPPIA_BUILD_TESTS=ON
cmake --build "$dir/build/sm89" --target test_kernels_gqa_qsa -j 5
& "$dir/build/sm89/test_kernels_gqa_qsa.exe" | Set-Content -Encoding ascii "$probe/integrated.out"
if ($LASTEXITCODE) { throw 'Schedule comparison failed' }
& $py -S scripts/fork_sparse.py --integrated --collect $probe
~~~

To check that the new dispatch preserves compiled GPU code, pass the two normal SM89 Ninja object files to the checker. It uses the CUDA toolkit's `cuobjdump`, normalizes symbol names, checks for local-memory traffic and compares the machine words and resource usage of every function.

~~~powershell
$obj = 'build/sm89/CMakeFiles/seppia_kernels_attn.dir/src/kernels/attn/gqa_prefill.cu.obj'
& $py -S scripts/fork_sparse.py --compare-objects "$bins/$gdn/normal/$obj" "$bins/$ordered/normal/$obj"
& $py -S scripts/fork_sparse.py --compare-objects "$bins/$wy/normal/$obj" "$bins/$update/normal/$obj"
& $py -S scripts/fork_sparse.py --integrated --compare-objects "$bins/$native/normal/$obj" "$bins/$grouped/normal/$obj"
~~~

Use the build directory created by `Build-SeppiaBenchmark` if it differs. The measured Windows executables used CUDA 13.5 and SM89. This comparison does not cover another compiler or architecture.

## Check checkpoint isolation

Start in a fresh shell with no `SEPPIA_*` environment variables. The [restart test](../../../scripts/fork_cache_mode.py) uses a temporary directory on the selected SSD. Each cold launch primes a distinct model fingerprint and switches to a second prompt. The warm launches reverse the order and enable the three decode switches. The script checks the cached length, file namespaces and output hash before writing the report. It removes the temporary KV data when it finishes.

~~~powershell
& $py scripts/fork_cache_mode.py --run "$bins/$single/seppia.exe" --scratch $bins --report "$bins/cache.csv"
& $py scripts/fork_cache_mode.py --run "$bins/$ordered/seppia.exe" --ordered --scratch $bins --report "$bins/cache-ordered.csv"
& $py scripts/fork_cache_mode.py --run "$bins/$grouped/seppia.exe" --grouped --scratch $bins --report "$bins/cache-grouped.csv"
& $py scripts/fork_cache_mode.py --run "$bins/$reduction/seppia.exe" --hc --scratch $bins --report "$bins/cache-hc.csv"
& $py scripts/fork_prefix.py --run "$bins/$gdn/seppia.exe" --report "$bins/prefix.csv"
~~~

The [prefix probe](../../../scripts/fork_prefix.py) checks stock main with 2 GiB of host parking. It changes exactly one body token at zero-based offset 61,443 and verifies that the other 65,535 token IDs match. It also requests the original prompt again, regenerates and then appends the usual 8K message. It checks the chunk size from the server's stats and cross-checks every cached length against the server log.

## Screen expert-cache settings

Use the [original route capture instructions](fork-coding-reproduction.md) to create `path.bin` and `main64.bin` in `$root`. The [screen](../../../scripts/fork_cache_screen.py) needs NumPy for simulation. It checks both route hashes before reading them. Its offline check requires only the public CSV files.

~~~powershell
& $py -X utf8 scripts/fork_cache_screen.py --collect "$root/path.bin" "$root/main64.bin"
~~~

The [90 candidates](fork-4080-eviction.csv) vary the decay shift, initial heat and initial age with the existing allocation. Select the smallest sum of miss counts relative to the existing policy at 90 and 161 slots. The [transfer study](fork-4080-cache-transfer.csv) also tests two alternative allocations with the existing eviction policy. Each allocation still has 40 offsets in multiples of 16 that sum to zero. One uses the per-layer costs at 161 slots alone. The other minimizes the same two-budget objective as the eviction screen. Both solvers see only the first 256 rounds at 32K. Score the remaining 885 rounds without resetting the cache, then start a fresh simulation for all 1,103 rounds at 64K. These counts describe recorded expert choices. They exclude model loading, prefill and transfer overlap.

## Check proposal coverage on sampled text

Use the isolated replay executable. Run one server at a time. The replay interface shares local request and result files. Only the first run for each seed samples from the target. It saves the emitted IDs privately. Every subsequent run uses greedy verification with those choices forced and the specified DFlash2 ranking parameters. The first number controls the proposal distribution, the second is the depth decay and the third bounds sibling count. All runs use seven proposed nodes and an anchor. Treat the round count as a coverage diagnostic. The instrumented executables cannot measure a normal sampled response time.

~~~powershell
$records = "$bins/rank"
foreach ($seed in 42, 97, 1234) {
    foreach ($rank in (& $py -S scripts/fork_rank.py --ranks)) {
        & $py scripts/fork_rank.py --run "$bins/$ordered/test-replay.exe" --scratch $records --seed $seed --rank $rank
        if ($LASTEXITCODE) { throw "Failed to capture seed $seed at $rank" }
    }
}
$validation = & $py -S scripts/fork_rank.py --pick $records
if ($LASTEXITCODE) { throw 'Incomplete proposal screen' }
foreach ($seed in 123, 4096, 17, 79, 101) {
    foreach ($rank in $validation) {
        & $py scripts/fork_rank.py --run "$bins/$ordered/test-replay.exe" --scratch $records --seed $seed --rank $rank
        if ($LASTEXITCODE) { throw "Failed to capture seed $seed at $rank" }
    }
}
~~~

The first six continuations select the non-default candidate with the lowest total number of verification rounds. Ties go to the first setting in the printed list. For the remaining ten continuations, record the targets and compare only the default ranking with that one candidate. The two sets use the same Django task, so this holds out the sampling seeds only. Greedy verification on replay cannot establish whether a new ranking would preserve the target distribution or increase live throughput.

The data import command `scripts/fork_rank.py --collect DIR` checks the executable hash against the matching replay and the output against the ordinary sampled server. A local rebuild can have a different executable hash. Collect your own corresponding runs before updating the published tables. Keep raw IDs and prompts out of version control.

## Sweep IQ4_XS expert launch shapes

Regenerate `path.bin` and `main64.bin` as described in [expert placement](fork-coding-reproduction.md#expert-placement). Set `$root` to that trace directory. The [probe](../../../scripts/moe_up_probe.py) checks the two route hashes and extracts the pinned [gate and up implementation](https://github.com/sfumato-ai/seppia/blob/9123773462f7c851f601300179e1ef72cfe14e52/src/kernels/moe/up.cu). Use a Visual Studio 2022 x64 developer shell with CUDA 13.5, GPU performance counters available and the selected RTX 4080 idle. Allocate at least 12 GiB of free device memory. The probe loads all 40 layers from the verified first shard and checks all tensor layouts.

~~~powershell
$trial = "$bins/iq4-up"
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
& $py -S scripts/moe_up_probe.py --prepare $src $trial
if ($LASTEXITCODE) { throw 'Source extraction failed' }
Push-Location $trial
try {
    nvcc -DNOMINMAX -DWIN32_LEAN_AND_MEAN -D_CRT_SECURE_NO_WARNINGS -D_WINDOWS -DNDEBUG -std=c++20 "-Xcompiler=/EHsc,-O2,-Ob2,-MD,/utf-8,/Zc:preprocessor,/Zc:__cplusplus,/bigobj" "--generate-code=arch=compute_89,code=[compute_89,sm_89]" -Xptxas=-v --ptxas-options=--warn-on-local-memory-usage -Iinclude -Isrc probe.cu -o probe.exe
    if ($LASTEXITCODE) { throw 'Probe build failed' }
} finally {
    Pop-Location
}
& $py -S scripts/moe_up_probe.py --run $trial "$root/path.bin" "$root/main64.bin"
if ($LASTEXITCODE) { throw 'Probe failed' }
& $py -S scripts/moe_up_probe.py --profile $trial "$root/path.bin" "$root/main64.bin"
if ($LASTEXITCODE) { throw 'Counter capture failed' }
& $py -S scripts/moe_up_probe.py --collect $trial
~~~

At 32K the graph uses verification rounds 0–95. At 64K it uses rounds 256–351. [Each graph](../../../scripts/moe_up_probe.cu) launches the 40 gate/up kernels for one verification round. Timings include a device copy of the new route IDs before each replay. After warmup each geometry runs once in each of eight positions, with 96 replays per timing. For eight route sets per depth the probe poisons the destination and checks 10,485,760 BF16 output words per geometry against the original kernel. Activations are synthetic, generated from seed 42. The weights and expert IDs are real. This checks implementation equivalence on those inputs only.

The [unprofiled times](fork-4080-up.csv) and [counters](fork-4080-up-ncu.csv) come from separate executions. The latter uses Nsight Compute with cold caches, unlocked clocks and six individual kernel launches. The first 32K round calls 20, 28 and 41 distinct experts at layers 7, 32 and 0. The probe launches 20 and 16 warps in that order at each layer. Do not use those individual kernel durations for the graph comparison.

## Check the eight-row hyper-connection projection

The [probe](../../../scripts/fork_hc_probe.cu) uses Seppia's real dense library and all 80 Q8_0 down-injection matrices from the first GGUF shard. The input activations are synthetic BF16 with seed 20261215. The independent metadata check also tests the 30 pairs of Gated DeltaNet weights against the [stacking requirement](https://github.com/sfumato-ai/seppia/blob/df833db2a4e416a7a6d2bf4391ae23c2732a1a23/src/models/qwen4/load.cpp#L1305-L1326). The Q5_K and Q8_0 types differ in each pair.

Run in an x64 Visual Studio developer shell with Ninja, nvcc, Nsight Compute and CUDA performance counter access. These commands use a clean, detached local clone because the builder verifies the source commit and links the same static libraries as the dense GPU test. Pick new scratch and output directories.

~~~powershell
$hcSource = "$bins/hc-src"
$scratch = "$bins/hc-tmp"
$out = "$bins/hc-results"
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = '0'
& $py -S scripts/fork_hc.py --weights
git clone --no-checkout $src $hcSource
git -C $hcSource switch --detach $stackedHC
cmake -S $hcSource -B "$hcSource/build/sm89" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSEPPIA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$hcSource/build/sm89" --target test_kernels_dense_gemv --parallel 5
ctest --test-dir "$hcSource/build/sm89" -R '^kernels_dense_gemv$' --output-on-failure
New-Item -ItemType Directory -Path $out | Out-Null
& $py -X utf8 -S scripts/fork_hc.py --build $hcSource --scratch $scratch
& $py -X utf8 -S scripts/fork_hc.py --run --scratch $scratch --out $out
& $py -X utf8 -S scripts/fork_hc.py --check --out $out
~~~

Repeat with a fresh clone and scratch directory, checking out `$reduction` in place of `$stackedHC`. Add `--four-warps` to each of the three `fork_hc.py` build, run and check commands. The builder checks the selected revision. Keep the two executables, offsets and raw profiler files in separate scratch directories. The four-warp [timings](fork-4080-hc4.csv) and [counters](fork-4080-hc4-ncu.csv) compare generic and fixed code at the same width.

For each matrix, the probe fills the output with two different byte patterns and compares the quantized bytes, scale pairs and four FP32 tail values per row after the ordinary and specialized launches. The [timing table](fork-4080-hc.csv) alternates their order across 12 blocks. A cold graph rotates through all 80 matrices, more than twice L2 capacity. A warm graph reuses one. The eager comparison uses the same rotating pool. Each timing averages 50 iterations of 80 projections. The bandwidth checks count both bytes read and bytes written for copies. The [Nsight Compute sample](fork-4080-hc-ncu.csv) uses separate launches with cache flushing, pairing both kernels on each of the first 10 matrices.

For the targeted Compute Sanitizer checks, set `$warps` to match the probe. The filter below selects the fixed Q8_0 kernel without L2 eviction hints on this SM89 build. Check the mangled name again if the CUDA compiler or the source changes. Each `profile` run compares ten pairs. Racecheck covers only the first selected launch. Reject any log where the filter matched no kernels.

~~~powershell
$warps = 8
$gguf = 'models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
$obj = "$hcSource/build/sm89/CMakeFiles/seppia_kernels_dense.dir/src/kernels/dense/s8tc.cu.obj"
$dump = (cuobjdump --dump-resource-usage -arch sm_89 $obj) -join "`n"
$pattern = "s8tc_silu_q8_fused_kernel\S*DenseFormatE6ELb0ELi${warps}ELNS0_2l25EvictE0ELb1EEE"
$names = [regex]::Matches($dump, $pattern)
if ($names.Count -ne 1) { throw 'Inspect the kernel names for this build' }
foreach ($tool in 'memcheck', 'synccheck', 'racecheck') {
    $limits = @()
    if ($tool -eq 'racecheck') { $limits = @('--launch-count', '1') }
    compute-sanitizer --error-exitcode 9 --tool $tool --kernel-name ('kns=' + $names[0].Value) @limits "$scratch/hc.exe" $gguf "$scratch/offsets.txt" profile
    if ($LASTEXITCODE) { throw "$tool failed" }
}
~~~

## Repeat the sampled Nsight Systems captures

Build normal executables for `1cff9ab020add3a63c71c30699a7116f17050536` and `a7a92495cf6c1f0e6aaf8c5f477ef98ce6295294` with the same loop. Install the Python `nvtx` package and put `nsys` on PATH. Use a new trace folder. The profiler takes node and graph traces separately, verifies the seed-42 text hash and aligns the same 90 verification rounds on the two builds. The capture parser writes the two profiler CSVs, so work in a separate checkout.

~~~powershell
$traces = "$bins/sampled-traces"
New-Item -ItemType Directory -Path $traces | Out-Null
& $py scripts/fork_coding_profile.py $traces --sampled --sampled-builds $bins --suffix repro
& $py scripts/fork_coding_profile.py $traces --ordered --sampled-builds $bins --suffix repro
& $py scripts/fork_coding_profile.py $traces --grouped --sampled-builds $bins --suffix repro
& $py scripts/fork_coding_profile.py $traces --stacked --sampled-builds $bins --suffix repro
~~~

The last three commands profile arithmetic-matched pairs at 32K and 64K. `--ordered` uses `2a89d48`, `--grouped` uses `17d4bc3`, and `--stacked` uses `cc73018` with four warps. Each pair compares Control with Fast. The separate projection probe covers both reduction widths.

For each depth, the first node trace supplies a sequence of 12 committed row counts after the marker. The parser locates that sequence exactly once in each trace, then compares the digest of all 90 consecutive counts. It also verifies that each full response hash and verification-round count match the corresponding unprofiled run. A failed alignment requires a new capture. Keep profiling separate from the uninstrumented TPS measurements.

The [node report](fork-4080-current-nodes.csv) partitions each selector-to-selector interval using kernel start and end timestamps. Its first three timing columns count time with zero, one and multiple kernels in flight. They sum to the measured period up to rounding. The `*_solo_us` columns count time when a named kernel was the only active kernel. A gap can include memory transfers and trace overhead. Overlap can still consume bandwidth. Neither measurement predicts the gain from deleting an operation. The [graph report](fork-4080-current-graphs.csv) comes from a separate capture and counts API transfers around the accept decision.

See [the profiling instructions](fork-coding-reproduction.md) for Nsight Compute, the greedy traces, memory layouts and spill inspection. The published records omit private model output, profiler databases and cached prompts.
