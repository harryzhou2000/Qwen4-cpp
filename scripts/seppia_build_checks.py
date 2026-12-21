"""Recheck Seppia build, profiler and integration evidence without a CUDA host."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = (
    Path(__file__).resolve().parents[1] / "docs/benchmarks/coding/semantic-checkpoints"
)


def check_fp8_control(root, old):
    """One object file changes, with the same test and input in both runs."""
    data = json.loads((root / "sm89-fp8-470.json").read_bytes())
    assert data["base"] == old
    assert data["test_revision"] == "dc0c0767dc25ea3e7b65f2d40afb5e5dad3fa973"
    assert data["changed_source"] == "src/kernels/blas/blas.cpp"
    libraries = data["old_libraries"]
    blas = "libseppia_kernels_blas.a"
    assert len(libraries) == 21 and set(data["library_changes"]) == {blas}
    assert libraries[blas] != data["library_changes"][blas]
    assert data["binaries"]["blas"] != data["binaries"]["control"]
    cases = data["runs"]
    assert [c["block"] for c in cases] == [1, 1, 2, 2, 3, 3]
    assert [c["arm"] for c in cases] == [
        "control",
        "blas",
        "blas",
        "control",
        "control",
        "blas",
    ]
    for entry in cases:
        assert re.fullmatch("[a-f0-9]{64}", entry["log_sha256"])
        lines = entry["markers"]
        if entry["arm"] == "control":
            assert entry["exit"] == 1
            assert lines == ["FAIL fp8_gemm sm_89 M=128 row0 bit_diffs=266/272"]
        else:
            assert entry["exit"] == 0
            assert lines[0] == "PASS blas::fp8_gemm splitk invariance (272x8192, cc=89)"
            assert lines[1].startswith("kernels_quant_matrix: PASS")
        print("SM89 FP8", entry["block"], entry["arm"], lines[0])


def check_model_blas(checks, older):
    """Validate the Windows 35B control and the two fixed-reference cross-checks."""
    evidence = json.loads((ROOT / "sm89-model-470.json").read_bytes())
    report = evidence["unmodified"]
    plans = evidence["trace"]
    assert report["base"] == checks["revisions"]["checkpoints"] == plans["base"]
    assert (
        report["previous"]
        == plans["previous"]
        == "cf962b937fc8726d17662503078ddfbe3f9b09da"
    )
    assert (
        report["base_binary"]
        == checks["executables_sha256"]["checkpoints"]
        == plans["base_binary"]
    )
    assert report["library"] == plans["library"] == "seppia_kernels_blas.lib"
    assert report["other_libraries"] == plans["other_libraries"]
    assert (
        len(report["other_libraries"]) == 39
        and report["library"] not in report["other_libraries"]
    )
    assert report["prompts_sha256"] == checks["validation_prompts_sha256"]
    assert report["release_sha256"] == checks["validation_sha256"]["main"]
    assert report["prior_release_sha256"] == older["validation_sha256"]["main"]
    refs = report["records"]
    assert (
        refs["prior"]
        == refs["oldblas"]
        != refs["release"]
        == refs["newblas"]
        == checks["validation_ref_sha256"]
    )
    assert report["identical_record_pairs"] == ["release=newblas", "oldblas=prior"]
    assert (
        report["pinned_shas"]["oldblas"]["library"]
        != report["pinned_shas"]["newblas"]["library"]
    )
    tables = report["reports"]
    assert tables["oldblas-self"]["report_sha256"] == report["prior_release_sha256"]
    assert tables["newblas-self"]["report_sha256"] == report["release_sha256"]
    assert tables["newblas-self"] == tables["newblas-vs-release"]
    assert tables["oldblas-self"]["shapes"] == older["validation"]["main"]["shapes"]
    assert tables["newblas-self"]["shapes"] == checks["validation"]["main"]["shapes"]
    expected = {
        "oldblas-self": (27, 24, 92),
        "newblas-self": (27, 24, 96),
        "oldblas-vs-release": (26, 24, 96),
        "newblas-vs-oldblas": (26, 24, 96),
        "newblas-vs-release": (27, 24, 96),
    }
    assert set(tables) == set(expected)
    for name, row in tables.items():
        shapes = row["shapes"]
        assert row["pass"] == all(s["pass"] for s in shapes.values())
        counts = tuple(shapes[k]["top1_matches"] for k in ("m1", "m8", "r20"))
        assert counts == expected[name]
        for key, n in (("m1", 27), ("m8", 24), ("r20", 96)):
            shape = shapes[key]
            assert shape["stages"] == n
            assert shape["pass"] == (
                shape["top1_matches"] / n >= 0.99
                and shape["mean_kl"] <= 0.02
                and shape["max_kl"] <= 0.15
            )
        print(
            "BLAS",
            name,
            counts,
            "max M1 KL",
            shapes["m1"]["max_kl"],
            "pass",
            row["pass"],
        )
    rows0 = evidence["prompt_logits"]
    assert [r["prompt_length"] for r in rows0] == [46, 1481, 2977]
    assert [r["same_top1"] for r in rows0] == [True, False, True]
    assert [r["changed_decode_positions"] for r in rows0] == [0, 8, 0]
    assert rows0[0]["max_abs_diff"] == 0 and rows0[2]["max_abs_diff"] > 0
    assert rows0[1]["reference_margin"] == rows0[1]["candidate_margin"] == 0.375
    for label, k in (
        ("newblas-vs-oldblas", "kl_ref_candidate"),
        ("oldblas-vs-release", "kl_candidate_ref"),
    ):
        assert abs(rows0[1][k] - tables[label]["shapes"]["m1"]["max_kl"]) < 1e-9
    patch = Path(__file__).with_name("seppia_fp8_plan_470.patch")
    assert plans["patch_sha256"] == hashlib.sha256(patch.read_bytes()).hexdigest()
    for name in ("old", "new"):
        run = plans["reports"][name + "plan"]
        assert run["report_sha256"] == tables[name + "blas-vs-release"]["report_sha256"]
        rows1 = run["plans"]
        assert rows1 and all(min(row["m"], row["n"], row["k"]) > 0 for row in rows1)
        assert all(
            all(isinstance(x, int) and x >= 0 for x in r.values()) for r in rows1
        )
        split = [r for r in rows1 if r["split_k"] > 1]
        print(name, "FP8 heuristic choices", len(rows1), "split-K > 1", len(split))
    old, new = (plans["reports"][a]["plans"] for a in ("oldplan", "newplan"))

    def signature(row):
        return row["m"], row["n"], row["k"]

    assert len(old) == len(new) == len(set(map(signature, new))) == 21
    assert list(map(signature, old)) == list(map(signature, new))
    changed = {
        signature(a): a["split_k"] for a, b in zip(old, new, strict=True) if a != b
    }
    assert changed == {(1488, 272, 8192): 2, (944, 272, 8192): 3, (944, 512, 2048): 2}
    assert all(r["split_k"] == 1 for r in new)
    ablation = evidence["shape_control"]
    assert ablation["target"] == [1488, 272, 8192]
    assert ablation["other_libraries"] == report["other_libraries"]
    assert ablation["base_binary"] == report["base_binary"]
    records = ablation["per_case_logit_sha256"]
    a, b = records["oldblas"], records["newblas"]
    assert len(a) == len(b) == 3 and a[0] == b[0] and a[1] != b[1] and a[2] != b[2]
    assert records["onlyhc"] == [a[0], b[1], a[2]]
    assert records["otherhc"] == [b[0], a[1], b[2]]
    assert evidence["weight_shapes"] == [
        {
            "name": f"blk.*.hc_{part}_down_inject.weight",
            "dimensions": [8192, 260],
            "gguf_type": 8,
            "count": 40,
        }
        for part in ("attn", "ffn")
    ]
    print(
        "Three configuration changes",
        changed,
        "prompt 2 follows the 1488 x 272 x 8192 choice",
    )


def check_integration(root):
    """Verify later build receipts independently from the #457 timing data."""
    checks = json.loads((root / "integration-467.json").read_bytes())
    for version in ("470", "477", "478"):
        extra = json.loads((root / f"integration-{version}.json").read_bytes())
        assert set(extra) == {version}
        checks.update(extra)
    pins = (root / "reproduce-428.md").read_text(encoding="utf-8")
    replay = hashlib.sha256((root / "cpu-428.json").read_bytes()).hexdigest()
    check_fp8_control(root, checks["467"]["builds"]["main"]["revision"])
    patch = Path(__file__).with_name("seppia_seal_failure_428.patch")
    for version in ("460", "467", "470", "477", "478"):
        case = checks[version]
        assert case["architecture"] == "sm_89" and case["cuda"] == "13.4"
        assert case["replay_sha256"] == replay
        failure = case["injected_failure"]
        assert failure["patch_sha256"] == hashlib.sha256(patch.read_bytes()).hexdigest()
        assert "checkpoint_slots_used == 0 (got 1 vs 0)" in failure["stock"]
        print(version, "injected failure on main", failure["stock"])
        assert set(case["builds"]) == {"main", "prefill", "checkpoints", "rollback"}
        for name, build in case["builds"].items():
            assert build["revision"] in pins and build["tree"] in pins
            if name in ("checkpoints", "rollback"):
                loop = build["engine_loop"]
                assert (loop["tests"], loop["repeat"]) == (1, 30)
            if name == "rollback":
                continue
            if name != "main":
                assert build["patch_id"] in pins
                if version == "478":
                    # The KV changes in upstream #478 alter the diff context.
                    assert build["production_u0_patch_id"] in pins
                    assert (
                        build["production_u0_patch_id"]
                        == {
                            "prefill": "c1855d9e5676c1dd53efd807c23ca26630035da3",
                            "checkpoints": "1c4bc3d1b198ced99b5f67c99aa859b7e00d1831",
                        }[name]
                    )
                if version != "478" or name == "prefill":
                    assert (
                        build["patch_id"] == checks["460"]["builds"][name]["patch_id"]
                    )
                else:
                    assert (
                        build["patch_id"] == "76eeb6b3a55d893a6021108e5c37e76f615ecf2a"
                    )
                assert set(build["lint_sha256"]) == {"style", "touched", "perf"}
            assert (build["cpu"]["tests"], build["cpu"]["repeat"]) == (77, 2)
            assert (build["mt"]["tests"], build["mt"]["repeat"]) == (39, 5)
            scan = build["cuda"]
            assert scan["arches"] == ["sm_89"] and scan["total_entries"] > 0
            reach = build["reachability"]
            assert reach["rc"] == int(bool(reach["new"] or reach["stale"]))
            if version != "460":
                assert case["runtime"]["kernel"].endswith("WSL2")
                expected = {"qwen4_mtp_batch"}
                if version in ("470", "477", "478"):
                    expected.add("kernels_quant_matrix")
                if name == "prefill":
                    expected.add("nn_moe_prefill")
                assert build["runtime_binaries"].keys() == expected
                assert build["runtime_tests"].keys() == expected
                for suite, result in build["runtime_tests"].items():
                    assert re.fullmatch(
                        "[a-f0-9]{64}", build["runtime_binaries"][suite]
                    )
                    output = "\n".join(result["lines"]) + "\n"
                    assert (
                        hashlib.sha256(output.encode()).hexdigest()
                        == result["log_sha256"]
                    )
                    assert result["exit"] == 0 and suite + ": PASS" in output
                    if suite == "qwen4_mtp_batch":
                        assert "fast=0, VramScope clean" in output
                    lines = result["lines"]
                    if suite == "kernels_quant_matrix":
                        line = "PASS blas::fp8_gemm splitk invariance (272x8192, cc=89)"
                        assert line in lines and all("FAIL" not in x for x in lines)
                        lines = [line, lines[-1]]
                    print(version, name, "4080 WSL2", *lines)
            print(
                version,
                name,
                build["revision"][:8],
                "CPU 77 x 2, MT 39 x 5",
                "hot spills",
                scan["hot_spill_count"],
                "new unreachable kernels",
                len(reach["new"]),
                "stale entries",
                len(reach["stale"]),
            )


def check_overlap_fixture(linux, patches):
    """Report the original assertion separately from the controlled scheduling probe."""
    probe = linux["overlap_fixture"]
    assert probe["patch_sha256"] == patches["seppia_overlap_order_448.patch"]
    print("Initial TSan run", linux["tsan"]["prior_failure"])
    for name, trial in probe["launches"].items():
        failures = trial["failures"]
        assert trial["passes"] + len(failures) == 100
        assert all(1 <= row["trial"] <= 100 for row in failures)
        print("Fresh engine_loop launches", name, trial["passes"], "/ 100", failures)
    for mode, rows in probe["delay_cases"].items():
        assert len(rows) == 10
        assert all((r["exit_code"] == 0) == r["fourth_threw"] for r in rows)
        assert all(not r["poisoned_solo"] or r["solo_calls"] > 0 for r in rows)
        print(
            "Delayed peers (ms)",
            probe["delay_ms"],
            mode,
            "passed",
            sum(r["exit_code"] == 0 for r in rows),
            "tag 44 in solo decode",
            sum(r["poisoned_solo"] for r in rows),
        )


def check_profiler_sampling(probe):
    """Verify the short CPU fixtures independently of the model profiles."""
    body = (ROOT / "reproduce-428.md").read_text(encoding="utf-8")
    body = body.split("### Repeating six short profiler cases\n")[1]
    script = body.split("cat >\"$probe\" <<'PY'\n")[1].split("\nPY\n")[0]
    names = ("B11", "B14", "D24", "D25", "D26", "D27")
    if "D28" in probe["host"]:
        names += ("D28",)
        script = script.replace('"D26", "D27"', '"D26", "D27", "D28"').replace(
            'else "peak_fds"', 'else "peak_threads" if cid == "D28" else "peak_fds"'
        )
    assert (
        hashlib.sha256((script + "\n").encode()).hexdigest() == probe["script_sha256"]
    )
    for mode in ("host", "pidns"):
        cases = probe[mode]
        print(
            "Profiler", mode, "visible PIDs", cases["pids"], "scan ms", cases["scan_ms"]
        )
        assert set(cases) == {"scan_ms", "pids", *names}
        for name in names:
            observations = cases[name]
            assert len(observations) == 10
            passed, counter = zip(*observations)
            assert all(isinstance(item, bool) for item in passed)
            assert all(isinstance(item, int) and item >= 0 for item in counter)
            print(
                name, sum(passed), "/ 10 detected, counter", min(counter), max(counter)
            )


def check_builds_and_profiles(checks):
    """Keep local compiler and profiler failures visible alongside timings."""
    builds = checks["builds"]
    for arm, plan in checks["placement_vs_runtime"].items():
        print(
            arm,
            "placement estimate",
            plan["placement_checkpoints"],
            "requested",
            plan["requested"],
            "fitted",
            plan["fitted_checkpoints"],
        )
        assert plan["active"] == 1
        assert plan["fitted_checkpoints"] == (4 if arm == "checkpoints" else 1)
    patches = checks["diagnostic_patch_sha256"]
    assert patches["seppia_seal_failure_428.patch"] == checks["failure_patch_sha256"]
    for name, digest in patches.items():
        patch = Path(__file__).with_name(name)
        assert hashlib.sha256(patch.read_bytes()).hexdigest() == digest, name
    for arm, rev in checks["revisions"].items():
        linux, windows = (builds[os_name][arm] for os_name in ("linux", "windows"))
        assert linux["revision"] == windows["revision"] == rev
        counts = checks["linux_gates"]
        cpu = linux["cpu_gate"]
        assert cpu["cpu"] == counts["cpu"]
        assert cpu["multithreaded"] == counts["mt_times_5"] and cpu["repetitions"] == 5
        if arm != "main":
            assert checks["audit"][arm]["revision"] == rev
            assert linux["asan_lsan_ubsan"]["cpu"] == counts["asan_lsan_ubsan_prs"]
            tsan = linux["tsan"]
            assert tsan["cpu"] == counts["tsan_prs"]
            assert tsan["multithreaded"] == counts["tsan_mt_times_5_prs"]
            assert tsan["repetitions"] == 5
        assert windows["cli_sha256"] == checks["executables_sha256"][arm]
        assert (
            linux["cuda134"]["89"]["cli_sha256"] == checks["linux_binaries_sha256"][arm]
        )
        spills = {
            arch: result["hot_spill_count"] for arch, result in linux["cuda134"].items()
        }
        if "cuda128" in linux:
            spills["89 (12.8)"] = linux["cuda128"]["hot_spill_count"]
        print(arm, "Linux CPU", linux["cpu_gate"], "hot spills", spills)
        if sampling := linux.get("sampling_trials"):
            check_profiler_sampling(sampling)
        if attempts := linux["cpu_gate"].get("combined_attempts"):
            print(arm, "combined CPU gate misses", [a["misses"] for a in attempts])
            assert all(a["passed"] == (not a["misses"]) for a in attempts)
        if isolated := linux["cpu_gate"].get("pid_namespace"):
            print(arm, "PID namespace diagnostic", isolated)
            assert isolated["b14_writes"] == 12000
            assert isolated["failures"] == [
                "D29",
                "E31",
                "E32",
                "E33",
                "E34",
                "F40",
                "N03",
            ]
        for env, test in linux.get("b14", {}).items():
            writes = test["writes"]
            assert len(writes) == 10
            print(
                "B14",
                env,
                "visible PIDs",
                test["pids"],
                "median scan ms",
                test["scan_ms"],
                "detections",
                sum(w > 3000 for w in writes),
                "of",
                len(writes),
            )
        if vmm := windows.get("vmm_elastic_roundtrip"):
            assert vmm["mode"] == "--fast" and vmm["skipped_oom_injection"]
            print(arm, "Windows VMM roundtrip, fast mode", vmm["passed"])
        if "kernel_check" in linux:
            dead = linux["kernel_check"]
            assert dead["stats"]["total_kernel_instantiations"] > 0
            assert dead["rc"] == int(bool(dead["new"] or dead["stale"]))
            print(arm, "unused kernels", dead["new"], "stale entries", dead["stale"])
        if "focused_only" in builds:
            assert builds["focused_only"] is True
            assert "kernel_check" in linux
            assert "l0" not in windows
            suites = ("cpu", "focused", "scratch_context")
            for key, count in zip(suites, (counts["cpu"], 5, 2)):
                assert windows[key]["tests"] == count
                assert not windows[key]["failures"] and not windows[key]["skipped"]
        else:
            suites = ("cpu", "l0", "scratch_context")
        for suite in suites:
            if suite == "scratch_context" and suite not in windows:
                continue
            gate = windows[suite]
            print(
                arm,
                "Windows",
                suite,
                gate["tests"],
                "failed",
                gate["failures"],
                "skipped",
                gate["skipped"],
            )
    if "overlap_fixture" in builds["linux"]["checkpoints"]:
        check_overlap_fixture(builds["linux"]["checkpoints"], patches)
    if pipes := builds.get("l0_named_pipes"):
        assert pipes["finished"] and pipes["samples"] > 0
        assert 0 < pipes["test_names"] <= pipes["test_launches"]
        print("Sampled Windows test processes", pipes)
    for suite in ("prefill_l0_sanitizers", "focused_l0_sanitizers"):
        if suite in builds:
            print(suite, builds[suite]["summary"], builds[suite]["issues"])
    if pilot := builds.get("wsl_cpu_profiler_selftest"):
        assert pilot["detected"] + len(pilot["misses"]) == pilot["tests"]
        assert pilot["revision"] == checks["revisions"]["main"]
        print("WSL profiler self-test", pilot["misses"], pilot["detected_writes"])
    if dma := builds.get("dma_diagnostic"):
        assert dma["archive_sha256"] == builds["linux"]["main"]["archive_sha256"]
        for variant, data in dma["tests"].items():
            for test, attempts in data["runs"].items():
                assert len(attempts) == 3
                assert all((a["rc"] == 0) == (a["result"] == "pass") for a in attempts)
                print(
                    "DMA", variant, test, dict(Counter(a["result"] for a in attempts))
                )
    if compat := builds.get("compatibility_443"):
        assert compat["replay_sha256"] == checks["linux_gates"]["public_fixture_sha256"]
        assert compat["trees"]["base"]["commit"].startswith("d7bd46d")
        assert compat["trees"]["ck"]["commit"] == checks["revisions"]["checkpoints"]
        assert compat["trees"]["db"]["commit"] == checks["revisions"]["prefill"]
        for name, result in compat["cpu"].items():
            print(
                "#443 CPU",
                name,
                result["cpu"],
                "MT",
                result["mt"],
                "x",
                result["repeat"],
            )
        print("#443 injected failure", compat["injected_main"]["failure"])
        print(
            "#443 standalone",
            compat["standalone_attempts"],
            "fork",
            compat["fork_attempt"],
        )
        for name, trials in compat["interleaved"].items():
            assert trials["passes"] + len(trials["failures"]) == 50
            print(
                "#443 engine_loop", name, trials["passes"], "/ 50", trials["failures"]
            )
    if compat := builds.get("compatibility_446"):
        wave = builds["calibrated_identity_446"]
        assert compat["replay_sha256"] == checks["linux_gates"]["public_fixture_sha256"]
        assert compat["trees"]["base"]["commit"] == wave["script_revision"]
        assert compat["script_sha256"] == wave["script_sha256"]
        assert wave["limit_nats"] == 0.15
        assert wave["builds"].keys() == checks["revisions"].keys()
        print("#446 CPU and multithreaded tests", compat["cpu"])
        print("#446 injected failure", compat["injected_main"]["failure"])
        for arm, result in wave["builds"].items():
            assert result["executable_sha256"] == checks["executables_sha256"][arm]
            assert len(result["exact"]) == 4
            exact = sum(result["exact"].values())
            flips = result["accepted_near_ties"]
            assert all(0 <= f["gap_nats"] <= wave["limit_nats"] for f in flips)
            assert exact + len(flips) <= 4
            if result["checks"]["batch"] == "PASS":
                assert exact + len(flips) == 4
            print(
                "#446 gate on #442",
                arm,
                "exact",
                exact,
                "accepted near ties",
                [f["gap_nats"] for f in flips],
                "overall",
                result["passed"],
            )
    if builds.get("focused_only"):
        assert all("cuda128" in a for a in builds["linux"].values())
    else:
        print(
            "Windows 12.8 hot spills",
            builds["cuda128_windows_spills"]["hot_spill_count"],
        )
    native = builds["cuda135_windows_spills"]
    assert (
        native["report_sha256"]
        == checks["windows_gates"]["native_cuda135_spill_report_sha256"]
    )
    assert native["hot_spill_count"] == len(native["hot_kernels"])
    print("Windows 13.5 hot spills", native["hot_kernels"])
    print("Memory guard stops", checks["guarded_attempts"])
    print("Interrupted before completion", checks["interrupted_runs"])
    for name, report in checks["nsys"].items():
        assert report["rounds"] > 0 and report["api"]["has_runtime_table"]
        assert report["passed"] == (not report["violations"])
        if name.startswith("decode-"):
            workload = report["workload"]
            assert workload["requests"] == workload["concurrency"] == 1
            assert workload["generated_tokens"] == 128 and workload["spec_rounds"] == 0
            assert "prefilled=37 generated=128 " in report["perf"]
            assert (report["gate_exit_code"] == 0) == report["strict_pass"]
            print(name, report["ple"], "graph launches", report["api"]["graph_launch"])
        diff = report["baseline_diff"]
        if diff:
            assert diff["max_regress_pct"] == 3
            assert diff["passed"] == (not diff["regressions"])
        assert report["strict_pass"] == (
            report["passed"] and (not diff or diff["passed"])
        )
        print(
            name,
            "strict",
            report["strict_pass"],
            "ms/round",
            report["wall_ms_per_round"],
            "violations",
            [v["gate"] for v in report["violations"]],
            "regressions",
            [r["name"] for r in diff["regressions"]] if diff else [],
        )


def compare_identity_repeats(repeats):
    """A letter denotes one exact answer within that prompt's column."""
    series = defaultdict(list)
    blocks = defaultdict(dict)
    order = defaultdict(str)
    initials = {"main": "m", "prefill": "p", "checkpoints": "c"}
    for row in repeats["rows"]:
        arm, block = row["arm"], row["block"]
        assert arm not in blocks[block] and len(row["batch"]) == len(row["solo"]) == 4
        assert (row["checks"]["batch"] == "PASS") == (
            row["same_length"] and row["same_finish"] and row["batch"] == row["solo"]
        )
        order[block] += initials[arm]
        blocks[block][arm] = row["batch"]
        series[arm].append(row)
    assert len(blocks) == len(set(order.values())) == 6
    assert list(order.values()) == repeats["orders"]
    assert all(set(block) == set(initials) for block in blocks.values())
    for arm, runs in series.items():
        solo = sum(r["solo"].count("A") for r in runs)
        batch = sum(
            x == y for r in runs for x, y in zip(r["batch"], r["solo"], strict=True)
        )
        same = sum(
            x == y
            for b in blocks.values()
            for x, y in zip(b[arm], b["main"], strict=True)
        )
        repeated = [
            sum(x == y for x, y in zip(a["batch"], b["batch"], strict=True))
            for a, b in combinations(runs, 2)
        ]
        print(
            arm,
            "C4 patterns",
            dict(Counter(r["batch"] for r in runs)),
            "solo vs first main",
            solo,
            "C4 vs solo",
            batch,
            "C4 vs paired main",
            same,
            "of",
            4 * len(runs),
            "long equal",
            sum(r["long_match"] for r in runs),
            "C4 vs other launches of same build",
            sum(repeated),
            "of",
            4 * len(repeated),
            "identical waves",
            repeated.count(4),
            "of",
            len(repeated),
        )


def check_tier_reuse(root):
    """Recompute the exact #478 hit threshold from the six raw requests."""
    data = json.loads((root / "a100-478-kv.json").read_bytes())
    script = Path(__file__).with_name("seppia_kv_reuse.py")
    assert data["script_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert data["selftest"] == "PASS test_check_serve_identity (12/12)"
    for name in ("a100-478-bench.csv", "a100-478-perf.txt"):
        assert data[name] == hashlib.sha256((root / name).read_bytes()).hexdigest()
    assert data["hardware"]["cc"] == "sm_80"
    assert data["hardware"]["gpu"] == "NVIDIA A100 80GB PCIe"
    for prefix in ("a100-478", "a100-470-host", "a100-478-host"):
        for suffix in ("branch.json", "public-time.csv"):
            name = f"{prefix}-{suffix}"
            assert data[name] == hashlib.sha256((root / name).read_bytes()).hexdigest()
    first = json.loads((root / "a100-470-checks.json").read_bytes())
    weights = json.loads((root / "rtx4080-470-checks.json").read_bytes())["weights"]
    assert data["weights_sha256"] == {w["name"]: w["sha256"] for w in weights["shards"]}
    assert len(data["runs"]) == 8
    reference = data["runs"]["kv-base470-off"]["turns"]
    pins = {
        v: json.loads((root / f"integration-{v}.json").read_bytes())[v]["builds"]
        for v in ("470", "478")
    }
    for v, builds in pins.items():
        for arm, code in (("main", "base"), ("checkpoints", "ck")):
            binary = data["builds"][v][arm]
            for key in ("revision", "tree"):
                assert binary[key] == builds[arm][key]
            if v == "470":
                assert binary["binary_sha256"] == first["builds"][arm]["binary_sha256"]
            assert binary["strict_exit"] == int(bool(binary["hot_spills"]))
            for host in ("off", "4G"):
                label = f"kv-{code}{v}-{host}"
                test = data["runs"][label]
                assert test["binary_sha256"] == binary["binary_sha256"]
                assert (
                    test["gate_sha256"]
                    == "4019b02752130241d204dd3513b63150c420a93f07b8d85f50982f9e296d17dd"
                )
                config = test["config"]
                assert config[config.index("--kv-host-budget") + 1] == host
                assert config[config.index("--kv-disk") + 1] == "off"
                assert config[config.index("--kv-grow") + 1] == "on"
                assert config[config.index("--max-batch") + 1] == "1"
                assert ("--checkpoint-slots" in config) == (arm == "checkpoints")
                assert test["pool"] == {
                    "active": 1,
                    "states": 1 if arm == "main" else 4,
                    "mapped": 128,
                    "reserved": 1024,
                }
                rows = test["turns"]
                assert list(rows) == ["s1", "s2", "a1", "b1", "a2", "b2"]
                assert all(
                    row["text_sha256"] == reference[name]["text_sha256"]
                    for name, row in rows.items()
                )
                assert [r["prompt_tokens"] for r in rows.values()] == [
                    11092,
                    11133,
                    10887,
                    10887,
                    10928,
                    10928,
                ]
                assert all(r["completion_tokens"] == 24 for r in rows.values())
                restored = v == "478" and host == "4G"
                assert rows["s2"]["cached_tokens"] == 11088
                for name in ("a2", "b2"):
                    assert rows[name]["cached_tokens"] == (10880 if restored else 0)
                    assert rows[name]["reuse"] == ("parked" if restored else "none")
                assert all(
                    0 <= s["cached_tokens"] <= s["prompt_tokens"]
                    and s["completion_tokens"] > 0
                    for s in rows.values()
                )
                hits = []
                for prefix, step in (("s", "single"), ("a", "alt_a2"), ("b", "alt_b2")):
                    n = rows[prefix + "1"]["prompt_tokens"]
                    second = rows[prefix + "2"]
                    k = second["cached_tokens"]
                    hit = n > 2048 and k >= n // 2 and second["reuse"] != "none"
                    assert test["checks"]["kv_reuse_" + step] == (
                        "PASS" if hit else "FAIL"
                    )
                    hits.append((k, second["reuse"], hit))
                assert test["passed"] == all(s[2] for s in hits)
                assert test["checks"]["kv_reuse"] == (
                    "PASS" if test["passed"] else "FAIL"
                )
                print(label, "S2, A2, B2", *hits)
    assert data["profiler_sha256"] == first["profiler_sha256"]
    assert data["dataset_sha256"] == first["dataset_sha256"]
    assert set(data["profiles"]) == {"main", "checkpoints", "prefill"}
    for arm, profiles in data["profiles"].items():
        build = data["builds"]["478"][arm]
        assert all(build[key] == pins["478"][arm][key] for key in ("revision", "tree"))
        assert build["strict_exit"] == int(bool(build["hot_spills"]))
        assert set(profiles) == {"8192", "27648"}
        for profile in profiles.values():
            runs = profile["runs"]
            assert [r["label"] for r in runs] == ["cold", "warm-1"]
            assert profile["passed"] == all(
                r["exit_code"] == 0
                and not r["timed_out"]
                and not r["failures"]
                and r["vram_leak_mb"] == 0
                and not r["oom_killed"]
                and not r["orphan_count"]
                for r in runs
            )
    return {
        "builds": data["builds"]["478"],
        "profiles": data["profiles"],
        "timed_runs": data["timed_runs"],
    }
