"""CPU-only regression checks for the NC3 benchmark evidence."""

import json
import tempfile
import unittest
from pathlib import Path

import nc3_bench as bench
import nc3_chart as chart
import nc3_compare as compare
import nc3_exllama as exl
import nc3_exllama_report as exl_report


class Evidence(unittest.TestCase):
    def test_windows_reserve_only_terminates_this_benchmark(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.Popen") as spawn:
            child = spawn.return_value.__enter__.return_value
            child.poll.side_effect = [None, 1]
            with (
                patch.object(
                    bench, "windows_headroom", side_effect=[(24, 40), (1.1, 35)]
                ),
                self.assertRaises(bench.MemoryPressure),
                patch("builtins.print"),
            ):
                bench.launch(
                    ["test"],
                    Path(tmp) / "log",
                    22,
                    reserve_gib=1.25,
                    single_attempt=True,
                )
            child.terminate.assert_called_once()
            child.wait.assert_called_once()
            child.kill.assert_not_called()

    def test_direct_generator_accounting(self):
        request = {"name": "a", "prompt_ids": [99, 31], "max_tokens": 5}
        row = {
            "name": "a",
            "prompt": 2,
            "prompt_sha256": exl.key(request["prompt_ids"]),
            "cached": 0,
            "fresh": 2,
            "token_ids": [5, 8, 11],
            "first_chunk": 2,
            "generated": 3,
            "eos": "stop_token",
            "ttft_s": 0.5,
            "decode_s": 0.125,
            "total_s": 0.625,
            "accepted": 1,
            "rejected": 2,
        }
        self.assertEqual(exl_report.check_result(row, request, True), 8.0)
        with self.assertRaises(ValueError):
            exl_report.check_result(row, request, False)
        for field, value in [
            ("eos", "max_new_tokens"),
            ("token_ids", [11, 1, 11]),
            ("prompt_sha256", "stale"),
            ("total_s", 0.126),
            ("accepted", 8),
            ("first_chunk", 3),
            ("cached", 1),
            ("generated", 7),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                exl_report.check_result({**row, field: value}, request, True)

    def test_program_cache_identity(self):
        from unittest.mock import patch

        from he_grade import IMAGE

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("he_grade.grade", return_value="assertion") as grader,
        ):
            directory = Path(tmp)
            program = "assert False"
            key = bench.digest(program.encode())
            path = directory / (key + ".json")
            bench.save(path, {"image": IMAGE, "result": "pass", "program": "different"})
            self.assertEqual(
                bench.grade_program(program, directory), (key, "assertion")
            )
            self.assertEqual(
                bench.grade_program(program, directory), (key, "assertion")
            )
            grader.assert_called_once_with(program)
            bench.save(path, {"image": "different", "result": "pass", "program": key})
            self.assertEqual(
                bench.grade_program(program, directory), (key, "assertion")
            )
            self.assertEqual(grader.call_count, 2)

    def test_first_difference(self):
        for left, right, index in [
            ([], [], None),
            ([3, 1], [3, 1], None),
            ([3, 1], [3, 2], 1),
            ([], [0], 0),
            ([3, 1], [3], 1),
        ]:
            self.assertEqual(compare.first_diff(left, right), index)

    def test_runtime(self):
        args = [
            "--vram-budget",
            "15360mb",
            "--moe-host-budget",
            "1024mb",
            "--drafter",
            "dflash2",
            "--quant",
            "draft=int8",
        ]
        log = """
nemotronh: gpu_expert_slots=1850 spilled_layers=11 min_live=28 pinned_expert_bytes=828116992 expert_stage_bytes=331481088 expert_payload_bytes=7127433216 expert_backing=window
dflash2: loaded 5 layers, block=8, ring=2048, format=int8 (proj=int8, ctx=int8), codebooks=host(65.0 MiB), scratch=27.79 MiB, heap=492.1 MiB
nemotronh: expert_cache_hits=87 expert_cache_misses=15
        """
        env = {"SEPPIA_DFLASH2_HOST_CODEBOOKS": "1"}
        cfg = bench.run_config(args, log, env)
        self.assertEqual(cfg["draft_heap_mib"], 492.1)
        self.assertEqual(cfg["expert_backing"], "window")
        self.assertEqual(cfg["min_live"], 28)
        self.assertEqual(cfg["cache_misses"], 15)
        for old, new in [
            ("spilled_layers=11", "spilled_layers=0"),
            ("min_live=28", "min_live=6"),
            ("proj=int8", "proj=bf16"),
            ("ctx=int8", "ctx=bf16"),
            ("codebooks=host", "codebooks=vram"),
            ("misses=15", "misses=0"),
            ("pinned_expert_bytes=828116992", "pinned_expert_bytes=2200000000"),
        ]:
            with self.subTest(change=old), self.assertRaises(ValueError):
                bench.run_config(args, log.replace(old, new), env)
        with self.assertRaises(ValueError):
            bench.run_config(args, "")
        with self.assertRaises(ValueError):
            bench.run_config([], log, env)
        self.assertEqual(bench.run_config([], ""), {})

    def test_reject_incomplete_trace_and_failed_replay(self):
        # The saved reference's verified digest is bound to complete float32 rows.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid"
            path.write_bytes(b"partial")
            with self.assertRaises(ValueError):
                compare.proof_summary([f"x={path}"], [])
            path.write_text(json.dumps({"pass": False}))
            with self.assertRaises(ValueError):
                compare.proof_summary([], [f"x={path}"])

    def test_pilot_replay_must_cover_every_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "verify.json"
            pilot = {
                "items": [
                    {"name": "x", "token_ids": [1, 2]},
                    {"name": "y", "token_ids": [3]},
                ]
            }
            cases = [
                {
                    "name": k,
                    "tokens": n,
                    "non_argmax": 0,
                    "max_gap": 0,
                    "first_diff": -1,
                }
                for k, n in [("x", 2), ("y", 1)]
            ]
            replay = {
                "cases": cases,
                "tokens": 3,
                "tie_margin": 0,
                "pass": True,
                "non_argmax": 0,
                "max_gap": 0,
            }
            path.write_text(json.dumps(replay))
            compare.proof_summary([], [f"x={path}"], pilot=pilot)
            cases[0]["tokens"], cases[1]["tokens"] = 1, 2
            path.write_text(json.dumps(replay))
            with self.assertRaises(ValueError):
                compare.proof_summary([], [f"x={path}"], pilot=pilot)

    def test_chart_accepts_early_eos_only_when_ids_match(self):
        trials = {}
        for arm in ("resident", "dflash", "spill", "combined"):
            trials[arm] = {
                "binary": "test",
                "draft": "dflash2" if arm in ("dflash", "combined") else "none",
                "cap": "15360mb" if arm in ("spill", "combined") else None,
                "django": [
                    {
                        "case": key,
                        "ttft_s": 1,
                        "tps": 2,
                        "restore": 64,
                        "fresh": 16,
                        "n": 686,
                        "token_sha256": "a" * 64,
                        "matched": True,
                    }
                    for key in chart.CASES
                ],
            }
        self.assertIn("<svg", chart.render({"trials": trials}))
        trials["resident-b"] = trials["resident"]
        with self.assertRaises(ValueError):
            chart.render({"trials": trials})
        for arm in ("resident", "dflash", "spill", "combined"):
            for suffix in ("b", "c"):
                trials[f"{arm}-{suffix}"] = trials[arm]
        self.assertIn("Medians of 3", chart.render({"trials": trials}))
        trials["hybrid-b"] = dict(trials["resident"], draft="hybrid")
        with self.assertRaises(ValueError):
            chart.render({"trials": trials})
        for arm in ("suffix", "hybrid"):
            for suffix in ("", "-b", "-c"):
                trials[arm + suffix] = dict(trials["resident"], draft=arm)
        self.assertIn("+ Hybrid", chart.render({"trials": trials}))
        trials["suffix-c"]["draft"] = "dflash2"
        with self.assertRaises(ValueError):
            chart.render({"trials": trials})
        trials["suffix-c"]["draft"] = "suffix"
        trials["spill"]["django"][1]["token_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            chart.render({"trials": trials})

    def test_placement_chart_requires_same_device_policy_and_continuation(self):
        case = {
            "case": "branch64",
            "matched": True,
            "restore": 64000,
            "fresh": 8000,
            "n": 686,
            "token_sha256": "a" * 64,
            "ttft_s": 2.5,
            "tps": 160.0,
        }
        target = {
            "binary": "pr",
            "cap": None,
            "draft": "none",
            "precision": None,
            "pinned_limit": None,
            "confidence": "default",
            "django": [case],
        }
        draft = dict(target, draft="dflash2", precision="bf16", django=[case.copy()])
        summary = {
            "reference_binary": "pr",
            "trials": {"resident": target, "dflash": draft},
        }
        self.assertIn("64K cache", chart.placement(summary, "branch64"))
        repeats = {
            **summary["trials"],
            "resident-b": dict(target, django=[dict(case, tps=140.0)]),
            "resident-c": dict(target, django=[dict(case, tps=150.0)]),
            "dflash-b": dict(draft, django=[dict(case, tps=134.0)]),
        }
        uneven = dict(summary, trials=repeats)
        with self.assertRaisesRegex(ValueError, "Incomplete pair"):
            chart.placement(uneven, "branch64")
        svg = chart.placement(uneven, "branch64", observed_counts=True)
        self.assertIn("n=3/2", svg)
        self.assertIn(">150.0</text>", svg)
        self.assertIn(">147.0</text>", svg)
        repeats["dflash-b"]["django"][0]["token_sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            chart.placement(uneven, "branch64", observed_counts=True)
        del repeats["resident-b"]
        with self.assertRaisesRegex(ValueError, "intervening"):
            chart.placement(uneven, "branch64", observed_counts=True)
        draft["pinned_limit"] = "1024mb"
        with self.assertRaises(ValueError):
            chart.placement(summary, "branch64")
        draft["pinned_limit"] = None
        draft["django"][0]["token_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            chart.placement(summary, "branch64")

    def test_spec_proof_requires_warm_replay(self):
        lines = """gpu_expert_slots=2000 spilled_layers=10 min_live=26
dflash2: loaded 5 layers, block=8, ring=2048, format=bf16 (proj=bf16, ctx=bf16), codebooks=vram
rounds=3 proposed=6 accepted=3 zero=1 partial=1 full=1
warm verifier captures=0 replays=3
parked prefix=512 branch=536 matched=32
model_spec_nemotronh: PASS (1 ms)
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.log"
            path.write_text(lines)
            self.assertEqual(compare.spec_proof(path)["spec"]["accepted"], 3)
            for change in ("captures=1 replays=3", "captures=0 replays=1"):
                path.write_text(lines.replace("captures=0 replays=3", change))
                with self.assertRaises(ValueError):
                    compare.spec_proof(path)


if __name__ == "__main__":
    unittest.main()
