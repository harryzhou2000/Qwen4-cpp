"""CPU-only regression checks for the NC3 benchmark evidence."""

import json
import tempfile
import unittest
from pathlib import Path

import nc3_bench as bench
import nc3_compare as compare


class Evidence(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
