"""Measure DFlash2 tree proposal coverage. The padded verifier has oracle ordering."""

import argparse
import json

from build_replay import WORK
from coding_bench import inputs
from profile_32k_export import write
from replay_django import SOURCES, benchmark

ROOT = WORK / "tree-probe"


def run(cases, export):
    rows = []
    ROOT.mkdir(exist_ok=True, parents=True)
    data = None if export else inputs()
    for case in cases:
        if not export:
            benchmark(case, "proposal", SOURCES, data, ROOT, seppia_variant=True)
        folder = ROOT / f"proposal-{case}_seppia-dflash2-7"
        records = json.loads((folder / "rows.json").read_bytes())
        for source, r in zip(SOURCES, records, strict=True):
            assert r["engine"] == case and r["source"] == source
            assert 0 < r["lookup_rounds"] <= r["branched_rounds"] <= r["rounds"]
            # Never publish elapsed time from a verifier that knows the winning
            # path in advance. The two counter fields count side paths and trees.
            rows.append(
                {
                    "policy": "cost" if case == "canopy" else "fixed",
                    "source": source,
                    **{
                        k: r[k]
                        for k in (
                            "prompt",
                            "cached",
                            "tokens",
                            "rounds",
                            "verified_rows",
                            "branched_rounds",
                        )
                    },
                    "side_hits": r["lookup_rounds"],
                    **{k: r[k] for k in ("advance", "text_sha256", "ids_sha256")},
                }
            )
            print(rows[-1], flush=True)
    if len(cases) == 2:
        write("tree-proposal.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--case", choices=("canopy", "seven"))
    args = p.parse_args()
    run([args.case] if args.case else ["canopy", "seven"], args.export_only)
