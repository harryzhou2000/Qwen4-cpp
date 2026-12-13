"""Run separate live and diagnostic campaigns for the native Seppia tree."""

import argparse
import json

from build_replay import WORK
from coding_bench import inputs
from he_collect import tasks
from he_grade import controls
from profile_32k_export import write
from replay_django import SOURCES, benchmark
from seppia_decode import (
    TREE,
    accuracy,
    django,
    inspect_output,
    speed_rows,
)

CASES = tuple(name + "-int8" for name in TREE)
PAIR = ("tailfork-int8", *CASES[:2])
ORDER = ("tailfork-int8", *CASES[2:])


def run(stage, export):
    if stage in ("ta", "tb", "tc", "td"):
        if not export:
            data = inputs()
            builds = PAIR if stage in ("ta", "tb") else ORDER
            for case in builds if stage in ("ta", "tc") else reversed(builds):
                django(case, data, stage)
        write("tree-live.csv", list(speed_rows(tree_campaign=True)))
    elif stage == "he":
        problems = tasks()
        if not export:
            controls(problems)
        write("tree-he.csv", [r for c in CASES for r in accuracy(c, problems, export)])
    elif stage == "repeat":
        write("tree-repetition.csv", [inspect_output(c, export, True) for c in CASES])
    elif stage == "replay":
        folder = WORK / "tree"
        folder.mkdir(exist_ok=True, parents=True)
        data = None if export else inputs()
        rows = []
        for case in ("tailfork", *TREE):
            if not export:
                benchmark(
                    case,
                    "paired",
                    (*SOURCES, *reversed(SOURCES)),
                    data,
                    folder,
                    seppia_variant=True,
                )
            p = folder / f"paired-{case}_seppia-dflash2-7/rows.json"
            rows.extend(json.loads(p.read_bytes()))
        write("tree-replay.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stages",
        nargs="+",
        choices=["ta", "tb", "tc", "td", "he", "repeat", "replay"],
    )
    p.add_argument("--export-only", action="store_true")
    args = p.parse_args()
    for stage in args.stages:
        run(stage, args.export_only)
