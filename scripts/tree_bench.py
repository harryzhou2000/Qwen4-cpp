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
    matrix,
    speed_rows,
)

CASES = tuple(name + "-int8" for name in TREE)
PAIR = ("tailfork-int8", *CASES[:2])
ORDER = ("tailfork-int8", *CASES[2:])
PATH_PAIR = ("tailfork-int8", "treecost-int8", "path-int8")


def run(stage, export, path_order=False):
    stem = "tree-path" if path_order else "tree"
    cases = ("path-int8",) if path_order else CASES
    if stage in ("ta", "tb", "tc", "td"):
        if not export:
            data = inputs()
            builds = (
                PATH_PAIR if path_order else PAIR if stage in ("ta", "tb") else ORDER
            )
            for case in builds if stage in ("ta", "tc") else reversed(builds):
                django(case, data, "p" + stage[1] if path_order else stage)
        write(
            stem + "-live.csv",
            list(speed_rows(tree_campaign=not path_order, path_campaign=path_order)),
        )
    elif stage == "he":
        problems = tasks()
        if not export:
            controls(problems)
        write(
            stem + "-he.csv", [r for c in cases for r in accuracy(c, problems, export)]
        )
    elif stage == "repeat":
        write(
            stem + "-repetition.csv", [inspect_output(c, export, True) for c in cases]
        )
    elif stage == "matrix":
        write(stem + "-matrix.csv", [r for c in cases for r in matrix(c, export)])
    elif stage == "replay":
        folder = WORK / stem
        folder.mkdir(exist_ok=True, parents=True)
        data = None if export else inputs()
        rows = []
        for case in ("treecost", "path") if path_order else ("tailfork", *TREE):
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
        write(stem + "-replay.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stages",
        nargs="+",
        choices=["ta", "tb", "tc", "td", "he", "repeat", "replay", "matrix"],
    )
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--path-order", action="store_true")
    args = p.parse_args()
    if args.path_order and set(args.stages) & {"tc", "td"}:
        p.error("The path-order comparison uses ta and tb only")
    for stage in args.stages:
        run(stage, args.export_only, args.path_order)
