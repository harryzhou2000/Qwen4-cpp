"""Select a cache policy on a 32K calibration prefix and check transfer to 64K."""

import argparse
import csv
import hashlib
import itertools
from pathlib import Path

from fork_draft_profile import write
from fork_results import DOC
from route_cache import DELTAS, calibrated, distribute, read_bias, requests, simulate

ROUTES = DOC / "fork-coding-routes.csv"
COSTS = DOC / "fork-coding-costs.csv"
SCREEN = DOC / "fork-4080-eviction.csv"
RESULT = DOC / "fork-4080-cache-transfer.csv"
SIZES = (90, 161)
BASE = (7, 32, 8)
GRID = tuple(itertools.product(range(4, 9), (0, 32, 128), (1, 4, 8, 16, 32, 64)))
FIELDS = ("shift", "initial_heat", "initial_age")


def read(path):
    with path.open(encoding="ascii") as src:
        return list(csv.DictReader(src))


def select(grid):
    """Minimize the sum of the two ratios to the serving policy."""
    assert tuple(grid) == GRID
    a, b = grid[BASE]
    return min(grid, key=lambda k: grid[k][0] * b + grid[k][1] * a)


def collect(paths):
    import numpy as np

    reference = read(ROUTES)
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths] == [
        r["route_sha256"] for r in reference[:2]
    ]
    short = list(requests(paths[0]))
    prefix = short[:256]
    bias = read_bias(COSTS)
    grid = {
        key: tuple(calibrated(prefix, size, bias, *key) for size in SIZES)
        for key in GRID
    }
    winner = select(grid)
    costs = [
        np.stack(
            [simulate(prefix, size + d, 7, ratio=True, per_layer=True) for d in DELTAS],
            axis=1,
        )
        for size in SIZES
    ]
    assert distribute(costs[0]) == bias
    a, b = grid[BASE]
    variants = (
        ("existing", BASE, bias),
        ("eviction", winner, bias),
        ("slots161", BASE, distribute(costs[1])),
        ("balanced", BASE, distribute(costs[0] * b + costs[1] * a)),
    )
    # No 64K routes enter either the grid or the allocation solver.
    long = list(requests(paths[1]))
    results = []
    for option, params, offsets in variants:
        for i, size in enumerate(SIZES):
            train = (
                grid[params][i]
                if offsets == bias
                else calibrated(prefix, size, offsets, *params)
            )
            results.append(
                {
                    "candidate": option,
                    "slots": size,
                    **dict(zip(FIELDS, params, strict=True)),
                    "calibration_32k": train,
                    "remaining_32k": calibrated(short, size, offsets, *params) - train,
                    "all_64k": calibrated(long, size, offsets, *params),
                    "offsets": " ".join(map(str, offsets)),
                }
            )
    write(
        SCREEN,
        [
            {**dict(zip(FIELDS, k, strict=True)), "slots90": a, "slots161": b}
            for k, (a, b) in grid.items()
        ],
    )
    write(RESULT, results)


def check():
    source, results, trials = map(read, (ROUTES, RESULT, SCREEN))
    assert len(trials) == len(GRID) and len(results) == 8
    grid = {
        tuple(int(r[k]) for k in FIELDS): (int(r["slots90"]), int(r["slots161"]))
        for r in trials
    }
    winner = select(grid)
    assert all(min(cost) > 0 for cost in grid.values())
    assert [int(r["rounds"]) for r in source] == [1141, 1103] * 2
    offsets = {}
    for i, row in enumerate(results):
        name = ("existing", "eviction", "slots161", "balanced")[i // 2]
        size = SIZES[i % 2]
        assert row["candidate"] == name and int(row["slots"]) == size
        params = tuple(int(row[k]) for k in FIELDS)
        assert params == (winner if name == "eviction" else BASE)
        layer = tuple(map(int, row["offsets"].split()))
        assert len(layer) == 40 and sum(layer) == 0 and set(layer) <= set(DELTAS)
        assert offsets.setdefault(name, layer) == layer
        a, b, c = (int(row[k]) for k in ("calibration_32k", "remaining_32k", "all_64k"))
        assert min(a, b, c) > 0
        if name in ("existing", "eviction"):
            assert layer == read_bias(COSTS) and a == grid[params][i % 2]
        if name == "existing":
            assert [a + b, c] == [
                int(r["adjusted_misses"]) for r in source if int(r["slots"]) == size
            ]
    print(f"Checked {len(grid)} calibration policies and eight transfer results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--collect", nargs=2, type=Path, metavar=("ROUTES32", "ROUTES64")
    )
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    check()
