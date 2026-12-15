"""Compare expert eviction policies and an offline lower bound on private route captures."""

import argparse
import csv
import hashlib
import itertools
from pathlib import Path


def requests(path):
    import numpy as np

    routes = np.fromfile(path, dtype="<i4").reshape(-1, 40, 8, 8)
    if not routes.size or routes.min() < 0 or routes.max() > 255:
        raise ValueError("Expected Qwen4 router indices in [0, 255]")
    if np.any(np.diff(np.sort(routes, axis=3), axis=3) == 0):
        raise ValueError("Repeated expert within one top-eight decision")
    layers = np.arange(40)[:, None] * 256
    for block in routes:
        yield np.bincount(
            (block.reshape(40, 64) + layers).ravel(), minlength=40 * 256
        ).reshape(40, 256)


def simulate(
    trace,
    slots,
    shift=0,
    *,
    multiplicity=False,
    recency=0,
    ratio=False,
    initial_heat=32,
    initial_age=8,
    per_layer=False,
):
    """Pin every current hit. Assign misses in expert order, like cache.cu."""
    import numpy as np

    if not 64 <= slots <= 256:
        raise ValueError("At least 64 slots are required for this trace")
    if ratio and (initial_heat < 0 or initial_age < 1):
        raise ValueError("Invalid frequency smoothing parameters")
    resident = np.tile(np.arange(slots), (40, 1))
    batch = np.arange(40)[:, None]
    last = np.zeros((40, 256), dtype=np.int64)
    heat = np.zeros_like(last)
    misses = np.zeros(40, dtype=np.int64)
    for step, count in enumerate(trace, 1):
        need = count > 0
        load = need.copy()
        load[batch, resident] = False
        row, expert = np.nonzero(load)
        misses += load.sum(axis=1)
        if shift:
            heat -= (heat + (1 << shift) - 1) >> shift
            heat += (count if multiplicity else need) * 64
        age = np.minimum(step - last[batch, resident], 65535)
        if ratio:
            priority = ((heat[batch, resident] + initial_heat) << 16) // (
                age + initial_age
            )
            score = (priority << 16) - age
        else:
            score = heat[batch, resident] * 65536 - age * (recency * 65536 + 1)
        score[need[batch, resident]] = np.iinfo(np.int64).max
        order = np.argsort(score, axis=1, kind="stable")
        lengths = load.sum(axis=1)
        offset = np.arange(len(row)) - (lengths.cumsum() - lengths)[row]
        resident[row, order[row, offset]] = expert
        last[need] = step
    return misses if per_layer else int(misses.sum())


DELTAS = tuple(range(-16, 65, 16))


def distribute(costs):
    """Minimize misses while preserving the original sum of capacities."""
    if len(costs) != 40:
        raise ValueError("Expected one cost curve per layer")
    best = {0: (0, ())}
    for layer in costs:
        updated = {}
        for total, (prior, path) in best.items():
            for delta, cost in zip(DELTAS, layer, strict=True):
                size = total + int(delta)
                candidate = (prior + int(cost), path + (int(delta),))
                if size not in updated or candidate < updated[size]:
                    updated[size] = candidate
        best = updated
    return best[0][1]


def calibration(path, output):
    import numpy as np

    trace = list(itertools.islice(requests(path), 256))
    if len(trace) != 256:
        raise ValueError("Expected 256 calibration rounds")
    costs = np.stack(
        [simulate(trace, 90 + d, 7, ratio=True, per_layer=True) for d in DELTAS], axis=1
    )
    if output:
        with output.open("w", encoding="ascii", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["layer", *(90 + d for d in DELTAS)])
            writer.writerows([i, *layer] for i, layer in enumerate(costs))
    return distribute(costs)


def read_bias(path):
    with path.open(encoding="ascii") as f:
        rows = csv.reader(f)
        assert next(rows) == ["layer", *(str(90 + d) for d in DELTAS)]
        costs = []
        for i, (layer, *data) in enumerate(rows):
            assert int(layer) == i and len(data) == len(DELTAS)
            costs.append(list(map(int, data)))
    return distribute(costs)


def calibrated(trace, slots, bias, shift=7, initial_heat=32, initial_age=8):
    """Expert tables are independent across layers. Group equal capacities."""
    import numpy as np

    if len(bias) != 40 or sum(bias) != 0:
        raise ValueError("Expected 40 zero-sum adjustments")
    misses = 0
    for delta in sorted(set(bias)):
        by_layer = simulate(
            trace,
            slots + delta,
            shift,
            ratio=True,
            per_layer=True,
            initial_heat=initial_heat,
            initial_age=initial_age,
        )
        misses += int(by_layer[np.array(bias) == delta].sum())
    return misses


def offline_minimum(trace, capacity):
    """Belady's algorithm with the complete active set pinned at each layer.

    For comparison only. All requested experts must be resident together.
    Evict the unrequested residents whose next uses are farthest away.
    """
    import numpy as np

    need = np.asarray(trace, dtype=bool)
    rounds, layers, experts = need.shape
    sizes = np.broadcast_to(np.asarray(capacity, dtype=int), (layers,))
    if np.any((sizes < 1) | (sizes > experts)) or np.any(need.sum(axis=2) > sizes):
        raise ValueError("Each layer must fit its full active expert set")
    future = np.full(need.shape, rounds, dtype=np.int32)
    for t, active in enumerate(need):
        future[t, active] = t
    np.minimum.accumulate(future[::-1], axis=0, out=future[::-1])
    ids = np.arange(experts)
    resident = ids < sizes[:, None]
    misses = 0
    for active, use in zip(need, future, strict=True):
        loads = (active & ~resident).sum(axis=1)
        # Current hits have the earliest next use, at this very step.
        order = np.argsort(np.where(resident, -use, 1), axis=1)
        batch, ranks = np.nonzero(ids < loads[:, None])
        victims = order[batch, ranks]
        assert not active[batch, victims].any()
        resident[batch, victims] = False
        resident |= active
        misses += len(victims)
    return misses


def record(path, slots, bias=None):
    import numpy as np

    trace = list(requests(path))
    result = {
        "route_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rounds": len(trace),
        "requests": sum(np.count_nonzero(t) for t in trace),
        "slots": slots,
        "lru_misses": simulate(trace, slots),
        "frequency_misses": simulate(trace, slots, 7, ratio=True),
        "uniform_minimum": offline_minimum(trace, slots),
    }
    if bias is not None:
        result["adjusted_misses"] = calibrated(trace, slots, bias)
        result["adjusted_minimum"] = offline_minimum(trace, slots + np.asarray(bias))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, nargs="*")
    parser.add_argument(
        "--csv", type=Path, help="Write aggregate counts in input order"
    )
    parser.add_argument(
        "--slots", type=int, action="append", help="Repeat for additional budgets"
    )
    parser.add_argument("--screen", action="store_true")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--calibrate", type=Path, help="Use the first 256 rounds of a routing trace"
    )
    inputs.add_argument(
        "--costs", type=Path, help="Reuse the published per-layer cost table"
    )
    parser.add_argument(
        "--write-costs", type=Path, help="Export the calibration curves"
    )
    args = parser.parse_args()
    rows = []
    if args.write_costs and not args.calibrate:
        parser.error("--write-costs requires --calibrate")
    if not args.capture and (args.csv or not args.costs):
        parser.error("Supply a routing trace or --costs to print just the offsets")
    bias = read_bias(args.costs) if args.costs else None
    if args.calibrate:
        bias = calibration(args.calibrate, args.write_costs)
    if bias:
        print("SEPPIA_QWEN4_MOE_BIAS=" + ",".join(map(str, bias)))
    for slots, path in ((s, p) for s in args.slots or [90] for p in args.capture):
        row = record(path, slots, bias)
        rows.append(row)
        total = row["requests"]
        lru = row["lru_misses"]
        n = row["frequency_misses"]
        print(f"{row['rounds']} rounds, {total} unique requests, {slots} slots/layer")
        print(f"LRU {lru} misses, {1 - lru / total:.2%} hits")
        print(f"Frequency {n} misses, {1 - n / total:.2%} hits")
        print("Offline minimum with equal capacities", row["uniform_minimum"])
        if bias:
            print("Layer allocation", row["adjusted_misses"], "misses")
            print("Offline minimum with these capacities", row["adjusted_minimum"])
        if args.screen and lru:
            trace = list(requests(path))
            for shift in (5, 6, 7, 8):
                for repeated in (False, True):
                    for recency in (0, 8, 32, 64):
                        n = simulate(
                            trace,
                            slots,
                            shift,
                            multiplicity=repeated,
                            recency=recency,
                        )
                        print(
                            f"count={int(repeated)} shift={shift} recency={recency:2} misses={n} delta={n / lru - 1:+.2%}"
                        )
                print(
                    f"ratio shift={shift} misses={simulate(trace, slots, shift, ratio=True)}"
                )
    if args.csv:
        with args.csv.open("w", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
