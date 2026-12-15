"""Compare restart policies for one fresh Qwen4 FP8 prefill with DFlash2."""

from bisect import bisect_right
from itertools import pairwise

from prefix_storage import COMPONENTS, GIB, STATE

K = 1024
STEP = 4 * K
ANCHOR = 64 * K
RECENT = 16 * K
INTERIOR = STATE - COMPONENTS["Last FP32 logits"]


def keep(position, end):
    """Keep 64K anchors and double the lifetime at every coarser grid."""
    if not 0 < position < end or position % STEP:
        return False
    stride = position & -position
    return position % ANCHOR == 0 or end - position <= 4 * stride


def policies(end):
    grid = list(range(STEP, end, STEP))
    yield "Endpoint only", []
    yield "Every 4K", grid
    yield "Every 32K", list(range(32 * K, end, 32 * K))
    yield "Newest 15", grid[-15:]
    yield "Age bands", [p for p in grid if keep(p, end)]


def mean_replay(points, end, start=0):
    """Uniform first difference in [start, end). Exclude the changed suffix."""
    total = 0
    for left, right in pairwise([0, *points, end]):
        first = max(left, start)
        if first < right:
            total += (right - first) * (first + right - 1 - 2 * left) // 2
    return total / (end - start)


def recent_break_even(end):
    """Fraction of edits in the last 16K where age bands tie the 32K grid."""
    grids = dict(policies(end))
    uniform, bands = grids["Every 32K"], grids["Age bands"]
    older = end - RECENT
    tail_gain = mean_replay(uniform, end, older) - mean_replay(bands, end, older)
    old_loss = mean_replay([p for p in bands if p < older], older) - mean_replay(
        [p for p in uniform if p < older], older
    )
    return old_loss / (old_loss + tail_gain)


def check():
    assert INTERIOR == 76_664_832
    assert not keep(0, STEP) and not keep(STEP, STEP)
    assert not keep(STEP + 1, 2 * STEP)
    assert keep(STEP, 5 * STEP) and not keep(STEP, 5 * STEP + 1)
    assert keep(ANCHOR, 512 * K)
    assert 0.347 < recent_break_even(512 * K) < 0.349
    # A retired interior point must never be needed again on a growing path.
    previous = set()
    for t in range(STEP, 512 * K + 1, STEP):
        for end in (t - 1, t):
            current = {p for p in range(STEP, end, STEP) if keep(p, end)}
            assert current - previous <= {t - STEP}
            assert len(current) <= 15
            previous = current
    for points in ([], [3], [1, 6, 8, 15]):
        for start in range(17):
            boundaries = [0, *points]
            replay = [
                t - boundaries[bisect_right(boundaries, t) - 1]
                for t in range(start, 17)
            ]
            assert mean_replay(points, 17, start) == sum(replay) / len(replay)


def main():
    check()
    print("One cold prefill. Replay counts only unchanged tokens. K = 1024.")
    print("| End | Policy | States | Host GiB | Mean last 16K | Mean all | Max gap |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for length in (64, 128, 256, 512):
        end = length * K
        for name, points in policies(end):
            gap = max(b - a for a, b in pairwise([0, *points, end]))
            print(
                f"| {length}K | {name} | {len(points)} | {len(points) * INTERIOR / GIB:.2f} "
                f"| {mean_replay(points, end, end - RECENT) / K:.2f}K "
                f"| {mean_replay(points, end) / K:.2f}K | {gap // K}K |"
            )
    anchors = dict(policies(512 * K))["Age bands"]
    print("\n512K retained positions (K)", [p // K for p in anchors])
    print(
        f"512K break-even fraction of recent edits = {recent_break_even(512 * K):.1%}"
    )


if __name__ == "__main__":
    main()
