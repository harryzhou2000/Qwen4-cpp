"""Compute Qwen4-35B-A3B FP8 cache payloads with optional periodic restart states."""

import argparse

KIB = 1 << 10
MIB = 1 << 20
GIB = 1 << 30
COMPONENTS = {
    "GDN FP32 matrices": 30 * 32 * 128**2 * 4,
    "GDN FP32 convolution": 30 * 3 * (2 * 16 + 32) * 128 * 4,
    "PLE FP32 convolution": 9 * 4 * 2048 * 4,
    "QSA FP32 index tail": 10 * 4 * 128 * 4,
    "Last FP32 logits": 248320 * 4,
    "DFlash2 BF16 ring": 5 * 2 * 2048 * 2 * 128 * 2,
}
STATE = sum(COMPONENTS.values())


def rows(tokens):
    """Packed K, V and compressed index, excluding allocator rounding."""
    return 10 * (2 * 2 * 256 * tokens + 128 * ((tokens + 3) // 4))


def sizes(tokens, spacing):
    """One path. Include a final checkpoint even for a partial last interval."""
    if tokens <= 0 or spacing <= 0:
        raise ValueError("Token counts must be positive")
    earlier = (tokens - 1) // spacing
    shared = rows(tokens) + (earlier + 1) * STATE
    full = shared + sum(rows(i * spacing) for i in range(1, earlier + 1))
    return {
        "shared": shared,
        "full": full,
        "extra": earlier * STATE,
    }


def check():
    assert STATE == 77_658_112
    assert rows(1) == 11_520 and rows(4) == 42_240
    assert rows(524288) == 5280 * MIB
    assert sizes(5, 4) == {
        "shared": rows(5) + 2 * STATE,
        "full": rows(5) + rows(4) + 2 * STATE,
        "extra": STATE,
    }
    for length in (64, 128, 256, 512):
        for stride in (2, 4, 8, 16, 32, 64):
            n = length // stride
            base = rows(length * KIB)
            values = sizes(length * KIB, stride * KIB)
            assert values["shared"] == base + n * STATE
            assert values["full"] == base * (n + 1) // 2 + n * STATE
            assert values["extra"] == (n - 1) * STATE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lengths",
        nargs="+",
        type=int,
        default=[64, 128, 256, 512],
        help="Lengths in units of 1,024 tokens",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        default=[64, 32, 16, 8, 4, 2],
        help="Checkpoint intervals in units of 1,024 tokens",
    )
    parser.add_argument(
        "--tokens", type=int, help="Exact token count for one parked prefix"
    )
    opt = parser.parse_args()
    if min(opt.lengths + opt.steps) <= 0 or (
        opt.tokens is not None and opt.tokens <= 0
    ):
        parser.error("Lengths and intervals must be positive")
    check()
    for name, value in COMPONENTS.items():
        print(f"{name:24} {value / MIB:9.5f} MiB")
    print(f"{'Restart state':24} {STATE / MIB:9.5f} MiB")
    if opt.tokens:
        print(
            f"{opt.tokens} tokens, one parked prefix = {rows(opt.tokens) + STATE:,} bytes"
        )
    for mode, title in [
        ("shared", "Single copy of KV and index with restart states"),
        ("full", "Independent full snapshots"),
        ("extra", "Extra host states with live GPU rows and endpoint"),
    ]:
        print(f"\n{title} (GiB)")
        print("| Spacing | " + " | ".join(f"{n}K" for n in opt.lengths) + " |")
        print("|---|" + "---:|" * len(opt.lengths))
        for step in (None, *opt.steps):
            label = "Endpoint only" if step is None else f"{step}K"
            totals = [sizes(n * KIB, (step or n) * KIB)[mode] for n in opt.lengths]
            print(f"| {label} | " + " | ".join(f"{v / GIB:.2f}" for v in totals) + " |")


if __name__ == "__main__":
    main()
