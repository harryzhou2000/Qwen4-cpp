"""Inspect Unsloth Qwen4 IQ4 PLE headers and reproduce one text-token lookup on CPU."""

import argparse
import struct
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "models/UD-IQ4_XS"
TYPES = {0: "F32", 1: "F16", 20: "IQ4_NL", 30: "BF16"}
MASK = (1 << 64) - 1


def inspect(path, meta, tensors):
    """Read GGUF v3 metadata and tensor descriptors without mapping either shard."""
    with path.open("rb") as f:

        def number(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def value(kind, keep=True):
            if kind == 8:
                size = number("Q")
                if keep:
                    return f.read(size).decode()
                f.seek(size, 1)
                return None
            if kind == 9:
                item, count = number("I"), number("Q")
                if keep:
                    return [value(item) for _ in range(count)]
                for _ in range(count):
                    value(item, False)
                return None
            return number("BbHhIif?xxQqd"[kind])

        if f.read(4) != b"GGUF" or number("I") != 3:
            raise ValueError(f"Expected GGUF v3 in {path}")
        n, pairs = number("Q"), number("Q")
        for _ in range(pairs):
            key, kind = value(8), number("I")
            keep = key.startswith("qwen4exp.ple.")
            field = value(kind, keep)
            if keep:
                meta[key.removeprefix("qwen4exp.ple.")] = field
        for _ in range(n):
            name = value(8)
            shape = tuple(number("Q") for _ in range(number("I")))
            kind = number("I")
            number("Q")
            if ".ple_" in name or name == "per_layer_token_embd.weight":
                if name in tensors:
                    raise ValueError(f"Duplicate tensor {name}")
                tensors[name] = (shape, TYPES.get(kind, kind))


def lookup(ids, meta):
    """IDs are in chronological order. Replicate Seppia's PLE history boundary."""
    if not ids or any(i < 0 or i >= 2**31 for i in ids):
        raise ValueError("Supply nonnegative text token IDs")
    eos = meta["eos_token_id"]
    mult = meta["layer_multipliers"]
    mixed = (ids[-1] * mult[0]) & MASK
    cut = False
    for i in range(1, meta["ngram_size"]):
        cut = cut or i >= len(ids) or ids[-1 - i] == eos
        prev = eos if cut else ids[-1 - i]
        mixed ^= (prev * mult[i]) & MASK
        width = meta["heads_per_ngram"]
        for h in range((i - 1) * width, i * width):
            row = meta["head_offsets"][h] + mixed % meta["head_vocab_sizes"][h]
            yield i + 1, h, mixed, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ids", nargs="*", type=int, default=[9, 17, 42])
    p.add_argument("--dir", type=Path, default=DEFAULT)
    args = p.parse_args()
    meta, tensors = {}, {}
    for i in (1, 2):
        inspect(
            args.dir / f"Qwen4-35B-A3B-UD-IQ4_XS-{i:05d}-of-00002.gguf", meta, tensors
        )
    assert tensors["per_layer_token_embd.weight"] == ((128, 160003584), "IQ4_NL")
    for name, rows in [("key", 8192), ("value", 2048)]:
        assert tensors[f"blk.1.ple_{name}.weight"] == ((2048, rows), "BF16")
    for name in ("key", "query", "conv"):
        assert tensors[f"blk.1.ple_norm_{name}.weight"] == ((8192,), "F32")
    assert tensors["blk.1.ple_conv1d.weight"] == ((4, 8192), "F16")
    assert (meta["ngram_size"], meta["heads_per_ngram"]) == (3, 8)
    sizes = meta["head_vocab_sizes"]
    assert len(sizes) == 16 and sum(sizes) == 160003086
    assert meta["head_offsets"] == [sum(sizes[:i]) for i in range(len(sizes))]
    example = [r[-1] for r in lookup([9, 17, 42], meta)]
    assert (example[0], example[1], example[8]) == (9295574, 17665829, 80979832)
    assert [r[-1] for r in lookup([10, 17, 42], meta)][:8] == example[:8]
    assert list(lookup([9, meta["eos_token_id"], 42], meta)) == list(lookup([42], meta))
    for key, val in tensors.items():
        print(key, *val)
    print("multipliers", meta["layer_multipliers"], "boundary", meta["eos_token_id"])
    print("n head hash offset size row")
    for n, h, mixed, row in lookup(args.ids, meta):
        assert row < sum(sizes)
        print(n, h, mixed, meta["head_offsets"][h], meta["head_vocab_sizes"][h], row)


if __name__ == "__main__":
    main()
