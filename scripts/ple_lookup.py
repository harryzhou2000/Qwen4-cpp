"""Inspect Qwen4 PLE headers and reproduce one text-token lookup on CPU."""

import argparse
import struct
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
VARIANTS = {
    "iq4": ("UD-IQ4_XS", "UD-IQ4_XS", "IQ4_NL"),
    "iq3": ("UD-IQ3_XXS", "UD-IQ3_XXS", "IQ4_NL"),
    "gsq": ("gsq-rco/gsq-iq3", "GSQ-RCO-IQ3_XXS", "BF16"),
}
TYPES = {0: "F32", 1: "F16", 20: "IQ4_NL", 30: "BF16"}
MASK = (1 << 64) - 1
CODEBOOK = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def tensor_index(path, meta):
    """Read tensor shapes, GGML types and absolute file offsets from GGUF v3."""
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
        alignment = 32
        tensors = {}
        for _ in range(pairs):
            key, kind = value(8), number("I")
            keep = key.startswith("qwen4exp.ple.")
            field = value(kind, keep)
            if key == "general.alignment":
                alignment = field
            if keep:
                meta[key.removeprefix("qwen4exp.ple.")] = field
        for _ in range(n):
            name = value(8)
            shape = tuple(number("Q") for _ in range(number("I")))
            kind = number("I")
            offset = number("Q")
            if name in tensors:
                raise ValueError(f"Duplicate tensor {name}")
            tensors[name] = (shape, kind, offset)
        base = ((f.tell() + alignment - 1) // alignment) * alignment
        return {
            name: (shape, kind, base + offset)
            for name, (shape, kind, offset) in tensors.items()
        }


def inspect(path, meta, tensors):
    table = None
    for name, (shape, kind, offset) in tensor_index(path, meta).items():
        if name == "per_layer_token_embd.weight":
            table = offset
        if ".ple_" in name or name == "per_layer_token_embd.weight":
            if name in tensors:
                raise ValueError(f"Duplicate tensor {name}")
            tensors[name] = (shape, TYPES.get(kind, kind))
    return table


def bf16(value):
    """Round a finite FP32 product to BF16, ties to even."""
    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    high = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return struct.unpack("<f", struct.pack("<I", high << 16))[0]


def show_block(path, base, row, storage):
    with path.open("rb") as f:
        if storage == "BF16":
            f.seek(base + 256 * row)
            data = f.read(64)
            for i in (0, 16):
                bits = data[2 * i : 2 * i + 2]
                (v,) = struct.unpack("<f", bytes(2) + bits)
                print(f"row {row} index {i}: BF16 {v}")
            return
        f.seek(base + 72 * row)
        scale, codes = struct.unpack("<e16s", f.read(18))
    print(
        f"row {row} first IQ4_NL block, FP16 scale {scale}, first packed byte 0x{codes[0]:02x}"
    )
    for i, code in ((0, codes[0] & 15), (16, codes[0] >> 4)):
        print(
            f"index {i}: code {code}, codebook {CODEBOOK[code]}, BF16 {bf16(scale * CODEBOOK[code])}"
        )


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
    p.add_argument("--variant", choices=VARIANTS, default="iq4")
    p.add_argument("--dir", type=Path, help="Override the local shard directory")
    p.add_argument(
        "--block",
        type=int,
        choices=range(16),
        help="Read elements 0 and 16 of the row selected by this head",
    )
    args = p.parse_args()
    folder, suffix, storage = VARIANTS[args.variant]
    root = args.dir or MODELS / folder
    meta, tensors = {}, {}
    for i in (1, 2):
        shard = root / f"Qwen4-35B-A3B-{suffix}-{i:05d}-of-00002.gguf"
        base = inspect(shard, meta, tensors)
        assert (base is not None) == (i == 2)
    stride = 256 if storage == "BF16" else 72
    assert base + stride * 160003584 <= shard.stat().st_size
    assert tensors["per_layer_token_embd.weight"] == ((128, 160003584), storage)
    for name, rows in [("key", 8192), ("value", 2048)]:
        assert tensors[f"blk.1.ple_{name}.weight"] == ((2048, rows), "BF16")
    for name in ("key", "query", "conv"):
        assert tensors[f"blk.1.ple_norm_{name}.weight"] == ((8192,), "F32")
    conv = "BF16" if args.variant == "gsq" else "F16"
    assert tensors["blk.1.ple_conv1d.weight"] == ((4, 8192), conv)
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
        if args.block == h:
            show_block(shard, base, row, storage)


if __name__ == "__main__":
    main()
