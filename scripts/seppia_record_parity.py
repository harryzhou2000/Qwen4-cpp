"""Compare greedy M=1 recordings when batched validation exceeds expert capacity."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np


def read_record(path):
    with path.open("rb") as source:
        if source.read(8) != b"SEPLOG1\0":
            raise ValueError(f"Unsupported Seppia logit recording in {path}")
        size = struct.unpack("<Q", source.read(8))[0]
        if size > path.stat().st_size - 16:
            raise ValueError("Truncated header")
        header = json.loads(source.read(size))
        stages = sum(1 + len(case["decode_tokens"]) for case in header["cases"])
        shape = (stages, header["vocab_size"])
        if min(shape) < 1 or path.stat().st_size != 16 + size + 4 * shape[0] * shape[1]:
            raise ValueError("Unexpected logit payload size")
        rows = np.fromfile(source, dtype="<f4").reshape(shape)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite logits")
    return header, rows


def log_probs(rows):
    shifted = rows.astype(np.float64) - rows.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def compare(reference, candidate):
    ref_header, ref = read_record(reference)
    new_header, new = read_record(candidate)
    if ref_header != new_header:
        raise ValueError("Vocabulary, prompts or greedy token histories differ")
    p, q = log_probs(ref), log_probs(new)
    kl = (np.exp(p) * (p - q)).sum(axis=1)
    return {
        "stages": len(ref),
        "top1_matches": int(np.count_nonzero(ref.argmax(axis=1) == new.argmax(axis=1))),
        "mean_kl": float(kl.mean()),
        "max_kl": float(kl.max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
