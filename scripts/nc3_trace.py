"""Read native Seppia full-vocabulary logits and verify greedy NC3 traces."""

import json
import struct

import numpy as np


def read_trace(path):
    with path.open("rb") as f:
        if f.read(8) != b"SEPLOG1\0":
            raise ValueError("Invalid Seppia trace")
        size = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(size))
        vocab = meta["vocab_size"]
        if vocab != 131072 or not meta["cases"]:
            raise ValueError("Expected NC3 vocabulary and at least one prompt")
        for case in meta["cases"]:
            n = len(case["decode_tokens"]) + 1
            y = np.fromfile(f, dtype="<f4", count=n * vocab).reshape(n, vocab)
            if not np.isfinite(y).all():
                raise ValueError(f"Nonfinite logits in {case['name']}")
            if y[:-1].argmax(-1).tolist() != case["decode_tokens"]:
                raise ValueError(f"Inconsistent greedy tokens in {case['name']}")
            yield case, y
        if f.read(1):
            raise ValueError("Trailing bytes in trace")


def compare_edges(short, long):
    """Compare two chunkings including the unconsumed token after eight steps."""
    results = []
    for (case, x), (other, y) in zip(read_trace(short), read_trace(long), strict=True):
        if case != other:
            raise ValueError("Edge trace token streams differ")
        x, y = x.astype(np.float64), y.astype(np.float64)
        x_norm = np.linalg.norm(x, axis=1)
        y_norm = np.linalg.norm(y, axis=1)
        cos = (x * y).sum(1) / (x_norm * y_norm)

        def logp(logits):
            z = logits - logits.max(axis=1, keepdims=True)
            return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

        p, q = logp(x), logp(y)
        kl = (np.exp(p) * (p - q)).sum(1)
        results.append(
            {
                "prompt": len(case["prompt_ids"]),
                "rows": len(x),
                "top1": int((x.argmax(1) == y.argmax(1)).sum()),
                "cos": float(cos.mean()),
                "min_cos": float(cos.min()),
                "kl": float(kl.mean()),
                "max_kl": float(kl.max()),
            }
        )
    return results
