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
        "exact_elements": int(np.count_nonzero(ref == new)),
        "elements": int(ref.size),
        "max_abs_diff": float(np.max(np.abs(ref - new))),
    }


def compare_prefills(reference, candidate):
    """Compare only rows whose conditioning is the unmodified prompt."""
    left, ref = read_record(reference)
    right, new = read_record(candidate)
    if left["vocab_size"] != right["vocab_size"]:
        raise ValueError("Vocabulary sizes differ")

    def margin(row):
        top = np.partition(row, -2)[-2:]
        return float(top[1] - top[0])

    cases = []
    offset = 0
    for index, (a, b) in enumerate(zip(left["cases"], right["cases"], strict=True), 1):
        if a["prompt_ids"] != b["prompt_ids"] or a.get("name") != b.get("name"):
            raise ValueError(f"Prompt mismatch at case {index}")
        tokens = list(zip(a["decode_tokens"], b["decode_tokens"], strict=True))
        x, y = ref[offset], new[offset]
        p, q = log_probs(np.stack((x, y)))
        cases.append(
            {
                "case": index,
                "prompt_length": len(a["prompt_ids"]),
                "decode_length": len(tokens),
                "changed_decode_positions": sum(s != t for s, t in tokens),
                "same_top1": bool(x.argmax() == y.argmax()),
                "reference_margin": margin(x),
                "candidate_margin": margin(y),
                "kl_ref_candidate": float(np.exp(p) @ (p - q)),
                "kl_candidate_ref": float(np.exp(q) @ (q - p)),
                "max_abs_diff": float(np.max(np.abs(x - y))),
            }
        )
        offset += 1 + len(tokens)
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--prefill-only",
        action="store_true",
        help="Compare only initial logits for identical prompts, even if subsequent tokens differ.",
    )
    args = parser.parse_args()
    measure = compare_prefills if args.prefill_only else compare
    print(json.dumps(measure(args.reference, args.candidate), indent=2))
