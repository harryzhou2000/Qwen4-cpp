"""Measure exact copies after HTTP timing without persisting generated text."""

import hashlib
from collections import Counter


class CopyStats:
    def __init__(self):
        self.buffer = bytearray()

    def update(self, data):
        self.buffer.extend(data)

    def hexdigest(self):
        return hashlib.sha256(self.buffer).hexdigest()

    def summarize(self, prompt):
        text = self.buffer.decode("utf8")

        def find(width):
            first = {}
            for i in range(len(text) - width + 1):
                chunk = text[i : i + width]
                j = first.setdefault(chunk, i)
                if i - j >= width:
                    return True
            return False

        lo, hi = 0, len(text) // 2 + 1
        while hi - lo > 1:
            width = (hi + lo) // 2
            if find(width):
                lo = width
            else:
                hi = width
        grams = Counter(text[i : i + 512] for i in range(len(text) - 511))
        sources = tuple(m["content"] for m in prompt)
        from_input = duplicated = echoes = 0
        for chunk, count in grams.items():
            duplicated += count - 1
            if any(chunk in s for s in sources):
                from_input += count
                echoes += count - 1
        return {
            "chars": len(text),
            "longest_nonoverlap": lo,
            "windows": grams.total(),
            "duplicate_windows": duplicated,
            "in_input": from_input,
            "duplicates_in_input": echoes,
        }
