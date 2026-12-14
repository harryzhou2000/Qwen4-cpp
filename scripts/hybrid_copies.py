"""Measure exact copies after HTTP timing without persisting generated text."""

import hashlib
from collections import Counter
from itertools import islice


def longest_repeat(text):
    """Longest two equal nonoverlapping substrings in linear space.

    Assign an exact integer ID to every power-of-two block. A pair of IDs
    for the left and right blocks covers any length up to twice their size.
    This avoids storing every long substring of a 32K-token reasoning trace.
    """

    def repeated(keys, width):
        first = {}
        return any(i - first.setdefault(key, i) >= width for i, key in enumerate(keys))

    if not repeated(text, 1):
        return 0
    ranks = list(map(ord, text))
    width = 1
    limit = len(text) // 2
    while 2 * width <= limit:
        ids = {}
        pairs = zip(ranks, islice(ranks, width, None))
        doubled = [ids.setdefault(pair, len(ids)) for pair in pairs]
        if not repeated(doubled, 2 * width):
            break
        ranks = doubled
        width *= 2
    lo, hi = width, min(2 * width, limit + 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if repeated(zip(ranks, islice(ranks, mid - width, None)), mid):
            lo = mid
        else:
            hi = mid
    return lo


class CopyStats:
    def __init__(self):
        self.buffer = bytearray()

    def update(self, data):
        self.buffer.extend(data)

    def hexdigest(self):
        return hashlib.sha256(self.buffer).hexdigest()

    def summarize(self, prompt):
        text = self.buffer.decode("utf8")

        lo = longest_repeat(text)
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
