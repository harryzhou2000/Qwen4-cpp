"""Emit nine reproducible code-review requests for semantic_live.py --trace-stdin."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from semantic_replay import trajectory

REVISION = "0b4d348fcf89b02a20c17bfd5d24c70996f830f1"
TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
TRACE = "be7c26b62d646b77cd88e0ea0e2a4065d1cc49e5f0e91e05f9a95b99c2128b8b"


def review(repo):
    """Read the pinned upstream implementation even when running against the fork."""
    source = subprocess.check_output(
        ["git", "-C", repo, "show", f"{REVISION}:src/engine/kv_pool.cpp"],
        encoding="utf-8",
    ).splitlines()

    def excerpt(first, last):
        return "\n".join(source[first - 1 : last])

    return [
        (
            "user",
            "Review the following parts of Seppia's KV cache. Explain how the engine "
            "selects a reusable prefix and chooses a checkpoint to evict. Identify "
            "the invariants that a regression test should check.\n\n"
            + excerpt(52, 153)
            + "\n\n"
            + excerpt(702, 828)
            + "\n\n"
            + excerpt(1280, 1363),
        ),
        (
            "assistant",
            "The prefix must belong to the same effective tenant and match the image "
            "digests. For a recurrent model the engine must also be able to restore "
            "the state at the prefix boundary. The sealed path has additional page "
            "ownership rules. Here is the relevant admission code.\n\n"
            + excerpt(851, 898),
        ),
        ("user", "Show how to test a failed restore after a cancelled request."),
        (
            "assistant",
            (
                "Save an aligned checkpoint, cancel generation and retry the prompt. "
                "Inject a failure while copying the saved state. Check the free page "
                "count, used checkpoints and active slots before retrying again."
            ),
        ),
        ("user", "Now include a failure while copying the sealed tail pages."),
        (
            "user",
            (
                "Focus on eviction instead. With three checkpoint slots and two divergent "
                "continuations of the same 64-token prefix, which pages can both branches "
                "reuse? Give an example that would distinguish fork-aware eviction from LRU."
            ),
        ),
        ("user", "How would tenant isolation change the expected reuse count?"),
    ]


def cases(repo, tokenizer):
    from tokenizers import Tokenizer

    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != TOKENIZER:
        raise ValueError("Use the pinned Qwen4 tokenizer-compat/tokenizer.json")
    turns = list(trajectory(review(repo), Tokenizer.from_file(str(tokenizer))))
    if (
        not 3073
        < min(len(t[1]) for t in turns)
        <= max(len(t[1]) for t in turns)
        <= 8064
    ):
        raise ValueError("Review no longer fits the branch controls")
    return turns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "seppia", type=Path, help="Seppia checkout containing the pinned commit"
    )
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("models/tokenizer-compat/tokenizer.json")
    )
    args = parser.parse_args()
    payload = json.dumps(cases(args.seppia, args.tokenizer), separators=(",", ":"))
    if hashlib.sha256(payload.encode()).hexdigest() != TRACE:
        raise ValueError("Replay token IDs differ from the published trace")
    print(payload)
