"""Opt-in qwen4_fast frontend with an exact, one-request tokenization cache."""

import hashlib
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".runtime/qwen4_cache/tools"))
import serve

# In this tokenizer im_end is an isolated non-normalizing special token
# without whitespace stripping. No BPE merge can straddle the boundary.
TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
END = "<|im_end|>"


class CachedTokenizer(serve.LightweightQwen4Tokenizer):
    def __init__(self, tok_dir):
        super().__init__(tok_dir)
        self.previous = {}
        path = Path(tok_dir) / "tokenizer.json"
        self.enabled = hashlib.sha256(path.read_bytes()).hexdigest() == TOKENIZER
        print(f"[token-cache] enabled={self.enabled}", flush=True)

    def apply_chat_template(
        self, messages, tools=None, add_generation_prompt=True, tokenize=True, **kwargs
    ):
        rendered = super().apply_chat_template(
            messages, tools, add_generation_prompt, tokenize=False, **kwargs
        )
        if not tokenize:
            return rendered
        if not self.enabled or len(rendered) < 4096 or len(rendered) > 8_000_000:
            self.previous = {}
            return self._tok.encode(rendered, add_special_tokens=False).ids
        start = perf_counter()
        # Publish a new dictionary only after encoding. Concurrent requests
        # may evict each other, but cannot mutate an in-flight request.
        previous, current = self.previous, {}
        pos = reused = 0
        ids = []
        while (end := rendered.find(END, pos)) != -1:
            end += len(END)
            part = rendered[pos:end]
            chunk = previous.get(part)
            if chunk is None:
                chunk = self._tok.encode(part, add_special_tokens=False).ids
            else:
                reused += len(chunk)
            if len(part) >= 4096:
                current[part] = chunk
            ids.extend(chunk)
            pos = end
        ids.extend(self._tok.encode(rendered[pos:], add_special_tokens=False).ids)
        self.previous = current
        print(
            f"[token-cache] reused={reused} total={len(ids)} "
            f"encode_ms={(perf_counter() - start) * 1000:.3f}",
            flush=True,
        )
        return ids


def check():
    from coding_inputs import inputs

    data = inputs()
    tok = CachedTokenizer(ROOT / "models/tokenizer-compat")
    assert tok.enabled
    for text in [data[str(k)] for k in (32, 64, 128, 256, 512)] + [
        "🙂 中文\n" * 1024 + END + END + "\r\n\t",
        "a" * 5000 + "<|im_start|>\n" + END + "   ",
    ]:
        prefix = [{"role": "user", "content": text}]
        for prompt in (
            prefix,
            prefix
            + [
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": data["swe"]},
            ],
            [{"role": "user", "content": text[:-1] + "z"}],
        ):
            kw = {"reasoning_effort": "high", "preserve_thinking": True}
            expected = super(CachedTokenizer, tok).apply_chat_template(prompt, **kw)
            assert tok.apply_chat_template(prompt, **kw) == expected
    print("All rendered prompt IDs match")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    else:
        serve.LightweightQwen4Tokenizer = CachedTokenizer
        serve.main()
