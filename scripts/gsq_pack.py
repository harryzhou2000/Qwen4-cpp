"""Pack ISTA IQ3 with optional BF16 attention projections for the stock IQ worker."""

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".runtime/qwen4_fast/tools"))
import pack_gguf_iq as iq

DIR = ROOT / "models/gsq-rco"
SOURCE = DIR / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
HASH = "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"
NATIVE = "6e264dfdf96fd8486e46be767340aece189225e4cbec0c2c1e214ecc32d44215"
IQ4 = ROOT / "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
IQ4_HASH = "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class AttentionWriter(iq.Q4IQWriter):
    def __init__(self, path):
        super().__init__(path)
        self.counts = Counter()

    def add_raw(self, name, raw_chunks, ggml_type, shape):
        if name.endswith((".gdn.qkvz", ".gdn.out", ".attn.q", ".attn.o")):
            self.counts[iq.GGML_INFO[ggml_type][0]] += 1
            raw_chunks = iq.gguf_tensor_to_bf16_chunks(raw_chunks, ggml_type, shape)
            ggml_type = iq.GGML_BF16
        super().add_raw(name, raw_chunks, ggml_type, shape)

    def finalize(self):
        assert sum(self.counts.values()) == 80, self.counts
        print("BF16 attention from", self.counts, flush=True)
        super().finalize()


def pack(bf16, *, iq4_dir=None):
    source, expected = (SOURCE, HASH) if iq4_dir is None else (IQ4, IQ4_HASH)
    if digest(source) != expected:
        raise ValueError(f"Unexpected GGUF shard {source}")
    if iq4_dir is None:
        dest = DIR / ("ista-bf16.q4iq" if bf16 else "ista.q4iq")
    else:
        assert bf16
        dest = iq4_dir / "iq4-bf16.q4iq"
    tmp = dest.with_suffix(".partial")
    if dest.exists() or tmp.exists():
        raise FileExistsError(dest)
    original = iq.Q4IQWriter
    try:
        if bf16:
            iq.Q4IQWriter = AttentionWriter
        iq.pack_target_gguf(str(source), str(tmp))
    finally:
        iq.Q4IQWriter = original
    h = digest(tmp)
    if not bf16 and h != NATIVE:
        raise ValueError("Pack differs from the verified stock IQ3 trunk")
    tmp.rename(dest)
    print(dest, h, flush=True)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bf16", action="store_true")
    pack(p.parse_args().bf16)
