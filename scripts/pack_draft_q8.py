"""Repack the local BF16 DFlash2 projections with the pinned upstream Q8_0 encoder."""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".runtime/qwen4_fast/tools"))
import pack_gguf_iq as pack

MODELS = ROOT / "models"
OUT = ROOT / ".runtime/prefill/attention/dflash2_q8.q4iq"


def projections():
    yield "fc", ["fc.weight"]
    for i in range(5):
        for name, parts in (
            ("qkv", ["self_attn.q", "self_attn.k", "self_attn.v"]),
            ("o", ["self_attn.o"]),
            ("gu", ["mlp.gate", "mlp.up"]),
            ("dn", ["mlp.down"]),
        ):
            yield f"D{i}.{name}", [f"layers.{i}.{p}_proj.weight" for p in parts]


def run():
    keys = dict(projections())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    path = OUT.with_suffix(".part")
    with (
        (MODELS / "dflash2/model.safetensors").open("rb") as src,
        (MODELS / "iq3_xxs/dflash2_q4.q4iq").open("rb") as ref,
    ):
        size = struct.unpack("<Q", src.read(8))[0]
        meta = json.loads(src.read(size))
        magic, version, count, _, length = struct.unpack("<QIIQQ", ref.read(32))
        assert (magic, version, count) == (pack.Q4IQ_MAGIC, 1, 66)
        entries = [struct.unpack("<128sQQII4q", ref.read(184)) for _ in range(count)]
        assert length == ref.seek(0, 2)
        writer = pack.Q4IQWriter(str(path))
        for raw, offset, n, fmt, ndim, *dims in entries:
            name = raw.rstrip(b"\0").decode("ascii")
            ref.seek(offset)
            existing = ref.read(n)
            if name not in keys:
                assert fmt == pack.GGML_BF16
                writer.add_raw(name, existing, fmt, dims[:ndim])
                continue
            assert fmt == pack.GGML_Q4_0 and ndim == 2
            parts = []
            for k in keys.pop(name):
                t = meta[k]
                a, b = t["data_offsets"]
                assert t["dtype"] == "BF16" and b - a == 2 * np.prod(t["shape"])
                src.seek(8 + size + a)
                bits = np.frombuffer(src.read(b - a), dtype="<u2").reshape(t["shape"])
                parts.append(bits)
            x = (np.concatenate(parts, axis=0).astype("<u4") << 16).view("<f4")
            assert list(x.shape) == dims[:ndim] and np.isfinite(x).all()
            if pack.quantize_q4_0_np(x) != existing:
                raise ValueError(
                    f"Reference Q4 projection disagrees with BF16 source at {name}"
                )
            writer.add_raw(name, pack.quantize_q8_0_np(x), pack.GGML_Q8_0, x.shape)
        assert not keys
        writer.finalize()
    path.replace(OUT)
    with OUT.open("rb") as f:
        print(
            "Q4 projections verified. Q8 pack SHA256",
            hashlib.file_digest(f, "sha256").hexdigest(),
        )


if __name__ == "__main__":
    run()
