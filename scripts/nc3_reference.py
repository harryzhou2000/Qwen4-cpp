"""Independent single-sequence NC3 EXL3 oracle for Seppia SEPLOG1 traces.

Run with a CUDA PyTorch environment with numpy and safetensors.
No ExLlama or Seppia libraries are loaded. The weight layout follows
turboderp-org/exllamav3 030a1bd tests/testlib/trellis.py. The forward pass
follows nvidia/Nemotron-Labs-Cascade-3-30B-A3B 69f8b67 modeling_nemotron_h.py.
"""

import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from nc3_trace import read_trace
from safetensors import safe_open


def codebook():
    word = np.arange(65536, dtype=np.uint32) * np.uint32(0x83DCD12D)
    total = word.view(np.uint8).reshape(-1, 4).sum(1).astype(np.float64)
    inv, bias = np.array([0x1EEE, 0xC931], dtype=np.uint16).view(np.float16)
    return torch.from_numpy(
        ((1024 + total) * float(inv) + float(bias)).astype(np.float16)
    ).cuda()


def trellis_layout(words):
    # Each stored position is ordered by MMA lane, then fragment offset.
    i = torch.arange(256, device="cuda", dtype=torch.int64)
    row, col = i // 16, i % 16
    pos = ((col % 8) * 4 + (row % 8) // 2) * 8 + row % 2 + row // 8 * 2 + col // 8 * 4
    start = ((pos + 1) * words // 8 - 16) % (words * 32)
    return start // 32, (start // 32 + 1) % words, (32 - start % 32).int()


def unpack(t, lut, layout):
    # u32 pair -> circular 16-bit window, independent of native CUDA.
    a, b, shift = layout
    src = t.view(torch.int32)
    first = src.index_select(-1, a)
    second = src.index_select(-1, b)
    win = (
        (first << (32 - shift)) | ((second >> shift) & ((1 << (32 - shift)) - 1))
    ) >> 16
    return lut[(win & 65535).long()]


class Reference:
    def __init__(self, path, stack, kv="bf16", *, backend=None):
        self.path = path
        self.kv = kv
        self.cfg = json.loads((path / "config.json").read_text("utf8"))
        names = json.loads((path / "model.safetensors.index.json").read_text("utf8"))[
            "weight_map"
        ]
        storage = {"backend": backend} if backend is not None else {}
        files = {
            f: stack.enter_context(
                safe_open(str(path / f), framework="pt", device="cpu", **storage)
            )
            for f in set(names.values())
        }
        self.sources = {k: files[v] for k, v in names.items()}
        self.lut = codebook()
        self.layout = {w: trellis_layout(w) for w in [28, 32, 40, 64]}
        h = torch.ones((1, 1), device="cuda")
        for _ in range(7):
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        self.h = h / math.sqrt(128)

    def get(self, key):
        return self.sources[key].get_tensor(key).cuda()

    def had(self, x):
        return (x.reshape(-1, 128).float() @ self.h).view(x.shape)

    def linear(self, key, x, logits=False):
        su = self.get(key + ".suh").float()
        sv = self.get(key + ".svh").float()
        t = self.get(key + ".trellis")
        if x.size(-1) < su.numel():
            x = F.pad(x, (0, su.numel() - x.size(-1)))
        x = self.had(x.float() * su).half().float()
        parts = []
        for tile in t.split(256, dim=1):
            k, n, b = tile.shape
            vals = unpack(tile.contiguous(), self.lut, self.layout[b // 2])
            mat = vals.reshape(k, n, 16, 16).transpose(1, 2).reshape(16 * k, 16 * n)
            parts.append(x @ mat.float())
        y = self.had(torch.cat(parts, dim=-1)) * sv
        return y if logits else y.bfloat16()

    def norm(self, x, key):
        w = self.get(key + ".weight")
        z = x.float()
        return (
            z * (z.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * w.float()
        ).bfloat16()

    def mamba(self, x, key):
        t = len(x)
        z, v, dt = (
            self.linear(key + ".in_proj", x)[:, :10304]
            .float()
            .split((4096, 6144, 64), dim=1)
        )
        w = self.get(key + ".conv1d.weight").float().squeeze(1)
        b = self.get(key + ".conv1d.bias").float()
        window = F.pad(v, (0, 0, 3, 0)).unfold(0, 4, 1)
        x, B, C = (
            F.silu((window * w).sum(-1) + b)
            .bfloat16()
            .float()
            .split((4096, 1024, 1024), dim=1)
        )
        dt = F.softplus(dt + self.get(key + ".dt_bias").float())
        decay = torch.exp(-dt * self.get(key + ".A_log").float().exp())
        D = self.get(key + ".D").float()
        x = x.view(t, 64, 64)
        B = B.view(t, 8, 128).repeat_interleave(8, dim=1)
        C = C.view(t, 8, 128).repeat_interleave(8, dim=1)
        s = x.new_zeros((64, 64, 128))
        ys = []
        for j in range(t):
            s = (
                s * decay[j, :, None, None]
                + (dt[j, :, None] * x[j]).unsqueeze(2) * B[j, :, None, :]
            )
            ys.append((s * C[j, :, None, :]).sum(2) + D[:, None] * x[j])
        y = torch.stack(ys).view(t, -1) * F.silu(z)
        y = y.view(t, 8, 512)
        y = y * (y.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        y = y.flatten(1) * self.get(key + ".norm.weight").float()
        return self.linear(key + ".out_proj", y.bfloat16())

    def attention(self, x, key):
        def project(name, h):
            return (
                self.linear(key + "." + name + "_proj", x)
                .view(len(x), h, 128)
                .transpose(0, 1)
                .float()
            )

        def cache(name):
            x = project(name, 2)
            if self.kv == "fp8":
                scale = x.abs().amax(-1, keepdim=True) / 448
                z = torch.where(scale > 0, x / scale, 0.0).clamp(-448, 448)
                x = z.to(torch.float8_e4m3fn).float() * scale
            elif self.kv == "int8":
                groups = x.unflatten(-1, (4, 32))
                scale = (groups.abs().amax(-1, keepdim=True) / 127).half().float()
                codes = (
                    torch.where(scale > 0, groups / scale, 0.0).round().clamp(-127, 127)
                )
                x = (codes * scale).flatten(-2)
            return x.repeat_interleave(16, dim=0)

        q, k, v = project("q", 32), cache("k"), cache("v")
        score = q @ k.transpose(1, 2) / math.sqrt(128)
        mask = torch.ones_like(score, dtype=torch.bool).triu(1)
        y = score.masked_fill(mask, -torch.inf).softmax(-1) @ v
        return self.linear(
            key + ".o_proj", y.transpose(0, 1).reshape(len(x), -1).bfloat16()
        )

    def mlp(self, x, key, width):
        u = self.linear(key + ".up_proj", x)[:, :width]
        return self.linear(key + ".down_proj", torch.relu(u).square())

    def moe(self, x, key):
        p = (x.float() @ self.get(key + ".gate.weight").float().T).sigmoid()
        priority = p + self.get(key + ".gate.e_score_correction_bias")
        idx = priority.topk(6, dim=1).indices
        score = p.gather(1, idx)
        score = score / score.sum(1, keepdim=True) * 2.5
        shared = self.mlp(x, key + ".shared_experts", 3712)
        outputs = torch.empty((*idx.shape, x.shape[1]), dtype=x.dtype, device=x.device)
        for e in idx.unique().tolist():
            rows, slots = torch.where(idx == e)
            outputs[rows, slots] = self.mlp(x[rows], key + f".experts.{e}", 1856)
        return shared + (outputs.float() * score.unsqueeze(-1)).sum(1).bfloat16()

    @torch.inference_mode()
    def forward(self, ids, start, dump=None):
        source = self.sources["backbone.embeddings.weight"]
        x = source.get_tensor("backbone.embeddings.weight")[ids].cuda()
        for i, kind in enumerate(self.cfg["hybrid_override_pattern"]):
            key = f"backbone.layers.{i}"
            mixer = {"M": self.mamba, "E": self.moe, "*": self.attention}[kind]
            x = x + mixer(self.norm(x, key + ".norm"), key + ".mixer")
            if dump:
                np.save(dump / f"hidden-{i}.npy", x.float().cpu().numpy())
        z = self.norm(x[start:], "backbone.norm_f")
        logits = self.linear("lm_head", z, logits=True)
        if not logits.isfinite().all():
            raise ValueError("Non-finite reference")
        return logits.cpu().numpy()


def report(y, ref):
    if y.shape != ref.shape or not (np.isfinite(y).all() and np.isfinite(ref).all()):
        raise ValueError("Invalid logits or dimensions")
    y, ref = torch.from_numpy(y).double(), torch.from_numpy(ref).double()
    kl = (ref.softmax(-1) * (ref.log_softmax(-1) - y.log_softmax(-1))).sum(-1)
    top = ref.topk(2).values
    gap = top[:, 0] - top[:, 1]
    return [
        {
            "cos": float(c),
            "kl": float(k),
            "actual": int(a),
            "reference": int(b),
            "margin": float(m),
        }
        for c, k, a, b, m in zip(
            F.cosine_similarity(y, ref), kl, y.argmax(-1), ref.argmax(-1), gap
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument(
        "--summary",
        type=Path,
        help="Save per-trace metrics, hashes and top-1 disagreements",
    )
    parser.add_argument("--kv", choices=("bf16", "int8", "fp8"), default="bf16")
    parser.add_argument(
        "--also",
        nargs="+",
        type=Path,
        default=[],
        help="Compare additional traces on the same token stream",
    )
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    files = [args.trace, *args.also]
    traces = [read_trace(path) for path in files]
    stats = [[] for _ in files]
    differences = [[] for _ in files]
    with contextlib.ExitStack() as stack:
        model = Reference(args.model, stack, args.kv)
        for i, group in enumerate(zip(*traces, strict=True)):
            case = group[0][0]
            if any(meta != case for meta, _ in group):
                raise ValueError("Trace tokens differ. Run the references separately.")
            prompt = case["prompt_ids"]
            ids = prompt + case["decode_tokens"]
            ref = model.forward(ids, len(prompt) - 1)
            if args.save:
                np.save(args.save / f"ref-{i}.npy", ref)
            for path, (_, y), results, mismatches in zip(
                files, group, stats, differences, strict=True
            ):
                rows = report(y, ref)
                for pos, row in enumerate(rows):
                    if row["actual"] != row["reference"]:
                        mismatches.append(
                            {"case": case["name"], "position": pos, **row}
                        )
                print(
                    json.dumps(
                        {
                            "file": path.name,
                            "name": case["name"],
                            "prompt_tokens": len(prompt),
                            "rows": rows,
                        }
                    ),
                    flush=True,
                )
                results.extend(rows)
    if not stats[0]:
        raise ValueError("No cases")
    success = True
    summary = []
    for path, values, mismatches in zip(files, stats, differences, strict=True):
        cos = np.mean([r["cos"] for r in values])
        kl = np.mean([r["kl"] for r in values])
        passed = bool(cos > 0.99 and kl < 0.10)
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        result = {
            "file": path.name,
            "sha256": sha,
            "kv": args.kv,
            "rows": len(values),
            "cos": cos,
            "kl": kl,
            "min_cos": min(r["cos"] for r in values),
            "max_kl": max(r["kl"] for r in values),
            "top1": sum(r["actual"] == r["reference"] for r in values),
            "differences": mismatches,
            "pass": passed,
        }
        print(json.dumps(result))
        summary.append(result)
        success &= passed
    if args.summary:
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
