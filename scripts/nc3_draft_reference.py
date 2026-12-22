"""Independent Cascade 3 DFlash2 check for Seppia's optional L1 trace.

Run 'prepare' on the GPU with PyTorch and safetensors. Supply taps.bf16 to the
native test, then 'compare' against its stdout. No model-supplied code runs.
"""

import argparse
import contextlib
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from nc3_reference import Reference, unpack
from safetensors import safe_open

PROMPT = [
    10,
    25708,
    1010,
    11,
    1010,
    10,
    3263,
    1010,
    7493,
    1395,
    1032,
    1050,
    1867,
    1032,
    1050,
    1063,
    11,
    1010,
    10,
    1503,
    19464,
    1010,
    12,
    13,
]
LAYERS = [20, 27, 34, 43, 49]
ANCHOR = 1050
MASK = 18


def rotate(x, start):
    steps = torch.arange(len(x), device=x.device, dtype=torch.float) + start
    freq = 1e7 ** (-torch.arange(64, device=x.device, dtype=torch.float) / 64)
    angle = torch.outer(steps, freq)[:, None, :]
    a, b = x.float().chunk(2, -1)
    c, s = angle.cos(), angle.sin()
    return torch.cat([a * c - b * s, b * c + a * s], -1).bfloat16()


def mix(x, projection, kernel):
    # Two causal offsets per side, one dynamic coefficient per group of 16.
    weight = kernel.float()[None, :, :] + projection.float().repeat_interleave(16, -1)
    prev = F.pad(x.float()[:-1], (0, 0, 1, 0))
    return weight[:, 0] * x.float() + weight[:, 1] * prev


class Draft:
    def __init__(self, target, draft):
        self.target = target
        self.draft = draft

    def weight(self, name):
        return self.draft.get_tensor(name).cuda()

    def dense(self, x, name):
        # Deliberately reconstruct the entire block transform before cropping.
        su = self.weight(name + ".suh").float()
        sv = self.weight(name + ".svh").float()
        compressed = self.weight(name + ".trellis")
        parts = []
        for tile in compressed.split(128, dim=1):
            k, n, b = tile.shape
            assert b == 128 and len(su) == k * 16
            m = unpack(tile.contiguous(), self.target.lut, self.target.layout[64])
            m = m.reshape(k, n, 16, 16).transpose(1, 2).reshape(16 * k, 16 * n)
            had = self.target.had
            parts.append(had(had(m.float()).T).T)
        w = (torch.cat(parts, 1) * su[:, None] * sv).bfloat16()
        return (x.float() @ w.float()).bfloat16()

    def norm(self, x, name):
        x = x.float()
        return (
            x
            * (x.square().mean(-1, True) + 1e-5).rsqrt()
            * self.weight(name + ".weight").float()
        ).bfloat16()

    def conv(self, x, base, name, fn):
        x = self.norm(
            x,
            base
            + (
                "input_layernorm" if name == "attention" else "post_attention_layernorm"
            ),
        )
        stem = base + name + "_conv."
        coeff = self.dense(x, stem + "kernel_projection")[:, :672].reshape(8, 2, 2, 168)
        kernel = self.weight(stem + "base_kernel")
        h = mix(x, coeff[:, 0], kernel[0]).bfloat16()
        return mix(fn(h), coeff[:, 1], kernel[1])

    def self_attention(self, x, context, base):
        stem = base + "self_attn."

        def project(name, data, heads):
            return self.dense(data, stem + name + "_proj").reshape(
                len(data), heads, 128
            )

        joined = torch.cat([context, x])
        q = rotate(self.norm(project("q", x, 32), stem + "q_norm"), len(context))
        k = rotate(self.norm(project("k", joined, 2), stem + "k_norm"), 0)
        v = project("v", joined, 2)
        scores = q.transpose(0, 1).float() @ k.transpose(
            0, 1
        ).float().repeat_interleave(16, 0).transpose(-2, -1)
        mask = torch.ones_like(scores, dtype=torch.bool).triu(1 + len(context))
        p = (scores / math.sqrt(128)).masked_fill(mask, -torch.inf).softmax(-1)
        out = (
            (p @ v.transpose(0, 1).float().repeat_interleave(16, 0))
            .transpose(0, 1)
            .reshape(8, -1)
        )
        return self.dense(out.bfloat16(), stem + "o_proj")

    def feed_forward(self, x, base):
        stem = base + "mlp."
        z = (
            F.silu(self.dense(x, stem + "gate_proj").float())
            * self.dense(x, stem + "up_proj").float()
        )
        return self.dense(z.bfloat16(), stem + "down_proj")

    def forward(self, taps):
        context = self.norm(self.dense(taps, "fc"), "hidden_norm")
        name = "backbone.embeddings.weight"
        residual = (
            self.target.sources[name].get_tensor(name)[[ANCHOR] + [MASK] * 7].cuda()
        )
        for layer in range(5):
            base = f"layers.{layer}."
            h = self.conv(
                residual,
                base,
                "attention",
                lambda x, base=base: self.self_attention(x, context, base),
            )
            residual = (residual.float() + h).bfloat16()
            h = self.conv(
                residual, base, "mlp", lambda x, base=base: self.feed_forward(x, base)
            )
            residual = (residual.float() + h).bfloat16()
        hidden = self.norm(residual[1:], "norm")
        logits = self.target.linear("lm_head", hidden, logits=True)
        projection = self.weight(
            "candidate_selector.hidden_projection.weight"
        ).bfloat16()
        selector = (hidden.float() @ projection.float().T).bfloat16()
        return logits, selector.float()


@torch.inference_mode()
def prepare(args):
    torch.set_float32_matmul_precision("highest")
    args.work.mkdir(parents=True, exist_ok=True)
    with (
        contextlib.ExitStack() as st,
        tempfile.TemporaryDirectory(dir=args.work) as tmp,
    ):
        target = Reference(args.target, st, "int8", backend="pread")
        draft = st.enter_context(
            safe_open(
                str(args.draft / "model.safetensors"),
                framework="pt",
                device="cpu",
                backend="pread",
            )
        )
        answer = target.forward(PROMPT, len(PROMPT) - 1, Path(tmp))
        if int(np.argmax(answer[-1])) != ANCHOR:
            raise RuntimeError("The independent target disagreed on the anchor")
        states = np.concatenate(
            [np.load(Path(tmp) / f"hidden-{i}.npy") for i in LAYERS], axis=1
        )
        taps = torch.from_numpy(states).cuda().bfloat16()
        assert taps.shape == (24, 13440)
        taps.view(torch.uint16).cpu().numpy().tofile(args.work / "taps.bf16")
        logits, selector = Draft(target, draft).forward(taps)
        if not (torch.isfinite(logits).all() and torch.isfinite(selector).all()):
            raise ValueError("Nonfinite draft outputs")
        np.savez(
            args.work / "draft.npz",
            logits=logits.cpu().numpy(),
            selector=selector.cpu().numpy(),
        )
    print("Saved independent target taps and draft scores to", args.work)


def read_samples(path):
    rows = []
    greedy = []
    for line in path.read_text("utf-8", errors="replace").splitlines():
        if line.startswith("nc3_greedy "):
            if greedy:
                raise ValueError("More than one native greedy draft")
            greedy = list(map(int, line.split()[1:]))
        if line.startswith("nc3_sparse "):
            fields = line.split()
            ids, prob = zip(*(pair.split("=") for pair in fields[2:]))
            ids = torch.tensor(list(map(int, ids)))
            prob = torch.tensor(list(map(float, prob)))
            if (
                len(ids) != 16
                or len(set(ids.tolist())) != 16
                or ids.min() < 0
                or ids.max() >= 131072
                or not torch.isfinite(prob).all()
                or prob.min() < 0
                or abs(float(prob.sum()) - 1) > 1e-4
                or int(fields[1]) not in ids.tolist()
            ):
                raise ValueError("Invalid native sparse proposal")
            rows.append((int(fields[1]), ids, prob))
    if len(greedy) != 7 or len(rows) != 7 or any(t < 0 or t >= 131072 for t in greedy):
        raise ValueError(
            "Expected one native seven-token draft with sparse probabilities"
        )
    return greedy, rows


def compare(args):
    saved = np.load(args.work / "draft.npz")
    logits, selector = (torch.from_numpy(saved[key]) for key in ("logits", "selector"))
    actual, rows = read_samples(args.log)
    pred = ANCHOR
    sampled = ANCHOR
    details = []
    with safe_open(
        str(args.draft / "model.safetensors"),
        framework="pt",
        device="cpu",
        backend="pread",
    ) as f:
        left = f.get_tensor("candidate_selector.predecessor_codebook")
        right = f.get_tensor("candidate_selector.successor_codebook")
        for i, (token, ids, prob) in enumerate(rows):
            top = logits[i].topk(16).indices

            def scores(indices, previous, i=i):
                return logits[i, indices] + right[indices].float() @ (
                    left[previous].float() * selector[i]
                )

            reference = scores(top, pred)
            before = pred
            pred = int(top[reference.argmax()])
            aligned = scores(top, actual[i - 1] if i else ANCHOR)
            order = aligned.topk(2)
            sparse = scores(ids, sampled).softmax(0)
            overlap = len(set(top.tolist()).intersection(ids.tolist()))
            ref_full = scores(top, sampled).softmax(0)
            diff = torch.zeros(logits.shape[-1])
            diff[top] = ref_full
            diff[ids] -= prob
            details.append(
                {
                    "row": i + 1,
                    "reference": pred,
                    "native": actual[i],
                    "matched_predecessor_top1": int(top[order.indices[0]]),
                    "matched_predecessor_gap": float(order.values[0] - order.values[1]),
                    "greedy_previous": before,
                    "sampled_previous": sampled,
                    "sampled": token,
                    "overlap": overlap,
                    "top16_tv": float(diff.abs().sum() / 2),
                    "common_support_tv": float((sparse - prob).abs().sum() / 2),
                }
            )
            sampled = token
    report = {
        "taps_sha256": hashlib.sha256(
            (args.work / "taps.bf16").read_bytes()
        ).hexdigest(),
        "anchor": ANCHOR,
        "top1": sum(x["reference"] == x["native"] for x in details),
        "matched_predecessor_top1": sum(
            x["matched_predecessor_top1"] == x["native"] for x in details
        ),
        "candidate_overlap": sum(x["overlap"] for x in details),
        "mean_tv": sum(x["top16_tv"] for x in details) / 7,
        "rows": details,
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", "utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "compare"))
    p.add_argument("--target", type=Path)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--log", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        if not args.target:
            p.error("prepare needs --target")
        prepare(args)
    else:
        if not args.log:
            p.error("compare needs --log")
        compare(args)


if __name__ == "__main__":
    main()
