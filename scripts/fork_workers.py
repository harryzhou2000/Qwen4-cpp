"""Run real Qwen4 experts in isolated ggml graphs on Windows. No inference-server changes."""

import argparse
import ctypes as c
import hashlib
import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from gsq_pack import IQ4, IQ4_HASH, digest, iq

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / ".runtime/llama"
P, I, L, Z = c.c_void_p, c.c_int, c.c_int64, c.c_size_t
X = 2048
H = 512
COUNT = 8
TYPES = (23, 23, 12)


class Params(c.Structure):
    _fields_ = [("size", Z), ("buffer", P), ("no_alloc", c.c_bool)]


def fn(dll, name, ret, *args):
    f = getattr(dll, name)
    f.argtypes = args
    f.restype = ret
    return f


def cuda_peers():
    d = c.WinDLL("nvcuda.dll")
    assert d.cuInit(0) == 0
    peers = []
    devices = []
    for i in range(2):
        name = c.create_string_buffer(128)
        assert d.cuDeviceGetName(name, len(name), i) == 0
        devices.append(name.value.decode())
        value = I()
        assert d.cuDeviceCanAccessPeer(c.byref(value), i, 1 - i) == 0
        peers.append(value.value)
    assert "4080" in devices[0] and "3060" in devices[1], devices
    return devices, peers


class Api:
    def __init__(self, threads):
        self.dll_dir = os.add_dll_directory(str(LIB))
        base, cuda, cpu = [
            c.CDLL(str(LIB / ("ggml-" + n + ".dll")))
            for n in ("base", "cuda", "cpu-zen4")
        ]
        self.init = fn(base, "ggml_init", P, Params)
        self.tensor = fn(base, "ggml_new_tensor_3d", P, P, I, L, L, L)
        self.mul = fn(base, "ggml_mul", P, P, P, P)
        self.silu = fn(base, "ggml_silu", P, P, P)
        self.mm = fn(base, "ggml_mul_mat_id", P, P, P, P, P)
        self.graph = fn(base, "ggml_new_graph", P, P)
        self.expand = fn(base, "ggml_build_forward_expand", None, P, P)
        self.alloc = fn(base, "ggml_backend_alloc_ctx_tensors", P, P, P)
        self.compute = fn(base, "ggml_backend_graph_compute", I, P, P)
        self.set = fn(base, "ggml_backend_tensor_set", None, P, P, Z, Z)
        self.get = fn(base, "ggml_backend_tensor_get", None, P, P, Z, Z)
        self.free = fn(base, "ggml_free", None, P)
        self.free_buffer = fn(base, "ggml_backend_buffer_free", None, P)
        self.free_backend = fn(base, "ggml_backend_free", None, P)
        self.nbytes = fn(base, "ggml_nbytes", Z, P)
        init_cuda = fn(cuda, "ggml_backend_cuda_init", P, I)
        self.backends = [
            init_cuda(0),
            init_cuda(1),
            fn(cpu, "ggml_backend_cpu_init", P)(),
        ]
        assert all(self.backends)
        fn(cpu, "ggml_backend_cpu_set_n_threads", None, P, I)(self.backends[2], threads)

    def close(self):
        for backend in self.backends:
            self.free_backend(backend)


def weights(layer):
    model = iq.GGUFReaderFast(IQ4)
    weights = []
    for name, code, a, b in zip(
        ("gate", "up", "down"), TYPES, (X, X, H), (H, H, X), strict=True
    ):
        key = f"blk.{layer}.ffn_{name}_exps.weight"
        shape, ty, _, size = model.tensors[key]
        assert shape == (a, b, 256) and code == ty
        raw = np.frombuffer(
            model.get_view(key), dtype=np.uint8, count=size // 256 * COUNT
        ).copy()
        weights.append(raw.reshape(COUNT, -1))
    return weights


def reference(data, x, scales):
    gate, up, down = [
        iq.dequant_ggml_blocks_f32(raw.ravel(), ty).reshape(COUNT, b, a)
        for raw, ty, a, b in zip(data, TYPES, (X, X, H), (H, H, X), strict=True)
    ]
    g, u = x @ gate.transpose(0, 2, 1), x @ up.transpose(0, 2, 1)
    partials = (g / (1 + np.exp(-g)) * u) @ down.transpose(0, 2, 1)
    return merge(partials.transpose(1, 0, 2), scales)


def merge(out, scales):
    values = np.zeros((len(out), X), np.float32)
    for i in range(COUNT):
        values += out[:, i, :] * scales[:, i, None]
    return values


class Worker:
    def __init__(self, api, device, data, x, start, stop):
        a = self.api = api
        self.backend = a.backends[device]
        self.device = device
        self.start, self.stop = start, stop
        self.x = x
        self.ctx = ctx = a.init(Params(2 << 20, None, True))
        assert ctx
        n = stop - start
        self.data = [v[start:stop] for v in data]
        self.experts = [
            a.tensor(ctx, ty, d, b, n)
            for ty, d, b in zip(TYPES, (X, X, H), (H, H, X), strict=True)
        ]
        self.input = a.tensor(ctx, 0, X, 1, len(x))
        self.routes = a.tensor(ctx, 26, n, len(x), 1)
        g, u = [a.mm(ctx, w, self.input, self.routes) for w in self.experts[:2]]
        act = a.mul(ctx, a.silu(ctx, g), u)
        self.output = a.mm(ctx, self.experts[2], act, self.routes)
        self.graph = a.graph(ctx)
        a.expand(self.graph, self.output)
        self.buffer = a.alloc(ctx, self.backend)
        assert self.buffer
        self.result = np.empty((len(x), n, X), dtype=np.float32)
        assert a.nbytes(self.output) == self.result.nbytes
        self.load()
        self.upload(x)
        self.write(self.routes, np.tile(np.arange(n, dtype=np.int32), (len(x), 1)))

    def write(self, tensor, x):
        assert x.flags.c_contiguous and self.api.nbytes(tensor) == x.nbytes
        self.api.set(tensor, x.ctypes.data, 0, x.nbytes)

    def load(self):
        for tensor, raw in zip(self.experts, self.data, strict=True):
            self.write(tensor, raw)

    def upload(self, x):
        self.write(self.input, x)

    def compute(self):
        if self.api.compute(self.backend, self.graph):
            raise RuntimeError("ggml graph failed")

    def read(self, tensor, out):
        self.api.get(tensor, out.ctypes.data, 0, out.nbytes)

    def run(self):
        self.compute()
        self.read(self.output, self.result)

    def close(self):
        self.api.free_buffer(self.buffer)
        self.api.free(self.ctx)


def summarize(samples):
    return {
        "median_us": round(statistics.median(samples) / 1000, 3),
        "p95_us": round(float(np.percentile(samples, 95)) / 1000, 3),
    }


def measure(fn, repeats):
    for _ in range(10):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        times.append(time.perf_counter_ns() - t0)
    return summarize(times)


def errors(x, ref):
    assert np.all(np.isfinite(x))
    return {
        "relative_l2": float(np.linalg.norm(x - ref) / np.linalg.norm(ref)),
        "max_abs": float(np.max(np.abs(x - ref))),
        "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
    }


def profile(api, blocks, tokens, repeats, pool):
    rng = np.random.default_rng(4080 + tokens)
    x = rng.normal(0, 0.1, (tokens, X)).astype(np.float32)
    scores = rng.uniform(0.2, 1, (tokens, COUNT)).astype(np.float32)
    scores /= scores.sum(1, keepdims=True)
    data = blocks[0]
    ref = reference(data, x, scores)
    ref2 = reference(blocks[1], x + ref, scores)
    payload = sum(v[0].nbytes for v in data)
    ws = {}

    def worker(dev, first, end, layer=0):
        key = (dev, first, end, layer)
        if key not in ws:
            ws[key] = Worker(api, dev, blocks[layer], x, first, end)
        return ws[key]

    main = worker(0, 0, 8)
    main.run()
    base = merge(main.result, scores)
    host_x = np.empty_like(x)
    host_parts = np.empty_like(main.result)
    rows = {}
    legs = {}
    for dev, name in enumerate(("4080", "3060", "cpu")):
        for first in (0, 4, 7):
            w = worker(dev, first, 8)
            w.run()
            legs[f"{name}-{8 - first}"] = {
                "compute": measure(w.compute, repeats),
                "upload": measure(lambda w=w: w.upload(x), repeats),
                "download": measure(lambda w=w: w.read(w.output, w.result), repeats),
                "weights": measure(w.load, repeats),
            }
    legs["ordered_merge"] = measure(lambda: merge(main.result, scores), repeats)
    legs["activation_d2h"] = measure(lambda: main.read(main.input, host_x), repeats)

    def run_case(name, partition, cold=0, concurrent=True):
        local, *others = [worker(*p) for p in partition]
        assert local.device == 0 and local.start == 0
        assert [j for w in [local, *others] for j in range(w.start, w.stop)] == list(
            range(8)
        )
        events = []

        def launch(w):
            begin = time.perf_counter_ns()
            if w is not local:
                w.upload(host_x)
            w.run()
            return begin, time.perf_counter_ns()

        def iteration():
            if cold:
                for t, v in zip(local.experts, data, strict=True):
                    values = v[-cold:]
                    api.set(
                        t, values.ctypes.data, v.nbytes - values.nbytes, values.nbytes
                    )
            if others:
                local.read(local.input, host_x)
            pending = [pool.submit(launch, w) for w in others] if concurrent else []
            first = launch(local)
            start_wait = time.perf_counter_ns()
            rest = (
                [f.result() for f in pending]
                if concurrent
                else [launch(w) for w in others]
            )
            end_wait = time.perf_counter_ns()
            for w in [local, *others]:
                host_parts[:, w.start : w.stop, :] = w.result
            merged = merge(host_parts, scores)
            local.upload(merged)
            # Restore the fixed input outside the measured interval.
            duration = time.perf_counter_ns()
            intervals = [first, *rest]
            overlap = max(
                0, min(b for a, b in intervals) - max(a for a, b in intervals)
            )
            events.append((end_wait - start_wait, overlap if rest else 0))
            return merged, duration

        times = []
        for i in range(10 + repeats):
            local.upload(x)
            start = time.perf_counter_ns()
            out, end = iteration()
            if i >= 10:
                times.append(end - start)
        local.upload(x)
        row = {
            "latency": summarize(times),
            "wait_after_local": summarize([v[0] for v in events[10:]]),
            "worker_overlap": summarize([v[1] for v in events[10:]]),
            "vs_4080": errors(out, base),
            "vs_dequantized": errors(out, ref),
            "cold_bytes": payload * cold,
            "host_transfer_bytes": x.nbytes
            * (1 + bool(others) + sum(w.device == 1 for w in others))
            + sum(w.result.nbytes for w in (local, *others) if w.device != 2),
            "partition": partition,
        }
        assert row["vs_dequantized"]["relative_l2"] < 0.05
        rows[name] = row
        print(tokens, name, row["latency"], row["vs_4080"]["relative_l2"], flush=True)

    run_case("resident", [(0, 0, 8)])
    for cold in (1, 4):
        ready = 8 - cold
        run_case(f"refill-{cold}", [(0, 0, 8)], cold=cold)
        for dev, name in [(1, "3060"), (2, "cpu")]:
            run_case(f"{name}-{cold}", [(0, 0, ready), (dev, ready, 8)])
    mixed = [(0, 0, 4), (1, 4, 7), (2, 7, 8)]
    run_case("triple-serial", mixed, concurrent=False)
    run_case("triple", mixed)

    for dev, name in [(0, "two-local"), (1, "contiguous-split")]:
        second = worker(dev, 0, 8, 1)

        def two_blocks(second=second):
            main.run()
            second.upload(x + merge(main.result, scores))
            second.run()
            out = merge(second.result, scores)
            main.upload(out)
            end = time.perf_counter_ns()
            main.upload(x)
            return out, end

        samples = []
        for i in range(10 + repeats):
            begin = time.perf_counter_ns()
            out, end = two_blocks()
            if i >= 10:
                samples.append(end - begin)
        rows[name] = {
            "latency": summarize(samples),
            "vs_dequantized": errors(out, ref2),
        }
        assert rows[name]["vs_dequantized"]["relative_l2"] < 0.08
        print(tokens, name, rows[name]["latency"], flush=True)
    for w in ws.values():
        w.close()
    return {"tokens": tokens, "components": legs, "cases": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    if args.output.exists() or args.repeats < 10 or not 1 <= args.threads <= 24:
        p.error("Use a new file, at least ten repeats and 1–24 threads")
    devices, peers = cuda_peers()
    assert digest(IQ4) == IQ4_HASH
    blocks = [weights(i) for i in [0, 1]]
    meta = {
        "devices": devices,
        "peers": peers,
        "threads": args.threads,
        "repeats": args.repeats,
        "shard_sha256": IQ4_HASH,
        "ggml": {
            name: digest(LIB / ("ggml-" + name + ".dll"))
            for name in ("base", "cuda", "cpu-zen4")
        },
        "fixture": "blk.0 and blk.1, experts 0..7, synthetic activations and mixture weights",
        "results": [],
    }
    api = Api(args.threads)
    try:
        with ThreadPoolExecutor(2) as pool:
            for tokens in (1, 8):
                meta["results"].append(profile(api, blocks, tokens, args.repeats, pool))
    finally:
        api.close()
    args.output.write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    main()
