"""Native ExLlamaV3 resident comparator for the single-device NC3 coding runs."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path

import nc3_bench as bench

VERSION = "1.7.5"
RECIPE = {
    "max_draft_tokens": 7,
    "dynamic": True,
    "confidence": 0.25,
    "draft_max_rows": 16,
}


def key(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def weight_files(path, pack):
    # The collector hashes the complete files once. Re-check identities on every load.
    _, repo, revision, names = bench.PACKS[pack]
    return {
        "repo": repo,
        "revision": revision,
        "files": {
            name: (
                (path / name).stat().st_size
                if name.endswith(".safetensors")
                else bench.digest((path / name).read_bytes())
            )
            for name in names
        },
    }


def cases(stage, reference, selected):
    if stage == "coding":
        jobs = list(bench.coding())
    else:
        jobs = [(name, items, 8192, 128, []) for name, items in bench.he_shards()]
    if selected:
        unknown = set(selected) - {j[0] for j in jobs}
        if unknown:
            raise ValueError(f"Unknown cases {sorted(unknown)}")
        jobs = [j for j in jobs if j[0] in selected]
    results = {}
    for name, prompts, size, chunk, options in jobs:
        path = reference / (name + "-out.json")
        record = bench.load(reference / (name + ".run.json"))
        if record["inputs"] != key(prompts) or record["output_sha256"] != bench.digest(
            path.read_bytes()
        ):
            raise ValueError(f"Mismatched reference inputs for {name}")
        native = bench.load(path)
        if native["max_ctx_tokens"] != size or "kv=int8" not in record["args"]:
            raise ValueError(f"Unexpected Seppia reference for {name}")
        requests = []
        for p, gold in zip(prompts, native["items"], strict=True):
            if (
                gold["name"] != p["name"]
                or len(gold["prompt_ids"]) != gold["prompt_tokens"]
            ):
                raise ValueError(f"Prompt ID mismatch for {p['name']}")
            requests.append(
                {
                    "name": p["name"],
                    "prompt_ids": gold["prompt_ids"],
                    "max_tokens": p["max_tokens"],
                }
            )
        results[name] = (requests, size, chunk, bool(options))
    return results


def run(args):
    import torch
    from exllamav3 import (
        ArgmaxSampler,
        Cache,
        CacheLayer_quant,
        Config,
        Generator,
        Job,
        Model,
        Tokenizer,
    )

    version = importlib.metadata.version("exllamav3")
    if version.split("+")[0] != VERSION:
        raise RuntimeError(f"Expected ExLlamaV3 {VERSION}, got {version}")
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU via CUDA_VISIBLE_DEVICES")
    print(
        "engine", version, torch.__version__, torch.cuda.get_device_name(0), flush=True
    )
    jobs = cases(args.stage, args.reference, args.only)
    if not jobs:
        raise ValueError("No cases requested")
    size = max(spec[1] for spec in jobs.values())
    chunk = max(256, max(spec[2] for spec in jobs.values()))
    if any(spec[1] != size or max(256, spec[2]) != chunk for spec in jobs.values()):
        raise ValueError("Use a separate process per context and chunk size")
    args.work.mkdir(exist_ok=True, parents=True)
    meta = {
        "engine": "ExLlamaV3",
        "version": version,
        "torch": torch.__version__,
        "triton_windows": importlib.metadata.version("triton-windows")
        if os.name == "nt"
        else None,
        "device": torch.cuda.get_device_name(0),
        "batch": 1,
        "kv": "Q8",
        "ctx": size,
        "chunk": chunk,
        "draft": RECIPE if args.dflash else None,
        "sampler": "ArgmaxSampler",
        "target_files": weight_files(args.model, "nc3-exl3"),
        "draft_files": weight_files(args.drafter, "nc3-dflash2")
        if args.dflash
        else None,
    }
    config = Config.from_directory(str(args.model))
    model = Model.from_config(config)
    print("target", type(model).__name__, flush=True)
    draft = None
    draft_cache = None
    if args.dflash:
        dc = Config.from_directory(str(args.drafter))
        draft = Model.from_config(dc)
        if not draft.caps.get("dflash_draft") or draft.caps["default_draft_size"] != 7:
            raise ValueError("Expected a seven-token DFlash2 draft")
        print("draft", type(draft).__name__, flush=True)
        draft_cache = Cache(draft, max_num_tokens=size, max_history=7, max_batch_size=1)
    cache = Cache(
        model,
        max_num_tokens=size,
        layer_type=CacheLayer_quant,
        k_bits=8,
        v_bits=8,
        max_batch_size=1,
        max_history=7 if draft else 0,
    )

    def mem():
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info(0)
        return {
            "device_mib": round((total - free) / 2**20, 1),
            "allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
            "reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        }

    if args.probe:
        print("configuration only", mem(), flush=True)
        return
    with torch.inference_mode():
        if draft is not None and not draft.caps.get("load_with_target"):
            draft.load(
                device="cuda:0",
                progressbar=False,
                max_batch_size=1,
                max_chunk_size=chunk,
            )
            print("draft loaded", mem(), flush=True)
        model.load(
            device="cuda:0",
            progressbar=False,
            max_chunk_size=chunk,
            max_batch_size=1,
            draft_model=draft,
        )
        print("target loaded", mem(), flush=True)
        failed = model.warmup(
            cache=cache,
            max_chunk_size=chunk,
            max_batch_size=1,
            max_q_len=8 if args.dflash else 1,
            progressbar=False,
        )
        if failed:
            raise RuntimeError(f"ExLlamaV3 warmup did not complete: {failed}")
        print("warmed", mem(), flush=True)
        tokenizer = Tokenizer.from_config(config)
        # Keep a single generator across the requests of a Django branch. Each cold
        # HumanEval shard gets a new generator and therefore an empty page table.
        for label, (requests, _, _, reuse) in jobs.items():
            path = args.work / f"{label}.json"
            fingerprint = {**meta, "input_sha256": key(requests), "cache": reuse}
            if args.resume and path.exists():
                old = bench.load(path)
                if (
                    old["params"] == fingerprint
                    and key(old["items"]) == old["output_sha256"]
                ):
                    print("resume", label, flush=True)
                    continue
            print("setup", label, "cache", reuse, flush=True)
            generator = Generator(
                model=model,
                cache=cache,
                tokenizer=tokenizer,
                max_batch_size=1,
                max_chunk_size=chunk,
                draft_model=draft,
                draft_cache=draft_cache,
                num_draft_tokens=7 if args.dflash else 0,
                dynamic_draft_tokens=args.dflash,
                draft_confidence=0.25 if args.dflash else None,
                draft_max_rows=16 if args.dflash else 0,
                cpu_cache_size=0,
                recurrent_cache_size=(512 << 20) if reuse else 0,
                rolling_checkpoint=reuse,
            )

            def generate(generator, req):
                ids = req["prompt_ids"]
                job = Job(
                    input_ids=torch.tensor([ids], dtype=torch.long),
                    max_new_tokens=req["max_tokens"],
                    stop_conditions=[2, 11],
                    sampler=ArgmaxSampler(),
                    seed=1,
                )
                torch.cuda.synchronize()
                start = time.perf_counter()
                generator.enqueue(job)
                first = None
                finish = None
                eos = None
                n_first = 0
                while generator.num_remaining_jobs():
                    events = generator.iterate()
                    now = time.perf_counter()
                    for event in events:
                        if event["stage"] == "error":
                            raise event["error"]
                        if event["stage"] == "streaming":
                            if first is None and job.new_tokens > 0:
                                first = now
                                n_first = job.new_tokens
                            if event["eos"]:
                                finish = now
                                eos = event
                if not eos or first is None:
                    raise RuntimeError("Missing generation statistics")
                all_ids = job.sequences[0].sequence_ids.torch().reshape(-1).tolist()
                tokens = all_ids[len(ids) :]
                n = eos["new_tokens"]
                if (
                    all_ids[: len(ids)] != ids
                    or not 0 < n <= req["max_tokens"]
                    or len(tokens) != n
                ):
                    raise ValueError(
                        f"Invalid prompt or generated tokens for {req['name']}"
                    )
                cached = eos["cached_tokens"]
                if not 0 <= cached <= len(ids):
                    raise ValueError(f"Invalid cache count {cached}")
                row = {
                    "name": req["name"],
                    "prompt": len(ids),
                    "prompt_sha256": key(ids),
                    "token_ids": tokens,
                    "cached": cached,
                    "fresh": len(ids) - cached,
                    "generated": n,
                    "first_chunk": n_first,
                    "ttft_s": first - start,
                    "decode_s": finish - first,
                    "total_s": finish - start,
                    "internal_prefill_s": eos["time_prefill"],
                    "internal_generate_s": eos["time_generate"],
                    "accepted": eos.get("accepted_draft_tokens", 0),
                    "rejected": eos.get("rejected_draft_tokens", 0),
                    "eos": eos["eos_reason"],
                    **mem(),
                }
                print(
                    req["name"],
                    len(ids),
                    cached,
                    n,
                    n_first,
                    round(row["ttft_s"], 3),
                    round((n - n_first) / (finish - first), 1) if finish > first else 0,
                    row["accepted"],
                    row["rejected"],
                    row["device_mib"],
                    flush=True,
                )
                return row

            if args.stage == "humaneval" and label == next(iter(jobs)):
                generate(generator, cases("coding", args.reference, ["he"])["he"][0][0])
            rows = [generate(generator, r) for r in requests]
            if args.dflash and not sum(r["accepted"] for r in rows):
                raise RuntimeError("No accepted DFlash2 tokens")
            if not reuse and any(r["cached"] for r in rows):
                raise RuntimeError("Unexpected recurrent cache hit")
            if label.startswith("branch") and (
                not rows[-1]["cached"]
                or rows[2]["name"] != "evict"
                or rows[2]["cached"]
            ):
                raise RuntimeError(
                    f"Expected genuine reuse after an intervening request: {rows[-1]['cached']}"
                )
            bench.save(
                path, {"params": fingerprint, "items": rows, "output_sha256": key(rows)}
            )
            generator.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("coding", "humaneval"))
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--model", type=Path, default=bench.TARGET)
    cli.add_argument("--drafter", type=Path, default=bench.DRAFT)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--only", nargs="+")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--dflash", action="store_true")
    cli.add_argument("--probe", action="store_true")
    args = cli.parse_args()
    run(args)


if __name__ == "__main__":
    main()
