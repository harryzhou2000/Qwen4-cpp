"""One-shot native qwen4_fast HumanEval speed run. Never executes completions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / ".runtime/qwen4_fast"
CACHE = ROOT / ".runtime/iq3-replication"
sys.path.insert(0, str(ENGINE / "tools"))


def gpu():
    line = subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=uuid,name,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True).strip()
    uuid, name, free, util = line.split(", ")
    if "RTX 4080" not in name:
        raise RuntimeError(f"Unexpected GPU 0: {name}")
    return uuid, int(free), int(util)


def main():
    import eval_accuracy as upstream
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Run all 164 tasks in dataset order")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--wait", action="store_true", help="Wait for three quiet GPU samples")
    args = parser.parse_args()
    upstream.DATA_CACHE = CACHE
    rows = upstream.load_humaneval()
    if [r["task_id"] for r in rows] != [f"HumanEval/{i}" for i in range(164)]:
        raise ValueError("Unexpected HumanEval IDs or order")
    if not args.all:
        rows = [rows[i] for i in (0, 32, 161)]
    tok = upstream.load_tokenizer(ROOT / "models/tokenizer-compat")
    stops = upstream.get_stop_ids(tok)
    if stops != [248044, 248046]:
        raise ValueError(f"Unexpected stop IDs {stops}")
    prompts = []
    for row in rows:
        user = ("Complete the following Python function. Output ONLY valid Python code "
                "(either the full function or its body) inside a ```python code block, with no explanations.\n\n"
                f"```python\n{row['prompt']}```")
        chat = upstream.format_chat(tok, user, assistant_prefix="```python\n")
        prompts.append(tok.encode(chat, add_special_tokens=False))
    binary = ENGINE / "qwen4_fast_iq.exe"
    pack = ROOT / "models/iq3_xxs"
    model = pack / "qwen4_iq.q4iq"
    ple = pack / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
    draft = pack / "dflash2_q4.q4iq"
    for path in (binary, model, ple, draft):
        if not path.is_file():
            raise FileNotFoundError(path)
    flags = ["--model", str(model), "--ple-gguf", str(ple), "--dflash", str(draft),
             "--max-seq", "8192", "--kv", "int8"]
    print(f"Prepared {len(rows)} prompts, stop IDs {stops}", flush=True)
    uuid, free, util = gpu()
    print(f"GPU 0: {free} MiB free, {util}% utilization", flush=True)
    if args.prepare_only:
        return
    quiet = 0
    while True:
        current, free, util = gpu()
        if current != uuid:
            raise RuntimeError("GPU changed")
        quiet = quiet + 1 if free >= 22000 and util <= 5 else 0
        if quiet >= (3 if args.wait else 1):
            break
        if not args.wait:
            raise RuntimeError("GPU busy. Use --wait to queue.")
        if quiet == 0:
            print(time.strftime("%FT%T"), "waiting", free, "MiB free", util, "% GPU", flush=True)
        time.sleep(20)
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    print("Starting native greedy DFlash2 batch", flush=True)
    outputs, stats, wall = upstream.run_engine_batch(
        prompts, "dflash2", 512, stops, flags, bin_path=str(binary))
    details = []
    for i, row in enumerate(rows):
        values = stats[i]["dflash2"]
        ids = outputs[i]["dflash2"]
        if not ids or values["tps"] <= 0:
            raise RuntimeError(f"Missing output or timing at index {i}")
        details.append(dict(task_id=row["task_id"], n_tokens=len(ids), **values))
    report = dict(mode="dflash2", kv="int8", max_seq=8192, max_new=512,
                  model=model.name, draft=draft.name, ple=ple.name, stop_ids=stops,
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  prompts_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
                  avg_tps=statistics.mean(r["tps"] for r in details),
                  selected_avg_tps=statistics.mean(r["tps"] for r in details
                      if r["task_id"] in {"HumanEval/0", "HumanEval/32", "HumanEval/161"}),
                  wall_s=wall, details=details)
    result = CACHE / time.strftime(f"native-{len(rows)}-%Y%m%d-%H%M%S.json")
    result.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(result, report["avg_tps"], "tok/s", flush=True)


if __name__ == "__main__":
    main()
