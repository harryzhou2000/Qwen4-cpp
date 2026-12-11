"""Run the matched Unsloth IQ3 campaign and IQ4 512K extension on GPU 0."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SHORT = (32768, 65536, 131072)
LONG = (524288,)
PROFILES = [("llama", "plain"), ("seppia", "plain"), ("qwen4_fast", "plain"),
            ("seppia", "dflash2"), ("llama", "dflash2"), ("qwen4_fast", "dflash2"),
            ("seppia", "mtp"), ("llama", "mtp")]


def run(folder, quant, engine, mode, lengths):
    job = f"{quant}-{engine}-{mode}-{max(lengths)}"
    path = folder / job
    cmd = [sys.executable, "-u", str(ROOT / "scripts/bench_4080.py"), "--result-dir", str(path),
           "--engines", engine, "--modes", mode, "--unsloth-quant", quant, "--qwen-build", "cached",
           "--context", "536576" if lengths == LONG else "143360", "--cached-prefix", "8192",
           "--lengths", *map(str, lengths), "--workloads", "code", "books", "--trials", "2"]
    print("Starting", job, flush=True)
    with (folder / (job + ".log")).open("w", encoding="utf-8") as log:
        result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    raw = path / "requests.jsonl"
    rows = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()] if raw.exists() else []
    status = "complete" if result.returncode == 0 and len(rows) == len(lengths) * 2 else "incomplete"
    with (folder / "measurements.csv").open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for r in rows:
            used = r["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
            hit = used is not None and used >= r["target"] - 2048
            if not hit:
                status = "cache miss"
            writer.writerow([job, quant, engine, mode, r["workload"], r["target"], r["usage"]["prompt_tokens"],
                             used, hit, round(r["ttft_s"], 4), round(r["tps"], 2), r["usage"]["completion_tokens"], r["retrieved"]])
    with (folder / "jobs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(job=job, status=status, requests=len(rows), exit_code=result.returncode)) + "\n")
    print(job, status, len(rows), flush=True)
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True)
    (folder / "measurements.csv").write_text("job,quant,engine,method,workload,prefix_target,total_input,cached_tokens,cache_hit,ttft_s,output_tps,output_tokens,terms_present\n", encoding="utf-8")
    jobs = [("iq4", "seppia", "plain", LONG)]
    jobs += [("iq3", engine, mode, lengths) for lengths in (SHORT, LONG) for engine, mode in PROFILES]
    jobs += [("iq4", engine, mode, LONG) for engine, mode in PROFILES if (engine, mode) != ("seppia", "plain")]
    pending = jobs.copy()
    outcomes = []
    while pending:
        for item in pending:
            quant, engine, mode, lengths = item
            if quant == "iq3":
                filename = "canonical.q4iq" if engine == "qwen4_fast" else "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"
                if not (ROOT / "models/UD-IQ3_XXS" / filename).is_file():
                    continue
            break
        else:
            raise SystemExit(f"Missing prepared Unsloth IQ3 weights for {len(pending)} remaining jobs")
        pending.remove(item)
        outcomes.append(run(folder, *item))
    print("Campaign finished.", outcomes.count("complete"), "of", len(jobs), "profiles complete.", flush=True)
