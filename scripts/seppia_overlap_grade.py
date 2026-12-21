"""Repeat the single-sample HumanEval check against one isolated local worker."""

import argparse
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from coding_bench import stream
from he_collect import sha, user
from he_grade import extract, grade
from seppia_checkpoint_slots import request


def read_tasks(path):
    with gzip.open(path, "rt", encoding="utf8") as source:
        rows = sorted(
            (json.loads(s) for s in source if s.strip()),
            key=lambda r: int(r["task_id"].split("/")[1]),
        )
    if [r["task_id"] for r in rows] != [f"HumanEval/{i}" for i in range(164)]:
        raise ValueError("Expected HumanEval tasks 0 through 163")
    return rows


def collect(port, tasks):
    # The existing grader only sends generated code to disposable, isolated containers.
    key = os.environ["SEPPIA_API_KEY"]
    endpoint = f"http://127.0.0.1:{port}/v1"
    model = request(port, key, "load")
    records = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = []
        for i, task in enumerate(tasks):
            prompt = user(task)
            chunks = []
            out = stream(
                endpoint,
                model,
                [{"role": "user", "content": prompt}],
                512,
                False,
                capture=chunks,
                api_key=key,
            )
            if not out["finish"] or out["rchunks"]:
                raise RuntimeError(f"Unexpected termination or thinking on task {i}")
            answer = "".join(chunks)
            program = extract(task, answer)
            jobs.append(pool.submit(grade, program))
            records.append(
                {
                    "task": i,
                    "prompt_sha256": sha(prompt),
                    "answer_sha256": sha(answer),
                    "program_sha256": sha(program),
                    "tokens": out["tokens"],
                    "cached": out["cached"],
                    "elapsed": out["elapsed"],
                    "finish": out["finish"],
                }
            )
        for record, job in zip(records, jobs, strict=True):
            record["grade"] = job.result()
    return {"rows": records, "score": sum(r["grade"] == "pass" for r in records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tasks", type=Path, required=True, help="HumanEval.jsonl.gz")
    args = parser.parse_args()
    print(json.dumps(collect(args.port, read_tasks(args.tasks)), indent=2))
