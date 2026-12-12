"""Read-only SWE trajectory with literal source search and numbered reads."""

import itertools
import json
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / ".runtime/coding"
TASK = "django__django-10554"
REV = "14d026cccb144c6877294ba4cd4e03ebf0842498"
IMAGE = "swebench/sweb.eval.x86_64.django_1776_django-10554@sha256:3e799bbbf2aa8ad8201cf7fa1302d3a8c2d0885bcd8141dbfcf67ae9d68ab2d1"


def source():
    D.mkdir(exist_ok=True, parents=True)
    issue = D / (TASK + ".json")
    if not issue.exists():
        url = "https://datasets-server.huggingface.co/rows?dataset=princeton-nlp%2FSWE-bench_Verified&config=default&split=test&offset=0&length=50"
        data = json.load(urllib.request.urlopen(url, timeout=60))
        row = next(r["row"] for r in data["rows"] if r["row"]["instance_id"] == TASK)
        issue.write_text(
            json.dumps(
                {
                    k: row[k]
                    for k in ["instance_id", "base_commit", "problem_statement", "repo"]
                }
            )
        )
    data = json.loads(issue.read_text())
    assert data["base_commit"] == REV
    archive = D / (REV + ".zip")
    if not archive.exists():
        with archive.with_suffix(".tmp").open("wb") as f:
            subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--network",
                    "none",
                    "--entrypoint",
                    "git",
                    IMAGE,
                    "-C",
                    "/testbed",
                    "archive",
                    "--format=zip",
                    REV,
                    "django",
                    "tests",
                ],
                stdout=f,
                check=True,
            )
        archive.with_suffix(".tmp").replace(archive)
    with zipfile.ZipFile(archive) as z:
        files = {
            n: z.read(n).decode("utf8", "replace")
            for n in sorted(z.namelist())
            if n.endswith(".py") and "/migrations/" not in n
        }
    return data["problem_statement"], files


def pilot():
    issue, files = source()
    messages = [
        {
            "role": "user",
            "content": """Investigate this real Django issue at its base revision. You have read-only tools.
On each turn output exactly one line SEARCH literal text, or READ path first_line last_line (1-based, maximum 180 lines), or FINAL followed by a unified diff including a regression test.
Search uses case-sensitive substrings in Python files. Inspect code before proposing a patch. Do not run tests. You have 12 turns.
Issue:
"""
            + issue,
        }
    ]
    with (D / "trajectory.jsonl").open("x", encoding="utf8") as log:
        for turn in range(12):
            body = {
                "model": "qwen4-35b-a3b",
                "messages": messages,
                "temperature": 0,
                "max_tokens": 16384,
                "reasoning_effort": "high",
                "chat_template_kwargs": {
                    "enable_thinking": True,
                    "reasoning_effort": "high",
                    "preserve_thinking": True,
                },
            }
            t = time.monotonic()
            req = urllib.request.Request(
                "http://127.0.0.1:18921/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=600) as r:
                result = json.load(r)
            msg = result["choices"][0]["message"]
            answer = (msg.get("content") or "").strip()
            print(turn, result["usage"], answer[:100], flush=True)
            action = answer.splitlines()[0].strip(chr(96) + " ") if answer else ""
            if action.startswith("SEARCH ") and action[7:].strip():
                hits = (
                    f"{n}:{i}: {s[:240]}"
                    for n, src in files.items()
                    for i, s in enumerate(src.splitlines(), 1)
                    if action[7:] in s
                )
                observation = "\n".join(itertools.islice(hits, 50)) or "No matches."
            elif (
                action.startswith("READ ")
                and len(action.split()) == 4
                and all(x.isdigit() for x in action.split()[2:])
            ):
                _, path, a, b = action.split()
                a = max(1, int(a))
                observation = (
                    "\n".join(
                        f"{i}: {s}"
                        for i, s in enumerate(files.get(path, "").splitlines(), 1)
                        if a <= i <= min(int(b), a + 179)
                    )
                    or "Invalid file or range."
                )
            else:
                observation = (
                    "Use SEARCH or READ as specified, or give FINAL and the patch."
                )
            log.write(
                json.dumps(
                    {
                        "turn": turn,
                        "seconds": time.monotonic() - t,
                        "usage": result["usage"],
                        "answer": answer,
                        "observation": observation
                        if not answer.startswith("FINAL")
                        else None,
                    }
                )
                + "\n"
            )
            log.flush()
            if answer.startswith("FINAL"):
                return
            messages.extend(
                [
                    msg,
                    {
                        "role": "user",
                        "content": observation
                        + ("\nRespond FINAL with the patch now." if turn >= 10 else ""),
                    },
                ]
            )
    raise RuntimeError("No final patch within 12 turns")


if __name__ == "__main__":
    pilot()
