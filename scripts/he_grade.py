"""Grade exact program hashes in individual disposable containers."""

import json
import re
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from he_collect import PROFILES, WORK, sha, tasks

IMAGE = "python@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34"
CACHE = WORK / "grades"
# Only the in-container interpreter executes model text. The host sees exit codes.
RUNNER = """import os,sys,signal
def expired(*args):
    os._exit(14)
signal.signal(signal.SIGALRM,expired)
source=sys.stdin.read()
signal.alarm(5)
try:
    exec(source,{})
except AssertionError:
    os._exit(11)
except SyntaxError:
    os._exit(12)
except BaseException:
    os._exit(13)
os._exit(10)
"""
CODES = {10: "pass", 11: "assertion", 12: "syntax", 13: "exception", 14: "timeout"}


def grade(program):
    name = "he-" + uuid.uuid4().hex
    cmd = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=16",
        "--memory=256m",
        "--memory-swap=256m",
        "--cpus=1",
        "--ulimit",
        "cpu=7:8",
        "--ulimit",
        "nofile=64:64",
        "--log-driver=none",
        IMAGE,
        "python",
        "-I",
        "-S",
        "-B",
        "-c",
        RUNNER,
    ]
    try:
        res = subprocess.run(
            cmd,
            input=program.encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
        raise
    if res.returncode not in CODES:
        raise RuntimeError(f"container exit {res.returncode}")
    return CODES[res.returncode]


def extract(r, text):
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    body = m.group(1) if m else text.split("```")[0]
    entry = r["entry_point"]
    if re.search(rf"^\s*def\s+{re.escape(entry)}\b", body, re.MULTILINE):
        body = "\n" + body
    else:
        lines = body.splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and not lines[0].startswith((" ", "\t")):
            lines = ["    " + ln if ln.strip() else ln for ln in lines]
        body = "\n".join(lines)
    return r["prompt"] + body + "\n\n" + r["test"] + f"\n\ncheck({entry})\n"


def save(program):
    dest = CACHE / (sha(program) + ".txt")
    result = grade(program)
    dest.write_text(result, encoding="ascii")


def controls(rows):
    for source, expected in [
        (extract(rows[0], rows[0]["canonical_solution"]), "pass"),
        ("assert False", "assertion"),
        ("bad +", "syntax"),
        ("1/0", "exception"),
        ("while True: pass", "timeout"),
    ]:
        actual = grade(source)
        assert actual == expected, (actual, expected)
        print("control", actual, flush=True)


if __name__ == "__main__":
    rows = tasks()
    CACHE.mkdir(exist_ok=True, parents=True)
    controls(rows)
    with ThreadPoolExecutor(max_workers=3) as pool:
        while True:
            done = 0
            pending = {}
            for p in PROFILES:
                for f in (WORK / ("he_" + p)).glob("[0-9]*.json"):
                    rec = json.loads(f.read_text())
                    code = extract(rows[rec["task"]], rec["answer"])
                    key = sha(code)
                    if (CACHE / (key + ".txt")).exists():
                        done += 1
                    else:
                        pending[key] = code
            print(
                time.ctime(),
                done,
                "graded,",
                len(pending),
                "unique pending",
                flush=True,
            )
            if done == 164 * len(PROFILES):
                break
            if pending:
                list(pool.map(save, pending.values()))
            elif "--watch" in sys.argv:
                time.sleep(15)
            else:
                break
