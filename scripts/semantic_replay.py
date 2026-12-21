"""Compare Seppia's CPU scheduler on a private Codex conversation or a public fixture.

Only visible user and assistant messages are consumed. No trace text, token IDs,
source identifiers or generated tokens are written to the report or to disk.
"""

import argparse
import json
import shlex
import subprocess
import tempfile
from pathlib import Path


def messages(path):
    active = False
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            event = json.loads(line)
            data = event.get("payload") or {}
            if event.get("type") == "turn_context":
                active = "deepseek" in str(data.get("model", "")).lower()
                if not active and rows:
                    break
            if (
                not active
                or event.get("type") != "response_item"
                or data.get("type") != "message"
            ):
                continue
            role = data.get("role")
            if role not in ("user", "assistant"):
                continue
            text = "".join(
                item.get("text", "")
                for item in data.get("content", [])
                if item.get("type") in ("input_text", "output_text")
            )
            if not text.strip() or text.startswith(
                (
                    "<environment_context>",
                    "# AGENTS.md",
                    "<permissions",
                    "<turn_aborted>",
                )
            ):
                continue
            rows.append((role, text))
    return rows


def trajectory(rows, tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    history = []
    turns = []
    header = encode("<|im_start|>assistant\n<think>\n")
    for role, text in rows:
        tokens = encode(f"<|im_start|>{role}\n{text}<|im_end|>\n")
        if role == "user":
            turns.append((history.copy(), tokens))
        history.extend(tokens)
    if len(turns) < 5:
        raise ValueError(
            "Select a DeepSeek trace with at least five visible user turns"
        )
    yield from branch(turns[-5:], header)


def branch(turns, header):
    root, a, next_a, alternative, redirect = turns
    b = a[0], alternative[1]
    c = a[0], redirect[1]
    cases = [
        ("seed", root, 0, 1),
        ("interrupt_A", a, 7, 1),
        ("retry_A", a, 0, 1),
        ("extend_A", next_a, 0, 1),
        ("branch_B", b, 0, 1),
        ("return_A", next_a, 0, 1),
        ("redirect_C", c, 0, 1),
        ("return_B", b, 0, 1),
        ("other_tenant", b, 0, 2),
    ]
    for label, (before, user), cancel, tenant in cases:
        prompt = before + user + header
        yield label, prompt, len(before) + len(user), cancel, tenant


def fixture():
    """Invented token IDs with the same lengths and page-level forks as the private run."""
    header = [91] * 5
    root = [11] * 3203
    common = root + header + [12] * 792
    a = [21] * 18
    return branch(
        [
            ([], root),
            (common, a),
            (common + a + header, [22] * 177),
            ([], [31] * 53),
            ([], [41] * 14),
        ],
        header,
    )


def private_cases(session, tokenizer):
    from tokenizers import Tokenizer

    return list(trajectory(messages(session), Tokenizer.from_file(str(tokenizer))))


def build(build_dir, exe, feature):
    """Use the existing test target's exact include paths and host libraries."""
    cmds = json.loads((build_dir / "compile_commands.json").read_text())
    unit = next(r for r in cmds if r["file"].endswith("/tests/cpu/engine_loop.cpp"))
    cmd = shlex.split(unit["command"])
    obj = Path(str(exe) + ".o")
    old_obj = cmd[cmd.index("-o") + 1]
    cmd[cmd.index("-o") + 1] = str(obj)
    cmd[cmd.index("-c") + 1] = str(Path(__file__).with_suffix(".cpp").resolve())
    cmd += ["-I", str(Path(unit["file"]).parents[2])]
    if feature:
        cmd.append("-DSEMANTIC_CHECKPOINTS")
    subprocess.run(cmd, cwd=build_dir, check=True)
    commands = subprocess.check_output(
        ["ninja", "-t", "commands", "test_engine_loop"],
        cwd=build_dir,
        text=True,
    )
    link = shlex.split(commands.strip().splitlines()[-1].split("&&")[1])
    link[link.index(old_obj)] = str(obj)
    link[link.index("-o") + 1] = str(exe)
    subprocess.run(link, cwd=build_dir, check=True)


def run(exe, slots, cases, batch=1):
    data = "".join(
        f"{len(ids)} {split} {stop} {tenant} " + " ".join(map(str, ids)) + "\n"
        for _, ids, split, stop, tenant in cases
    )
    out = subprocess.run(
        [exe, str(slots), str(batch)],
        text=True,
        input=data,
        stdout=subprocess.PIPE,
        check=True,
        timeout=60,
    )
    observations = []
    for case, line in zip(cases, out.stdout.splitlines(), strict=True):
        capacity, used, reused, processed, generated = map(int, line.split())
        label, ids, split, _, _ = case
        observations.append(
            {
                "step": label,
                "prompt": len(ids),
                "boundary": split,
                "reused": reused,
                "prefilled": processed,
                "generated": generated,
                "used": used,
            }
        )
    return {"capacity": capacity, "steps": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", action="store_true", help="Use invented token IDs")
    source.add_argument("--session", type=Path)
    parser.add_argument(
        "--after-428",
        action="store_true",
        help="Check the exact fixture hits with upstream #417's automatic solo policy",
    )
    parser.add_argument(
        "--tokenizer", type=Path, help="Qwen4 tokenizer.json for --session"
    )
    parser.add_argument(
        "--stock", type=Path, required=True, help="Ninja build directory"
    )
    parser.add_argument(
        "--feature", type=Path, required=True, help="Ninja build directory"
    )
    args = parser.parse_args()
    if args.session and not args.tokenizer:
        parser.error("--session requires --tokenizer")
    if args.after_428 and not args.fixture:
        parser.error("--after-428 applies only to --fixture")
    cases = (
        list(fixture()) if args.fixture else private_cases(args.session, args.tokenizer)
    )
    with tempfile.TemporaryDirectory() as work:
        stock = Path(work) / "stock"
        feature = Path(work) / "feature"
        build(args.stock.resolve(), stock, False)
        build(args.feature.resolve(), feature, True)
        result = {
            "stock": run(stock, -1, cases),
            "auto": run(feature, -1, cases),
            "stock_batch_2": run(stock, -1, cases, 2),
            "auto_batch_2": run(feature, -1, cases, 2),
            "off": run(feature, 0, cases),
            "off_batch_2": run(feature, 0, cases, 2),
        }
        for size in (1, 2, 3, 4):
            result[f"semantic_{size}"] = run(feature, size, cases)
    if result["stock"] != result["auto"] or (
        args.fixture and result["stock_batch_2"] != result["auto_batch_2"]
    ):
        raise RuntimeError("Automatic policy diverged on the control")
    disabled = result["off"]
    if (
        disabled["capacity"]
        or disabled != result["off_batch_2"]
        or any(step["reused"] or step["used"] for step in disabled["steps"])
    ):
        raise RuntimeError("Disabling checkpoints still reused a branch")
    expected_solo = result["semantic_1"] if args.after_428 else disabled
    if result["stock"] != expected_solo or not result["stock_batch_2"]["capacity"]:
        raise RuntimeError("Stock checkpoint allocation changed. Revisit the control.")
    steps = result["semantic_4"]["steps"]
    for index, previous in [(1, 0), (2, 1), (3, 1), (4, 0), (5, 3)]:
        if steps[index]["reused"] < steps[previous]["boundary"] // 16 * 16:
            raise RuntimeError(f"Unexpected reuse at {steps[index]['step']}")
    if args.fixture and [s["reused"] for s in steps] != [
        0,
        3200,
        4016,
        4016,
        3200,
        4192,
        3200,
        4048 if args.after_428 else 4000,
        0,
    ]:
        raise RuntimeError("Public fixture reuse changed")
    if steps[-1]["reused"] != 0:
        raise RuntimeError("Cross-tenant reuse")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
