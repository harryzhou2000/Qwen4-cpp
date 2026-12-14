"""Check a one-token edit, regeneration and extension on the same 64K Django prompt."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

from fork_coding import study
from fork_draft_profile import write
from fork_results import DOC, ROOT, UPSTREAM_GDN, verified_inputs

REPORT = DOC / "fork-4080-prefix.csv"
EDIT_AT = 60 * 1024 + 3
CHUNKS = (2048, 4096)


def edit(text):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(
        str(ROOT / "models/tokenizer-compat/tokenizer.json")
    )
    source = tokenizer.encode(text, add_special_tokens=False)
    start, end = source.offsets[EDIT_AT]
    assert text[start:end] == "i"
    changed = text[:start] + "x" + text[end:]
    variant = tokenizer.encode(changed, add_special_tokens=False)
    assert len(source.ids) == len(variant.ids) == 65536
    assert [
        i
        for i, (a, b) in enumerate(zip(source.ids, variant.ids, strict=True))
        if a != b
    ] == [EDIT_AT]
    return changed


def measure(exe, root):
    from coding_bench import run, stream
    from fork_clients import REUSE
    from seppia_decode import PROFILE, setup

    if any(k.startswith("SEPPIA_") for k in os.environ) or "replay" in exe.stem.lower():
        raise ValueError("Use the original main binary in a clean shell")
    data = verified_inputs()
    original = [{"role": "user", "content": data["64"]}]
    changed = [{"role": "user", "content": edit(data["64"])}]
    extended = original + [
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": data["swe"]},
    ]
    binary = hashlib.sha256(exe.read_bytes()).hexdigest()

    def configure(cmd, out):
        setup("stock-int8")(cmd, out)
        cmd[0] = str(exe)
        cmd.extend(["--kv-host-budget", "2048mb"])

    def request(base, model, out):
        rows = []
        for name, messages, n in (
            ("prime", original, 1),
            ("edit", changed, 1),
            ("restore", original, 16),
            ("regenerate", original, 1),
            ("extend", extended, 1),
        ):
            trace = {}
            response = stream(base, model, messages, n, True, request_trace=trace)
            rows.append((name, trace["id"], response))
        return rows

    os.environ["SEPPIA_PLE_PREFAULT"] = "1"
    for chunk in CHUNKS:
        os.environ["SEPPIA_PREFILL_CHUNK"] = str(chunk)
        cfg = SimpleNamespace(root=root, tag=f"probe-{chunk}", ctx=81920, stage="main")
        results = run(cfg, PROFILE, data, callback=request, configure=configure)
        folder = root / f"{cfg.tag}_{PROFILE}"
        assert (
            json.loads((folder / "prefill-profile.json").read_bytes())[
                "prefill_chunk_tokens"
            ]
            == chunk
        )
        log = (folder / "server.log").read_text(errors="replace")
        assert "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
        entries = {m[1]: m for m in REUSE.finditer(log)}
        for name, key, row in results:
            match = entries[key]
            assert (int(match[3]), int(match[4]), int(match[5])) == (
                row["cached"],
                row["prompt"] - row["cached"],
                row["tokens"],
            )
            yield {
                "revision": UPSTREAM_GDN,
                "exe_sha256": binary,
                "chunk": chunk,
                "case": name,
                "reuse": match[2],
                "prompt": row["prompt"],
                "cached": row["cached"],
                "fresh": int(match[4]),
                "output": row["tokens"],
                "elapsed_s": round(row["elapsed"], 5),
            }


def check(rows, published):
    cases = (
        ("prime", "none", 65558, 0, 1),
        ("edit", "none", 65558, 0, 1),
        ("restore", "parked", 65558, 65554, 16),
        ("regenerate", "checkpoint", 65558, 65554, 1),
        ("extend", "extend", 73763, 65558, 1),
    )
    assert len(rows) == len(CHUNKS) * len(cases)
    (binary,) = {r["exe_sha256"] for r in rows}
    assert len(bytes.fromhex(binary)) == 32
    if published:
        assert binary in {
            r["exe_sha256"]
            for r in study("fork-r89-")
            if r["revision"] == UPSTREAM_GDN and r["test"] == "he"
        }
    for i, r in enumerate(rows):
        assert (
            r["revision"] == UPSTREAM_GDN and int(r["chunk"]) == CHUNKS[i // len(cases)]
        )
        assert (
            r["case"],
            r["reuse"],
            int(r["prompt"]),
            int(r["cached"]),
            int(r["output"]),
        ) == cases[i % len(cases)]
        assert (
            int(r["fresh"]) + int(r["cached"]) == int(r["prompt"])
            and float(r["elapsed_s"]) > 0
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--run", type=Path, metavar="EXE")
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.run:
        with tempfile.TemporaryDirectory() as tmp:
            rows = list(measure(args.run.resolve(strict=True), Path(tmp)))
        for row in rows:
            print(row["chunk"], row["case"], row["reuse"], row["cached"], row["fresh"])
        check(rows, False)
        write(args.report, rows)
    else:
        with args.report.open(encoding="ascii") as f:
            check(list(csv.DictReader(f)), True)
    print("Verified 64K checkpoint reuse and one-token edits at two chunk sizes.")


if __name__ == "__main__":
    main()
