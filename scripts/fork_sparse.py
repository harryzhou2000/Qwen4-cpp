"""Probe FP8 sparse attention repeatability on pinned Seppia source."""

import argparse
import csv
import hashlib
import io
import re
import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

from fork_draft_profile import write
from fork_results import DOC, MERGED_NATIVE, UPSTREAM_GDN, UPSTREAM_WY
from main_replay import replace

REPORT = DOC / "fork-4080-sparse.csv"
UPDATED = DOC / "fork-4080-update-sparse.csv"
INTEGRATED = DOC / "fork-4080-grouped.csv"
VARIANTS = ("grouped", "ordered")
SCHEDULES = (*VARIANTS, "ordered_grouped")


def instructions(obj):
    """Check the SM89 machine code independently of the host dispatch change."""

    def extract(flag):
        return subprocess.check_output(
            ["cuobjdump", "-arch", "sm_89", flag, obj], text=True
        )

    resources = extract("--dump-resource-usage")
    sass = extract("--dump-sass")
    assert not re.search(r"\b(?:LDL|STL)\b", sass)
    symbols = {}
    for name, fields in re.findall(r" Function (\S+):\n([^\n]+)", resources):
        assert "STACK:0 " in fields and "LOCAL:0 " in fields
        symbols[name] = fields.strip()
    programs = []
    for body in sass.split("Function : ")[1:]:
        name, code = body.split("\n", 1)
        words = re.findall(r"/\* (0x[0-9a-fA-F]{16}) \*/", code)
        assert words and len(words) % 2 == 0
        digest = hashlib.sha256("".join(words).encode("ascii")).hexdigest()
        programs.append((digest, len(words) // 2, symbols.pop(name.strip())))
    assert programs and not symbols
    return sorted(programs)


def prepare(repo, out, variant, revision):
    archive = subprocess.check_output(
        ["git", "-C", repo, "archive", "--format=zip", revision]
    )
    out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        source.extractall(out)
    target = out / "tests/l0/kernels_gqa_qsa.cpp"
    target.rename(target.with_name("gqa_original.inc"))
    shutil.copyfile(Path(__file__).with_name("gqa_probe.cpp"), target)
    if variant == "integrated":
        replace(
            target,
            "#define main seppia_gqa_test_main",
            "#define SEPPIA_PROBE_SCHEDULES\n#define main seppia_gqa_test_main",
        )
    if variant == "ordered":
        replace(
            out / "src/kernels/attn/gqa_prefill.cu",
            "if (can_group_sparse(args)) {",
            "if (args.format != kv::Format::fp8 && can_group_sparse(args)) {",
        )


def collect(folder, revision):
    fields = (
        "prefix",
        "rows",
        "shared_blocks",
        "sorted",
        "repeat",
        "words",
        "changed",
        "relative_error",
        "us",
    )
    integrated = revision == MERGED_NATIVE
    for name in ("integrated",) if integrated else VARIANTS:
        lines = (folder / (name + ".out")).read_text(encoding="ascii").splitlines()
        assert any("gqa_probe: PASS" in line for line in lines)
        emitted = 0
        for line in lines:
            if line.startswith("GQA"):
                tag, *values = line.split(",")
                if integrated:
                    rep, pos = divmod(emitted, len(SCHEDULES))
                    assert tag == "GQA" + SCHEDULES[(rep + pos) % len(SCHEDULES)]
                    assert int(values[4]) == rep % 9 + 1
                else:
                    assert tag == "GQA"
                emitted += 1
                yield {
                    "revision": revision,
                    "path": tag[3:] if integrated else name,
                    **dict(zip(fields, values, strict=True)),
                }


def verify(rows, revision):
    keys = set()
    integrated = revision == MERGED_NATIVE
    modes = SCHEDULES if integrated else VARIANTS
    repeats = 9 if integrated else 8
    for r in rows:
        assert r["revision"] == revision
        assert r["path"] in modes and int(r["prefix"]) in (32768, 65536)
        assert int(r["shared_blocks"]) in (0, 384, 512) and int(r["repeat"]) in range(
            1, repeats + 1
        )
        assert int(r["rows"]) == 256 and int(r["words"]) == 256 * 16 * 256
        assert 0 <= int(r["changed"]) <= int(r["words"])
        assert 0 <= float(r["relative_error"]) < 0.01 and float(r["us"]) > 0
        if r["path"] in ("ordered", "ordered_grouped"):
            assert int(r["changed"]) == 0 and float(r["relative_error"]) == 0
        assert int(r["sorted"]) in (0, 1)
        keys.add((r["path"], r["prefix"], r["shared_blocks"], r["sorted"], r["repeat"]))
    assert len(keys) == len(rows) == len(modes) * 2 * 3 * 2 * repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, nargs=2, metavar=("REPO", "DEST"))
    action.add_argument("--collect", type=Path, metavar="DIR")
    action.add_argument(
        "--compare-objects", type=Path, nargs=2, metavar=("STOCK", "FORK")
    )
    action.add_argument("--check", action="store_true")
    version = parser.add_mutually_exclusive_group()
    version.add_argument(
        "--updated", action="store_true", help="Use the pipelined prefill snapshot"
    )
    version.add_argument(
        "--integrated",
        action="store_true",
        help="Rotate all three schedules on one fork build",
    )
    args = parser.parse_args()
    revision, report = (
        (UPSTREAM_WY, UPDATED) if args.updated else (UPSTREAM_GDN, REPORT)
    )
    if args.integrated:
        revision, report = MERGED_NATIVE, INTEGRATED
    if args.compare_objects:
        stock, fork = map(instructions, args.compare_objects)
        if args.integrated:
            assert not (Counter(stock) - Counter(fork))
            (extra,) = (Counter(fork) - Counter(stock)).elements()
            print(f"One additional kernel with {extra[1]} instructions. {extra[2]}")
        else:
            assert stock == fork
        print(
            f"Matched {len(stock)} SM89 functions and {sum(p[1] for p in stock)} instructions."
        )
        return
    if args.prepare:
        repo, root = args.prepare
        for name in ("integrated",) if args.integrated else VARIANTS:
            prepare(repo, root / name, name, revision)
        return
    if args.collect:
        rows = list(collect(args.collect, revision))
        verify(rows, revision)
        write(report, rows)
    else:
        with report.open(encoding="ascii") as f:
            rows = list(csv.DictReader(f))
            verify(rows, revision)
    print(f"Verified {len(rows)} sparse prefill comparisons.")


if __name__ == "__main__":
    main()
