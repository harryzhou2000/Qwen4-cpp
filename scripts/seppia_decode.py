"""Compare DFlash2 builds on the BF16-dense IQ4 target, keeping seven draft slots."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from types import SimpleNamespace

from coding_bench import ROOT, cases, inputs, run, stream
from coding_export import read
from he_collect import WORK as HE
from he_collect import collect, sha, tasks
from he_grade import CACHE, controls, save
from he_precision import records
from prefill_bench import CTX, WORK
from prefill_bench import setup as qwen_setup
from profile_32k_export import write

PROFILE = "seppia-dflash2-7"
SUFFIX = ("suffix", "guard")
TAIL = ("observe", "tail", "tailcurve", "tailfork")
TREE = ("tree", "treecost", "orderline", "ordered")
HYBRID = (
    "graft",
    "lookup",
    "repair",
    "batch",
    "budget",
    "bridge",
    "lattice",
    "resident",
    "packed",
    "graph",
    "prompt",
)
BRANCH_MATCH = (
    "compact",
    "trim",
    "handoff",
    "shared",
    "spin",
    "ready",
    "index",
    "strided",
    "delta",
    "carry",
    "treeconv",
    "fulltree",
)
BUILDS = (
    "release",
    "stock",
    "clock",
    "curve",
    *SUFFIX,
    *TAIL,
    *TREE,
    "path",
    *HYBRID,
    *BRANCH_MATCH,
)


def setup(case, *, hybrid=False, limit_suffix=False):
    build, draft = case.rsplit("-", 1)
    assert build in BUILDS and draft in ("int4", "int8", "bf16")

    def configure(cmd, out):
        if build != "release":
            cmd[0] = str(ROOT / ".runtime/seppia-ab" / (build + ".exe"))
        cmd[cmd.index("--quant") + 1] = f"dense=bf16,kv=fp8,draft={draft}"
        assert cmd[cmd.index("--draft-tokens") + 1] == "7"
        assert cmd[cmd.index("--drafter") + 1] == "dflash2"
        if build in SUFFIX or hybrid:
            cmd[cmd.index("--drafter") + 1] = "hybrid"
        # An explicit seven also caps suffix copies. The checkpoint already
        # supplies the seven neural slots when this argument is omitted.
        if build in SUFFIX or (hybrid and not limit_suffix):
            start = cmd.index("--draft-tokens")
            del cmd[start : start + 2]
        (out / "settings.json").write_text(json.dumps(cmd), encoding="utf8")

    return configure


def check(folder, case):
    build, fmt = case.rsplit("-", 1)
    log = (folder / "server.log").read_text(errors="replace")
    cmd = json.loads((folder / "settings.json").read_bytes())
    assert cmd[0].endswith(("seppia" if build == "release" else build) + ".exe")
    assert f"ring=2048, format={fmt}," in log
    assert "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
    if build in SUFFIX:
        assert "--draft-tokens" not in cmd and "DFlash2 + Suffix drafter" in log
        assert cmd[cmd.index("--drafter") + 1] == "hybrid"
    else:
        assert cmd[cmd.index("--draft-tokens") + 1] == "7"
    assert "spec_graph=ON" in log
    return log


def accuracy(case, problems, export):
    tag = "decode-" + case
    if not export:
        collect(PROFILE, problems, tag, setup(case))
    check(HE / (tag + "_" + PROFILE), case)
    refs = {}
    with (ROOT / "docs/benchmarks/followup/precision.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["mode"], r["dense"], r["kv"]) == ("dflash2-7", "bf16", "fp8") and r[
                "build"
            ] in ("release", "fixed"):
                refs[int(r["task"]), r["dflash_draft"]] = r
    assert len(refs) == 328
    rows, missing = [], {}
    for rec, code in records(problems, "dflash2-7", "bf16", "fp8", tag):
        i = rec["task"]
        assert rec["rchunks"] == 0 and rec["cached"] == 0
        assert rec["finish"] in ("stop", "length") and 0 < rec["tokens"] <= 512
        assert rec["prompt"] == int(refs[i, "int8"]["prompt"])
        key = sha(code)
        if not (CACHE / (key + ".txt")).exists():
            missing[key] = code
        rows.append(
            {
                "case": case,
                "task": i,
                "prompt": rec["prompt"],
                "cached": 0,
                "tokens": rec["tokens"],
                "finish": rec["finish"],
                "ttft_ms": round(1000 * rec["ttft"], 3),
                "tps": round(rec["tps"], 2) if rec["tps"] else "",
                "int8_result": refs[i, "int8"]["result"],
                "bf16_result": refs[i, "bf16"]["result"],
                "same_int8": int(rec["sha256"] == refs[i, "int8"]["sha256"]),
                "same_bf16": int(rec["sha256"] == refs[i, "bf16"]["sha256"]),
                "prompt_sha256": rec["prompt_sha256"],
                "sha256": rec["sha256"],
                "program_sha256": key,
            }
        )
    if missing:
        if export:
            raise ValueError("Missing container verdicts")
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(save, missing.values()))
    for r in rows:
        r["result"] = (CACHE / (r["program_sha256"] + ".txt")).read_text()
        assert r["result"] in ("pass", "syntax", "exception", "assertion", "timeout")
    print(
        case,
        sum(r["result"] == "pass" for r in rows),
        "/164",
        len(missing),
        "new grades",
        median(r["ttft_ms"] for r in rows),
        "ms",
        flush=True,
    )
    return rows


def django(case, data, tag):
    config = SimpleNamespace(
        root=WORK, tag=f"decoder-{tag}-{case}", ctx=CTX, stage="main"
    )
    folder = WORK / (config.tag + "_" + PROFILE)

    def request(base, model, out):
        prefix = [{"role": "user", "content": data["32"]}]
        prime = stream(base, model, prefix, 1, True)
        prompt = prefix + [
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": data["swe"]},
        ]
        if tag.startswith("hxfinal"):
            from hybrid_copies import CopyStats

            digest = CopyStats()
        else:
            digest = hashlib.sha256()
        r = stream(base, model, prompt, 4096, True, output_hash=digest)
        assert (r["cached"], r["prompt"], r["tokens"], r["finish"]) == (
            32790,
            40995,
            4096,
            "length",
        )
        r.update(prime_s=prime["elapsed"], text_sha256=digest.hexdigest())
        if tag.startswith("hxfinal"):
            r["copies"] = digest.summarize(prompt)
        (out / "results.json").write_text(json.dumps(r), encoding="utf8")
        print(tag, case, r["ttft"], r["tps"], r["text_sha256"][:12], flush=True)

    if not (folder / "results.json").exists():
        run(config, PROFILE, data, callback=request, configure=setup(case))


def speed_rows(
    suffix=False,
    tail=False,
    *,
    tree_campaign=False,
    path_campaign=False,
    hybrid_campaign=False,
):
    for f in sorted(WORK.glob("decoder-*_" + PROFILE + "/results.json")):
        _, tag, case = f.parent.name.split("_")[0].split("-", 2)
        if tag.startswith("hx") != hybrid_campaign:
            continue
        if (tag in ("pa", "pb")) != path_campaign:
            continue
        if (tag in ("ta", "tb", "tc", "td")) != tree_campaign:
            continue
        if (
            not (tree_campaign or path_campaign or hybrid_campaign)
            and (case.split("-")[0] in TAIL) != tail
        ):
            continue
        if (case.split("-")[0] in SUFFIX) != suffix:
            continue
        log = check(f.parent, case)
        r = json.loads(f.read_bytes())
        assert (r["cached"], r["prompt"], r["tokens"]) == (32790, 40995, 4096)
        accept, prefill = re.findall(
            r"reused=32790 prefilled=8205 generated=4096 accept=([\d.]+)/rnd prefill=([\d.]+)s",
            log,
        )[-1]
        info = {}
        if tail:
            counts = re.findall(r"\[tail\] (\d+) (\d+) (\d+)", log)[-1]
            info.update(zip(("rounds", "partial", "exposed"), counts, strict=True))
            assert 0 < int(counts[2]) <= int(counts[1]) <= int(counts[0])
        if suffix:
            counts = re.findall(r"\[suffix\] (\d+) (\d+) (\d+) (\d+) ([\d.]+)", log)[-1]
            info = dict(
                zip(
                    ("wide_rounds", "proposed", "accepted", "replays", "wide_host_ms"),
                    counts,
                    strict=True,
                )
            )
        yield {
            "tag": tag,
            "case": case,
            "prompt": r["prompt"],
            "cached": r["cached"],
            "tokens": r["tokens"],
            "prime_s": round(r["prime_s"], 4),
            "prefill_ms": round(float(prefill) * 1000, 2),
            "ttft_ms": round(r["ttft"] * 1000, 2),
            "tps": round(r["tps"], 2),
            "advance": round(float(accept) + 1, 2),
            "total_s": round(r["elapsed"], 4),
            **info,
            "text_sha256": r["text_sha256"],
        }


def matrix(case, export):
    config = SimpleNamespace(
        root=WORK,
        tag=f"matrix-{case}",
        ctx=CTX,
        stage="main",
        repeat=1,
        depths=None,
        hash_output=True,
    )
    folder = WORK / (config.tag + "_" + PROFILE)
    if not export and not (folder / "rows.jsonl").exists():
        run(config, PROFILE, inputs(), configure=setup(case))
    check(folder, case)
    rows = list(read(folder))
    if len(rows) != 15:
        raise ValueError(f"Expected a complete 15-request sweep in {folder}")
    for row, expected in zip(rows, cases(config), strict=True):
        assert (row["task"], row["k"], row["trial"], row["limit"]) == expected
        assert row["finish"] in ("stop", "length") and 0 < row["tokens"] <= row["limit"]
        assert row["cached"] == (row["k"] * 1024 + 22 if row["k"] else 0)
        if row["k"]:
            assert row["fresh"] == 8205
        assert row["accept_per_round"] is not None and row["prefill_s"] is not None
        assert re.fullmatch("[a-f0-9]{64}", row["text_sha256"])
        row["variant"] = case
        if case.split("-")[0] in SUFFIX:
            row.update(method="hybrid", cap=127)
    return rows


def inspect_output(case, export, cached=False):
    qwen = case.startswith("256-")
    profile = "qwen4_fast-dflash2-7" if qwen else PROFILE
    tag = "32" if cached else "zero"
    config = SimpleNamespace(
        root=WORK, tag=f"inspect-{tag}-{case}", ctx=CTX, stage="main"
    )
    folder = WORK / (config.tag + "_" + profile)
    result = folder / "diagnostic.json"

    def replay(base, model, out):
        class Text:
            def __init__(self):
                self.buffer = bytearray()

            def update(self, chunk):
                self.buffer.extend(chunk)

        output = Text()
        messages = []
        if cached:
            messages.append({"role": "user", "content": data["32"]})
            prime = stream(base, model, messages, 1, True)
            assert prime["prompt"] == 32790
            messages.append({"role": "assistant", "content": "OK"})
        messages.append({"role": "user", "content": data["swe"]})
        r = stream(
            base,
            model,
            messages,
            4096,
            True,
            output_hash=output,
        )
        expected = (
            (32768 if qwen else 32790, 40995, 4096) if cached else (0, 8214, 4096)
        )
        assert (r["cached"], r["prompt"], r["tokens"]) == expected
        text = output.buffer.decode("utf8")
        stats = {
            "case": case,
            "prompt": r["prompt"],
            "cached": r["cached"],
            "tokens": r["tokens"],
            "ttft_ms": round(r["ttft"] * 1000, 2),
            "tps": round(r["tps"], 2),
            "chars": len(text),
            "text_sha256": hashlib.sha256(output.buffer).hexdigest(),
        }
        for width in (32, 128, 512):
            grams = Counter(text[i : i + width] for i in range(len(text) - width + 1))
            stats[f"distinct_{width}_pct"] = round(100 * len(grams) / grams.total(), 2)
            stats[f"max_{width}_count"] = max(grams.values())
        result.write_text(json.dumps(stats), encoding="utf8")
        print(stats, flush=True)

    if not export and not result.exists():
        data = inputs()
        configure = qwen_setup(case) if qwen else setup(case)
        run(config, profile, data, callback=replay, configure=configure)
    if qwen:
        log = (folder / "server.log").read_text(errors="replace")
        assert all(
            s in log
            for s in ("10240/10240", "Lattice-DDTree ON", "INT8 KV", "pf_chunk=2048")
        )
        assert ("Resident E4M3 projections:" in log) == case.endswith("-fp8")
    else:
        check(folder, case)
    return json.loads(result.read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cases", nargs="+")
    p.add_argument("--tag", default="a")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--accuracy", action="store_true")
    modes.add_argument("--matrix", action="store_true")
    modes.add_argument("--inspect-zero", action="store_true")
    modes.add_argument("--inspect-cached", action="store_true")
    p.add_argument("--export-only", action="store_true")
    opts = p.parse_args()
    if any(c.split("-")[0] in TREE for c in opts.cases):
        p.error("Use tree_bench.py to keep tree results separate")
    suffix = [case.split("-")[0] in SUFFIX for case in opts.cases]
    if any(suffix) and (not all(suffix) or opts.inspect_zero):
        p.error("Collect suffix builds separately on the cached workload")
    stem = "seppia-suffix" if all(suffix) else "seppia-decode"
    tail = [case.split("-")[0] in TAIL for case in opts.cases]
    if any(tail):
        if not all(tail) or opts.inspect_zero:
            p.error("Collect rollback builds separately on the cached workload")
        stem = "qsa-tail"
    if opts.inspect_cached:
        write(
            "qsa-tail-repetition.csv"
            if all(tail)
            else ("suffix-repetition.csv" if all(suffix) else "django-repetition.csv"),
            [inspect_output(c, opts.export_only, True) for c in opts.cases],
        )
    elif opts.inspect_zero:
        write(
            "seppia-uncached.csv",
            [inspect_output(c, opts.export_only) for c in opts.cases],
        )
    elif opts.matrix:
        write(
            "qsa-tail-matrix.csv"
            if all(tail)
            else (
                "seppia-suffix-matrix.csv" if all(suffix) else "seppia-curve-matrix.csv"
            ),
            [row for case in opts.cases for row in matrix(case, opts.export_only)],
        )
    elif opts.accuracy:
        problems = tasks()
        if not opts.export_only:
            controls(problems)
        write(
            stem + "-he.csv",
            [
                r
                for case in opts.cases
                for r in accuracy(case, problems, opts.export_only)
            ],
        )
    else:
        if not opts.export_only:
            data = inputs()
            for case in opts.cases:
                django(case, data, opts.tag)
        write(stem + ".csv", list(speed_rows(all(suffix), all(tail))))
