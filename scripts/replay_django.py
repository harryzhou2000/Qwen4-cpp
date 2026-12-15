"""Compare actual GPU work on identical continuations. Never use replay for grading."""

import argparse
import csv
import hashlib
import json
import struct
from types import SimpleNamespace

from build_replay import WORK
from coding_bench import inputs, run, stream
from prefill_bench import CTX, setup
from profile_32k_export import DEST, write
from seppia_decode import setup as seppia_setup

WIDE = "256-5-0-2048-1"
SOURCES = ("wide", "seppia")
TRANSFER_TAPES = {
    "main64": "fork-tipgrow",
    "tree64": "fork-long1",
    "guard64": "fork-xglive",
}
CASES = ("seppia", "wide", "linear", "hybrid", "adaptive", "linear8", "suffix", "guard")
ACTION = WORK / "request.txt"
DONE = WORK / "emitted.txt"


def original(source):
    if source in TRANSFER_TAPES:
        runs = json.loads((DEST / "fork-runs.json").read_bytes())
        run = next(r for r in runs if r["tag"] == TRANSFER_TAPES[source])
        return next(row["sha256"] for row in run["rows"] if row["depth"] == 64)
    if source in ("path", "lattice"):
        with (DEST / "hybrid-repetition.csv").open() as f:
            return next(
                r["text_sha256"]
                for r in csv.DictReader(f)
                if r["case"] == source + "-int8"
            )
    if source not in SOURCES:
        raise ValueError(source)
    case = WIDE if source == "wide" else "stock-int8"
    with (DEST / "django-repetition.csv").open() as f:
        return next(r["text_sha256"] for r in csv.DictReader(f) if r["case"] == case)


def idle():
    ACTION.write_text("idle\n", encoding="ascii")


def benchmark(
    case,
    tag,
    sources,
    data,
    root=WORK,
    *,
    seppia_variant=False,
    check_copies=False,
    seppia_draft="int8",
    seppia_dense_label="bf16",
    seppia_binary=None,
    seppia_executable=None,
    seppia_budget=None,
    seppia_fixed=False,
    seppia_hybrid=False,
    limit_suffix=False,
    capture_tape=False,
    local_reference=None,
    ctx=CTX,
):
    sources = tuple(sources)
    if local_reference is not None:
        if len(sources) != 1 or not tag.startswith("local-") or not seppia_variant:
            raise ValueError("Independent recordings require a separate local run")
        if capture_tape and local_reference.exists():
            raise FileExistsError(local_reference)
    sep = seppia_variant or case in (
        "seppia",
        "suffix",
        "guard",
        "tail",
        "tailcurve",
        "tailfork",
        "leaves",
    )
    profile = ("seppia" if sep else "qwen4_fast") + "-dflash2-7"
    config = SimpleNamespace(root=root, tag=tag + "-" + case, ctx=ctx, stage="main")
    if case in ("canopy", "seven"):
        # Proposal-only workers require a tape for every speculative round.
        config.warmup_tokens = 1
    folder = root / (config.tag + "_" + profile)
    if (folder / "rows.json").exists():
        return

    def configure(cmd, out):
        if sep:
            base = case if case in ("guard", "suffix") else "stock"
            seppia_setup(
                base + "-" + seppia_draft,
                hybrid=seppia_hybrid,
                limit_suffix=limit_suffix,
            )(cmd, out)
            name = seppia_binary or ("s" if case in ("seppia", "suffix") else case)
            cmd[0] = str(seppia_executable or WORK / (name + "-replay.exe"))
            if seppia_budget is not None:
                cmd[cmd.index("--vram-budget") + 1] = f"{seppia_budget}mb"
                config.sample_ms = 100
            if seppia_fixed:
                cmd.append("--no-kv-grow")
        else:
            setup(WIDE)(cmd, out)
            idx = cmd.index("--engine-cmd") + 1
            cmd[idx] = cmd[idx].replace(
                ".runtime/qwen4_cache/qwen4_fast_iq_wide.exe",
                ".runtime/prefill/replay/q-replay.exe",
            )
            assert "q-replay.exe" in cmd[idx]
            if case == "linear":
                cmd[idx] += " --no-tree"
            if case == "linear8":
                cmd[idx] += " --no-tree --df-conf 0"
            if case == "adaptive":
                cmd[idx] += " --tree-stop-p 0.22"
            if case == "hybrid":
                cmd[cmd.index("--mode") + 1] = "hybrid"
        (out / "settings.json").write_text(json.dumps(cmd), encoding="utf8")

    def request(base, model, out):
        rows = []
        depth = 64 if sources[0] in TRANSFER_TAPES else 32
        assert all((s in TRANSFER_TAPES) == (depth == 64) for s in sources)
        prefix = [{"role": "user", "content": data[str(depth)]}]
        prompt = [
            *prefix,
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": data["swe"]},
        ]
        for trial, source in enumerate(sources):
            idle()
            prime = stream(base, model, prefix, 1, True)
            assert prime["prompt"] == 1024 * depth + 22
            dest = (WORK if source in SOURCES else root) / (source + ".ids")
            recording = tag == "capture" or capture_tape
            tape = "" if recording else dest.read_text(encoding="ascii")
            mode = "record" if recording else "replay"
            ACTION.write_text(f"{mode} 4096\n{tape}", encoding="ascii")
            DONE.write_text("", encoding="ascii")
            if check_copies:
                from hybrid_copies import CopyStats

                h = CopyStats()
            else:
                h = hashlib.sha256()
            r = stream(base, model, prompt, 4096, True, output_hash=h)
            idle()
            assert (r["prompt"], r["cached"], r["tokens"], r["finish"]) == (
                1024 * depth + 8227,
                1024 * depth + (22 if sep else 0),
                4096,
                "length",
            )
            header, ids = DONE.read_text(encoding="ascii").splitlines()
            rounds, verified, lookups, trees = map(int, header.split())
            tokens = list(map(int, ids.split()))
            assert len(tokens) == 4096 and all(0 <= t < 248320 for t in tokens)
            if local_reference is None:
                assert h.hexdigest() == original(source), (source, case, h.hexdigest())
            if recording:
                assert (
                    case == source
                    or (capture_tape and source in TRANSFER_TAPES)
                    or local_reference is not None
                )
                if dest.exists():
                    assert dest.read_text(encoding="ascii") == ids
                else:
                    dest.write_text(ids, encoding="ascii")
            else:
                assert ids == tape
            row = {
                "tag": tag,
                "engine": case,
                "source": source,
                "trial": trial,
                "prompt": r["prompt"],
                "cached": r["cached"],
                "tokens": 4096,
                "rounds": rounds,
                "verified_rows": verified,
                "lookup_rounds": lookups,
                "branched_rounds": trees,
                "advance": round(4095 / rounds, 5),
                "ttft_ms": round(1000 * r["ttft"], 3),
                "tps": round(r["tps"], 3),
                "ms_per_round": round(1000 * (r["elapsed"] - r["ttft"]) / rounds, 5),
                "text_sha256": h.hexdigest(),
                "ids_sha256": hashlib.sha256(
                    struct.pack("<4096i", *tokens)
                ).hexdigest(),
            }
            if check_copies:
                row.update(h.summarize(prompt))
            if local_reference is not None:
                hashes = {k: row[k] for k in ("cached", "text_sha256", "ids_sha256")}
                if recording:
                    with local_reference.open("x", encoding="utf8") as f:
                        json.dump(hashes, f)
                elif hashes != json.loads(local_reference.read_bytes()):
                    raise ValueError("Replay differs from the local continuation")
            rows.append(row)
            print(
                tag,
                case,
                source,
                trial,
                rounds,
                trees,
                lookups,
                row["tps"],
                row["ms_per_round"],
                flush=True,
            )
        log = (out / "server.log").read_text(errors="replace")
        if sep:
            assert ("DFlash2 + Suffix drafter" in log) == (
                seppia_hybrid or case in ("suffix", "guard")
            )
            for s in (
                f"dense={seppia_dense_label} expert=iq4_xs/q4_k | kv fp8",
                f"ring=2048, format={seppia_draft},",
                "spec_graph=ON",
            ):
                assert s in log
        else:
            assert "10240/10240" in log and "INT8 KV" in log
            assert ("Lattice-DDTree ON" in log) == (case not in ("linear", "linear8"))
        (out / "rows.json").write_text(json.dumps(rows), encoding="utf8")

    idle()
    try:
        run(config, profile, data, callback=request, configure=configure)
    finally:
        idle()


def rollback_replays(export, probe):
    root = WORK / "rollback"
    root.mkdir(exist_ok=True)
    cases = ("leaves",) if probe else ("seppia", "tail", "tailcurve", "tailfork")
    order = SOURCES if probe else (*SOURCES, *reversed(SOURCES))
    data = None if export else inputs()
    rows = []
    for case in cases:
        if not export:
            benchmark(case, "cross", order, data, root)
        folder = root / f"cross-{case}_seppia-dflash2-7"
        group = json.loads((folder / "rows.json").read_bytes())
        assert tuple(r["source"] for r in group) == order
        assert all(r["engine"] == case for r in group)
        if probe:
            from branch_probe import summarize

            summarize(folder, order)
        rows.extend(group)
    if not probe:
        write("qsa-tail-replay.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rollback", action="store_true")
    mode.add_argument("--probe", action="store_true")
    opts = parser.parse_args()
    if opts.rollback or opts.probe:
        rollback_replays(opts.export_only, opts.probe)
        raise SystemExit(0)
    if not opts.export_only:
        data = inputs()
        for source in SOURCES:
            benchmark(source, "capture", [source], data)
        for case in CASES:
            benchmark(case, "cross", [*SOURCES, *reversed(SOURCES)], data)
    rows = [
        r
        for p in sorted(WORK.glob("*_*-dflash2-7/rows.json"))
        for r in json.loads(p.read_bytes())
    ]
    assert len(rows) == 2 + 4 * len(CASES)
    write("crossed-replay.csv", rows)
