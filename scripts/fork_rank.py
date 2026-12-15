"""Screen proposal rankings on forced tokens from live sampled requests."""

import argparse
import csv
import hashlib
import json
import os
import struct
from pathlib import Path
from types import SimpleNamespace

from fork_coding import study
from fork_draft_profile import write
from fork_results import (
    DOC,
    ORDERED_SPARSE,
    thinking_sampling,
    verified_inputs,
)

REPORT = DOC / "fork-4080-rank.csv"
DEFAULT = "1.60,0.95,4"
CHALLENGER = "1.25,0.95,4"
RANKS = (
    "record",
    DEFAULT,
    "1.05,0.95,4",
    CHALLENGER,
    "2.00,0.95,4",
    "1.60,0.95,2",
    "1.60,0.95,7",
    "1.60,0.75,4",
    "1.60,1.00,4",
)
SEEDS = (42, 97, 1234)
HELD_OUT = (123, 4096, 17, 79, 101)
OPTIONS = {
    "SEPPIA_QWEN4_TREE": "off",
    "SEPPIA_KV_HOST_BUDGET": "off",
    "SEPPIA_QWEN4_GDN_SINGLE_STAGE": "1",
    "SEPPIA_QWEN4_ORDERED_SPARSE": "1",
    "SEPPIA_QWEN4_FIXED_EIGHT": "1",
    "SEPPIA_QWEN4_HC_EIGHT": "1",
    "SEPPIA_QWEN4_TREE_IO": "direct",
}


def measure(exe, root, seed, rank):
    from coding_bench import run, stream
    from replay_django import ACTION, DONE, idle
    from seppia_decode import PROFILE, setup

    if "replay" not in exe.stem.lower() or any(
        k.startswith("SEPPIA_") for k in os.environ
    ):
        raise ValueError("Use an isolated replay binary and no SEPPIA_* overrides")
    root.mkdir(parents=True, exist_ok=True)
    ACTION.parent.mkdir(parents=True, exist_ok=True)
    record = rank == "record"
    tag = f"sample-{seed}-{RANKS.index(rank)}"
    trial = root / (tag + ".json")
    if trial.exists():
        raise FileExistsError(trial)
    os.environ.update(OPTIONS, SEPPIA_PLE_PREFAULT="1")
    if not record:
        os.environ["SEPPIA_QWEN4_TREE_RANK"] = rank
    data = verified_inputs()
    cfg = SimpleNamespace(root=root, tag=tag, ctx=536576, stage="main")
    binary = hashlib.sha256(exe.read_bytes()).hexdigest()

    def configure(cmd, out):
        setup("stock-int8")(cmd, out)
        cmd[0] = str(exe)

    def request(base, model, out):
        results = []
        for depth in (32, 64):
            prefix = [{"role": "user", "content": data[str(depth)]}]
            prime = stream(base, model, prefix, 1, True)
            assert prime["prompt"] == depth * 1024 + 22 and prime["cached"] == 0
            prompt = [
                *prefix,
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": data["swe"]},
            ]
            path = root / f"{seed}-{depth}.ids"
            ids = "" if record else path.read_text(encoding="ascii")
            mode = "record" if record else "replay"
            DONE.write_text("", encoding="ascii")
            ACTION.write_text(f"{mode} 4096\n{ids}", encoding="ascii")
            digest = hashlib.sha256()
            try:
                r = stream(
                    base,
                    model,
                    prompt,
                    4096,
                    True,
                    output_hash=digest,
                    sampling=thinking_sampling(seed) if record else None,
                )
            finally:
                idle()
            assert r["cached"] == prime["prompt"] and r["prompt"] - r["cached"] == 8205
            assert r["tokens"] == 4096 and r["finish"] == "length"
            header, actual = DONE.read_text(encoding="ascii").splitlines()
            rounds, verified, lookups, trees = map(int, header.split())
            tokens = list(map(int, actual.split()))
            assert len(tokens) == 4096 and all(0 <= tok < 248320 for tok in tokens)
            if record and not path.exists():
                path.write_text(actual, encoding="ascii")
            assert path.read_text(encoding="ascii") == actual
            assert rounds == r["timings"]["spec_rounds"] and not lookups
            row = {
                "revision": ORDERED_SPARSE,
                "exe_sha256": binary,
                "depth_k": depth,
                "seed": seed,
                "ranking": rank,
                "ids_sha256": hashlib.sha256(
                    struct.pack("<4096i", *tokens)
                ).hexdigest(),
                "text_sha256": digest.hexdigest(),
                "rounds": rounds,
                "verified_rows": verified,
                "tree_rounds": trees,
                "tokens_per_round": round(4095 / rounds, 5),
            }
            results.append(row)
            print(tag, depth, rounds, verified, row["text_sha256"][:12], flush=True)
        return results

    idle()
    rows = run(cfg, PROFILE, data, callback=request, configure=configure)
    log = (root / f"{tag}_{PROFILE}" / "server.log").read_text(errors="replace")
    for marker in (
        "spec_graph=ON",
        "single-stage GDN prefill enabled",
        "ordered sparse prefill enabled",
        "tree I/O=direct",
        "fixed eight-row S8TC enabled",
        "fixed eight-row HC enabled",
        "dense=bf16 expert=iq4_xs/q4_k | kv fp8",
    ):
        assert marker in log
    assert ("greedy tree rank=" in log) != record
    if not record:
        assert f"greedy tree rank={rank}" in log
    trial.write_text(json.dumps(rows), encoding="ascii")


def read_trials(root, seeds, ranks):
    return [
        row
        for seed in seeds
        for rank in ranks
        for row in json.loads(
            (root / f"sample-{seed}-{RANKS.index(rank)}.json").read_bytes()
        )
    ]


def alternative(rows):
    """Choose a single challenger using only the six original continuations."""
    counts = {
        (int(r["seed"]), int(r["depth_k"]), r["ranking"]): int(r["rounds"])
        for r in rows
        if int(r["seed"]) in SEEDS
    }

    def cost(rank):
        return sum(counts[seed, depth, rank] for seed in SEEDS for depth in (32, 64))

    return min(RANKS[2:], key=cost)


def validate(rows, *, screen_only=False):
    live = {
        (r["sampling"]["seed"], t["depth"]): t
        for r in study("fork-s89-")
        if r["revision"] == ORDERED_SPARSE
        and r["options"] == OPTIONS
        and r["request_tokens"] == 4096
        for t in r["rows"]
    }
    binaries = {
        r["exe_sha256"]
        for r in study("fork-r89-")
        if r["revision"] == ORDERED_SPARSE and r["test"] == "replay"
    }
    assert len(binaries) == 1
    by_key = {(int(r["seed"]), int(r["depth_k"]), r["ranking"]): r for r in rows}
    finalist = alternative(rows)
    seeds = SEEDS if screen_only else SEEDS + HELD_OUT
    assert (
        len(rows)
        == len(by_key)
        == sum(2 * (len(RANKS) if seed in SEEDS else 3) for seed in seeds)
    )
    for seed in seeds:
        for depth in (32, 64):
            response = live[seed, depth]
            assert response["tokens"] == 4096
            capture = by_key[seed, depth, "record"]
            for rank in RANKS if seed in SEEDS else ("record", DEFAULT, finalist):
                r = by_key[seed, depth, rank]
                assert r["revision"] == ORDERED_SPARSE and r["exe_sha256"] in binaries
                assert (
                    r["ids_sha256"] == capture["ids_sha256"]
                    and len(bytes.fromhex(r["ids_sha256"])) == 32
                )
                assert r["text_sha256"] == response["sha256"]
                rounds, trees = int(r["rounds"]), int(r["tree_rounds"])
                assert 0 <= rounds - trees <= 7 and 0 < trees <= rounds <= 4095
                assert int(r["verified_rows"]) == 7 * trees + rounds
                assert float(r["tokens_per_round"]) == round(4095 / rounds, 5)
                if rank in ("record", DEFAULT):
                    assert rounds == response["rounds"]
    return finalist


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, metavar="EXE")
    mode.add_argument("--collect", type=Path, metavar="DIR")
    mode.add_argument(
        "--pick",
        type=Path,
        metavar="DIR",
        help="List the held-out settings from the completed screen",
    )
    mode.add_argument("--check", action="store_true")
    mode.add_argument(
        "--ranks", action="store_true", help="List tested proposal settings"
    )
    p.add_argument("--scratch", type=Path)
    p.add_argument("--rank", choices=RANKS)
    p.add_argument("--seed", type=int, choices=SEEDS + HELD_OUT)
    args = p.parse_args()
    if args.ranks:
        print("\n".join(RANKS))
        return
    if args.pick:
        rows = read_trials(args.pick, SEEDS, RANKS)
        # A rebuild can have a different executable hash from the public manifest.
        assert len({r["exe_sha256"] for r in rows}) == 1
        for seed in SEEDS:
            for depth in (32, 64):
                group = [r for r in rows if (r["seed"], r["depth_k"]) == (seed, depth)]
                assert [r["ranking"] for r in group] == list(RANKS)
                assert len({(r["ids_sha256"], r["text_sha256"]) for r in group}) == 1
                assert group[0]["rounds"] == group[1]["rounds"]
        print("record", DEFAULT, alternative(rows), sep="\n")
        return
    if args.run:
        if not (args.scratch and args.rank and args.seed):
            p.error("Provide --scratch, --seed and --rank")
        measure(
            args.run.resolve(strict=True), args.scratch.resolve(), args.seed, args.rank
        )
        return
    if args.collect:
        rows = read_trials(args.collect, SEEDS, RANKS)
        ranks = ("record", DEFAULT, validate(rows, screen_only=True))
        rows.extend(read_trials(args.collect, HELD_OUT, ranks))
        finalist = validate(rows)
        write(REPORT, rows)
    else:
        with REPORT.open(encoding="ascii") as f:
            rows = list(csv.DictReader(f))
        finalist = validate(rows)
    assert finalist == CHALLENGER
    print(
        f"Verified {len(rows)} proposal coverage measurements. Challenger {finalist}."
    )


if __name__ == "__main__":
    main()
