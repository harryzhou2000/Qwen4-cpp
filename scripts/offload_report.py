"""Check Seppia offload evidence and regenerate tables from the public archive."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

from fork_results import ROOT, TAPES, thinking_sampling
from main_replay import OFFLOAD_BUILDS, OFFLOAD_CURRENT, offload_pair

DEST = ROOT / "docs/benchmarks/coding/offload"
CACHE = re.compile(r"moe-cache (\d+)/256 slots x (\d+) layers")
ADAPT = re.compile(
    r"adaptive cache (\d+) -> (\d+)\.\.(\d+) slots per layer \((\d+)/(\d+) bytes mapped\)"
)
PERF = re.compile(r"\[seppia:perf\] decode_graph=.*? vram=\d+\.\d+/\d+\.\d+GiB")
ORDER = ("main", "off", "prefill", "overlap", "frequency", "adaptive")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def table(out, name, rows):
    if not rows:
        return
    keys = dict.fromkeys(k for r in rows for k in r)
    with (out / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def folder(root, run):
    from he_collect import WORK
    from offload_pr import PROFILE

    test = run["test"]
    parent = WORK if test in ("live", "he") else root
    extra = "-off" if test.startswith("replay") else ""
    return parent / (run["tag"] + extra + "_" + PROFILE)


def collect(root):
    from offload_pr import OFFLOAD, WEIGHT

    records = []
    for path in sorted(root.glob("of-*.json")):
        r = read(path)
        assert r["tag"] == path.stem
        dest = folder(root, r)
        log = (dest / "server.log").read_text(errors="replace")
        cmd = read(dest / "settings.json")
        test, arm = r["test"], r["arm"]
        current = offload_pair(r["revision"], arm) == OFFLOAD_CURRENT
        assert Path(cmd[2]).samefile(ROOT / WEIGHT)
        assert cmd[1] == ("validate" if test == "validate" else "serve")
        cmd[0], cmd[2] = Path(cmd[0]).name, WEIGHT
        if "--port" in cmd:
            cmd[cmd.index("--port") + 1] = "8003"
        for flag in ("--prompts", "--record-logits", "--compare-logits", "--json"):
            if flag in cmd:
                i = cmd.index(flag) + 1
                cmd[i] = Path(cmd[i]).name
        r["command"] = cmd
        assert (test.startswith("replay")) == ("replay" in Path(cmd[0]).stem)
        assert ("PLE io=" + r["flags"]["SEPPIA_PLE_IO"]) in log
        assert r["flags"].get(OFFLOAD, "off") == ("off" if arm == "main" else arm)
        if r["planner_mib"]:
            assert cmd[cmd.index("--vram-budget") + 1] == f"{r['planner_mib']}mb"
            assert CACHE.search(log)
            assert ("pipelined expert prefill" in log) == (arm not in ("main", "off"))
            assert ("overlapping expert decode" in log) == (arm in ORDER[3:])
            assert ("decayed expert frequency" in log) == (arm in ORDER[4:])
        if test != "validate":
            assert "spec_graph=ON" in log and "expert=iq4_xs/q4_k" in log
            assert "DFlash2 drafter" in log and "ring=2048, format=int8" in log
            assert "tree_bypass" not in log
            assert ("kv seal2" if test == "public" else "kv fp8") in log
            if current:
                # Starting with #218, the banner reports the first projection.
                assert "dense=q5_k expert=iq4_xs/q4_k" in log
                r["first_projection"] = "q5_k"
                (r["codebooks"],) = re.findall(r"codebooks=(host|vram)\(", log)
            else:
                assert ("dense=fp8 " if test == "public" else "dense=bf16 ") in log
        r["quant"] = cmd[cmd.index("--quant") + 1]
        r["ctx"] = int(cmd[cmd.index("--ctx") + 1])
        r["log_sha256"] = digest(dest / "server.log")
        r["gpu_sha256"] = digest(dest / "gpu.csv")
        vram = [
            int(x[1])
            for x in csv.reader((dest / "gpu.csv").read_text().splitlines())
            if len(x) == 4
        ]
        assert r["peak_mib"] == max(vram) <= 1024 * r["cap"]
        r["gpu_samples"] = len(vram)
        r["sample_ms"] = (
            500
            if test == "he" or (test.startswith("replay") and not r["planner_mib"])
            else 100
        )
        r["placement"] = [
            line.split("qwen4: ", 1)[1]
            for line in log.splitlines()
            if "qwen4: " in line
            and any(
                tag in line
                for tag in (
                    "moe-cache",
                    "moe-host",
                    "adaptive cache",
                    "KV resized",
                    "kv-grow",
                    "kv-shrink",
                    "PLE io=",
                    "pipelined expert",
                    "overlapping expert",
                    "decayed expert",
                )
            )
        ]
        r["perf"] = PERF.findall(log)
        r["warnings"] = [
            line.split("[seppia:perf:warn]", 1)[1].strip()
            for line in log.splitlines()
            if "[seppia:perf:warn]" in line
        ]
        assert len(r["perf"]) == log.count("[seppia:perf]")
        if test == "validate":
            compare = dest / "compare.json"
            if compare.is_file():
                r["compare"] = read(compare)
                assert r["compare"]["pass"]
            assert r["rows"]["reference"] == digest(root / f"reference-{r['cap']}.bin")
        if test == "public":
            native = r["rows"]
            assert native == read(dest / "public.json")
            for k in ("server", "date", "url", "gpu_start", "gpu_end"):
                native.pop(k, None)
            for w in native["long"].values():
                w.pop("answer_text", None)
        if test == "he":
            if "prime" in r:
                assert r["prime"] == read(dest / "prime.json")
            cases = read(dest / "graded.json")
            r["tasks"] = [
                {
                    k: x[k]
                    for k in (
                        "task",
                        "prompt_sha256",
                        "sha256",
                        "program_sha256",
                        "result",
                        "tokens",
                        "finish",
                    )
                }
                for x in cases
            ]
            r["rows"] = [
                {
                    k: v
                    for k, v in r["rows"][0].items()
                    if k not in ("changed", "gained", "lost")
                }
            ]
        if test == "live":
            r["sampling"] = thinking_sampling(r["seed"])
        assert not re.search(
            r"(?i)users[/\\]|[a-z]:[/\\]|chatcmpl-|api[ _-]?key", json.dumps(r)
        )
        records.append(r)
    return records


def metrics(r):
    placement = "\n".join(r["placement"])
    host = re.search(r"moe-host (\d+)/40 layers zero-copy", placement)
    uncached = int(host[1]) if host else 0
    cache, adaptive = CACHE.search(placement), ADAPT.search(placement)
    slots, layers = map(int, cache.groups()) if cache else (256, 0)
    low = high = slots
    if adaptive:
        initial, low, high, mapped, budget = map(int, adaptive.groups())
        assert initial == slots and max(64, slots - 16) <= low <= high <= min(
            255, slots + 16
        )
        assert mapped <= budget
    return {
        "arm": r["arm"],
        "cap": r["cap"],
        "block": r["block"],
        "tag": r["tag"],
        "planner_mib": r["planner_mib"],
        "pin_limit_mib": r["flags"].get("SEPPIA_HOST_PIN_LIMIT_MB"),
        "ple": r["flags"]["SEPPIA_PLE_IO"],
        "slots": slots,
        "cached_layers": layers,
        "zero_copy_layers": uncached,
        "resident_layers": 40 - uncached - layers,
        "redistributed": bool(adaptive),
        "min_slots": low,
        "max_slots": high,
        "peak_mib": r["peak_mib"],
        "cuda_gib": max(
            (float(x.split("vram=")[1].split("/")[0]) for x in r["perf"]), default=None
        ),
    }


def coding(r):
    live = r["test"] == "live"
    for x in r["rows"]:
        depth = (x["cached"] - 22) // 1024
        assert depth in (32, 64) and x["cached"] == depth * 1024 + 22
        assert x["prompt"] - x["cached"] == 8205
        assert 1 < x["tokens"] <= 4096
        if live:
            assert r["sampling"] == thinking_sampling(r["seed"])
            rounds = x["timings"]["spec_rounds"]
            ttft = 1000 * x["ttft"]
        else:
            assert x["tokens"] == 4096 and x["lookup_rounds"] == 0
            assert (x["cached"], x["ids_sha256"], x["text_sha256"]) == TAPES[
                x["source"]
            ]
            rounds = x["rounds"]
            assert 0 < rounds <= x["verified_rows"] <= 8 * rounds
            assert x["branched_rounds"] == (
                rounds if r["flags"]["SEPPIA_PLE_IO"] == "ram" else 0
            )
            ttft = x["ttft_ms"]
        matches = [
            p
            for p in r["perf"]
            if f"reused={x['cached']} prefilled=8205 generated={x['tokens']} " in p
        ]
        assert len(matches) == 1 and "reuse=extend" in matches[0]
        p = matches[0]
        assert "spec_graph=ON(replays=" in p
        prefill_s = float(re.search(r" prefill=([\d.]+)s", p)[1])
        accept = float(re.search(r" accept=([\d.]+)/rnd", p)[1])
        assert abs(accept + 1 - (x["tokens"] - 1) / rounds) <= 0.0051 + 7 / rounds
        prime = r["perf"][r["perf"].index(p) - 1]
        prime_rows = int(re.search(r" prefilled=(\d+) ", prime)[1])
        prime_s = float(re.search(r" prefill=([\d.]+)s", prime)[1])
        assert "reuse=none" in prime and prime_rows == x["cached"]
        elapsed = ttft / 1000 + (x["tokens"] - 1) / x["tps"]
        yield dict(
            **metrics(r),
            mode="live" if live else "replay",
            depth=depth,
            seed=r["seed"],
            prompt=x["prompt"],
            cached=x["cached"],
            tokens=x["tokens"],
            prime_rows=prime_rows,
            prime_s=prime_s,
            ttft_ms=round(ttft, 3),
            extension_s=round(elapsed, 4),
            prefill_tps=round(8205 / prefill_s, 1),
            tps=round(x["tps"], 3),
            rounds=rounds,
            verified_rows=x.get("verified_rows"),
            tree_rounds=x.get("branched_rounds"),
            accept=accept,
            ms_per_round=round(1000 * (x["tokens"] - 1) / x["tps"] / rounds, 5),
            longest_repeat=x.get("longest_nonoverlap"),
            visible_s=x.get("visible"),
            response_sha256=x.get("sha256") or x.get("text_sha256"),
        )


def pairs(rows):
    def index(x):
        return tuple(
            x[k]
            for k in ("cap", "block", "mode", "depth", "ple", "planner_mib", "seed")
        )

    ref = {index(x): x for x in rows if x["arm"] == "main"}
    for x in rows:
        if x["arm"] != "adaptive" or index(x) not in ref:
            continue
        base = ref[index(x)]
        for k in (
            "prompt",
            "cached",
            "slots",
            "cached_layers",
            "zero_copy_layers",
            "pin_limit_mib",
        ):
            assert base[k] == x[k], (k, base, x)
        yield {
            "cap": x["cap"],
            "block": x["block"],
            "mode": x["mode"],
            "depth": x["depth"],
            "ple": x["ple"],
            "planner_mib": x["planner_mib"],
            "pin_limit_mib": x["pin_limit_mib"],
            "seed": x["seed"],
            "main_tps": base["tps"],
            "adaptive_tps": x["tps"],
            "delta_pct": round(100 * (x["tps"] / base["tps"] - 1), 3),
            "main_ms": base["ttft_ms"],
            "adaptive_ms": x["ttft_ms"],
            "ttft_delta_ms": round(x["ttft_ms"] - base["ttft_ms"], 3),
            "main_extension_s": base["extension_s"],
            "adaptive_extension_s": x["extension_s"],
            "saved_s": round(base["extension_s"] - x["extension_s"], 4),
            "main_repeat": base["longest_repeat"],
            "adaptive_repeat": x["longest_repeat"],
        }


def chart(out, paired):
    rows = {}
    for p in paired:
        if p["mode"] == "replay" and p["ple"] == "mmap":
            rows.setdefault((p["cap"], p["depth"]), []).append(p)
    if not rows:
        return
    height = 147 + 42 * len(rows)
    domain = 50 * (
        1
        + int(
            max(
                max(r["main_tps"], r["adaptive_tps"])
                for xs in rows.values()
                for r in xs
            )
            / 50
        )
    )
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="856" height="{height}" viewBox="0 0 856 {height}">',
        "<title>Matched Django decode on a 32 GiB RTX 4080, tokens per second</title>",
        "<style>text{font:14px Arial,sans-serif;fill:#193349;font-variant-numeric:tabular-nums}.h{font:bold 20px Arial}.k{font-size:12px;fill:#526476}.f{fill:#007769;font-weight:bold}</style>",
        '<rect width="100%" height="100%" fill="#f9faf9"/>',
        '<text x="22" y="31" class="h">Django decode · Same 4,096 output tokens</text>',
        '<text x="22" y="54">RTX 4080 · IQ4_XS · FP8 KV · Memory-mapped PLE · 8K new input</text>',
        '<g class="k"><text x="22" y="87">Placement</text><text x="120" y="87">Cached</text>',
        f'<text x="197" y="87">0</text><text x="462" y="87">{domain} tok/s</text>',
        '<text x="546" y="87">Main</text><text x="610" y="87" class="f">PR</text><text x="675" y="87">Change</text><text x="777" y="87">Pairs</text></g>',
    ]
    for i, ((cap, depth), xs) in enumerate(sorted(rows.items())):
        main, pr, change = (
            median(x[k] for x in xs) for k in ("main_tps", "adaptive_tps", "delta_pct")
        )
        label = "Resident" if cap == 32 else f"{cap} GiB"
        svg.extend(
            [
                f'<g transform="translate(0 {113 + 42 * i})"><text x="22" y="5">{label}</text><text x="124" y="5">{depth}K</text>',
                f'<path d="M198 -5h{315 * main / domain:.1f}" stroke="#6c8296" stroke-width="7"/>',
                f'<path d="M198 5h{315 * pr / domain:.1f}" stroke="#007769" stroke-width="7"/>',
                f'<text x="546" y="5">{main:.1f}</text><text x="610" y="5" class="f">{pr:.1f}</text>',
                f'<text x="675" y="5">{change:+.1f}%</text><text x="788" y="5">{len(xs)}</text></g>',
            ]
        )
    svg.append(
        f'<text x="22" y="{height - 19}" class="k">Software placement targets on one board. Changes are medians of paired ratios. Each one-pair result is preliminary.</text></svg>'
    )
    raw = "\n".join(svg).encode()
    assert len(raw) < 5000
    (out / "decode.svg").write_bytes(raw)


def check_logits(c):
    """Recalculate Seppia's aggregate validation gate and keep top-1 misses visible."""
    cases = c["cases"]
    assert [x["name"] for x in cases] == ["code", "long", "followup"]
    assert all(x["stages"] == 17 and 0 <= x["top1_matches"] <= 17 for x in cases)
    assert c["stages"] == 51
    assert c["top1_matches"] == sum(x["top1_matches"] for x in cases)
    assert c["top1_rate"] == c["top1_matches"] / c["stages"]
    assert abs(c["mean_kl"] - sum(x["mean_kl"] for x in cases) / 3) < 1e-10
    assert c["max_kl"] == max(x["max_kl"] for x in cases)
    assert c["pass"] and c["top1_rate"] >= 0.95
    assert c["mean_kl"] <= 0.01 and c["max_kl"] <= 0.25


def public_rate(rows):
    """Match benchmark/bench.py using its rounded per-request rates."""
    timed = [r for r in rows if r["decode"]]
    if not timed:
        return None
    tokens = sum(r["out"] - 1 for r in timed)
    seconds = sum((r["out"] - 1) / r["decode"] for r in timed)
    return round(tokens / seconds, 1)


def verify(records):
    """Check source pins, paired settings and one verdict per program hash offline."""
    assert records and len({r["tag"] for r in records}) == len(records)
    if len({offload_pair(r["revision"], r["arm"]) for r in records}) != 1:
        raise ValueError("Do not combine trials from different Seppia revision pairs")
    pair_settings, prompts, programs, references = {}, {}, {}, {}
    binaries = {}
    for r in records:
        arm, case, cap = r["arm"], r["test"], r["cap"]
        assert arm in ORDER
        assert r["tag"] == f"of-{cap}-{arm}-{case}-{r['block']}"
        executable = r["revision"], case.startswith("replay")
        assert binaries.setdefault(executable, r["exe_sha256"]) == r["exe_sha256"]
        assert r["gpu_samples"] > 0 and 0 < r["peak_mib"] <= cap * 1024
        cmd = r["command"]
        assert cmd[cmd.index("--quant") + 1] == r["quant"]
        assert int(cmd[cmd.index("--ctx") + 1]) == r["ctx"]
        budget = f"{r['planner_mib']}mb" if r["planner_mib"] else "auto"
        assert cmd[cmd.index("--vram-budget") + 1] == budget
        flags = dict(r["flags"])
        if r["revision"] in OFFLOAD_CURRENT and case != "validate":
            assert flags["SEPPIA_DFLASH2_SUFFIX"] == "0"
            assert r["first_projection"] == "q5_k"
            assert r["codebooks"] in ("host", "vram")
            assert r["quant"] == (
                "kv=seal2" if case == "public" else "dense=bf16,kv=fp8,draft=int8"
            )
        assert flags.pop("SEPPIA_QWEN4_OFFLOAD", "off") == (
            "off" if arm == "main" else arm
        )
        key = (cap, case, r["block"])
        m = metrics(r)
        assert 0 <= m["resident_layers"] <= 40
        settings = (
            flags,
            r["planner_mib"],
            r["quant"],
            r["ctx"],
            r["limit"],
            r["seed"],
            r.get("codebooks"),
            r.get("prime"),
            m["slots"],
            m["cached_layers"],
            m["zero_copy_layers"],
            cmd if case != "validate" else cmd[: cmd.index("--vram-budget") + 2],
        )
        assert pair_settings.setdefault(key, settings) == settings, r["tag"]
        if case == "validate":
            assert references.setdefault(cap, r["rows"]) == r["rows"]
            assert ("--compare-logits" in cmd) == ("compare" in r)
            if "compare" in r:
                check_logits(r["compare"])
        else:
            assert r["perf"] and all(PERF.fullmatch(p) for p in r["perf"])
        if case == "he":
            assert sum(t["tokens"] for t in r["tasks"]) == r["rows"][0]["tokens"]
            after_warmup = r["perf"][1:]
            if "prime" in r:
                prime = r["prime"]
                assert prime["prompt_sha256"] == (
                    "efd4603d59676fce4b9b399cddba8b944d9e8002569ad4a8f73dcf4a9f82e0c7"
                )
                assert prime["prompt"] >= 512 and prime["cached"] == 0
                assert prime["tokens"] == 1
                assert (
                    f"reused=0 prefilled={prime['prompt']} generated=1 "
                    in after_warmup[0]
                )
                after_warmup = after_warmup[1:]
            if cap == 12:
                assert m["redistributed"] == (arm == "adaptive" and "prime" in r)
            for p, t in zip(after_warmup, r["tasks"], strict=True):
                assert "reuse=none reused=0 " in p and f" generated={t['tokens']} " in p
            for t in r["tasks"]:
                assert (
                    prompts.setdefault(t["task"], t["prompt_sha256"])
                    == t["prompt_sha256"]
                )
                assert (
                    programs.setdefault(t["program_sha256"], t["result"]) == t["result"]
                )
        if case == "public":
            result = r["rows"]
            assert len(result["short"]) == 7
            short = []
            for name, group in result["short"].items():
                total = 20 if name == "code (HumanEval)" else 10
                assert len(group["rows"]) == min(total, r["limit"] or total)
                assert group["decode_tok_s"] == public_rate(group["rows"])
                short.extend(group["rows"])
            assert result["short_all_decode_tok_s"] == public_rate(short)
            sessions = result["agent"]
            assert len(sessions) == min(3, r["limit"] or 3)
            assert all(len(session) == 8 for session in sessions)
            assert result["agent_decode_tok_s"] == public_rate(
                turn for session in sessions for turn in session
            )
            assert result["agent_followup_ttft_median_s"] == round(
                median(turn["ttft"] for session in sessions for turn in session[1:]), 3
            )


def render(records, out):
    verify(records)
    runs, he, checks, public, perf = [], [], [], [], []
    for r in records:
        meta = metrics(r)
        assert r["peak_mib"] <= 1024 * r["cap"]
        perf.extend(
            ["[" + r["tag"] + "]", *r["placement"], *r["warnings"], *r["perf"], ""]
        )
        if r["test"] == "live" or r["test"].startswith("replay"):
            runs.extend(coding(r))
        elif r["test"] == "he":
            tasks = r["tasks"]
            assert [x["task"] for x in tasks] == list(range(164))
            assert r["rows"][0]["passed"] == sum(x["result"] == "pass" for x in tasks)
            he.extend(dict(tag=r["tag"], **x) for x in tasks)
        elif r["test"] == "validate" and "compare" in r:
            c = r["compare"]
            if c["top1_matches"] != c["stages"]:
                print(r["tag"], "top-1 agreement", c["top1_matches"], "/", c["stages"])
            checks.append(dict(**meta, **{k: v for k, v in c.items() if k != "cases"}))
        elif r["test"] == "public":
            native = r["rows"]
            assert native["dataset"] == "Francesco/llm-serving-bench@v3.3"
            for key, x in native["long"].items():
                assert x["runs"] == 3
                public.append(
                    dict(
                        **meta,
                        limit=r["limit"],
                        window=key,
                        short_code_tps=native["short_all_decode_tok_s"],
                        code_tps=native["short"]["code (HumanEval)"]["decode_tok_s"],
                        agent_tps=native["agent_decode_tok_s"],
                        agent_followup_s=native["agent_followup_ttft_median_s"],
                        **x,
                    )
                )
    paired = list(pairs(runs))
    chart(out, paired)
    for name, rows in (
        ("django", runs),
        ("pairs", paired),
        ("humaneval", he),
        ("validation", checks),
        ("public", public),
    ):
        table(out, name, rows)
    (out / "perf.txt").write_text("\n".join(perf), encoding="utf8", newline="\n")
    for key in sorted({(p["cap"], p["mode"], p["depth"], p["ple"]) for p in paired}):
        xs = [
            p
            for p in paired
            if tuple(p[k] for k in ("cap", "mode", "depth", "ple")) == key
        ]
        print(
            key,
            len(xs),
            [
                round(median(p[k] for p in xs), 2)
                for k in (
                    "main_tps",
                    "adaptive_tps",
                    "delta_pct",
                    "main_ms",
                    "adaptive_ms",
                )
            ],
            [x["delta_pct"] for x in xs],
        )
    for r in records:
        if r["test"] != "he" or r["arm"] != "adaptive":
            continue
        ref = next(
            (
                x
                for x in records
                if x["tag"] == r["tag"].replace("-adaptive-", "-main-")
            ),
            None,
        )
        if ref:
            print(
                r["tag"],
                "passes main vs candidate",
                ref["rows"][0]["passed"],
                r["rows"][0]["passed"],
            )
            for field in ("sha256", "program_sha256", "result"):
                changed = [
                    a["task"]
                    for a, b in zip(ref["tasks"], r["tasks"], strict=True)
                    if a[field] != b[field]
                ]
                print(field, "changed tasks", changed)


def check_export(out, expected=None):
    records = read(out / "runs.json")
    if expected:
        if (
            not records
            or offload_pair(records[0]["revision"], records[0]["arm"]) != expected
        ):
            raise ValueError(f"Wrong revision pair for {out}")
        # A matching CSV by itself cannot detect an omitted pair in the manifest.
        counts = {
            "public": 8,
            "replay32": 19,
            "replay64": 14,
            "live": 8,
            "validate": 8,
            "he": 2,
        }
        if expected == OFFLOAD_CURRENT:
            counts.update(live=4, validate=15, he=4)
        if Counter(r["test"] for r in records) != counts:
            raise ValueError(f"Incomplete published trial set for {out}")
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        render(records, tmp)
        for result in tmp.iterdir():
            if result.read_text(encoding="utf8") != (out / result.name).read_text(
                encoding="utf8"
            ):
                raise ValueError(f"Stale table or chart: {out / result.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect",
        type=Path,
        help="Private run directory. Omit to regenerate from published evidence.",
    )
    parser.add_argument("--out", type=Path, help="Directory for one revision pair")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify both published series or one explicit --out directory",
    )
    args = parser.parse_args()
    if args.check and args.collect:
        parser.error("Use --check on an existing export")
    published = {DEST: OFFLOAD_BUILDS, DEST / "submission": OFFLOAD_CURRENT}
    if args.check:
        for out in [args.out.resolve()] if args.out else published:
            check_export(out, published.get(out))
        return
    out = args.out.resolve() if args.out else DEST
    out.mkdir(exist_ok=True, parents=True)
    data = out / "runs.json"
    if args.collect:
        records = collect(args.collect)
        verify(records)
        pair = offload_pair(records[0]["revision"], records[0]["arm"])
        if out in published and pair != published[out]:
            parser.error("Use a separate --out directory for this revision pair")
        data.write_text(
            json.dumps(records, indent=1) + "\n", encoding="utf8", newline="\n"
        )
    render(read(data), out)


if __name__ == "__main__":
    main()
