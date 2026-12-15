"""Publish redacted Seppia fork measurements and verify them without model access."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/benchmarks/coding"
OUTPUT = DOC / "fork-runs.json"
RUNTIME = ROOT / ".runtime"
PROFILE = "_seppia-dflash2-7"
BELOW_GATE = 3
STOCK = "a0e33c296326dffbea5f23d7e76ab29b635fe69f"
UPSTREAM_MAIN = "48f951d294d93f1acb1d93a2e8ab03cae82e7c53"
UPSTREAM_SHORTLIST = "80587d00cd27459cfc9cb71cd83437133e5ad1a9"
UPSTREAM_LOGPROBS = "21a81fd80afcd753911ef3d6288c83e8aa9ed01f"
UPSTREAM_FP8 = "1cff9ab020add3a63c71c30699a7116f17050536"
UPSTREAM_OCCUPANCY = "37ee4f5438f241bf30e46017b31a88f1da3bd529"
UPSTREAM_PREFILL = "affaaa734dd0f97520c36217207f9d1e2d784b68"
UPSTREAM_GDN = "a6af8e60ddd299731595009cd28ec717bf28f015"
UPSTREAM_WY = "9123773462f7c851f601300179e1ef72cfe14e52"
UPSTREAM_NATIVE = "bfb216e9b404b3c668897a6315e27d534f518f62"
UPSTREAM_STACKED = "df833db2a4e416a7a6d2bf4391ae23c2732a1a23"
UPSTREAM_MOE = "b1442270268de1f419895c15f7dd8edd03e02ba9"
PREFILL_CONTROLS = {
    "onepart": (UPSTREAM_PREFILL, UPSTREAM_GDN),
    "rounded": (UPSTREAM_PREFILL,),
    "selective": (UPSTREAM_PREFILL,),
    "chunk32": (UPSTREAM_GDN, UPSTREAM_WY),
}
CODING_REFERENCES = (
    UPSTREAM_SHORTLIST,
    UPSTREAM_LOGPROBS,
    UPSTREAM_FP8,
    UPSTREAM_OCCUPANCY,
    UPSTREAM_PREFILL,
    UPSTREAM_GDN,
    UPSTREAM_WY,
    UPSTREAM_NATIVE,
    UPSTREAM_STACKED,
    UPSTREAM_MOE,
)
HYBRID_BRANCH = "78a52840e49ff4274346f39d015260f959ecd61b"
HYBRID_ORDER = "b9f8314e476476ed4a1a0dc900b09b0ca9b08ed5"
HYBRID_BACKOFF = "2d0aaff058e78f56e57e36e3e1227be317087b5b"
TREE_RANK = "2825a5dadfe66456c19e116374821082dec681b3"
FREQUENCY = "9de8d97b92df19fa1b9fd7b923bdd47b2090a4ac"
FIXED_EIGHT = "4f997252406c7b67885f463a975e9e693156e27e"
OVERLAP = "157a229e9aff3f20e9fb663007b6cbe553076c7d"
COPY_PROBE = "5a502c36688f8ef6fe8d3f8330e1c38f4b651e49"
SPLIT_UP = "cab10f3c51f9bf798a5bab59e288fe82819e99aa"
HC_EIGHT = "ffeb18acf78f3b1dcbdae3111d93e1bb7e336859"
SLOT_BIAS = "8515eb35d5480fe3768bb089be00920952e13b92"
TREE_IO = "3a4c717d128870df3ff6c9ab00325eff288febfe"
STAGED = "9735fc3399b08ebd36b49f12c5133bc64014c5ab"
ELASTIC = "e484a978be51217d640e946393ef67906bf46d65"
WIDE_PREFILL = "5667d3a80ce695b3bda644287503c928add8a24b"
ALIGNED_PREFILL = "47f6136253f87a5e463ee38f965a95c3a8c4f175"
PREFILL_PIPELINE = "207135ddba83101967d364be9e6698c5b7a94ea4"
MERGED_FP8 = "aabed471d5f3eaa1959b2c0a5b5a23a92d3af696"
SAMPLED_IO = "a7a92495cf6c1f0e6aaf8c5f477ef98ce6295294"
MERGED_OCCUPANCY = "9295ccdc04314f1f2746e86c3676c0c5538ac967"
MERGED_PREFILL = "db03a3fe209145eeb1c4ceb2be12af65f7f22c70"
MERGED_GDN = "423d63f8700e5255fdf20d2f9fd5bfe1dcdb39d1"
SINGLE_STAGE_GDN = "37e5438071ec36f60a3eb72a734c56ba2003c4d8"
ORDERED_SPARSE = "2a89d48ce2ab2daf35d0a2aedae8ecd4761fb7e2"
MERGED_WY = "4172a7a24c5a37a4be8f875bb993bb14155e5857"
MERGED_NATIVE = "17d4bc39260bbb04cb35a129b06c0e489593073b"
HOST_SLOTS = "781159547d1b28022ebc224b204a4f71bf7b94ea"
MERGED_STACKED = "29de24e607a09b6a090d5b8b3d8fdaa826bb2da2"
STACKED_HC = "a804d768d95ee37a360ca90c25240a8a64298257"
HC_REDUCTION = "cc7301875669f8c4f7e547fe7c2b65e4b10bf5ec"
PACKED_EXPERTS = "d717334e7f50fa70a7faf5e9e254408e2bec55d8"
REQUEST_TELEMETRY = (
    UPSTREAM_NATIVE,
    MERGED_NATIVE,
    HOST_SLOTS,
    UPSTREAM_STACKED,
    UPSTREAM_MOE,
    MERGED_STACKED,
    STACKED_HC,
    HC_REDUCTION,
    PACKED_EXPERTS,
)
CODING_BUILDS = (
    TREE_RANK,
    FREQUENCY,
    FIXED_EIGHT,
    OVERLAP,
    COPY_PROBE,
    SPLIT_UP,
    HC_EIGHT,
    SLOT_BIAS,
    TREE_IO,
    STAGED,
    ELASTIC,
    WIDE_PREFILL,
    ALIGNED_PREFILL,
    PREFILL_PIPELINE,
    MERGED_FP8,
    SAMPLED_IO,
    MERGED_OCCUPANCY,
    MERGED_PREFILL,
    MERGED_GDN,
    SINGLE_STAGE_GDN,
    ORDERED_SPARSE,
    MERGED_WY,
    MERGED_NATIVE,
    HOST_SLOTS,
    MERGED_STACKED,
    STACKED_HC,
    HC_REDUCTION,
    PACKED_EXPERTS,
)
MAIN_BUILDS = (
    UPSTREAM_MAIN,
    *CODING_REFERENCES,
    HYBRID_BRANCH,
    HYBRID_ORDER,
    HYBRID_BACKOFF,
    *CODING_BUILDS,
)


def thinking_sampling(seed, budget=None):
    """Qwen4 thinking defaults. Pass the same request fields to every server."""
    if not isinstance(seed, int) or not 0 <= seed < 2**31:
        raise ValueError("Expected a non-negative 31-bit seed")
    request = {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
        "seed": seed,
    }
    if budget is not None:
        if type(budget) is not int or budget < 1:
            raise ValueError("Expected a positive thinking budget")
        request["thinking_budget_tokens"] = budget
    return request


def check_generation(row, cap):
    """A chat completion can return a tool request without any answer text."""
    assert 1 < row["tokens"] <= cap
    assert row["finish"] in ("length", "stop", "tool_calls")
    if row["finish"] == "length":
        assert row["tokens"] == cap


def verified_inputs():
    """Reject cached or rebuilt prompts that differ from the published workload."""
    from coding_inputs import inputs

    data = inputs()
    expected = json.loads((DOC / "pilot.json").read_bytes())["input_sha256"]
    for key in ("swe", "32", "64", "128", "256", "512"):
        if hashlib.sha256(data[key].encode()).hexdigest() != expected[key]:
            raise ValueError(f"Django input {key} differs from pilot.json")
    return data


def valid_chunk(revision, chunk):
    if revision in CODING_BUILDS[12:]:
        return 2176 <= chunk <= 8320 and chunk % 128 == 0
    return revision == WIDE_PREFILL and chunk in (4096, 8192)


def native_chunk(revision, options):
    return (
        revision
        in (
            UPSTREAM_PREFILL,
            UPSTREAM_GDN,
            UPSTREAM_WY,
            UPSTREAM_NATIVE,
            UPSTREAM_STACKED,
            UPSTREAM_MOE,
            MERGED_PREFILL,
            MERGED_GDN,
            SINGLE_STAGE_GDN,
            ORDERED_SPARSE,
            MERGED_WY,
            MERGED_NATIVE,
            HOST_SLOTS,
            MERGED_STACKED,
            STACKED_HC,
            HC_REDUCTION,
            PACKED_EXPERTS,
        )
        and "SEPPIA_QWEN4_WIDE_PREFILL" not in options
        and options.get("SEPPIA_PREFILL_CHUNK") in ("4096", "8192")
    )


def logs_chunk(revision, options):
    """The merged fork also reports scratch for native chunks above 2,048."""
    return options.get("SEPPIA_QWEN4_WIDE_PREFILL") == "1" or (
        revision in CODING_BUILDS[CODING_BUILDS.index(MERGED_PREFILL) :]
        and native_chunk(revision, options)
    )


PORT = "d24d511843420c284e21273a2a8e3a7d75a43c45"
REPLAY_FIX = "9b48b0956a7638c88d7466d6f7d4e4bc1a301be3"
DECISION = "f2cd0536d8bc92743af897cd29b720d1d1e72dbf"
TAPES = {
    "path": (
        32790,
        "5743919fdeda4ad166a8bd9e5feafce98a3ab0f0775d5c14d29fe022b6327597",
        "856eb046c552c52f68286fb446e1a69ff2128df5a83750a42048e29b671e9f46",
    ),
    "main64": (
        65558,
        "8af52be4c83790c8759163c7ca12f939ed8e464222a8f6e653220074b626467b",
        "97d4ff68e9346eb61c78e122e50d0986b4c1d9f9447afe80273b6fe9f5cacc0f",
    ),
    "guard64": (
        65558,
        "3b582c66a33c14025bebb76a4fd5174c30577794261c90478a46c7a3a22fae1c",
        "5418fafd36f53a05e1c0559ae59e5dc029b2925e247c1172ab71df370017d820",
    ),
    "tree64": (
        65558,
        "291a75239851c84cf95a00315051f85ad6754a03d3808d4511eff7837ff81d9d",
        "f458a1332449be1645133d695ea7373f9e9f061bf5c11a24f61696ddc6087629",
    ),
}
EARLY = {
    "4780a605bb": STOCK,
    "d8ff772570": PORT,
    "044be21f3c": PORT,
    "c4180abf43": REPLAY_FIX,
    "4ee3e43498": DECISION,
    "87d36abdb7": DECISION,
}


def digest(rows):
    fields = [
        "task",
        "prompt_sha256",
        "sha256",
        "program_sha256",
        "result",
        "tokens",
        "finish",
    ]
    values = [[str(row[k]) for k in fields] for row in rows]
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode()
    ).hexdigest()


def reference(policy):
    file = "seppia-decode-he.csv" if policy == "off" else "branch-phase-he.csv"
    name = "stock" if policy == "off" else policy
    with (DOC / file).open(encoding="utf8") as f:
        return sorted(
            [r for r in csv.DictReader(f) if r["case"] == name + "-int8"],
            key=lambda r: int(r["task"]),
        )


def telemetry(log):
    r = {}
    if "qwen4: branch-local Q4_K reduction enabled" in log:
        r["branch_order"] = True
    if m := re.search(r"dflash2: projections=(\w+) q4_rows=(\d+)", log):
        r["draft_packing"] = [m[1], int(m[2])]
    if m := re.search(r"dflash2: copy=(\w+)", log):
        r["copy_mode"] = m[1]
    if m := re.search(r"\[tree-draft\] q4_rows=(\d+) hot=(\d+) bytes=(\d+)", log):
        r["draft_prefix"] = list(map(int, m.groups()))
    if m := re.search(r"\[tree-draft\] first=(\d+) second=(\d+) splits=(\d+)", log):
        r["draft_plan"] = list(map(int, m.groups()))
    if m := re.search(r"codebooks=(\w+)\(([\d.]+) MiB\)", log):
        r["codebooks"] = [m[1], float(m[2])]
    if "[replay-draft] projections=int8 shortlist=q6_k" in log:
        r["draft_repacks_disabled"] = True
    if "[replay-draft] projections=int4_g32 shortlist=q6_k" in log:
        r["draft_q6_shortlist"] = True
    if m := re.search(r"moe-cache (\d+)/(\d+) slots x (\d+) layers", log):
        r["expert_slots"] = list(map(int, m.groups()))
    if m := re.search(
        r"moe-cache mean=(\d+)/(\d+) layers=(\d+) range=(\d+)\.\.(\d+)", log
    ):
        r["expert_slots"] = list(map(int, m.groups()[:3]))
        r["slot_range"] = list(map(int, m.groups()[3:]))
    if m := re.search(r"qwen4: PLE io=(ram|mmap|direct) \(([^\n)]+)\)", log):
        r["ple_io"] = m[1]
        r["ple_uva"] = "zero-copy GPU gather" in m[2]
        if size := re.search(r"UVA pinned ([\d.]+) GiB", m[2]):
            r["ple_pinned_gib"] = float(size[1])
    if m := re.search(
        r"\[tree-ple\] registered=(\d+) cache=(\d+) heads=(\d+) setup_ms=([\d.]+)", log
    ):
        r["ple"] = {
            "registered": int(m[1]),
            "cache": int(m[2]),
            "heads": int(m[3]),
            "setup_ms": float(m[4]),
        }
    for name, rx in [
        ("decision_counts", r"\[tree-decision\] mode=\w+ device=(\d+) total=(\d+)"),
        ("ple_counts", r"\[tree-ple\] rows=(\d+) checked=(\d+) hits=(\d+)"),
        ("draft_counts", r"\[tree-draft\] launches=(\d+),(\d+),(\d+),(\d+)"),
        ("probe_counts", r"\[tree-history\] probes=(\d+)"),
        ("packet_counts", r"\[tree-packet\] rounds=(\d+)"),
        ("head_counts", r"\[tree-head\] rounds=(\d+)"),
        ("stage_counts", r"\[tree-stage\] submissions=(\d+)"),
        ("commit_counts", r"\[tree-commit\] rounds=(\d+)"),
        ("history_counts", r"\[tree-history\] deferred=(\d+) resumed=(\d+)"),
    ]:
        values = [list(map(int, m.groups())) for m in re.finditer(rx, log)]
        if values:
            r[name] = [sum(col) for col in zip(*values, strict=True)]
    r["diagnostics"] = sorted(set(re.findall(r"\b([a-z_]+)\(x\d+:", log)))
    return r


def spec_replays(line):
    """Read a single target graph count and reject partial replay or fallback."""
    (count,) = re.findall(
        r"\[seppia:perf\] decode_graph=\S+ spec_graph=ON\(replays=([1-9]\d*)\) ",
        line,
    )
    return int(count)


def collect(tag):
    if not re.fullmatch("fork-[a-z0-9-]+", tag):
        raise ValueError(tag)
    candidates = [RUNTIME / "followup" / (tag + PROFILE)]
    candidates += list((RUNTIME / "prefill/replay/response").glob(tag + "-*" + PROFILE))
    (folder,) = [
        p
        for p in candidates
        if (p / "summary.json").is_file()
        and json.loads((p / "summary.json").read_bytes())["tag"] == tag
    ]
    r = json.loads((folder / "summary.json").read_bytes())
    cmd = json.loads((folder / "settings.json").read_bytes())
    log = (folder / "server.log").read_text(encoding="utf8", errors="replace")
    if "revision" not in r:
        r["revision"] = EARLY[r["exe_sha256"][:10]]
    if r["revision"] in MAIN_BUILDS:
        # A board-wide peak can come from VRAM already in use at process start.
        with (folder / "gpu.csv").open(encoding="utf8") as f:
            samples = [int(row[1]) for row in csv.reader(f) if len(row) == 4]
        assert max(samples) == r["peak_mib"]
        r["board_mib"] = {"first": samples[0], "min": min(samples), "last": samples[-1]}
    ctx = int(cmd[cmd.index("--ctx") + 1])
    assert r.get("ctx", ctx) == ctx
    r["ctx"] = ctx
    r["fixed"] = "--no-kv-grow" in cmd
    r["vram"] = cmd[cmd.index("--vram-budget") + 1]
    assert cmd[cmd.index("--quant") + 1] == "dense=bf16,kv=fp8,draft=int8"
    if tag.startswith("fork-m89-"):
        assert "--embed-host" in cmd and cmd[1] == "serve"
        assert cmd[2].replace("\\", "/").split("/")[-1] == (
            "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
        )
        assert cmd[cmd.index("--drafter") + 1] == "dflash2"
        assert cmd[cmd.index("--draft-tokens") + 1] == "7"
        times = []
        with (folder / "gpu.csv").open(encoding="utf8") as f:
            for sample in csv.reader(f):
                if len(sample) == 4:
                    times.append(datetime.strptime(sample[0], "%Y/%m/%d %H:%M:%S.%f"))
        r["board_samples"] = len(times)
        r["max_sample_gap_ms"] = round(
            1000 * max((b - a).total_seconds() for a, b in itertools.pairwise(times))
        )
    if r.get("drafter") == "hybrid":
        assert cmd[cmd.index("--drafter") + 1] == "hybrid"
        assert "DFlash2 + Suffix drafter" in log and "block=8, ring=2048" in log
        assert ("--draft-tokens" in cmd) == r["limit_suffix"]
    if r["options"].get("SEPPIA_KV_HOST_BUDGET") == "off":
        assert "parking off" in log
        r["host_parking"] = "off"
    if rank := r["options"].get("SEPPIA_QWEN4_TREE_RANK"):
        assert f"qwen4: greedy tree rank={rank}" in log
    if m := re.search(r"qwen4: diagnostic sampled rank=([0-9.,]+)", log):
        r["sampled_rank"] = m[1]
    if m := re.search(r"qwen4: (?:greedy )?tree I/O=(\w+)", log):
        r["tree_io"] = m[1]
    if m := re.search(r"qwen4: wide prefill chunk=(\d+) scratch=(\d+)", log):
        r["prefill_chunk"], r["prefill_scratch_bytes"] = map(int, m.groups())
    if native_chunk(r["revision"], r["options"]):
        assert "clamped prefill_chunk" not in log
        profile = json.loads((folder / "prefill-profile.json").read_bytes())
        assert r["native_prefill_chunk"] == profile["prefill_chunk_tokens"]
    if "frequency-aware expert eviction enabled" in log:
        r["frequency"] = True
    if "fixed eight-row S8TC enabled" in log:
        r["fixed_eight"] = True
    if "fixed eight-row HC enabled" in log:
        r["hc_eight"] = True
    if "four-warp HC reduction enabled" in log:
        r["hc_four_warps"] = True
    if "overlapping down-weight transfers with expert up" in log:
        r["overlap_down"] = True
    if "partitioning cached and incoming expert routes" in log:
        r["split_up"] = True
    if "staging cached expert contributions" in log:
        r["stage_down"] = True
    if "qwen4: packed expert transfers s8tc_16x256" in log:
        r["packed_transfers"] = True
        if r.get("stage_down"):
            assert "staging cached expert contributions (S8TC)" in log
    if "pipelining prefill expert transfers" in log:
        r["prefill_pipeline"] = True
    if "single-stage GDN prefill enabled" in log:
        r["gdn_single_stage"] = True
    if "ordered sparse prefill enabled" in log:
        r["ordered_sparse"] = True
    if "ordered grouped FP8 prefill enabled" in log:
        r["ordered_grouped"] = True
    if r.get("drafter") != "hybrid" or r["limit_suffix"]:
        assert cmd[cmd.index("--draft-tokens") + 1] == "7"
    assert "tree_bypass" not in log and "tree_ple_host" not in log
    assert "spec_graph=ON" in log and "dense=bf16 expert=iq4_xs/q4_k | kv fp8" in log
    if r["test"] == "he":
        tasks = json.loads((folder / "graded.json").read_bytes())
        assert [t["task"] for t in tasks] == list(range(164))
        if r["revision"] in REQUEST_TELEMETRY:
            lines = [s for s in log.splitlines() if "[seppia:perf]" in s]
            assert len(lines) == 1 + len(tasks)
            counts = []
            for line, task in zip(lines[1:], tasks, strict=True):
                assert f" generated={task['tokens']} " in line
                counts.append(spec_replays(line))
            r["rows"][0]["spec_graph_replays"] = sum(counts)
        r["digest"] = digest(tasks)
        r["changes"] = [
            {
                k: t[k]
                for k in (
                    "task",
                    "sha256",
                    "program_sha256",
                    "result",
                    "tokens",
                    "finish",
                )
            }
            for t in tasks
            if t["changed"]
        ]
    r.update(telemetry(log))
    events = re.findall(
        r"qwen4: elastic ctx=(\d+) slots=(\d+) kv=(\d+) mapped=(\d+) limit=(\d+)",
        log,
    )
    if events:
        (r["cache_limit"],) = {int(event[-1]) for event in events}
        r["cache_maps"] = [list(map(int, event[:-1])) for event in events]
    if r["test"] == "he" and "probe_counts" in r:
        # The server's warm-up precedes the 164 measured requests.
        requests = re.split(r"start id=chatcmpl-[a-z0-9]+ prompt=", log)[1:]
        assert len(requests) == 165
        prompts = reference(r["policy"])
        r["probe_tasks"] = []
        for task, group in enumerate(requests[1:]):
            assert group.splitlines()[0] == prompts[task]["prompt"]
            (probes,) = re.findall(r"\[tree-history\] probes=(\d+)", group)
            if int(probes):
                r["probe_tasks"].append([task, int(probes)])
    if r["test"] != "he":
        lines = re.split(r"start id=chatcmpl-[a-z0-9]+ prompt=", log)[1:]
        groups = [
            (index, g)
            for index, g in enumerate(lines)
            if re.search(r"\[seppia:perf\].*?generated=(?:[1-9]\d+)\b", g)
        ]
        assert len(groups) == len(r["rows"]), (tag, len(groups))
        for row, (index, group) in zip(r["rows"], groups, strict=True):
            assert int(group.split()[0]) == row["prompt"]
            perf = re.search(
                r"reused=(\d+) prefilled=(\d+) generated=(\d+) accept=([\d.]+)/rnd",
                group,
            )
            assert (
                int(perf[1]) == row["cached"]
                and int(perf[2]) + int(perf[1]) == row["prompt"]
                and int(perf[3]) == row["tokens"]
            )
            row["accepted_per_round"] = float(perf[4])
            if r["revision"] in REQUEST_TELEMETRY:
                row["spec_graph_replays"] = spec_replays(group)
            if events:
                tail = group[group.index("[seppia:perf]") :]
                remaining = sum(
                    g.count("qwen4: elastic ctx=") for g in lines[index + 1 :]
                )
                row["cache_index"] = (
                    len(events) - remaining - tail.count("qwen4: elastic ctx=") - 1
                )
            if "draft_plan" in r:
                m = re.search(r"\[tree-draft\] launches=(\d+),(\d+),(\d+),(\d+)", group)
                row["draft_calls"] = list(map(int, m.groups()))
            if "probe_counts" in r:
                row["probes"] = int(
                    re.search(r"\[tree-history\] probes=(\d+)", group)[1]
                )
            if r["options"].get("SEPPIA_TREE_MEMORY_STATS") == "1":
                phases = {}
                if row["cached"]:
                    assert index > 0
                    prior = lines[index - 1]
                    assert int(prior.split()[0]) == row["cached"]
                    m = re.search(r"\[tree-memory\] phase=prefill ([^\n]+)", prior)
                    phases["prime"] = {
                        k: float(v) if "." in v else int(v)
                        for k, v in re.findall(r"(\w+)=([\d.]+)", m[1])
                    }
                for phase, values in re.findall(
                    r"\[tree-memory\] phase=(\w+) ([^\n]+)", group
                ):
                    phases[phase] = {
                        k: float(v) if "." in v else int(v)
                        for k, v in re.findall(r"(\w+)=([\d.]+)", values)
                    }
                row["memory"] = phases
            row["graphs"] = [
                list(map(int, x))
                for x in re.findall(
                    r"\[tree-graph\] m=(\d+) snapshots=(\d+) sparse=(\d+) hits=(\d+) captures=(\d+) fallback=(\d+) invalidations=(\d+)",
                    group,
                )
            ]
            if m := re.search(
                r"\[hybrid\] \d+ \d+ \d+ (\d+) \d+ \d+ (\d+) \d+ ([\d.]+) ([\d.]+)",
                group,
            ):
                row.update(
                    wide=int(m[1]),
                    repairs=int(m[2]),
                    wide_ms=float(m[3]),
                    repair_ms=float(m[4]),
                )
            if tag.startswith(("fork-x", "fork-y")) and r["policy"] != "off":
                m = re.search(r"\[direct\] (\d+) (\d+)", group)
                assert int(m[1]) == row["tokens"]
                row["direct"] = int(m[2])
                wide = re.search(r"\[hybrid\] \d+ \d+ \d+ \d+ (\d+) (\d+)", group)
                row["wide_proposed"], row["wide_accepted"] = map(int, wide.groups())
            if r["options"].get("SEPPIA_TREE_GUARD_HISTORY") == "1":
                guard = re.search(
                    r"\[tree-history\] deferred=(\d+) resumed=(\d+)", group
                )
                row["deferred"], row["resumed"] = map(int, guard.groups())
            if r["test"] == "live":
                if row.get("finish") == "tool_calls":
                    marker = f"prompt={row['prompt']} completion={row['tokens']} finish=tool_calls "
                    assert marker in log
                timings = row.pop("timings", None) or {}
                if "spec_rounds" in timings:
                    assert timings["cache_n"] == row["cached"]
                    assert timings["prompt_n"] == row["prompt"] - row["cached"]
                    assert timings["predicted_n"] == row["tokens"]
                    row["rounds"] = timings["spec_rounds"]
                    row["accepted"] = timings["draft_n_accepted"]
    assert "tree_commit_host" not in log and "tree_decision_host" not in log
    return r


def verify(r):
    assert ("sampled_rank" in r) == r["tag"].startswith("fork-rank125-")
    if "sampled_rank" in r:
        assert r["sampled_rank"] == "1.25,0.95,4" and r["revision"] == MERGED_WY
    if r["tag"].startswith(("fork-rank125-", "fork-rank160-")):
        assert r["policy"] == "off" and r["host_parking"] == "off"
        assert not r.get("budget") and not r.get("fixed") and not r.get("drafter")
        assert r["test"] == "he" or (r["test"] == "live" and "sampling" in r)
    for kind in PREFILL_CONTROLS:
        assert (r.get("prefill_control") == kind) == r["tag"].startswith(
            f"fork-{kind}-"
        )
    if "prefill_control" in r:
        assert r["revision"] in PREFILL_CONTROLS[r["prefill_control"]]
        assert r["test"] in ("he", "live") and r["policy"] == "off"
        assert not r.get("budget") and not r["fixed"]
    if "sampling" in r:
        assert r["test"] == "live" and r["repeat"] == 1
        budget = r["sampling"].get("thinking_budget_tokens")
        assert r["sampling"] == thinking_sampling(r["sampling"]["seed"], budget)
        for row in r["rows"]:
            check_generation(row, r["request_tokens"])
        if budget is not None:
            assert budget < r["request_tokens"]
            assert all(0 <= t["reasoning_tokens"] <= budget for t in r["rows"])
        assert not r["tag"].startswith(("fork-r89-", "fork-cd-"))
    if r["tag"].startswith(("fork-s89-", "fork-t89-")):
        assert "sampling" in r
        assert "thinking_budget_tokens" not in r["sampling"]
    if r["tag"].startswith("fork-b89-"):
        assert "thinking_budget_tokens" in r["sampling"]
    assert re.fullmatch("[a-f0-9]{40}", r["revision"])
    assert re.fullmatch("[a-f0-9]{64}", r["exe_sha256"])
    assert r["options"]["SEPPIA_QWEN4_TREE"] == r["policy"]
    assert r.get("branch_order", False) == (
        r["options"].get("SEPPIA_QWEN4_BRANCH_ORDER") == "1"
    )
    assert r.get("host_parking") == r["options"].get("SEPPIA_KV_HOST_BUDGET")
    wide = r["options"].get("SEPPIA_QWEN4_WIDE_PREFILL") == "1"
    reported = logs_chunk(r["revision"], r["options"])
    assert reported == ("prefill_chunk" in r) == ("prefill_scratch_bytes" in r)
    native = native_chunk(r["revision"], r["options"])
    assert native == ("native_prefill_chunk" in r)
    assert (wide or native) == ("SEPPIA_PREFILL_CHUNK" in r["options"])
    if native:
        assert str(r["native_prefill_chunk"]) == r["options"]["SEPPIA_PREFILL_CHUNK"]
        assert r["ctx"] >= r["native_prefill_chunk"] and r["ple_uva"]
    if reported:
        assert r["ple_uva"] and r["prefill_scratch_bytes"] > 0
        assert valid_chunk(r["revision"], r["prefill_chunk"])
        assert str(r["prefill_chunk"]) == r["options"]["SEPPIA_PREFILL_CHUNK"]
    elastic = r["options"].get("SEPPIA_QWEN4_MOE_ELASTIC") == "1"
    assert ("cache_limit" in r) == ("cache_maps" in r) == elastic
    if elastic:
        assert not r["fixed"] and r["revision"] in CODING_BUILDS[10:]
        assert r["budget"] in (14848, 15498) and r["vram"] == f"{r['budget']}mb"
        assert r["peak_mib"] <= 16384
        init = r["cache_maps"][0]
        mean, experts, layers = r["expert_slots"]
        lo, hi = r.get("slot_range", [mean, mean])
        assert init[:2] == [min(16384, r["ctx"]), mean]
        assert init[3] == r["cache_limit"] and (experts, layers) == (256, 40)
        for ctx, slots, kv, mapped in r["cache_maps"]:
            assert init[0] <= ctx <= r["ctx"] and slots <= mean
            assert 64 <= slots + lo - mean <= slots + hi - mean < experts
            assert 0 < kv < mapped <= r["cache_limit"]
            assert mapped - kv >= slots * layers * 1703936
        if r["test"] != "he":
            for row in r["rows"]:
                idx = row["cache_index"]
                assert 0 <= idx < len(r["cache_maps"])
                ctx, slots, *_ = r["cache_maps"][idx]
                assert ctx >= row["prompt"] + row["tokens"] - 1 and slots < mean
    assert r.get("frequency", False) == (
        r["options"].get("SEPPIA_QWEN4_MOE_FREQUENCY") == "1"
    )
    if r.get("frequency"):
        assert (r["fixed"] or elastic) and r["revision"] in CODING_BUILDS[1:]
    assert r.get("tree_io") == r["options"].get("SEPPIA_QWEN4_TREE_IO")
    if "tree_io" in r:
        assert (
            r["tree_io"] in ("direct", "packed") and r["revision"] in CODING_BUILDS[8:]
        )
    bias = r["options"].get("SEPPIA_QWEN4_MOE_BIAS")
    assert bool(bias) == ("slot_range" in r)
    if bias:
        assert (r["fixed"] or elastic) and r["revision"] in CODING_BUILDS[7:]
        mean, experts, layers = r["expert_slots"]
        slots = [mean + int(x) for x in bias.split(",")]
        assert len(slots) == layers and sum(slots) == layers * mean
        assert 64 <= min(slots) <= max(slots) < experts
        assert r["slot_range"] == [min(slots), max(slots)]
    assert r.get("fixed_eight", False) == (
        r["options"].get("SEPPIA_QWEN4_FIXED_EIGHT") == "1"
    )
    if r.get("fixed_eight"):
        assert r["revision"] in CODING_BUILDS[2:]
    assert r.get("hc_eight", False) == (
        r["options"].get("SEPPIA_QWEN4_HC_EIGHT") == "1"
    )
    if r.get("hc_eight"):
        assert r["revision"] in CODING_BUILDS[6:]
    assert r.get("hc_four_warps", False) == (
        r["options"].get("SEPPIA_QWEN4_HC_FOUR_WARPS") == "1"
    )
    if r.get("hc_four_warps"):
        assert r["revision"] in (HC_REDUCTION, PACKED_EXPERTS)
    overlap = r["options"].get("SEPPIA_QWEN4_MOE_OVERLAP")
    assert r.get("overlap_down", False) == (overlap in ("1", "split", "stage"))
    assert r.get("split_up", False) == (overlap in ("split", "stage"))
    assert r.get("stage_down", False) == (overlap == "stage")
    if r.get("stage_down"):
        assert r["revision"] in CODING_BUILDS[9:]
    if r.get("split_up"):
        assert r["revision"] in CODING_BUILDS[5:]
    if r.get("overlap_down"):
        assert (r["fixed"] or elastic) and r["revision"] in CODING_BUILDS[3:]
    assert r.get("prefill_pipeline", False) == (
        r["options"].get("SEPPIA_QWEN4_PREFILL_PIPELINE") == "1"
    )
    if r.get("prefill_pipeline"):
        assert r["revision"] in CODING_BUILDS[13:] and (r["fixed"] or elastic)
        assert "expert_slots" in r
    assert r.get("packed_transfers", False) == (
        r["revision"] == PACKED_EXPERTS
        and (r.get("split_up", False) or r.get("prefill_pipeline", False))
    )
    assert r.get("gdn_single_stage", False) == (
        r["options"].get("SEPPIA_QWEN4_GDN_SINGLE_STAGE") == "1"
    )
    if r.get("gdn_single_stage"):
        assert r["revision"] in CODING_BUILDS[CODING_BUILDS.index(SINGLE_STAGE_GDN) :]
    schedule = r["options"].get("SEPPIA_QWEN4_ORDERED_SPARSE")
    assert schedule in (None, "1", "grouped")
    assert r.get("ordered_sparse", False) == (schedule == "1")
    assert r.get("ordered_grouped", False) == (schedule == "grouped")
    if schedule is not None:
        first = MERGED_NATIVE if schedule == "grouped" else ORDERED_SPARSE
        assert r["revision"] in CODING_BUILDS[CODING_BUILDS.index(first) :]
    if "min_pass" in r:
        assert r["test"] == "he" and r["min_pass"] in (153, 154, 157)
        if r["min_pass"] == 153:
            assert r["revision"] == PACKED_EXPERTS and r["tag"].startswith("fork-m89-")
    if r["tag"].startswith("fork-m89-"):
        assert r["revision"] in (UPSTREAM_MOE, PACKED_EXPERTS)
        assert r["board_samples"] > 10 and r["max_sample_gap_ms"] > 0
        assert r["ple_uva"] and not r.get("drafter") and not r.get("branch_order")
        assert r["ctx"] == (8192 if r["test"] == "he" else 536576)
        assert r["fixed"] == r["tag"].startswith("fork-m89-f-")
        if r["tag"].startswith("fork-m89-r-"):
            assert r["vram"] == "auto" and not r.get("budget")
        else:
            cap = r["tag"].split("-")[2]
            budget = {"e": 14848, "f": 14848, "g": 13312, "a": 15498}[cap]
            assert r["budget"] == budget and r["vram"] == f"{budget}mb"
            assert r["native_prefill_chunk"] == 4096
            assert r["expert_slots"][1:] == [256, 40]
    if r["tag"].startswith(
        ("fork-cd-", "fork-r89-", "fork-s89-", "fork-b89-", "fork-t89-", "fork-m89-")
    ):
        assert r["revision"] in (*CODING_BUILDS, *CODING_REFERENCES)
        assert r["policy"] == "off" and r["host_parking"] == "off"
        if r["test"] == "he" and r["revision"] not in CODING_REFERENCES:
            assert r["min_pass"] in (
                (153, 154) if r["revision"] == PACKED_EXPERTS else (154,)
            )
    if rank := r["options"].get("SEPPIA_QWEN4_TREE_RANK"):
        assert r["revision"] in CODING_BUILDS
        temp, decay, width = rank.split(",")
        assert 0.25 <= float(temp) <= 3 and 0.25 <= float(decay) <= 1.5
        assert 2 <= int(width) <= 7
    if "drafter" in r:
        assert r["drafter"] == "hybrid" and r["policy"] == "off"
        assert type(r["limit_suffix"]) is bool
        assert r.get("copy_mode") == r["options"].get("SEPPIA_DFLASH2_COPY")
        if any(
            r["options"].get("SEPPIA_DFLASH2_Q4_" + k) == "0" for k in ("HEAVY", "HEAD")
        ):
            assert "draft_packing" in r
        if "draft_packing" in r:
            fmt, prefix = r["draft_packing"]
            assert fmt == (
                "int8" if r["options"].get("SEPPIA_DFLASH2_Q4_HEAVY") == "0" else "int4"
            )
            assert (prefix == 0) == (r["options"].get("SEPPIA_DFLASH2_Q4_HEAD") == "0")
    if r["revision"] in MAIN_BUILDS:
        board = r["board_mib"]
        assert all(
            0 <= board["min"] <= board[k] <= r["peak_mib"] for k in ("first", "last")
        )
    small = r["options"].get("SEPPIA_TREE_DRAFT_SMALL") == "1"
    split = r["options"].get("SEPPIA_TREE_DRAFT_SPLIT") == "1"
    compact = r["options"].get("SEPPIA_TREE_DRAFT_Q4") == "1"
    if compact:
        n = (65536 if small else 98304) - 512
        assert r["draft_prefix"] == [n, 512, n * 1152]
    else:
        assert "draft_prefix" not in r
    if small or split or "draft_plan" in r:
        assert r["policy"] == "fulltree"
        first, second = (32768, 65536) if small else (65536, 98304)
        assert r["draft_plan"] == [first, second, 32 if split else 8]
        assert len(r["draft_counts"]) == 4 and sum(r["draft_counts"][:2]) > 0
    assert ("probe_counts" in r) == (
        r["options"].get("SEPPIA_TREE_PROBE_HISTORY") == "1"
    )
    if r["options"].get("SEPPIA_TREE_DECISION", "host") != "host":
        device, total = r["decision_counts"]
        assert 0 < device <= total
    ple = r["options"].get("SEPPIA_TREE_PLE", "host")
    if ple != "host":
        assert 0 < r["ple"]["heads"] <= 16 and r["ple"]["registered"] > 0
        assert "tree_ple_host" not in r["diagnostics"]
        total, checked, hits = r["ple_counts"]
        assert 0 <= hits <= total and total > 0
        assert checked == (total if ple == "shadow" else 0)
    if r["options"].get("SEPPIA_TREE_COMMIT", "host") != "host":
        assert r["commit_counts"][0] == r["decision_counts"][0] > 0
    if r["options"].get("SEPPIA_TREE_PACK_PATHS", "0") == "1":
        assert r["packet_counts"][0] > 0
    if r["options"].get("SEPPIA_TREE_HEAD_ARGMAX") == "1":
        assert r["head_counts"][0] > 0
    if r["options"].get("SEPPIA_TREE_OVERLAP_STAGE") == "1":
        assert r["stage_counts"][0] > 0
        assert "tree_stage_idle" not in r["diagnostics"]
    if r["options"].get("SEPPIA_TREE_GUARD_HISTORY") == "1":
        assert r["policy"] != "off" and len(r["history_counts"]) == 2
        if r["test"] != "he":
            for i, key in enumerate(("deferred", "resumed")):
                assert sum(row[key] for row in r["rows"]) <= r["history_counts"][i]
    else:
        assert "history_counts" not in r
    if r["vram"] != "auto":
        assert r["peak_mib"] <= 16384
    if r["test"] == "he":
        (row,) = r["rows"]
        ref = reference(r["policy"])
        assert len(ref) == 164 and r["ctx"] == 8192
        old = {i for i, t in enumerate(ref) if t["result"] == "pass"}
        assert [t["task"] for t in r["changes"]] == row["changed"]
        for t in r["changes"]:
            ref[t["task"]].update(t)
        now = {i for i, t in enumerate(ref) if t["result"] == "pass"}
        assert sorted(old - now) == row["lost"] and sorted(now - old) == row["gained"]
        assert len(now) == row["passed"] and row["tokens"] == sum(
            int(t["tokens"]) for t in ref
        )
        assert r["digest"] == digest(ref)
        if r["revision"] in REQUEST_TELEMETRY:
            assert len(ref) <= row["spec_graph_replays"] <= row["tokens"]
        if "probe_counts" in r:
            hits = r["probe_tasks"]
            assert hits == sorted(hits) and len(dict(hits)) == len(hits)
            assert all(0 <= task < len(ref) and n > 0 for task, n in hits)
            assert sum(n for _, n in hits) == r["probe_counts"][0]
        if r["tag"].startswith(("fork-migrate-", "fork-final")) or r["tag"] in {
            "fork-stock0",
            "fork-stagehe1",
            "fork-combohe1",
        }:
            assert not r["changes"] and len(now) == (
                154 if r["policy"] == "off" else 157
            )
        return ref
    for row in r["rows"]:
        if r["options"].get("SEPPIA_TREE_MEMORY_STATS") == "1":
            pre, post = (row["memory"][k] for k in ("prefill", "decode"))
            assert pre["ctx"] >= row["prompt"]
            assert post["ctx"] >= row["prompt"] + row["tokens"] - 1
            for k in ("hits", "misses", "payload", "maps", "map_ms"):
                assert post[k] >= pre[k]
            for snapshot in row["memory"].values():
                assert snapshot["payload"] == snapshot["misses"] * 1703936
        if "draft_plan" in r:
            calls = row["draft_calls"]
            assert len(calls) == 4 and sum(calls) > 0 and min(calls) >= 0
            if r["test"] == "replay":
                assert sum(calls) + row["wide"] + row["direct"] == row["rounds"]
        if "probe_counts" in r:
            assert 0 <= row["probes"] <= row["direct"]
        if r["revision"] in REQUEST_TELEMETRY:
            assert 0 < row["spec_graph_replays"] <= row["rounds"]
            if r["test"] == "replay":
                assert row["spec_graph_replays"] + row["lookup_rounds"] == row["rounds"]
            elif not r.get("drafter") and not r.get("sampling", {}).get(
                "thinking_budget_tokens"
            ):
                assert row["spec_graph_replays"] == row["rounds"]
        if r["test"] == "replay":
            assert row["source"] == r.get("tape", "path")
            if r.get("drafter") == "hybrid":
                assert row["lookup_rounds"] + row["branched_rounds"] <= row["rounds"]
                if r["limit_suffix"]:
                    assert row["lookup_rounds"] == 0
            cached, ids, text = TAPES[row["source"]]
            assert (row["ids_sha256"], row["text_sha256"]) == (ids, text)
            assert (row["cached"], row["prompt"], row["tokens"]) == (
                cached,
                cached + 8205,
                4096,
            )
            assert 0 < row["rounds"] <= row["verified_rows"]
            assert math.isclose(row["advance"], 4095 / row["rounds"], abs_tol=0.000005)
            if r["revision"] in MAIN_BUILDS and r["tag"].startswith(
                ("fork-z", "fork-cd-", "fork-r89-", "fork-m89-")
            ):
                # The tree verifier counts accepted drafts before truncating the
                # last eight-row block at the output limit. The tape counts IDs.
                extra = (1 + row["accepted_per_round"]) * row["rounds"] - 4095
                rounding = 0.005 * row["rounds"]
                assert -rounding <= extra <= 7 + rounding
            if r["tag"].startswith(("fork-x", "fork-y")):
                # Server telemetry prints accepted draft tokens to two decimals.
                assert math.isclose(
                    row["accepted_per_round"], 4095 / row["rounds"] - 1, abs_tol=0.005
                )
                if r["policy"] == "fulltree":
                    assert row["wide"] == row["lookup_rounds"]
                    assert 0 <= row["wide_accepted"] <= row["wide_proposed"]
                    assert row["wide"] + row["direct"] <= row["rounds"]
            assert math.isclose(
                row["tps"],
                4095000 / (row["ms_per_round"] * row["rounds"]),
                abs_tol=0.002,
            )
        else:
            k = row["depth"]
            assert row["prompt"] == k * 1024 + (8227 if k else 8214)
            assert row["cached"] == (k * 1024 + 22 if k else 0)
            assert math.isclose(
                row["tps"], (row["tokens"] - 1) / (row["elapsed"] - row["ttft"])
            )
            assert row["prompt"] + row["tokens"] <= r["ctx"]
            assert re.fullmatch("[a-f0-9]{64}", row["sha256"])
            if "accepted" in row:
                assert 0 < row["rounds"] < row["tokens"]
                assert math.isclose(
                    row["accepted"] / row["rounds"],
                    row["accepted_per_round"],
                    abs_tol=0.005,
                )
        assert all(x[5] == 0 for x in row["graphs"])


def verify_manifest(rows):
    """Check the shared task set and cached verdicts across every engine build."""
    assert rows and len({r["tag"] for r in rows}) == len(rows)
    prompts, extracted, verdicts = {}, {}, {}
    for r in rows:
        try:
            suite = verify(r)
            if r["test"] != "he":
                continue
            for i, row in enumerate(suite):
                assert i == int(row["task"])
                prompt = row["prompt_sha256"]
                answer, program = row["sha256"], row["program_sha256"]
                assert all(
                    re.fullmatch("[0-9a-f]{64}", value)
                    for value in (prompt, answer, program)
                )
                assert row["result"] in {
                    "pass",
                    "assertion",
                    "syntax",
                    "exception",
                    "timeout",
                }
                assert prompts.setdefault(i, prompt) == prompt
                assert extracted.setdefault((i, answer), program) == program
                result = (i, row["result"])
                assert verdicts.setdefault(program, result) == result
        except Exception as e:
            raise ValueError(r["tag"]) from e
    return len(verdicts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect",
        nargs="*",
        metavar="TAG",
        help="Update the public file from completed local tags, or re-export its existing tags",
    )
    args = parser.parse_args()
    rows = json.loads(OUTPUT.read_bytes()) if OUTPUT.is_file() else []
    if args.collect is not None:
        existing = {r["tag"]: r for r in rows}
        for tag in args.collect or list(existing):
            existing[tag] = collect(tag)
        rows = [existing[tag] for tag in sorted(existing)]
    programs = verify_manifest(rows)
    if args.collect is not None:
        OUTPUT.write_text(
            json.dumps(rows, indent=2, sort_keys=True) + "\n",
            encoding="utf8",
            newline="\n",
        )
    print(
        "Verified",
        len(rows),
        "runs and",
        sum(r["test"] == "he" for r in rows),
        "HumanEval suites covering",
        programs,
        "distinct programs.",
    )


if __name__ == "__main__":
    main()
