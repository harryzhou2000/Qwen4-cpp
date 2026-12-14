"""Check the matched hybrid comparison and render the published table from run hashes."""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

from fork_draft_profile import kernel_resources, write
from fork_results import (
    DOC,
    HYBRID_BACKOFF,
    HYBRID_BRANCH,
    HYBRID_ORDER,
    OUTPUT,
    UPSTREAM_SHORTLIST,
    reference,
    verify,
)

GUARD = "10a641989de8749d2bea1cf07d1dfa6ad72a118c"
SVG = DOC / "fork-hybrid.svg"
RESOURCES = DOC / "fork-hybrid-resources.csv"
ENGINES = ("Main", "Hybrid", "FullTree")
SUITES = {
    "Resident": ("yuher", "zhhe", "ycherparity"),
    "16 GiB": ("zuhec", "zhhec", "zchec"),
}
LOOPS = (
    ("Live 32K", "l", 0),
    ("Live 64K", "l", 1),
    ("Fixed 32K", "p", 0),
    ("Fixed 64K · main", "m", 0),
    ("Fixed 64K · guard", "g", 0),
)
EXTRAS = {"ycmr": "ycmrrev", "ycmc": "ycmcrev", "ycgc": "ycgc-rev-retry"}
# Pin the study independently of later additions to the shared run manifest.
# Keep the paired interventions in their measured order when repeating all tags.
STUDY = (
    ("yuher", "zhhe", "ycherparity", "zuhec", "zhhec", "zchec", "znhe", "zfhe")
    + ("yulr", "zhlr", "yclr", "yulc", "zhlc", "yclc")
    + ("yupr", "zhpr", "ycpr", "yupc", "zhpc", "ycpc-retry3")
    + ("yumr", "zhmr", "ycmr", "ycmrrev", "yumc", "zhmc", "ycmc", "ycmcrev")
    + ("yugr", "zhgr", "ycgr", "yugc", "zhgc", "ycgc", "ycgc-rev-retry")
    + ("zohe", "zwhe", "zbhe", "zqhe", "zihe", "zjhe")
    + ("zopr", "zwpr", "zbpr", "zbmr", "zwmr", "zomr")
    + ("ztohe", "zthe", "ztbhe", "ztjhe", "ztjbhe")
    + ("zomr2", "zbmr2", "zbgr", "zogr")
    + ("zrohe", "zrahe", "zramr", "zromr", "zrogr", "zragr", "zrapr", "zropr")
    + ("zrolr", "zralr", "zralr2", "zrolr2")
)


def audit(build, ptxas):
    (obj,) = (build / "CMakeFiles").rglob("moe/down.cu.obj")
    rows = []
    for _, _, name, fields, asm in kernel_resources(
        obj, ptxas, {"moe_down_q4k_bf16_mma_kernel": 6}
    ):
        match = re.search(
            r"Li2048ELi512ELi256ELb([01])E.*EvictE([01])ELb([01])EEE", name
        )
        assert match, name
        conv, evict, ordered = map(int, match.groups())
        rows.append(
            {
                "tree_conv": conv,
                "evict": evict,
                "branch_order": ordered,
                "registers": fields["REG"],
                "shared": fields["SHARED"],
                "stack": fields["STACK"],
                "local": fields["LOCAL"],
                "local_ops": len(re.findall(r"\b(?:LDL|STL)\b", asm)),
                "bf16_hmma": len(re.findall(r"HMMA\.\S*BF16", asm)),
            }
        )
    write(RESOURCES, rows)


def check_resources():
    with RESOURCES.open(encoding="ascii") as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    assert len(rows) == 6
    assert {(r["tree_conv"], r["evict"], r["branch_order"]) for r in rows} == {
        (conv, evict, order)
        for conv, order in ((0, 0), (1, 0), (0, 1))
        for evict in (0, 1)
    }
    for row in rows:
        assert row["stack"] == row["local"] == row["local_ops"] == 0
        assert row["bf16_hmma"] > 0 and row["registers"] > 0


def responses(run):
    rows = reference(run["policy"])
    for change in run["changes"]:
        rows[change["task"]].update(change)
    return rows


def tasks(run):
    return {int(row["task"]) for row in responses(run) if row["result"] == "pass"}


def baseline(run, engine, capped):
    assert run["revision"] == (GUARD if engine == "FullTree" else UPSTREAM_SHORTLIST)
    options = {"SEPPIA_QWEN4_TREE": "off"}
    if engine == "FullTree":
        options.update(SEPPIA_QWEN4_TREE="fulltree", SEPPIA_TREE_GUARD_HISTORY="1")
        if capped:
            for key in ("FP8", "GDN", "HC"):
                options["SEPPIA_TREE_PACK_" + key] = "0"
    assert run["options"] == options
    assert (run.get("drafter") == "hybrid") == (engine == "Hybrid")
    assert not run.get("limit_suffix")
    if engine != "FullTree":
        assert run["ple_uva"] and run["codebooks"] == ["host", 123.1]
    assert not run.get("record") and not run.get("trace")
    budget(run, capped)


def budget(run, capped):
    he = run["test"] == "he"
    assert run["ctx"] == (8192 if he else 536576)
    assert run["fixed"] == capped
    assert run["vram"] == ("14848mb" if capped else "auto")
    if capped:
        assert run["expert_slots"] == [172 if he else 90, 256, 40]
    else:
        assert "expert_slots" not in run


def django(runs, engine, tag, kind, idx, capped):
    resident = runs[tag[:-1] + "r"]["rows"][idx]
    if tag == "ycpc":
        tag += "-retry3"
    samples = [runs[tag]]
    if tag in EXTRAS:
        samples.append(runs[EXTRAS[tag]])
    ttft, rate = [], []
    for sample in samples:
        baseline(sample, engine, capped)
        row = sample["rows"][idx]
        assert row["tokens"] == 4096 and row["prompt"] == row["cached"] + 8205
        if kind == "l":
            assert sample["test"] == "live" and row["depth"] == (32, 64)[idx]
            assert row["prime_cached"] == 0 and row["rchunks"] > 0 and not row["chunks"]
            assert row["finish"] == "length" and row["longest_nonoverlap"] < 1024
            assert row["sha256"] == resident["sha256"]
            ttft.append(row["ttft"] * 1000)
        else:
            assert sample["test"] == "replay"
            assert row["source"] == {"p": "path", "m": "main64", "g": "guard64"}[kind]
            for k in ("rounds", "verified_rows", "ids_sha256", "text_sha256"):
                assert row[k] == samples[0]["rows"][0][k]
            if engine in ("Main", "Hybrid"):
                assert (row["lookup_rounds"] > 0) == (engine == "Hybrid")
            for k in ("rounds", "verified_rows", "lookup_rounds"):
                assert row[k] == resident[k]
            ttft.append(row["ttft_ms"])
        rate.append(row["tps"])
    return statistics.mean(ttft), statistics.mean(rate)


def matrix(runs):
    for tag, run in runs.items():
        if run["revision"] == UPSTREAM_SHORTLIST:
            source = "yupr" if run["test"] == "replay" else "yuher"
            assert run["exe_sha256"] == runs[source]["exe_sha256"], tag
        if run["revision"] == GUARD:
            source = "ycpr" if run["test"] == "replay" else "ycherparity"
            assert run["exe_sha256"] == runs[source]["exe_sha256"], tag
    tables = {}
    for budget_name, suites in SUITES.items():
        capped = budget_name == "16 GiB"
        columns = []
        for engine, suite, prefix in zip(
            ENGINES, suites, ("yu", "zh", "yc"), strict=True
        ):
            run = runs[suite]
            baseline(run, engine, capped)
            assert run["test"] == "he"
            assert run["digest"] == runs[SUITES["Resident"][len(columns)]]["digest"]
            (row,) = run["rows"]
            col = [(row["passed"], row["tps"])]
            print(
                budget_name,
                engine,
                row["passed"],
                round(row["median_ttft_ms"], 1),
                round(row["tps"], 1),
            )
            for _, kind, index in LOOPS:
                tag = prefix + kind + ("c" if capped else "r")
                col.append(django(runs, engine, tag, kind, index, capped))
            columns.append(col)
        table = list(zip(*columns, strict=True))
        tables[budget_name] = table
        for (label, _, _), values in zip(LOOPS, table[1:], strict=True):
            print(
                "|",
                budget_name,
                "|",
                label,
                "|",
                *[f"{t:,.0f} / {v:.2f} |" for t, v in values],
            )
    main, hybrid, guard = (tasks(runs[k]) for k in SUITES["Resident"])
    assert hybrid - main == {130} and main - hybrid == {108}
    assert guard - hybrid == {12, 83, 108, 118} and hybrid - guard == {132}
    for tag in ("znhe", "zfhe"):
        assert runs[tag]["revision"] == UPSTREAM_SHORTLIST
        assert runs[tag]["drafter"] == "hybrid" and runs[tag]["test"] == "he"
        budget(runs[tag], False)
    assert runs["znhe"]["limit_suffix"] and runs["znhe"]["rows"][0]["passed"] == 151
    assert runs["zfhe"]["options"]["SEPPIA_PRUNED_UNEMBED"] == "0"
    assert runs["zfhe"]["digest"] == runs["zhhe"]["digest"]
    return tables


def experiments(runs):
    control = runs["zhhe"]
    tree_off = {"SEPPIA_QWEN4_TREE": "off"}
    fit = {"SEPPIA_DFLASH2_COPY": "fit"}
    guarded = {"SEPPIA_DFLASH2_COPY": "guard"}
    head = {"SEPPIA_DFLASH2_Q4_HEAD": "0"}
    heavy = {"SEPPIA_DFLASH2_Q4_HEAVY": "0"}
    order = {"SEPPIA_QWEN4_BRANCH_ORDER": "1"}
    backoff = {"SEPPIA_DFLASH2_COPY": "backoff"}
    controls = {HYBRID_BRANCH: "zohe", HYBRID_ORDER: "ztohe", HYBRID_BACKOFF: "zrohe"}
    suites = (
        ("zohe", HYBRID_BRANCH, {}),
        ("zwhe", HYBRID_BRANCH, fit),
        ("zbhe", HYBRID_BRANCH, guarded),
        ("zqhe", HYBRID_BRANCH, head),
        ("zihe", HYBRID_BRANCH, heavy),
        ("zjhe", HYBRID_BRANCH, head | heavy),
        ("ztohe", HYBRID_ORDER, {}),
        ("zthe", HYBRID_ORDER, order),
        ("ztbhe", HYBRID_ORDER, order | guarded),
        ("ztjhe", HYBRID_ORDER, order | head | heavy),
        ("ztjbhe", HYBRID_ORDER, order | head | heavy | guarded),
        ("zrohe", HYBRID_BACKOFF, {}),
        ("zrahe", HYBRID_BACKOFF, backoff),
    )
    for name, commit, options in suites:
        run = runs[name]
        assert run["revision"] == commit and run["test"] == "he"
        assert run["options"] == tree_off | options
        assert run["exe_sha256"] == runs[controls[commit]]["exe_sha256"]
        budget(run, False)
        if not options:
            assert run["digest"] == control["digest"]
        diff = sum(
            a["sha256"] != b["sha256"]
            for a, b in zip(responses(control), responses(run), strict=True)
        )
        row = run["rows"][0]
        print(
            name,
            row["passed"],
            f"{row['median_ttft_ms']:.1f} ms",
            f"{row['tps']:.1f} tok/s",
            diff,
            "changed",
            sorted(tasks(run) - tasks(control)),
            "gained",
            sorted(tasks(control) - tasks(run)),
            "lost",
        )
    assert runs["zwhe"]["digest"] == runs["zbhe"]["digest"]
    assert runs["zrahe"]["digest"] == control["digest"]
    for kind in ("p", "m", "g"):
        ref = runs["zh" + kind + "r"]["rows"][0]
        policies = {"o": {}, "b": guarded, "ro": {}, "ra": backoff}
        if kind != "g":
            policies["w"] = fit
        for suffix, options in policies.items():
            tag = "z" + suffix + kind + "r"
            samples = [runs[tag]]
            if kind == "m" and suffix in ("o", "b"):
                samples.append(runs[tag + "2"])
            last = suffix.startswith("r")
            revision = HYBRID_BACKOFF if last else HYBRID_BRANCH
            binary = runs["zropr" if last else "zopr"]["exe_sha256"]
            rows = []
            for run in samples:
                assert run["revision"] == revision and run["test"] == "replay"
                assert run["options"] == tree_off | options
                assert run["exe_sha256"] == binary
                budget(run, False)
                (row,) = run["rows"]
                assert row["source"] == ref["source"]
                rows.append(row)
                for field in (
                    "rounds",
                    "verified_rows",
                    "branched_rounds",
                    "lookup_rounds",
                ):
                    assert row[field] == (rows[0] if options else ref)[field]
            ms = statistics.mean(row["ttft_ms"] for row in rows)
            rate = statistics.mean(row["tps"] for row in rows)
            print(
                tag,
                f"{ms:,.0f} / {rate:.2f}",
                rows[0]["rounds"],
                "rounds",
                rows[0]["verified_rows"],
                "rows",
                rows[0]["lookup_rounds"],
                "wide",
            )


def live_backoff(runs):
    for label in ("zrolr", "zralr"):
        pair = [runs[label], runs[label + "2"]]
        options = {"SEPPIA_KV_HOST_BUDGET": "off", "SEPPIA_QWEN4_TREE": "off"}
        if label == "zralr":
            options["SEPPIA_DFLASH2_COPY"] = "backoff"
        for sample in pair:
            assert sample["options"] == options
            assert sample["test"] == "live" and not sample["trace"]
            assert sample["revision"] == HYBRID_BACKOFF
            assert sample["exe_sha256"] == runs["zrohe"]["exe_sha256"]
            assert sample["depths"] == [32, 64] and sample["repeat"] == 1
            budget(sample, False)
        for idx, rows in enumerate(zip(*(run["rows"] for run in pair), strict=True)):
            for field in (
                "sha256",
                "rounds",
                "longest_nonoverlap",
                "duplicate_windows",
            ):
                assert rows[0][field] == rows[1][field]
            if label == "zralr" and idx == 1:
                assert rows[0]["longest_nonoverlap"] == 2254
                assert rows[0]["duplicate_windows"] == 3699
                assert all(row["duplicates_in_input"] == 0 for row in rows)
            for row in rows:
                assert row["tokens"] == 4096 and row["depth"] == (32, 64)[idx]
                assert (
                    row["prime_cached"] == 0 and row["prompt"] == row["cached"] + 8205
                )
                assert (
                    row["finish"] == "length" and row["rchunks"] and not row["chunks"]
                )
                if label == "zrolr":
                    assert row["sha256"] == runs["zhlr"]["rows"][idx]["sha256"]
            print(
                label,
                rows[0]["depth"],
                "K",
                f"{1000 * statistics.mean(r['ttft'] for r in rows):.0f} ms",
                f"{statistics.mean(r['tps'] for r in rows):.2f} tok/s",
                [r["rounds"] for r in rows],
                "rounds",
                [r["longest_nonoverlap"] for r in rows],
                "repeat lengths",
                "same stream",
                rows[0]["sha256"] == rows[1]["sha256"],
            )


def chart(tables):
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 914 407" width="914" height="407" role="img" aria-labelledby="t d">',
        '<title id="t">Seppia on Qwen4 IQ4, RTX 4080</title>',
        '<desc id="d">Decode tokens per second. Green marks each row’s fastest observation per memory budget. HumanEval passes are shown separately.</desc>',
        '<rect width="914" height="407" rx="12" fill="#102438"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" fill="#edf5ff" font-size="16">',
        '<text x="25" y="36" font-size="23" font-weight="bold">Qwen4 IQ4 · RTX 4080</text>',
        '<text x="885" y="34" text-anchor="end" fill="#a4c7dd">Decode tok/s · highest in each group in green</text>',
        '<path d="M20 110H894M20 183H894M20 256H894M557 57V364" stroke="#476076"/>',
    ]
    labels = ["HumanEval / 164", "HumanEval tok/s"] + [row[0] for row in LOOPS]
    for j, label in enumerate(labels):
        items.append(f'<text x="25" y="{135 + 36 * j}">{label}</text>')
    items.append('<g text-anchor="middle">')
    for i, (budget_name, data) in enumerate(tables.items()):
        mid = 384 + 344 * i
        title = "32 GiB resident" if not i else "16 GiB ceiling"
        items.append(
            f'<text x="{mid}" y="70" fill="#9bd9ff" font-weight="bold">{title}</text>'
        )
        for col, engine in enumerate(ENGINES):
            x = mid + (col - 1) * 108
            style = ' fill="#a4c7dd"'
            items.append(f'<text x="{x}" y="98"{style}>{engine}</text>')
        for j, row in enumerate([data[0], *data]):
            vals = [cell[0 if j == 0 else 1] for cell in row]
            for col, v in enumerate(vals):
                x = mid + (col - 1) * 108
                style = ' fill="#67e7b6" font-weight="bold"' if v == max(vals) else ""
                label = str(v) if not j else f"{v:.1f}"
                items.append(f'<text x="{x}" y="{135 + 36 * j}"{style}>{label}</text>')
    items.append(
        '</g><text x="25" y="388" font-size="14" fill="#a4c7dd">FullTree uses the guard. Django adds 8,205 tokens. Fixed rows match output IDs. Each budget uses the same 4080.</text></g></svg>'
    )
    return "\n".join(items) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--render", action="store_true")
    mode.add_argument("--audit", type=Path, nargs=2, metavar=("BUILD", "PTXAS_LOG"))
    mode.add_argument(
        "--tags", action="store_true", help="Print run tags for repeat_fork.py"
    )
    args = p.parse_args()
    data = json.loads(OUTPUT.read_bytes())
    archive = {r["tag"]: r for r in data}
    assert len(archive) == len(data)
    runs = {name: archive["fork-" + name] for name in STUDY}
    assert len(runs) == len(STUDY)
    assert [
        sum(r["test"] == k for r in runs.values()) for k in ("he", "live", "replay")
    ] == [
        21,
        10,
        37,
    ]
    for run in runs.values():
        verify(run)
        assert not run.get("record") and not run.get("trace")
        if run["revision"] in (HYBRID_BRANCH, HYBRID_ORDER, HYBRID_BACKOFF):
            assert run["drafter"] == "hybrid" and not run["limit_suffix"]
            budget(run, bool(run.get("budget")))
    if args.tags:
        for run in runs.values():
            print(run["tag"])
        return
    if args.audit:
        audit(*args.audit)
    check_resources()
    svg = chart(matrix(runs)).encode()
    experiments(runs)
    live_backoff(runs)
    assert len(svg) < 5000
    if args.render:
        SVG.write_bytes(svg)
    assert SVG.read_bytes() == svg
    print("Verified hybrid comparison and", len(svg), "SVG bytes")


if __name__ == "__main__":
    main()
