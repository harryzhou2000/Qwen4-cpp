"""Validate the 4080 draft experiments, compare matched work and render the chart."""

import argparse
import csv
import json
import math
import re
from statistics import mean

from fork_draft_profile import verify as verify_traces
from fork_results import DOC, OUTPUT, RUNTIME, UPSTREAM_SHORTLIST, verify

FIRST = "967e79250434381d6d225aa68ea63bf10514659a"
SCREEN = "cb2240cb600bac5fdacd418bc7d7efff29be2cb1"
FINAL = "10a641989de8749d2bea1cf07d1dfa6ad72a118c"
SVG = DOC / "fork-shortlist.svg"
STARTUPS = DOC / "fork-draft-startups.csv"
LABELS = {"u": "Upstream", "c": "Guarded", "h": "Probe"}
MODES = {"s": "DRAFT_SMALL", "a": "DRAFT_SPLIT", "p": "PROBE_HISTORY", "q": "DRAFT_Q4"}


def export_startups():
    rows = []
    for root in (RUNTIME / "followup", RUNTIME / "prefill/replay/response"):
        for log in root.glob("fork-y*/server.log"):
            if (log.parent / "summary.json").exists():
                continue
            text = log.read_text(encoding="utf8", errors="replace")
            match = re.search(
                r"insufficient pinned host RAM for MoE offload \(layer (\d+), .*?\): "
                r"requested ([\d.]+) MiB exceeds available host RAM ([\d.]+) MiB "
                r"\(headroom ([\d.]+) MiB\)",
                text,
            )
            if not match:
                continue
            meta = json.loads((log.parent / "fork.json").read_bytes())
            assert meta["fixed"] and meta["budget"] == 14848
            rows.append((meta["tag"], meta["revision"], meta["test"], *match.groups()))
    assert rows
    with STARTUPS.open("w", encoding="ascii", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "tag",
                "revision",
                "test",
                "layer",
                "requested_mib",
                "available_mib",
                "headroom_mib",
            )
        )
        writer.writerows(sorted(rows))


def check_startups(runs):
    with STARTUPS.open(encoding="ascii") as f:
        rows = list(csv.DictReader(f))
    tags = {r["tag"] for r in rows}
    assert len(tags) == len(rows) and tags.isdisjoint(r["tag"] for r in runs.values())
    for row in rows:
        assert re.fullmatch(r"fork-y[a-z0-9-]+", row["tag"])
        assert row["revision"] in (FIRST, FINAL)
        assert row["test"] in ("he", "live", "replay")
        assert 0 <= int(row["layer"]) < 40 and float(row["headroom_mib"]) == 512
        assert 0 <= float(row["available_mib"]) < float(row["requested_mib"]) + 512
    print(f"Verified {len(rows)} excluded host pinning failures.")


def single(run):
    (row,) = run["rows"]
    return row


def check(run):
    verify(run)
    capped = run["vram"] != "auto"
    assert run["fixed"] == capped
    assert (run.get("budget") or None) == (14848 if capped else None)
    assert run["ctx"] == (8192 if run["test"] == "he" else 536576)
    if capped:
        assert run["peak_mib"] <= 16384 and run["vram"] == "14848mb"
        assert run["expert_slots"] == [172 if run["test"] == "he" else 90, 256, 40]
    else:
        assert "expert_slots" not in run
    if run["revision"] == UPSTREAM_SHORTLIST:
        assert run["policy"] == "off" and run["codebooks"] == ["host", 123.1]
    else:
        assert run["revision"] in (FIRST, SCREEN, FINAL)
    if run["policy"] == "fulltree":
        for pack in ("FP8", "HC", "GDN"):
            assert run["options"].get("SEPPIA_TREE_PACK_" + pack, "1") == str(
                int(not capped)
            )
    if run["test"] == "live" and not run["trace"]:
        assert [r["depth"] for r in run["rows"]] == [32, 64]
        for row in run["rows"]:
            assert (
                row["prime_cached"] == 0 and row["cached"] == row["depth"] * 1024 + 22
            )
            assert row["prompt"] == row["cached"] + 8205
            assert row["tokens"] == 4096 and row["finish"] == "length"
            assert row["rchunks"] > 0 and row["chunks"] == 0 and row["visible"] is None
            assert 0 <= row["longest_nonoverlap"] <= row["chars"] // 2


def switches(run):
    return {
        k.removeprefix("SEPPIA_TREE_")
        for k, v in run["options"].items()
        if k.startswith("SEPPIA_TREE_") and v == "1"
    }


def cost(a, b):
    """Symmetric split of b minus a on an identical continuation, in milliseconds."""
    assert a["ids_sha256"] == b["ids_sha256"] and a["text_sha256"] == b["text_sha256"]
    na, nb = a["rounds"], b["rounds"]
    ta, tb = a["ms_per_round"], b["ms_per_round"]
    counts = (nb - na) * (tb + ta) / 2
    times = (tb - ta) * (na + nb) / 2
    assert math.isclose(times + counts, tb * nb - ta * na, abs_tol=1e-8)
    return counts, times


def screen(runs):
    for short, ref in (
        ("utracer", "ulr"),
        ("btracer", "bherparity"),
        ("qtracer", "qlr"),
    ):
        trace = runs[short]
        assert (
            trace["trace"]
            and trace["request_tokens"] == 512
            and trace["depths"] == [64]
        )
        assert trace["exe_sha256"] == runs[ref]["exe_sha256"]
        assert trace["options"] == runs[ref]["options"]
    print("Fixed output | rounds | ms/round | tok/s | count effect | time effect (ms)")
    for ref, ids in [
        ("bmr", ["qmr"]),
        ("bgr", ["qgr"]),
        ("bmc", ["qmc"]),
        ("bpr", ["qpr"]),
        ("bpc", ["qpc"]),
        ("zmr", ["smr", "amr", "pmr", "samr", "sapmr"]),
    ]:
        base = runs[ref]
        assert switches(base) == {"GUARD_HISTORY"}
        for name in [ref, *ids]:
            test = runs[name]
            assert test["exe_sha256"] == base["exe_sha256"]
            assert test["test"] == "replay" and not test.get("record")
            assert test["fixed"] == base["fixed"] == (ref[-1] == "c")
            assert (
                single(test)["source"]
                == {"m": "main64", "g": "guard64", "p": "path"}[ref[-2]]
            )
            assert test["revision"] == (SCREEN if ref == "zmr" else FIRST)
            mode = name[:-2] if name != ref else ""
            assert switches(test) == {"GUARD_HISTORY", *(MODES[k] for k in mode)}
            row = single(test)
            a, b = cost(single(base), row)
            print(
                f"{name:9s} {row['rounds']:4d} {row['ms_per_round']:8.4f} {row['tps']:8.2f} {a:+8.1f} {b:+8.1f}"
            )
    for name in ("qher", "qhec3", "qlr", "qlc", "qpr", "qpc"):
        run = runs[name]
        control = runs["qmr" if run["test"] == "replay" else "bherparity"]
        assert run["revision"] == FIRST and run["exe_sha256"] == control["exe_sha256"]
        assert switches(run) == {"GUARD_HISTORY", "DRAFT_Q4"}
        assert run["fixed"] == ("c" in name)
        if name.startswith("qp"):
            assert single(run)["source"] == "path"
        if name.startswith("ql"):
            for row in run["rows"]:
                print(
                    name,
                    row["depth"],
                    round(row["ttft"] * 1000),
                    round(row["tps"], 2),
                    "tok/s, longest repeat",
                    row["longest_nonoverlap"],
                )
    for name, ref, control in (("hqmr", "qmr", "cmr"), ("hqher", "qher", "cherparity")):
        run = runs[name]
        assert run["revision"] == FINAL
        assert run["exe_sha256"] == runs[control]["exe_sha256"]
        assert run["options"] == runs[ref]["options"]
        assert run["draft_plan"] == [65536, 98304, 8]
        if run["test"] == "he":
            assert run["digest"] == runs[ref]["digest"]
        else:
            a, b = single(runs[ref]), single(run)
            for k in (
                "rounds",
                "verified_rows",
                "wide",
                "wide_accepted",
                "direct",
                "ids_sha256",
                "text_sha256",
            ):
                assert a[k] == b[k]
            assert b["draft_calls"] == [983, 0, 0, 0]
    assert runs["qher"]["digest"] == runs["qhec3"]["digest"]
    assert single(runs["qher"])["passed"] == 157
    assert not single(runs["qher"])["lost"] and not single(runs["qher"])["gained"]
    assert len(runs["qher"]["changes"]) == 20
    for a, b in zip(runs["qlr"]["rows"], runs["qlc"]["rows"], strict=True):
        for key in (
            "sha256",
            "longest_nonoverlap",
            "duplicate_windows",
            "wide",
            "wide_accepted",
            "wide_proposed",
        ):
            assert a[key] == b[key]
    q4 = runs["qlr"]["rows"][1]
    assert (
        q4["longest_nonoverlap"],
        q4["duplicate_windows"],
        q4["duplicates_in_input"],
    ) == (5139, 7726, 0)
    assert single(runs["uher"])["passed"] == 154
    for name in ("oherparity", "bherparity"):
        assert not runs[name]["changes"]


def gate(runs):
    assert runs["hher"]["digest"] == runs["hhec"]["digest"]
    assert single(runs["hher"])["changed"] == [126]
    assert runs["offherparity"]["policy"] == "off"
    assert runs["defherparity"]["policy"] == "fulltree"
    assert not switches(runs["defherparity"])
    assert switches(runs["cherparity"]) == {"GUARD_HISTORY"}
    for name in ("offherparity", "defherparity", "cherparity", "hher", "hhec"):
        run = runs[name]
        result = single(run)
        assert (
            run["revision"] == FINAL and run["exe_sha256"] == runs["hlr"]["exe_sha256"]
        )
        assert result["passed"] == (154 if name.startswith("off") else 157)
        if name.endswith("parity"):
            assert not run["changes"]
        else:
            assert switches(run) == {"GUARD_HISTORY", "PROBE_HISTORY"}
            assert run["probe_tasks"] == [[19, 2], [126, 1]]
            assert not result["lost"] and not result["gained"]
        print(name, result["passed"], "passed,", len(run["changes"]), "changed")
    for name, score, lost, gained in (
        ("sher", 157, [], []),
        ("aher", 155, [130, 147], []),
        ("saher", 155, [130, 134, 147], [132]),
    ):
        assert runs[name]["revision"] == SCREEN
        result = single(runs[name])
        assert (result["passed"], result["lost"], result["gained"]) == (
            score,
            lost,
            gained,
        )
        assert runs[name]["exe_sha256"] == runs["saher"]["exe_sha256"]
        assert switches(runs[name]) == {"GUARD_HISTORY", *(MODES[k] for k in name[:-3])}
        print(
            name,
            single(runs[name])["passed"],
            "passed,",
            len(runs[name]["changes"]),
            "changed",
        )


def pair(runs, tag):
    reverse_tag = tag + ("-rev" if tag.endswith("gc") else "rev")
    original, reverse = runs[tag], runs[reverse_tag]
    for key in ("revision", "exe_sha256", "options", "vram", "fixed", "ctx", "test"):
        assert original[key] == reverse[key]
    a, b = single(original), single(reverse)
    for key in (
        "ids_sha256",
        "text_sha256",
        "rounds",
        "verified_rows",
        "wide",
        "wide_accepted",
        "direct",
    ):
        assert a[key] == b[key]
    print(f"{tag} {a['tps']:.3f} and {b['tps']:.3f}")
    return dict(
        a,
        tps=mean((a["tps"], b["tps"])),
        ms_per_round=mean((a["ms_per_round"], b["ms_per_round"])),
    )


def matrix(runs):
    data = {}
    for budget in ("r", "c"):
        for m in LABELS:
            live = runs[m + "l" + budget]
            assert live["test"] == "live" and not live["trace"]
            revision = UPSTREAM_SHORTLIST if m == "u" else FINAL
            assert live["revision"] == revision
            expected = {
                "u": set(),
                "c": {"GUARD_HISTORY"},
                "h": {"GUARD_HISTORY", "PROBE_HISTORY"},
            }[m]
            assert switches(live) == expected and live["fixed"] == (budget == "c")
            for row in live["rows"]:
                data[budget, "live" + str(row["depth"]), m] = row
            for key, source in (("p", "path"), ("m", "main64"), ("g", "guard64")):
                run = runs[m + key + budget]
                assert run["test"] == "replay" and not run.get("record")
                assert run["revision"] == revision and run["fixed"] == live["fixed"]
                assert (
                    run["options"] == live["options"]
                    and run["exe_sha256"] != live["exe_sha256"]
                )
                row = (
                    pair(runs, m + key + budget)
                    if m != "u" and (key == "m" or (key, budget) == ("g", "c"))
                    else single(run)
                )
                assert row["source"] == source
                data[budget, source, m] = row
                if m == "h":
                    assert run["exe_sha256"] == runs["c" + key + budget]["exe_sha256"]
                    assert live["exe_sha256"] == runs["cl" + budget]["exe_sha256"]
                    counts, times = cost(data[budget, source, "c"], row)
                    print(
                        f"{budget} {key} probe vs guarded, rounds {counts:+.1f} ms, time {times:+.1f} ms"
                    )
        for key in ("live32", "live64", "path", "main64", "guard64"):
            rows = [data[budget, key, m] for m in LABELS]
            u, c, h = (r["tps"] for r in rows)
            print(
                f"{budget} {key:9} {u:7.2f} {c:7.2f} {h:7.2f}  vs guard {100 * (h / c - 1):+.2f}%  vs main {100 * (h / u - 1):+.2f}%"
            )
    for depth in ("live32", "live64"):
        for m in LABELS:
            a, b = (data[budget, depth, m] for budget in ("r", "c"))
            assert (a["sha256"] == b["sha256"]) == (m != "h")
    for budget in ("r", "c"):
        for m, source in (("u", "main64"), ("c", "guard64")):
            assert (
                data[budget, "live64", m]["sha256"]
                == data[budget, source, m]["text_sha256"]
            )
    return data


def chart(data):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="384" viewBox="0 0 820 384" role="img" aria-labelledby="t d">',
        '<title id="t">Qwen4 IQ4_XS decode on a modified RTX 4080</title>',
        '<desc id="d">Live rates include changes in output. Three fixed continuations below compare the same 4096 tokens. Columns show tokens per second.</desc>',
        '<rect width="820" height="384" fill="#f8fafc"/>',
        '<g font-family="Arial,sans-serif" fill="#183348" font-size="15">',
        '<text x="20" y="31" font-size="21" font-weight="bold">Qwen4 decode · tokens per second</text>',
        '<text x="800" y="30" text-anchor="end">IQ4_XS · DFlash2 · 4,096 output tokens</text>',
        '<path d="M512 48V338M18 194H802M18 104H802" stroke="#bacbd6"/>',
    ]
    for j, title in enumerate(("Resident · 32 GiB", "16 GiB ceiling")):
        x = 359 + 292 * j
        parts.append(
            f'<text x="{x}" y="64" text-anchor="middle" font-weight="bold">{title}</text>'
        )
        for i, label in enumerate(LABELS.values()):
            parts.append(
                f'<text x="{x + (i - 1) * 94}" y="92" text-anchor="middle">{label}</text>'
            )
    for i, (key, label) in enumerate(
        (
            ("live32", "Live · 32K"),
            ("live64", "Live · 64K"),
            ("path", "Fixed · 32K branch"),
            ("main64", "Fixed · 64K main"),
            ("guard64", "Fixed · 64K guard"),
        )
    ):
        y = 132 + i * 40 + (14 if i >= 2 else 0)
        parts.append(f'<text x="20" y="{y}">{label}</text>')
        for b, budget in enumerate(("r", "c")):
            values = [data[budget, key, m]["tps"] for m in LABELS]
            best = values.index(max(values))
            x = 265 + b * 292
            if key.startswith("live"):
                for j, m in enumerate(LABELS):
                    if data[budget, key, m]["longest_nonoverlap"] >= 1024:
                        parts.append(
                            f'<rect x="{x + 94 * j - 40}" y="{y - 21}" width="80" height="30" rx="5" fill="#ffdfb2"/>'
                        )
            else:
                parts.append(
                    f'<rect x="{x + 94 * best - 40}" y="{y - 21}" width="80" height="30" rx="5" fill="#b9ede1"/>'
                )
            labels = "".join(
                f'<tspan x="{x + 94 * j}">{v:.1f}</tspan>' for j, v in enumerate(values)
            )
            parts.append(f'<text y="{y}" text-anchor="middle">{labels}</text>')
    parts.append(
        '<text x="20" y="362" font-size="14">Green = fastest on identical IDs. Orange = live answer repeated at least 1,024 characters.</text></g></svg>'
    )
    return "\n".join(parts) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render", action="store_true")
    p.add_argument(
        "--collect-startups",
        action="store_true",
        help="Export failed launches from private draft study logs",
    )
    args = p.parse_args()
    runs = {}
    for run in json.loads(OUTPUT.read_bytes()):
        if run["tag"].startswith("fork-y"):
            name = re.sub(r"-retry[0-9]*$", "", run["tag"][6:])
            assert name not in runs, f"Ambiguous draft run for {name}"
            check(run)
            runs[name] = run
    if args.collect_startups:
        export_startups()
    check_startups(runs)
    verify_traces()
    screen(runs)
    gate(runs)
    data = matrix(runs)
    svg = chart(data)
    assert len(svg.encode()) < 5000
    if args.render:
        SVG.write_text(svg, encoding="utf8", newline="\n")
    assert SVG.read_bytes() == svg.encode()
    print(f"Verified {len(runs)} draft study runs and {len(svg.encode())}-byte SVG.")


if __name__ == "__main__":
    main()
