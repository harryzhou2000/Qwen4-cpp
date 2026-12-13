"""Audit the upstream/FullTree crossover and decompose its measured decode time."""

import argparse
import json
import math
from statistics import mean

from fork_decode_profile import TRACES
from fork_decode_profile import verify as verify_profiles
from fork_results import OUTPUT, UPSTREAM_MAIN, verify

BASE = "973629b90e31354250baa7895b6e56dbeafc5c34"
OVERLAP = "acce4815981e66c8797c68aea254e88f8954b16b"
UPDATED = "c9ec929fa607d04ca8324d9897bf153522932ec4"
GUARD = "a8eb7e60263749b3e9e32a75bc5e7632d1895467"
POLICY = {"m": "off", "f": "fulltree"}
SOURCE = {"m": "main64", "f": "tree64"}


def one(run):
    (row,) = run["rows"]
    return row


def check_budget(run, capped):
    assert run["fixed"] == capped
    assert run["vram"] == ("14848mb" if capped else "auto")
    if capped:
        assert run["peak_mib"] <= 16384
        assert run["expert_slots"] == [90, 256, 40]
    else:
        assert "expert_slots" not in run
    if run["policy"] == "fulltree":
        for pack in ("FP8", "GDN", "HC"):
            assert run["options"].get("SEPPIA_TREE_PACK_" + pack, "1") == str(
                int(not capped)
            )


def seconds(row):
    return row["rounds"] * row["ms_per_round"] / 1000


def decompose(cells):
    # Average both orders of changing the engine and the continuation.
    trajectory = mean(seconds(cells[e, "f"]) - seconds(cells[e, "m"]) for e in POLICY)
    per_round, counts = [], []
    for s in SOURCE:
        a, b = (cells[e, s] for e in POLICY)
        ta, tb = (r["ms_per_round"] / 1000 for r in (a, b))
        na, nb = a["rounds"], b["rounds"]
        per_round.append((tb - ta) * (nb + na) / 2)
        counts.append((nb - na) * (tb + ta) / 2)
    total = seconds(cells["f", "f"]) - seconds(cells["m", "m"])
    result = (trajectory, mean(counts), mean(per_round))
    assert math.isclose(sum(result), total, abs_tol=1e-9)
    return (*result, total)


def chart(results):
    """Render the signed time contributions horizontally on the same scale."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 326" role="img" aria-labelledby="title desc">',
        '<title id="title">64K Django decode time, old FullTree minus upstream</title>',
        '<desc id="desc">Negative values save time for FullTree. Round cost is the largest penalty with offloaded experts.</desc>',
        '<rect width="840" height="326" fill="#f7f9fc" rx="10"/>',
        '<g fill="#182d48" font-family="Segoe UI,Arial,sans-serif" font-size="14">',
        '<text x="22" y="30" font-weight="bold" font-size="18">Where the 64K decode gap comes from</text>',
        '<text x="22" y="52">Seconds for 4,095 tokens after the first · Original FullTree minus upstream main</text>',
    ]
    for x, (name, values) in zip((370, 696), results.items(), strict=True):
        svg += [
            f'<text x="{x - 100}" y="88" font-weight="bold">{name}</text>',
            f'<path d="M{x} 104v174" stroke="#a2b2c6"/>',
        ]
        for i, value in enumerate(values):
            y = 128 + 44 * i
            length = abs(value) * 46
            left = x - length if value < 0 else x
            color = "#12806b" if value < 0 else "#be551d"
            if i == 3:
                color = "#254b78"
            svg += [
                f'<rect x="{left:.1f}" y="{y - 15}" width="{length:.1f}" height="20" rx="2" fill="{color}"/>',
                f'<text x="{x - 108}" y="{y}" text-anchor="end" fill="{color}" font-weight="bold">{value:+.3f}</text>',
            ]
    for i, label in enumerate(
        ("Continuation", "Round count", "Cost per round", "Net time gap")
    ):
        svg.append(f'<text x="22" y="{128 + 44 * i}">{label}</text>')
    svg += [
        '<text x="22" y="305" fill="#435d79">Left of zero saves time for FullTree. Each budget uses both engines on both continuations.</text>',
        "</g></svg>",
    ]
    return "\n".join(svg) + "\n"


def guard_chart(runs):
    """Compare live effects with fixed continuations using one build per mode."""
    cases = (
        ("Live · 32K", "dflive", "glive", 0),
        ("Live · 64K", "dflive", "glive", 1),
        ("Fixed · 32K branch order", "dfpath", "gpath", 0),
        ("Fixed · 64K main", "dfm", "gfm", 0),
        ("Fixed · 64K FullTree", "dff", "gff", 0),
        ("Fixed · 64K guarded", "dfguard", "gguard", 0),
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 350" role="img" aria-labelledby="title desc">',
        '<title id="title">Decode throughput change with guarded history</title>',
        '<desc id="desc">All rows compare guard on against guard off. Only the live rows can change the response.</desc>',
        '<rect width="840" height="350" fill="#f7f9fc" rx="10"/>',
        '<g fill="#182d48" font-family="Segoe UI,Arial,sans-serif" font-size="14">',
        '<text x="22" y="30" font-weight="bold" font-size="18">How much faster is guarded FullTree?</text>',
        '<text x="22" y="52">Change in output tok/s with the same build and prompt · Live generation can change the answer</text>',
        '<path d="M22 171H818" stroke="#c4ccd7"/>',
    ]
    for i, (label, before, after, index) in enumerate(cases):
        y = 116 + i * 36 + (10 if i >= 2 else 0)
        svg.append(f'<text x="22" y="{y}">{label}</text>')
        for x, suffix, title in (
            (254, "", "32 GiB resident"),
            (576, "cap", "16 GiB ceiling"),
        ):
            if i == 0:
                svg.append(f'<text x="{x}" y="84" font-weight="bold">{title}</text>')
            a, b = (
                runs["fork-x" + k + suffix]["rows"][index]["tps"]
                for k in (before, after)
            )
            gain = (b / a - 1) * 100
            assert -1.5 < gain < 10
            size = abs(gain) * 19
            left = x - size if gain < 0 else x
            fill = "#254b78" if i < 2 else "#12806b"
            svg += [
                f'<rect x="{left:.1f}" y="{y - 15}" width="{size:.1f}" height="19" rx="1" fill="{fill}"/>',
                f'<text x="{x + 202}" y="{y}" fill="{fill}" font-weight="bold">{gain:+.2f}%</text>',
            ]
    svg += [
        '<path d="M254 94V320M576 94V320" stroke="#93a4b6"/>',
        '<text x="22" y="338" fill="#435d79">Single trials · Each fixed row uses identical 4,096 output IDs on both policies</text>',
        "</g></svg>",
    ]
    return "\n".join(svg) + "\n"


def check_cross(runs):
    records = {e: runs["fork-xrec" + e] for e in POLICY}
    for e, reference in (("m", "fork-tipgrow"), ("f", "fork-long1")):
        history = next(r for r in runs[reference]["rows"] if r["depth"] == 64)
        rec = records[e]
        assert rec["record"] and rec["policy"] == POLICY[e]
        assert rec["revision"] == (UPSTREAM_MAIN if e == "m" else BASE)
        assert one(rec)["text_sha256"] == history["sha256"]
        assert one(rec)["source"] == SOURCE[e]
        if e == "m":
            assert one(rec)["rounds"] == history["rounds"]
            assert rec["exe_sha256"] != runs[reference]["exe_sha256"]
    work = {}
    results = {}
    for suffix in ("", "cap"):
        cells = {}
        for e, policy in POLICY.items():
            for s, source in SOURCE.items():
                run = runs[f"fork-x{e}{s}{suffix}"]
                check_budget(run, bool(suffix))
                assert run["policy"] == policy and run["test"] == "replay"
                assert run["tape"] == source and not run["record"]
                assert run["exe_sha256"] == records[e]["exe_sha256"]
                assert run["revision"] == records[e]["revision"]
                row = one(run)
                assert row["ids_sha256"] == one(records[s])["ids_sha256"]
                if e == "m":
                    assert run["ple_uva"] and not row["lookup_rounds"]
                    assert row["verified_rows"] == 8 * row["rounds"]
                else:
                    assert row["wide"] == row["lookup_rounds"]
                if e == s:
                    assert row["rounds"] == one(records[s])["rounds"]
                signature = tuple(
                    row[k]
                    for k in (
                        "rounds",
                        "verified_rows",
                        "lookup_rounds",
                        "branched_rounds",
                    )
                )
                assert work.setdefault((e, s), signature) == signature
                cells[e, s] = row
                print(
                    f"{suffix or 'resident'} {e}/{s}  {row['rounds']} rounds  {row['ms_per_round']:.3f} ms  {row['tps']:.2f} tok/s"
                )
        text, count, cost, total = decompose(cells)
        results["16 GiB ceiling" if suffix else "32 GiB resident"] = (
            text,
            count,
            cost,
            total,
        )
        print(
            f"FullTree minus main in seconds   text {text:+.3f}  count {count:+.3f}  cost {cost:+.3f}  total {total:+.3f}"
        )

    return results


def check_head(runs):
    means = []
    for suffix in ("", "plain"):
        trials = []
        for t in ("a", "b"):
            run = runs["fork-xmain" + suffix + t]
            check_budget(run, False)
            assert run["exe_sha256"] == runs["fork-xrecm"]["exe_sha256"]
            assert run["options"].get("SEPPIA_PRUNED_UNEMBED", "1") == (
                "0" if suffix else "1"
            )
            row = one(run)
            assert (
                row["source"] == "path"
                and row["rounds"] == 1141
                and row["verified_rows"] == 9128
            )
            trials.append(row["ms_per_round"])
        means.append(mean(trials))
    print(f"Upstream pruning saved {means[1] - means[0]:.3f} ms/round on the 32K tape.")
    cap = runs["fork-xmaincap"]
    check_budget(cap, True)
    assert cap["exe_sha256"] == runs["fork-xrecm"]["exe_sha256"]
    assert cap["options"] == runs["fork-xmaina"]["options"]
    assert one(cap)["source"] == "path" and one(cap)["rounds"] == 1141
    assert one(cap)["verified_rows"] == 9128
    live = runs["fork-xunpruned"]
    plain = one(live)
    original = runs["fork-xmainlive"]
    assert live["test"] == "live" and not live["trace"] and plain["depth"] == 64
    assert live["exe_sha256"] == original["exe_sha256"]
    assert live["options"]["SEPPIA_PRUNED_UNEMBED"] == "0"
    assert plain["tokens"] == 4096 and plain["prime_cached"] == 0
    print(
        "Pruning disabled on 64K live",
        plain["sha256"] == original["rows"][1]["sha256"],
        plain["rounds"],
        round(plain["tps"], 2),
    )


def check_draft(runs):
    for source in SOURCE:
        run = runs["fork-xplain" + source]
        standard = runs["fork-xm" + source]
        assert run["test"] == "replay" and run["revision"] == UPSTREAM_MAIN
        assert (
            run["draft_repacks_disabled"] and "draft_repacks_disabled" not in standard
        )
        assert run["exe_sha256"] != standard["exe_sha256"] and run["ple_uva"]
        assert run["options"] == standard["options"] and not run["record"]
        check_budget(run, False)
        row = one(run)
        assert row["ids_sha256"] == one(standard)["ids_sha256"]
        assert row["lookup_rounds"] == 0 and row["verified_rows"] == row["rounds"] * 8
        print(
            f"Plain INT8 + Q6_K {source}  {row['rounds']} rounds  {row['ms_per_round']:.3f} ms  {row['tps']:.2f} tok/s"
        )
        mixed = runs["fork-xq6" + source]
        assert mixed["draft_q6_shortlist"] and "draft_repacks_disabled" not in mixed
        assert mixed["options"] == standard["options"] and mixed["ple_uva"]
        assert mixed["revision"] == UPSTREAM_MAIN and not mixed["record"]
        assert mixed["exe_sha256"] not in (standard["exe_sha256"], run["exe_sha256"])
        check_budget(mixed, False)
        m = one(mixed)
        assert m["ids_sha256"] == row["ids_sha256"]
        assert m["verified_rows"] == 8 * m["rounds"] and m["lookup_rounds"] == 0
        print(
            f"INT4 + Q6_K {source}  {m['rounds']} rounds  {m['ms_per_round']:.3f} ms  {m['tps']:.2f} tok/s"
        )


def check_update(runs):
    def trial(key):
        return runs["fork-x" + key]

    def fixed(key, rev):
        r = trial(key)
        assert r["test"] == "replay" and r["revision"] == rev
        assert not r.get("record") and r["policy"] == "fulltree"
        check_budget(r, key.endswith("cap"))
        assert r["exe_sha256"] == trial("recf" if rev == BASE else "new1")["exe_sha256"]
        return one(r)

    def same_work(a, b):
        for k in (
            "ids_sha256",
            "rounds",
            "verified_rows",
            "lookup_rounds",
            "branched_rounds",
            "wide_proposed",
            "wide_accepted",
            "direct",
        ):
            assert a[k] == b[k], k

    for keys in (("1", "2"), ("cap",)):
        before, after = [], []
        for k in keys:
            a, b = fixed("base" + k, BASE), fixed("new" + k, UPDATED)
            same_work(a, b)
            assert a["rounds"] == 1037 and a["verified_rows"] == 9200
            before.append(a["tps"])
            after.append(b["tps"])
        print(f"32K {keys}  {mean(before):.3f} to {mean(after):.3f} tok/s")

    for suffix in ("", "cap"):
        for s in SOURCE:
            a, b = fixed("f" + s + suffix, BASE), fixed("newf" + s + suffix, UPDATED)
            same_work(a, b)
            print(f"64K {s} {suffix}  {a['tps']:.3f} to {b['tps']:.3f} tok/s")
        for engine, rev, ref in (
            ("main", UPSTREAM_MAIN, "fork-tipgrow"),
            ("old", BASE, "fork-finalfull1"),
            ("new", UPDATED, "fork-xhe"),
        ):
            key = engine + "live" + suffix
            r = trial("oldlivecap2" if key == "oldlivecap" else key)
            check_budget(r, bool(suffix))
            assert r["test"] == "live" and not r["trace"] and r["revision"] == rev
            assert r["exe_sha256"] == runs[ref]["exe_sha256"]
            history = (
                ("fork-tip32b", "fork-tipgrow")
                if engine == "main"
                else ("fork-full32a", "fork-long1")
            )
            for row, depth, old in zip(r["rows"], (32, 64), history, strict=True):
                assert row["depth"] == depth and row["tokens"] == 4096
                assert row["sha256"] == runs[old]["rows"][0]["sha256"]
                assert row["prime_cached"] == 0
                print(
                    f"{engine} {suffix} {depth}K  {row['ttft'] * 1000:.1f} ms  {row['tps']:.2f} tok/s"
                )

    for key, ref in (
        ("he", "fork-finalfull1"),
        ("hecap", "fork-finalfull1"),
        ("offhe", "fork-finaloff1"),
    ):
        r = trial(key)
        assert r["test"] == "he" and r["revision"] == UPDATED
        assert r["exe_sha256"] == trial("he")["exe_sha256"]
        assert r["digest"] == runs[ref]["digest"] and not r["changes"]
        assert one(r)["passed"] == (154 if key == "offhe" else 157)
        assert r["fixed"] == key.endswith("cap")
        print(f"{key}  {one(r)['passed']}/164  {one(r)['tps']:.2f} tok/s")


def check_narrow_screen(runs):
    # This deliberately includes the rejected candidate in the audit.
    for case in ("nhe", "nreal", "nfm", "nff"):
        r = runs["fork-x" + case]
        assert r["revision"] == UPDATED and r["options"]["SEPPIA_TREE_WIDE"] == "0"
        if r["test"] == "he":
            assert one(r)["passed"] == 156 and one(r)["lost"] == [83, 130]
            assert one(r)["gained"] == [101] and len(r["changes"]) == 42
        else:
            assert all(row["direct"] > 0 and row["wide"] == 0 for row in r["rows"])
            if r["test"] == "replay":
                ref = one(runs["fork-x" + case[1:]])
                assert one(r)["ids_sha256"] == ref["ids_sha256"]
            else:
                assert all(
                    x["sha256"] != y["sha256"]
                    for x, y in zip(
                        r["rows"], runs["fork-xnewlive"]["rows"], strict=True
                    )
                )


def check_guard(runs):
    def case(key, guarded, capped=False):
        r = runs["fork-x" + key + ("cap" if capped else "")]
        assert r["revision"] == GUARD
        options = {"SEPPIA_QWEN4_TREE": "off" if key == "goff" else "fulltree"}
        if guarded:
            options["SEPPIA_TREE_GUARD_HISTORY"] = "1"
        if capped:
            options.update({"SEPPIA_TREE_PACK_" + k: "0" for k in ("FP8", "GDN", "HC")})
        assert r["options"] == options
        anchor = "gfm" if r["test"] == "replay" else "gdefault"
        assert r["exe_sha256"] == runs["fork-x" + anchor]["exe_sha256"]
        if r["test"] != "he":
            check_budget(r, capped)
        return r

    def he(key, guarded, capped):
        r = case(key, guarded, capped)
        assert r["test"] == "he" and r["fixed"] == capped
        off = key == "goff"
        ref = "fork-finaloff1" if off else "fork-finalfull1"
        assert r["digest"] == runs[ref]["digest"]
        assert not r["changes"] and one(r)["passed"] == (154 if off else 157)
        if guarded:
            assert r["history_counts"] == [0, 0]
        if capped:
            assert r["vram"] == "14848mb" and r["expert_slots"] == [172, 256, 40]
        print(f"{r['tag']}  {one(r)['passed']}/164  {one(r)['tps']:.2f} tok/s")

    he("goff", False, False)
    for capped in (False, True):
        suffix = "cap" if capped else ""
        he("dfhe" if capped else "gdefault", False, capped)
        he("ghe", True, capped)
        live = case("glive", True, capped)
        default = case("dflive", False, capped)
        assert live["test"] == default["test"] == "live"
        assert not live["trace"] and not default["trace"]
        for row, ref, depth, original, prev in zip(
            live["rows"],
            default["rows"],
            (32, 64),
            case("glive", True)["rows"],
            runs["fork-xnewlive"]["rows"],
            strict=True,
        ):
            assert row["depth"] == ref["depth"] == depth
            assert row["tokens"] == ref["tokens"] == 4096
            assert row["prime_cached"] == ref["prime_cached"] == 0
            assert row["sha256"] == original["sha256"]
            assert ref["sha256"] == prev["sha256"] != row["sha256"]
            assert row["deferred"] > 0
            print(
                f"Live {suffix} {depth}K  {ref['ttft'] * 1000:.1f} ms / {ref['tps']:.2f} tok/s"
                f" to {row['ttft'] * 1000:.1f} ms / {row['tps']:.2f} tok/s  {row['deferred']} deferred"
            )
        for key, ref, source, prior in (
            ("path", "dfpath", "path", "new1"),
            ("fm", "dfm", "main64", "newfm"),
            ("ff", "dff", "tree64", "newff"),
            ("guard", "dfguard", "guard64", None),
        ):
            default = case(ref, False, capped)
            replay = case("g" + key, True, capped)
            assert default["test"] == replay["test"] == "replay"
            assert not default.get("record") and not replay.get("record")
            a, b = one(default), one(replay)
            assert a["source"] == b["source"] == source
            assert b["ids_sha256"] == a["ids_sha256"]
            assert b["lookup_rounds"] == b["wide"]
            assert b["deferred"] > 0
            for field in (
                "rounds",
                "verified_rows",
                "wide",
                "direct",
                "wide_accepted",
                "wide_proposed",
            ):
                assert a[field] == one(case(ref, False))[field]
                assert b[field] == one(case("g" + key, True))[field]
                if prior:
                    assert a[field] == one(runs["fork-x" + prior])[field]
            print(
                f"Guard fixed {suffix} {source}  {a['tps']:.3f} to {b['tps']:.3f} tok/s"
                f"  {a['wide']} to {b['wide']} wide, {b['deferred']} deferred"
            )


def check_third_tape(runs):
    record = runs["fork-xgrec"]
    assert record["record"] and record["revision"] == GUARD
    assert record["options"]["SEPPIA_TREE_GUARD_HISTORY"] == "1"
    assert record["exe_sha256"] == runs["fork-xgfm"]["exe_sha256"]
    assert one(record)["text_sha256"] == runs["fork-xglive"]["rows"][1]["sha256"]
    for suffix in ("", "cap"):
        r = runs["fork-xmguard" + suffix]
        check_budget(r, bool(suffix))
        assert r["exe_sha256"] == runs["fork-xmm"]["exe_sha256"]
        assert r["revision"] == UPSTREAM_MAIN
        assert r["options"] == runs["fork-xmm" + suffix]["options"]
        assert r["test"] == "replay" and r["ple_uva"] and not r["record"]
        assert one(r)["ids_sha256"] == one(record)["ids_sha256"]
        assert one(r)["verified_rows"] == 8 * one(r)["rounds"]

        def row(key, suffix=suffix):
            return one(runs["fork-x" + key + suffix])

        assert row("gguard")["rounds"] == one(record)["rounds"]
        for engine, a, b, c in (
            ("default", "dff", "dfguard", "gff"),
            ("main", "mm", "mguard", "gfm"),
        ):
            # Orient the 2x2 as the reference vs the guarded policy.
            effects = decompose(
                {
                    ("m", "m"): row(a),
                    ("m", "f"): row(b),
                    ("f", "m"): row(c),
                    ("f", "f"): row("gguard"),
                }
            )
            print(
                f"Guard minus {engine} {suffix}, text/count/cost/total (s)",
                *(f"{v:+.3f}" for v in effects),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--render", action="store_true", help="Regenerate both decode charts"
    )
    args = parser.parse_args()
    runs = {r["tag"]: r for r in json.loads(OUTPUT.read_bytes())}
    for tag, run in runs.items():
        if tag.startswith("fork-x"):
            verify(run)
            if run["test"] == "live" and "live" in tag:
                assert all(
                    r["rchunks"] > 0 and r["chunks"] == 0 and r["visible"] is None
                    for r in run["rows"]
                )
    results = check_cross(runs)
    check_head(runs)
    check_draft(runs)
    check_narrow_screen(runs)
    check_update(runs)
    check_guard(runs)
    check_third_tape(runs)
    verify_profiles()
    for tag, rev in zip(TRACES, (UPSTREAM_MAIN, BASE, OVERLAP), strict=True):
        r = runs[tag]
        assert r["trace"] and r["test"] == "live" and r["revision"] == rev
        assert one(r)["depth"] == 64 and one(r)["tokens"] == 512
    assert one(runs[TRACES[1]])["sha256"] == one(runs[TRACES[2]])["sha256"]
    for filename, svg in (
        ("fork-decode.svg", chart(results)),
        ("fork-decode-guard.svg", guard_chart(runs)),
    ):
        plot = OUTPUT.with_name(filename)
        assert len(svg.encode()) < 5000
        if args.render:
            plot.write_text(svg, encoding="utf8", newline="\n")
        assert plot.read_text(encoding="utf8") == svg


if __name__ == "__main__":
    main()
