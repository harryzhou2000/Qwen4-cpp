"""Render matched cached NC3 runs from the verified reports, excluding the prime."""

import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

CASES = ("branch32", "branch64")


def points(report, arms, *, exl=False, capped=False, draft="none"):
    observations = {case: [] for case in CASES}
    for arm in arms:
        trial = report["trials"][arm]
        if not exl and (
            trial["cap"] != ("15360mb" if capped else None)
            or trial["binary"] != report["trials"]["resident"]["binary"]
            or trial["draft"] != draft
        ):
            raise ValueError(f"Unexpected Seppia configuration for {arm}")
        for row in trial["django"]:
            case = row["job" if exl else "case"]
            if case not in CASES:
                continue
            saved = row["cached" if exl else "restore"]
            if (
                saved <= 0
                or row["fresh"] <= 0
                or (not exl and (not 1 < row["n"] <= 1024 or not row["matched"]))
            ):
                raise ValueError(f"Invalid response or cache count at {arm}/{case}")
            observations[case].append((row["ttft_s"], row["tps"], saved, row["fresh"]))
    for case, rows in observations.items():
        if len(rows) != len(arms) or len({r[2:] for r in rows}) != 1:
            raise ValueError(f"Incomplete or inconsistent repetitions for {case}")
    return [
        (median(r[0] for r in rows), median(r[1] for r in rows), *rows[0][2:])
        for rows in observations.values()
    ]


def render(summary, external=None):
    repeated = "resident-b" in summary["trials"]
    capped_repeats = "spill-b" in summary["trials"]
    if capped_repeats and not repeated:
        raise ValueError("Expected resident repeats for the repeated spill campaign")

    policies = (
        ("suffix", "hybrid")
        if any(
            f"{arm}-{suffix}" in summary["trials"]
            for arm in ("suffix", "hybrid")
            for suffix in ("b", "c")
        )
        else ()
    )

    def labels(arm):
        expected = capped_repeats if arm in ("spill", "combined") else repeated
        repeats = [arm + "-b", arm + "-c"]
        if arm not in summary["trials"] or any(
            (key in summary["trials"]) != expected for key in repeats
        ):
            raise ValueError(f"Partial repeat set at {arm}")
        return [arm, *repeats] if expected else [arm]

    for case in CASES:
        rows = [
            row
            for arm in ("resident", "dflash", "spill", "combined", *policies)
            for name in labels(arm)
            for row in summary["trials"][name]["django"]
            if row["case"] == case
        ]
        if (
            len({(r["restore"], r["fresh"], r["n"], r["token_sha256"]) for r in rows})
            != 1
        ):
            raise ValueError(f"Seppia responses differ for {case}")

    def seppia(arm, draft="none"):
        return points(
            summary, labels(arm), capped=arm in ("spill", "combined"), draft=draft
        )

    items = [
        ("Seppia · resident", "Target only", seppia("resident")),
        ("Seppia · resident", "+ DFlash2", seppia("dflash", "dflash2")),
    ]
    for arm in policies:
        items.append(("Seppia · resident", "+ " + arm.capitalize(), seppia(arm, arm)))
    if external:
        if (
            external["software"]["device"] != summary["gpu"]
            or external["reference_binary"] != summary["reference_binary"]
            or external["target"] != summary["weights"]["nc3-exl3"]["revision"]
            or external["draft"] != summary["weights"]["nc3-dflash2"]["revision"]
        ):
            raise ValueError("Mismatched hardware, prompts or weights")
        for arm, mode in [("plain", "Target only"), ("dflash", "+ DFlash2")]:
            names = [arm, arm + "-2", arm + "-3"] if repeated else [arm]
            items.append(
                ("ExLlamaV3 · resident", mode, points(external, names, exl=True))
            )
    items.extend(
        [
            ("Seppia · 15 GiB", "Target only", seppia("spill")),
            ("Seppia · 15 GiB", "+ DFlash2", seppia("combined", "dflash2")),
        ]
    )

    for i in range(2):
        if len({row[2][i][2] + row[2][i][3] for row in items}) != 1:
            raise ValueError("Prompt lengths differ")
        for a, b in zip(items[::2], items[1::2], strict=True):
            if a[2][i][2:] != b[2][i][2:]:
                raise ValueError(f"Different hit sizes within {a[0]}")

    note = "One run per bar"
    if capped_repeats:
        note = "Medians of 3 · 15 GiB cases use a 1 GiB host limit"
    elif repeated:
        note = "Resident medians of 3 · One run at 15 GiB placement"
    return draw(items, note)


def placement(summary, case, *, observed_counts=False):
    """Compare paired modes on one fixed continuation, using every complete repeat."""
    trials = summary["trials"]
    reference = next(row for row in trials["resident"]["django"] if row["case"] == case)

    def measure(arm, budget, window, spec):
        trial = trials[arm]
        if (
            trial["binary"] != summary["reference_binary"]
            or trial["cap"] != (f"{budget * 1024}mb" if budget else None)
            or trial["draft"] != ("dflash2" if spec else "none")
            or trial["precision"] != ("bf16" if spec else None)
            or trial["confidence"] != "default"
            or trial["pinned_limit"] != ("1024mb" if window else None)
        ):
            raise ValueError(f"Wrong placement or precision at {arm}")
        (row,) = (r for r in trial["django"] if r["case"] == case)
        if (
            not row["matched"]
            or row["restore"] <= 0
            or row["fresh"] <= 0
            or any(
                row[key] != reference[key]
                for key in ("n", "token_sha256", "fresh", "restore")
            )
        ):
            raise ValueError(f"Unmatched prompt or continuation at {arm}")
        return row["ttft_s"], row["tps"]

    items = []
    for budget, target, draft, window in [
        (8, "cap8", "cap8-dflash", True),
        (11, "cap11", "cap11-dflash", True),
        (15, "spill", "combined", True),
        (15, "mirror", "mirror-dflash", False),
        (16, "cap16", "cap16-dflash", True),
        (16, "mirror16", "mirror16-dflash", False),
        (0, "resident", "dflash", False),
    ]:
        if target not in trials and draft not in trials:
            continue
        present = [
            arm + suffix in trials for arm in (target, draft) for suffix in ("-b", "-c")
        ]
        if not observed_counts and any(present) and not all(present):
            raise ValueError(f"Incomplete pair of repeats for {target}")
        values = []
        counts = []
        for arm in (target, draft):
            if arm not in trials or (arm + "-c" in trials and arm + "-b" not in trials):
                raise ValueError(f"Missing placement or intervening repeat for {arm}")
            rows = [
                measure(arm + tag, budget, window, arm == draft)
                for tag in ("", "-b", "-c")
                if arm + tag in trials
            ]
            counts.append(len(rows))
            values.append(tuple(median(xs) for xs in zip(*rows, strict=True)))
        label = f"{budget} GiB" if budget else "Resident"
        host = "1 GiB host limit" if window else "Full pinned copy"
        if observed_counts:
            label += f" · n={counts[0]}/{counts[1]}"
        elif all(present):
            label += " *"
        items.append(
            (
                label,
                host if budget else "All experts on GPU",
                values,
            )
        )
    note = (
        "Medians · n = target/draft runs"
        if observed_counts
        else "* Median of 3 · Other rows one run"
    )
    return draw(items, note, placement_case=case)


def draw(items, note, placement_case=None):
    title = "NC3 · cached Django · RTX 4080"
    legends = ("32K + 8K", "64K + 8K")
    group_heading = "Engine and placement"
    step = 2
    if placement_case:
        title = f"NC3 · {placement_case.removeprefix('branch')}K cache + 8K · RTX 4080"
        legends = ("Target only", "DFlash2")
        group_heading = "Budget and backing"
        step = 1
    h = 136 + len(items) * 64
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 870 {h}" role="img" aria-labelledby="t">',
        f'<title id="t">{title}. Bars start at zero.</title>',
        f'<rect width="870" height="{h}" fill="#f7f8f9" rx="12"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" fill="#183348" font-size="14">',
        f'<text x="22" y="35" font-size="21" font-weight="700">{title}</text>',
        f'<path fill="#147674" d="M599 23h14v11h-14z"/><text x="620" y="34">{legends[0]}</text>',
        f'<path fill="#a3581d" d="M731 23h14v11h-14z"/><text x="752" y="34">{legends[1]}</text>',
        f'<g font-weight="600" font-size="15"><text x="22" y="77">{group_heading}</text>',
        '<text x="207" y="77">First token · seconds ↓</text>',
        '<text x="528" y="77">Decode · tokens/s ↑</text></g>',
        '<path stroke="#c9d2d8" d="'
        + "".join(
            f"M22 {89 + i * step * 64}H846" for i in range(len(items) // step + 1)
        )
        + '"/>',
    ]
    for i, (group, mode, _) in enumerate(items):
        y = 114 + i * 64
        out.append(
            f'<text x="22" y="{y}" font-weight="600">{group}</text><text x="22" y="{y + 19}">{mode}</text>'
        )
    for metric, (x, digits) in enumerate([(207, 2), (528, 1)]):
        maximum = max(value[metric] for _, _, values in items for value in values)
        for j, color in enumerate(["#147674", "#a3581d"]):
            out.append(f'<g fill="{color}">')
            for i, (_, _, values) in enumerate(items):
                y = 101 + i * 64 + j * 21
                v = values[j][metric]
                width = round(245 * v / maximum)
                out.append(
                    f'<path d="M{x} {y}h{width}v13h-{width}z"/><text x="{x + width + 6}" y="{y + 12}">{v:.{digits}f}</text>'
                )
            out.append("</g>")
    out.append(
        f'<text x="22" y="{h - 18}" fill="#465b6b">{note} · 8-bit KV · Priming excluded · Live greedy responses</text></g></svg>'
    )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--exllama", type=Path)
    mode.add_argument("--placement", choices=CASES)
    parser.add_argument(
        "--observed-counts",
        action="store_true",
        help="Show the actual run counts on placement rows when policies have unequal repeats",
    )
    args = parser.parse_args()
    if args.observed_counts and not args.placement:
        parser.error("--observed-counts requires --placement")
    summary = json.loads(args.summary.read_bytes())
    svg = (
        placement(summary, args.placement, observed_counts=args.observed_counts)
        if args.placement
        else render(
            summary,
            json.loads(args.exllama.read_bytes()) if args.exllama else None,
        )
    )
    args.output.write_bytes(svg.encode())
