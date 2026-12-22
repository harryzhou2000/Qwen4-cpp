"""Render matched cached NC3 runs from the verified reports, excluding the prime."""

import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

CASES = ("branch32", "branch64")


def points(report, arms, *, exl=False, capped=False):
    observations = {case: [] for case in CASES}
    for arm in arms:
        trial = report["trials"][arm]
        if not exl and (
            trial["cap"] != ("15360mb" if capped else None)
            or trial["binary"] != report["trials"]["resident"]["binary"]
            or trial["draft"]
            != ("dflash2" if arm.startswith(("dflash", "combined")) else "none")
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

    def labels(arm):
        expected = capped_repeats if arm in ("spill", "combined") else repeated
        repeats = [arm + "-b", arm + "-c"]
        if any((key in summary["trials"]) != expected for key in repeats):
            raise ValueError(f"Partial repeat set at {arm}")
        return [arm, *repeats] if expected else [arm]

    for case in CASES:
        rows = [
            row
            for arm in ("resident", "dflash", "spill", "combined")
            for name in labels(arm)
            for row in summary["trials"][name]["django"]
            if row["case"] == case
        ]
        if len({(r["n"], r["token_sha256"]) for r in rows}) != 1:
            raise ValueError(f"Seppia responses differ for {case}")

    def seppia(arm):
        return points(summary, labels(arm), capped=arm in ("spill", "combined"))

    items = [
        ("Seppia · resident", "Target only", seppia("resident")),
        ("Seppia · resident", "+ DFlash2", seppia("dflash")),
    ]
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
            ("Seppia · 15 GiB", "+ DFlash2", seppia("combined")),
        ]
    )

    for i in range(2):
        if len({row[2][i][2] + row[2][i][3] for row in items}) != 1:
            raise ValueError("Prompt lengths differ")
        for a, b in zip(items[::2], items[1::2], strict=True):
            if a[2][i][2:] != b[2][i][2:]:
                raise ValueError(f"Different hit sizes within {a[0]}")

    h = 136 + len(items) * 64
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 870 {h}" role="img" aria-labelledby="t">',
        '<title id="t">NC3 cached Django on an RTX 4080. Bars start at zero.</title>',
        f'<rect width="870" height="{h}" fill="#f7f8f9" rx="12"/>',
        '<g font-family="Segoe UI,Arial,sans-serif" fill="#183348" font-size="14">',
        '<text x="22" y="35" font-size="21" font-weight="700">NC3 · cached Django · RTX 4080</text>',
        '<path fill="#147674" d="M599 23h14v11h-14z"/><text x="620" y="34">32K + 8K</text>',
        '<path fill="#a3581d" d="M731 23h14v11h-14z"/><text x="752" y="34">64K + 8K</text>',
        '<g font-weight="600" font-size="15"><text x="22" y="77">Engine and placement</text>',
        '<text x="207" y="77">First token · seconds ↓</text>',
        '<text x="528" y="77">Decode · tokens/s ↑</text></g>',
        '<path stroke="#c9d2d8" d="'
        + "".join(f"M22 {89 + i * 128}H846" for i in range(len(items) // 2 + 1))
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
    note = "One run per bar"
    if capped_repeats:
        note = "Medians of 3 · 15 GiB model placement limit"
    elif repeated:
        note = "Resident medians of 3 · One run at 15 GiB placement"
    out.append(
        f'<text x="22" y="{h - 18}" fill="#465b6b">{note} · 8-bit KV · Priming excluded · Live greedy responses</text></g></svg>'
    )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exllama", type=Path)
    args = parser.parse_args()
    svg = render(
        json.loads(args.summary.read_bytes()),
        json.loads(args.exllama.read_bytes()) if args.exllama else None,
    )
    args.output.write_bytes(svg.encode())
