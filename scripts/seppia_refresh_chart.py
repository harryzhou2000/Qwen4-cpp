"""Render the cross-revision chart from the checked benchmark files."""

from math import ceil
from statistics import median

from seppia_pr_summary import ROOT, public_history, refresh_data


def render(history, totals):
    rows = []
    for base, replay in history.items():
        pairs = totals[8192, str(base)]
        before, after = map(sum, zip(*pairs))
        effect = 100 * (after / before - 1)
        typical = median(100 * (b / a - 1) for a, b in pairs)
        rows.append((base, effect, typical, replay["main"] / 1000, replay["4"] / 1000))

    # Independent scales. In the left panel the vertical rule is no change.
    origin = 244
    scale = 134 / max(1, ceil(max(abs(row[1]) for row in rows)))
    seconds = 139 / ceil(max(max(row[-2:]) for row in rows))
    bottom = 104 + 36 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 990 {bottom + 46}" role="img">',
        "<title>Seppia experiments against each corresponding upstream build</title>",
        (
            "<desc>Elapsed time changes for prefill, then summed time to first token "
            "with one active request and either one or four checkpoint states. Lower is better.</desc>"
        ),
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        (
            "<style>text{font:15px Arial,sans-serif;fill:#19344a;font-variant-numeric:tabular-nums}"
            ".h{font:bold 18px Arial,sans-serif}.s,.s text{font-size:13px;fill:#475f73}"
            ".v{text-anchor:end}path{stroke-width:8}</style>"
        ),
        '<text x="22" y="30" class="h">RTX 4080 · 8,192 MiB placement · less time is better</text>',
        '<text x="102" y="63" class="h">Prefill · 32K request pairs</text>',
        '<text x="608" y="63" class="h">Checkpoint history · public code</text>',
        '<g class="s"><text x="22" y="89">Base</text><text x="102" y="89">Time vs. main</text>',
        f'<text x="{origin}" y="89" text-anchor="middle">0%</text>',
        '<text x="608" y="89">Sum of TTFT</text><g class="v">',
        '<text x="459" y="89">Total</text><text x="552" y="89">Median</text>',
        '<text x="835" y="89">Main</text><text x="952" y="89">4 states</text></g></g>',
        f'<path d="M22 99H965M{origin} 101V{bottom}M582 47V{bottom}" stroke="#bccbd6" style="stroke-width:1"/>',
    ]
    for n, (base, effect, typical, main, four) in enumerate(rows):
        color = "#087e73" if effect <= 0 else "#b44c25"
        label = "0.8.2" if base == 451 else f"#{base}"
        parts.append(
            f'<g transform="translate(0 {124 + 36 * n})"><text x="22">{label}</text>'
            f'<path d="M{origin} -5h{effect * scale:.1f}" stroke="{color}"/>'
            f'<g class="v"><text x="459">{effect:+.2f}%</text><text x="552">{typical:+.2f}%</text>'
            f'<path d="M608 -11h{main * seconds:.1f}" stroke="#617d97"/>'
            f'<path d="M608 -1h{four * seconds:.1f}" stroke="#087e73"/>'
            f'<text x="835">{main:.2f} s</text><text x="952">{four:.2f} s</text></g></g>'
        )
    parts.append(
        f'<text x="22" y="{bottom + 25}" class="s">Merge order · Left shows changes vs. main by total and median block. '
        "Right shows the median sum over 8 replies for main (blue) and 4 states (green).</text></svg>"
    )
    return "\n".join(parts) + "\n"


def render_parking():
    """Show the same interrupted code replay under each host parking policy."""
    rows = []
    for version in (470, 478):
        for host in (False, True):
            prefix = f"a100-{version}" + ("-host" if host else "")
            groups = public_history(prefix, expert_slots=64)
            # The default archive is a control, reported separately in the tables.
            seconds = [
                median(s[1] for s in groups[arm, setting, slots, 64]) / 1000
                for arm, setting, slots in (
                    ("main", "auto", 1),
                    ("checkpoints", "2", 2),
                    ("checkpoints", "4", 4),
                )
            ]
            rows.append((version, "4 GiB" if host else "Off", seconds))
    limit = ceil(max(max(times) for _, _, times in rows))
    scale = 155 / limit
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 944 337" role="img">',
        "<title>Waiting for the first token across eight coding replies</title>",
        (
            "<desc>One active slot on an A100 PCIe, host parking off or 4 GiB. "
            "All bars start at zero and use the same scale. Shorter is better.</desc>"
        ),
        '<rect width="100%" height="100%" fill="#f7fafc"/>',
        (
            "<style>text{font:16px Arial,sans-serif;fill:#163449;font-variant-numeric:tabular-nums}"
            ".h{font:bold 22px Arial,sans-serif}.s,.s text{font-size:14px;fill:#496578}"
            ".v{text-anchor:end}path{stroke-width:10}</style>"
        ),
        '<text x="24" y="33" class="h">First-token wait across eight coding replies</text>',
        '<text x="24" y="58" class="s">A100 PCIe · One active request · Median sum of TTFT across four replays · Lower is better</text>',
        '<g class="s"><text x="24" y="99">Base</text><text x="95" y="99">Host KV</text>',
        '<text x="181" y="99">Main · 1 state</text><text x="437" y="99">Archive · 2 states</text>',
        '<text x="693" y="99">Archive · 4 states</text></g>',
        '<path d="M24 111H920M24 198H920M24 286H920" stroke="#bdcdd8" style="stroke-width:1"/>',
    ]
    for n, (base, parking, times) in enumerate(rows):
        y = 133 + n * 44
        parts.append(
            f'<g transform="translate(0 {y})"><text x="24" y="5">#{base}</text>'
            f'<text x="95" y="5">{parking}</text>'
        )
        for i, (seconds, color) in enumerate(
            zip(times, ("#587085", "#4266ad", "#08796c"))
        ):
            x = 181 + 256 * i
            parts.append(
                f'<path d="M{x} 0h{seconds * scale:.1f}" stroke="{color}"/>'
                f'<text x="{x + 226}" y="5" class="v">{seconds:.2f} s</text>'
            )
        parts.append("</g>")
    parts.append(
        f'<text x="24" y="316" class="s">The scale runs from 0 to {limit} seconds. '
        "The interrupted stream is excluded. The final request switches tenants.</text></svg>"
    )
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    charts = {
        "rtx4080-refresh.svg": render(*refresh_data()),
        "a100-478-parking.svg": render_parking(),
    }
    for name, chart in charts.items():
        data = chart.encode("utf-8")
        if len(data) >= 5000:
            raise ValueError(f"{name} exceeds the repository size target")
        (ROOT / name).write_bytes(data)
