"""Cross the two new live answers, including a prompt-only lookup control."""

import argparse
import json

from coding_bench import inputs
from hybrid_bench import KEYS, TAPES, metrics
from profile_32k_export import write
from replay_django import benchmark, original

ROOT = TAPES / "response"
SOURCES = ("lattice", "path")
CASES = ("path", "tailfork", "lattice", "prompt", "hybrid")


def collect(export):
    ROOT.mkdir(exist_ok=True, parents=True)
    data = None if export else inputs()
    rows = []
    for i, case in enumerate((*SOURCES, *CASES)):
        capture = i < len(SOURCES)
        tag = "capture" if capture else "cross"
        order = (case,) if capture else (*SOURCES, *reversed(SOURCES))
        seppia = case != "hybrid"
        if not export:
            benchmark(case, tag, order, data, ROOT, seppia_variant=seppia)
        profile = ("seppia" if seppia else "qwen4_fast") + "-dflash2-7"
        folder = ROOT / f"{tag}-{case}_{profile}"
        group = json.loads((folder / "rows.json").read_bytes())
        assert tuple(r["source"] for r in group) == order
        counts = (
            metrics(folder)
            if case in ("lattice", "prompt")
            else [dict.fromkeys((*KEYS, "direct"), "")] * len(group)
        )
        for r, c in zip(group, counts, strict=True):
            assert r["engine"] == case and r["tag"] == tag
            assert r["text_sha256"] == original(r["source"])
            r.update(c)
            rows.append(r)
    write("hybrid-cross.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-only", action="store_true")
    collect(p.parse_args().export_only)
