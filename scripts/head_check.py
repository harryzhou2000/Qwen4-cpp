"""Check every wide output logit against Seppia's original eight-row Q6_K head."""

import argparse
import json
import re
from types import SimpleNamespace

from build_seppia_controls import SRC
from coding_bench import inputs, run, stream
from prefill_bench import CTX, WORK
from profile_32k_export import write
from seppia_decode import PROFILE, setup


def check(tag, export):
    config = SimpleNamespace(root=WORK, tag=tag, ctx=CTX, stage="main")
    folder = WORK / (tag + "_" + PROFILE)
    if not export:
        data = inputs()

        def configure(cmd, out):
            setup("batch-int8")(cmd, out)
            cmd[0] = str(SRC / "headcheck.exe")
            (out / "settings.json").write_text(json.dumps(cmd), encoding="utf8")

        def request(base, model, out):
            prefix = [{"role": "user", "content": data["32"]}]
            assert stream(base, model, prefix, 1, True)["prompt"] == 32790
            prompt = prefix + [
                {"role": "assistant", "content": "OK"},
                {"role": "user", "content": data["swe"]},
            ]
            row = stream(base, model, prompt, 4096, True)
            assert (row["cached"], row["tokens"]) == (32790, 4096)

        run(config, PROFILE, data, callback=request, configure=configure)
    assert json.loads((folder / "settings.json").read_bytes())[0].endswith(
        "headcheck.exe"
    )
    log = (folder / "server.log").read_text(errors="replace")
    assert "generated=4096" in log
    groups = {16: 0, 32: 0, 64: 0}
    offset = 0
    for m, i, size in re.findall(r"\[head-check\] (\d+) (\d+) (\d+)", log):
        m, i, size = map(int, (m, i, size))
        assert size == 8 * 248320 and i == offset
        if offset == 0:
            width = m
            groups[m] += 1
        assert m == width
        offset = (offset + 8) % m
    assert offset == 0 and all(groups.values()), groups
    rows = [
        {"width": w, "passes": n, "logits": w * n * 248320, "mismatches": 0}
        for w, n in groups.items()
    ]
    print(rows)
    write("hybrid-head.csv", rows)
    fields = ("width", "slices_a", "tiled_a", "tiled_b", "slices_b")
    clocks = [
        dict(zip(fields, s.split(), strict=True))
        for s in re.findall(r"\[head-time\] ([\d .]+)", log)
    ]
    assert [int(r["width"]) for r in clocks] == [16, 32, 64] * groups[64]
    write("hybrid-head-time.csv", clocks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="headcheck")
    p.add_argument("--export-only", action="store_true")
    args = p.parse_args()
    check(args.tag, args.export_only)
