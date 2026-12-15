"""Build a separate Linux KV pressure probe from an existing Seppia Ninja build.

The model sees a smaller free-memory value only at its three KV reservation
queries. VMM operations, page rounding, graph invalidation and inference are
unchanged. This never allocates a ballast buffer or modifies the checkout.
"""

import argparse
import shlex
import subprocess
from pathlib import Path


def instrument(source, slack):
    grow = "void Qwen4Runtime::grow_kv_mapped(int target_tokens) {"
    shrink = "void Qwen4Runtime::shrink_kv_mapped(int target_tokens) {"
    end = "bool Qwen4Runtime::can_use_pruned_unembed() const noexcept {"
    query = "CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));"
    limit = """
    auto limit_free = [&](std::size_t physical) {
        std::size_t mapped = 0;
        for (const auto& mp : weights_->moe_cache_planes) mapped += mp.heap.mapped_bytes();
        for (int f = 0; f < state_->num_full; ++f) {
            const auto i = static_cast<std::size_t>(f);
            mapped += state_->kv_k_heaps[i].mapped_bytes() + state_->kv_v_heaps[i].mapped_bytes()
                    + state_->kv_aux_heaps[i].mapped_bytes() + state_->qsa_pool_heaps[i].mapped_bytes();
        }
        if (!probe_limit) probe_limit = mapped + (std::size_t{SLACK} << 20);
        const auto available = std::min(physical, mapped < probe_limit ? probe_limit - mapped : 0);
        std::fprintf(stderr, "PR223 mapped=%zu limit=%zu physical_free=%zu simulated_free=%zu\\n",
                     mapped, probe_limit, physical, available);
        return available;
    };
""".replace("SLACK", str(slack))
    a, b, c = (source.index(marker) for marker in (grow, shrink, end))
    if source[a:b].count(query) != 2 or source[b:c].count(query) != 1:
        raise ValueError("Unexpected KV query sites")
    body = source[a:c].replace(
        query, query + "\n        free_bytes = limit_free(free_bytes);"
    )
    body = body.replace(grow, grow + limit).replace(shrink, shrink + limit)
    return source[:a] + "static std::size_t probe_limit = 0;\n" + body + source[c:]


def build(directory, slack):
    directory = directory.resolve(strict=True)
    lines = subprocess.check_output(
        ["ninja", "-t", "commands", "seppia"], cwd=directory, text=True
    ).splitlines()
    (compile_cmd,) = [
        s for s in lines if " -c " in s and s.endswith("/models/qwen4/qwen4.cpp")
    ]
    (link_cmd,) = [s for s in lines if " -o seppia " in s]
    cc = shlex.split(compile_cmd)
    original = Path(cc[-1])
    probe = directory / "kv_pressure.cpp"
    probe.write_text(instrument(original.read_text(), slack))
    for flag, out in (
        ("-o", "kv_pressure.o"),
        ("-MF", "kv_pressure.d"),
        ("-MT", "kv_pressure.o"),
    ):
        cc[cc.index(flag) + 1] = out
    cc[-1:] = ["-I" + str(original.parent), str(probe)]
    subprocess.run(cc, cwd=directory, check=True)
    if not link_cmd.startswith(": && ") or not link_cmd.endswith(" && :"):
        raise ValueError("Unexpected Ninja link command")
    link = shlex.split(link_cmd[5:-5].replace(r"\$ORIGIN", "$ORIGIN"))
    i = link.index("-o")
    link[i : i + 2] = ["kv_pressure.o", "-o", "seppia-pressure"]
    subprocess.run(link, cwd=directory, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("--slack-mib", type=int, default=320)
    args = parser.parse_args()
    if args.slack_mib <= 0:
        parser.error("Slack must be positive")
    build(args.build_dir, args.slack_mib)
