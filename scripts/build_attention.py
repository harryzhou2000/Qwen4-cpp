"""Isolate warp-level matrix loads in the pinned SM89 INT8 KV kernel."""

import argparse
import shutil
import subprocess

from build_prefill import ROOT, RUNTIME, SOURCE

WORK = RUNTIME / "prefill/attention"
OUT = WORK / "csrc"


def transform(code):
    start = code.index(
        "template<int KV_MODE, bool PACKED_KV = false>\n__global__ void __launch_bounds__(128) k_qsa_gqa8_f16tc_iq"
    )
    end = code.index("\n}", start) + 2
    kernel = code[start:end]

    def replace(first, last, body):
        nonlocal kernel
        i = kernel.index(first)
        j = kernel.index(last, i)
        kernel = kernel[:i] + body + kernel[j:]

    kernel = kernel.replace(
        "bool PACKED_KV = false>", "bool PACKED_KV = false, int TILE = 0>"
    )

    def fragment(name, first, last, loc, trans):
        nonlocal kernel
        i = kernel.index(first)
        j = kernel.index(last, i)
        old = kernel[i:j]
        for k in range(4):
            old = old.replace(f"uint32_t {name}{k} =", f"{name}{k} =")
        old = "\n".join("    " + s for s in old.splitlines())
        replace(
            first,
            last,
            f"""            uint32_t {name}0, {name}1, {name}2, {name}3;
            if constexpr (TILE >= 1) {{
                const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared({loc}));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4{trans}.shared.b16 {{%0,%1,%2,%3}}, [%4];"
                    : "=r"({name}0), "=r"({name}1), "=r"({name}2), "=r"({name}3) : "r"(addr) : "memory");
            }} else {{
{old}
            }}
""",
        )

    fragment(
        "a",
        "            uint32_t a0 =",
        "            uint32_t b0 =",
        "&sK[lane & 15][d_base + kk + (lane >> 4) * 8]",
        "",
    )
    fragment(
        "va",
        "            int d0 = d_base + im * 16 + gid,",
        "            mma_m16n8k16_f16(acc_o",
        "&sV[(lane & 7) + (lane >> 4) * 8][d_base + im * 16 + (lane & 8)]",
        ".trans",
    )
    # Each warp loads four whole rows. It can compute its own positions
    # and publish the mask at the existing barrier following the K/V stores.
    replace(
        "        if (tid < 16) {",
        "        // Simultaneous",
        "        if constexpr (TILE < 2) {\n"
        + kernel[
            kernel.index("        if (tid < 16) {") : kernel.index(
                "        // Simultaneous"
            )
        ]
        + "        }\n",
    )
    kernel = kernel.replace(
        "            int pos = s_pos[kt];",
        """            int pos;
            if constexpr (TILE >= 2) {
                const int item = ii + kt;
                pos = -1;
                if (item < i1) {
                    if (grp_ptr == nullptr) pos = item;
                    else if (item >= n_grp_items * 4) pos = tail_start + item - n_grp_items * 4;
                    else {
                        int group = grp_ptr[item >> 2];
                        if (group >= 0) pos = group * 4 + (item & 3);
                    }
                }
                if (pos >= valid_len) pos = -1;
                if (do_tree && pos >= base_pos)
                    pos = base_pos + (int)tree_spec->anc[b][pos - base_pos];
                if (lane == 0) s_pos[kt] = pos;
            } else {
                pos = s_pos[kt];
            }""",
    )
    assert kernel.count("if constexpr (TILE") == 4
    return code[:start] + kernel + code[end:]


def build(mode, fp8=False):
    shutil.copytree(SOURCE, OUT, dirs_exist_ok=True)
    shutil.copyfile(ROOT / "scripts/prefill_expert.cuh", OUT / "prefill_expert.cuh")
    patches = ["prefill", "control", "wide"]
    if fp8:
        if mode != 1:
            raise ValueError("Only the selected matrix loads are paired with FP8")
        shutil.copyfile(ROOT / "scripts/prefill_fp8.cuh", OUT / "prefill_fp8.cuh")
        patches.append("fp8")
    for name in patches:
        subprocess.run(
            ["git", "apply", "--no-index", ROOT / f"scripts/qwen4-{name}.patch"],
            cwd=OUT,
            check=True,
        )
    path = OUT / "kernels_iq_w4.cuh"
    path.write_text(
        transform(path.read_text(encoding="utf8")), encoding="utf8", newline="\n"
    )
    flags = ["nvcc", "-O3", "-std=c++17", "--use_fast_math", "-I.", "-arch=sm_89"]
    if mode == 0:
        cmd = [*flags, ROOT / "scripts/check_attention.cu", "-o", WORK / "check.exe"]
    else:
        path = OUT / "engine_iq.cu"
        code = path.read_text(encoding="utf8")
        key = "k_qsa_gqa8_f16tc_iq<1, true>"
        assert code.count(key) == 1
        code = code.replace(key, f"k_qsa_gqa8_f16tc_iq<1, true, {mode}>")
        path.write_text(code, encoding="utf8", newline="\n")
        exe = "mixed.exe" if fp8 else f"attention{mode}.exe"
        cmd = [
            *flags,
            "engine_iq.cu",
            "-lcublas",
            *(["-lcublasLt"] if fp8 else []),
            "-o",
            WORK / exe,
        ]
    subprocess.run(cmd, cwd=OUT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="0 builds the differential test, 1 and 2 build serving workers",
    )
    parser.add_argument("--fp8", action="store_true")
    build(**vars(parser.parse_args()))
