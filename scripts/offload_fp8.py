"""Build an additional NVFP4 error diagnostic from the existing SM89 L0 test.

Run in a Windows MSVC/Ninja shell. Keep the original binary, thresholds and
test cases intact. The observer uses the suite's existing E4M3 row reference.
"""

import argparse
import subprocess
from pathlib import Path


def swap(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"Expected one match for {old!r}")
    return src.replace(old, new)


def observer(src):
    start = src.index("    const auto w13_codes = w13.codes->download();")
    end = src.index("    std::vector<float> got_a, got_d;", start)
    oracle = src[start:end]
    start = src.index("bool test_qwen4_nvfp4_suite(")
    end = src.index("    for (int tokens : {64, 200, 600})", start)
    code = src[start:end]
    anchor = "    auto run_prefill_mode = [&](int tokens, int mode) {"
    code = swap(
        code,
        anchor,
        "    constexpr bool is_fp8 = true;\n"
        + oracle
        + anchor
        + """
        std::vector<double> qx, gx, ux, gr0, ur0, xonly, both;
        const auto activate = [](double g, double u) {
            double v = rbf(g);
            return v / (1.0 + std::exp(-v)) * rbf(u);
        };""",
    )
    anchor = "            moe::quantize_fp8(d_act.get(),"
    code = swap(
        code,
        anchor,
        """            // Read the actual E4M3 operand only in the diagnostic binary.
            ctx.sync();
            const auto raw_x = d_xq.download();
            const auto scales_x = d_xs.download();
            for (size_t j = 0; j < raw_x.size(); ++j)
                qx.push_back(double(fp8_e4m3_to_f32(raw_x[j])) * scales_x[j / k_q4.hidden]);
"""
        + anchor,
    )
    anchor = "                    const double gv = rbf(g);"
    code = swap(
        code,
        anchor,
        """                    if (mode == 1) {
                        row_exact(w13_codes, w13_scales, w13_factor, w13.fmt, 2*k_q4.inter,
                                  k_q4.hidden, e, 2*i, gr0, gx);
                        row_exact(w13_codes, w13_scales, w13_factor, w13.fmt, 2*k_q4.inter,
                                  k_q4.hidden, e, 2*i+1, ur0, ux);
                        double a = 0, b = 0, c = 0, d = 0;
                        for (int h = 0; h < k_q4.hidden; ++h) {
                            double xh = qx[size_t(t)*k_q4.hidden + h];
                            a += gr[h]*xh;
                            b += ur[h]*xh;
                            c += gx[h]*xh;
                            d += ux[h]*xh;
                        }
                        xonly.push_back(activate(a,b));
                        both.push_back(activate(c,d));
                    }
"""
        + anchor,
    )
    anchor = "        const double l2_a = rel_l2(got_a, ref_a);"
    code = swap(
        code,
        anchor,
        r"""        if (mode == 1) {
            std::printf("PROBE,%d,%zu,%.9f,%.9f,%.9f\n", tokens, got_a.size(),
                        rel_l2(got_a, ref_a), rel_l2(got_a, xonly), rel_l2(got_a, both));
        }
"""
        + anchor,
    )
    return src[:start] + code + src[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    src = parser.parse_args().source.resolve()
    target = "test_kernels_moe_experts"
    build = src / "build/sm89"
    original = src / "tests/l0/kernels_moe_experts.cpp"
    probe = build / "fp8_probe.cpp"
    probe.write_text(observer(original.read_text(encoding="utf8")), encoding="utf8")
    lines = subprocess.check_output(
        ["ninja", "-t", "commands", target], cwd=build, text=True
    ).splitlines()
    (compile_cmd,) = [s for s in lines if "-c " + str(original) in s]
    (link,) = [s for s in lines if "/out:" + target + ".exe" in s]
    obj = rf"CMakeFiles\{target}.dir\tests\l0\kernels_moe_experts.cpp.obj"
    compile_cmd = swap(compile_cmd, str(original), f'/I"{original.parent}" "{probe}"')
    compile_cmd = compile_cmd.replace("/showIncludes ", "")
    subprocess.run(swap(compile_cmd, obj, "fp8_probe.obj"), cwd=build, check=True)
    link = swap(link, obj, "fp8_probe.obj").replace(":" + target + ".", ":fp8_probe.")
    subprocess.run(link, cwd=build, check=True)


if __name__ == "__main__":
    main()
