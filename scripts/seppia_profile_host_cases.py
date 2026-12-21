"""Repeat the Seppia profiler fixtures with short samples in a private PID namespace.

Run from the trusted Seppia checkout. Use the two invocations in explicit-limit.md.
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

SHORT = {"A08", "B11", "B14", "D24", "D25", "D26", "D27", "D28", "D30"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("normal", "private"))
    args = parser.parse_args()
    private = args.mode == "private"
    if (os.getpid() == 1) != private:
        parser.error("Use unshare --pid --fork --mount-proc only for the private group")
    source = Path.cwd() / "scripts"
    if not (source / "test_profile_mem.py").is_file():
        parser.error("Run from the root of a Seppia checkout")
    sys.path.insert(0, str(source))
    from test_profile_mem import (
        build_controls,
        build_host_cases,
        pick_disk_tmp,
        run_case,
    )

    seen = set()
    with tempfile.TemporaryDirectory(dir=pick_disk_tmp()) as tmp:
        root = Path(tmp)
        cases = build_host_cases(root) + build_controls(root, False, 0)
        if len(cases) != 43 or not SHORT.issubset({case.cid for case in cases}):
            raise RuntimeError("Expected the 43 pinned host fixtures")
        for case in cases:
            if (case.cid in SHORT) != private:
                continue
            if (
                case.gpu
                or case.cid in seen
                or private
                and ("--ram-cap" in case.flags or case.cat == "E.Cgroup")
            ):
                raise RuntimeError(f"Unexpected fixture {case.cid}")
            run_case(case, root)
            seen.add(case.cid)
            print("PASS", case.cid, args.mode, flush=True)
    if len(seen) != (len(SHORT) if private else 43 - len(SHORT)):
        raise RuntimeError("Incomplete run")


if __name__ == "__main__":
    main()
