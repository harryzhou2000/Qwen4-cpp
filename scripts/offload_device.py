"""Compare SM89 device code in two trusted Seppia builds with cuobjdump."""

import argparse
import hashlib
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path


def sections(elf):
    # cuobjdump exports little-endian ELF64 cubins. Read code before relocation.
    if elf[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Expected little-endian ELF64")
    base = struct.unpack_from("<Q", elf, 40)[0]
    size, count, strings = struct.unpack_from("<HHH", elf, 58)

    def header(index):
        return struct.unpack_from("<IIQQQQ", elf, base + size * index)

    pool = header(strings)[4]
    for i in range(count):
        name, _, _, _, start, length = header(i)
        label = elf[pool + name : elf.index(0, pool + name)]
        if label.startswith(b".text.") and length:
            if start + length > len(elf):
                raise ValueError("Truncated CUDA section")
            yield label, hashlib.sha256(elf[start : start + length]).digest()


def inspect(exe):
    code = Counter()
    modules = Counter()
    with tempfile.TemporaryDirectory() as work:
        subprocess.run(
            ["cuobjdump", "--extract-elf", "all", exe.resolve(strict=True)],
            cwd=work,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        for path in Path(work).glob("*.sm_89.cubin"):
            elf = path.read_bytes()
            modules[hashlib.sha256(elf).digest()] += 1
            code.update(sections(elf))
    if not code:
        raise ValueError(f"No SM89 device code in {exe}")
    print(exe.name, hashlib.sha256(exe.read_bytes()).hexdigest())
    return modules, code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measured", type=Path)
    parser.add_argument("updated", type=Path)
    args = parser.parse_args()
    old_modules, old = inspect(args.measured)
    new_modules, new = inspect(args.updated)
    print("group                measured  updated  identical")
    for group, a, b in (("modules", old_modules, new_modules), ("code", old, new)):
        print(f"{group:20} {a.total():8} {b.total():8} {(a & b).total():10}")
    for key in (b"moe5cache", b"moe_up_s8tc", b"moe_down_s8tc", b"wgemm_q8_kernel"):
        values = [
            sum(n for (name, _), n in counts.items() if key in name)
            for counts in (old, new, old & new)
        ]
        print(f"{key.decode():20} {values[0]:8} {values[1]:8} {values[2]:10}")
        if not values[0] or len(set(values)) != 1:
            raise ValueError(f"Device code differs for {key.decode()}")
    print("Old sections with no exact match", (old - new).total())
    print(
        "Of these, named nvfp4",
        sum(n for (k, _), n in (old - new).items() if b"nvfp4" in k),
    )


if __name__ == "__main__":
    main()
