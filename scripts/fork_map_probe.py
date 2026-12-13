"""Read-only CUDA registration checks on progressively larger Windows GGUF mappings."""

import ctypes as c
import msvcrt
import pathlib
import time

p = next(pathlib.Path("models/UD-IQ4_XS").glob("*00002-of-00002.gguf"))
k = c.WinDLL("kernel32", use_last_error=True)
d = c.WinDLL("nvcuda.dll")
P = c.c_void_p
U = c.c_uint64


def call(n, *args):
    r = getattr(d, n)(*args)
    if r:
        err = c.c_char_p()
        d.cuGetErrorName(r, c.byref(err))
        raise RuntimeError(n, r, err.value)


k.CreateFileMappingW.restype = P
k.MapViewOfFile.restype = P
call("cuInit", 0)
ctx = P()
call("cuDevicePrimaryCtxRetain", c.byref(ctx), 0)
call("cuCtxSetCurrent", ctx)
assert p.stat().st_size == 11520258048 + 192
for size in [65536, 64 << 20, 512 << 20, 2 << 30, 11520258048]:
    mem = (c.c_uint64 * 8)()
    mem[0] = c.sizeof(mem)
    if not k.GlobalMemoryStatusEx(c.byref(mem)):
        raise c.WinError(c.get_last_error())
    headroom = min(mem[2], mem[4])
    if size + (4 << 30) > headroom:
        print("Skipped mapping for insufficient headroom", size)
        continue
    with p.open("rb") as f:
        h = P(
            k.CreateFileMappingW(
                P(msvcrt.get_osfhandle(f.fileno())), None, 2, 0, 0, None
            )
        )
        if not h.value:
            raise c.WinError(c.get_last_error())
        base = P(k.MapViewOfFile(h, 4, 0, 0, c.c_size_t(size + 192)))
        if not base.value:
            raise c.WinError(c.get_last_error())
        ptr = P(base.value + 192)
        registered = False
        try:
            start = time.perf_counter()
            call("cuMemHostRegister_v2", ptr, c.c_size_t(size), 10)
            registered = True
            dev = U()
            call("cuMemHostGetDevicePointer_v2", c.byref(dev), ptr, 0)
            print(
                "mapped",
                size,
                "ms",
                round(1000 * (time.perf_counter() - start), 3),
                "same_address",
                dev.value == ptr.value,
                flush=True,
            )
            m = P()
            code = b""".version 8.0
 .target sm_89
 .address_size 64
 .visible .entry readrows(.param .u64 a,.param .u64 b) {
 .reg .u32 r, x;
 .reg .u64 src,dst,off;
 ld.param.u64 src,[a];
 ld.param.u64 dst,[b];
 mov.u32 r,%tid.x;
 mul.wide.u32 off,r,STRIDE;
 add.u64 src,src,off;
 ld.global.u32 x,[src];
 mul.wide.u32 off,r,4;
 add.u64 dst,dst,off;
 st.global.u32 [dst],x;
 ret;
 }"""
            code = code.replace(b"STRIDE", str((size // 1024) * 4).encode())
            call("cuModuleLoadData", c.byref(m), c.c_char_p(code))
            func = P()
            call("cuModuleGetFunction", c.byref(func), m, c.c_char_p(b"readrows"))
            out = U()
            call("cuMemAlloc_v2", c.byref(out), c.c_size_t(1024))
            args = (P * 2)(c.addressof(dev), c.addressof(out))
            call("cuLaunchKernel", func, 1, 1, 1, 256, 1, 1, 0, None, args, None)
            buf = c.create_string_buffer(1024)
            call("cuMemcpyDtoH_v2", buf, out, c.c_size_t(1024))
            ref = b"".join(
                c.string_at(ptr.value + i * ((size // 1024) * 4), 4) for i in range(256)
            )
            assert buf.raw == ref and len(set(ref)) > 1
            print(
                "GPU kernel matched CPU on 256 strided uint32 reads, canonical IQ4_XS shard 2."
            )
            call("cuMemFree_v2", out)
            call("cuModuleUnload", m)
        finally:
            if registered:
                call("cuMemHostUnregister", ptr)
            k.UnmapViewOfFile(base)
            k.CloseHandle(h)

call("cuCtxSetCurrent", None)
call("cuDevicePrimaryCtxRelease_v2", 0)
