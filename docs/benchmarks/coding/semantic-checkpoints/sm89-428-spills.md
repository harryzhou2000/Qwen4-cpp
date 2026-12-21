## Law 4 Zero-Spill Audit (`cuobjdump`) — 114 target(s), 17254 kernel-arch entries (sm_89)

| Status | Arch | Kernel | File | REGS/cap | SMEM (B) | STACK (B) | LOCAL (B) | STL | LDL |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| FAIL(hot) | `sm_89` | `seppia::kernels::head::pruned::pass1_plane012_b1_kernel<5120, 2>` | `CMakeFiles\seppia_kernels_head.dir\src\kernels\head\pruned_unembed.cu.obj` | 64/255 | 20616 | **8** | **0** | **5** | **12** |

Summary: **1** hot spill(s), **0** allowlisted cold spill(s), **0** reserved stack frame(s) without local traffic, **17254** total kernel-arch entries checked.

1 target(s) parsed with zero kernel entries (host-only, empty, or stripped object): `CMakeFiles\seppia_kernels_common.dir\src\kernels\common\l2.cu.obj`
