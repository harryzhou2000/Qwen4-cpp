## Law 4 Zero-Spill Audit (`cuobjdump`) — 101 target(s), 16094 kernel-arch entries (sm_89)

| Status | Arch | Kernel | File | REGS/cap | SMEM (B) | STACK (B) | LOCAL (B) | STL | LDL |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| FAIL(hot) | `sm_89` | `seppia::kernels::head::pruned::pass1_plane012_b1_kernel<5120, 2>` | `CMakeFiles\seppia_kernels_head.dir\src\kernels\head\pruned_unembed.cu.obj` | 64/255 | 20616 | **8** | **0** | **5** | **12** |
| FAIL(hot) | `sm_89` | `seppia::kernels::dense::s8tc_silu_q8_fused_kernel<(seppia::weights::DenseFormat)13, 1, false, (seppia::kernels::l2::Evict)1>` | `CMakeFiles\seppia_kernels_dense.dir\src\kernels\dense\s8tc_fused.cu.obj` | 40/255 | 4100 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_89` | `seppia::kernels::dense::s8tc_silu_q8_fused_kernel<(seppia::weights::DenseFormat)8, 1, false, (seppia::kernels::l2::Evict)1>` | `CMakeFiles\seppia_kernels_dense.dir\src\kernels\dense\s8tc_fused.cu.obj` | 40/255 | 4100 | **8** | **0** | **1** | **1** |

Summary: **3** hot spill(s), **0** allowlisted cold spill(s), **0** reserved stack frame(s) without local traffic, **16094** total kernel-arch entries checked.

1 target(s) parsed with zero kernel entries (host-only, empty, or stripped object): `CMakeFiles\seppia_kernels_common.dir\src\kernels\common\l2.cu.obj`
