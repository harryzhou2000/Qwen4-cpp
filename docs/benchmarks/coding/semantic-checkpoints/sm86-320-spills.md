## Law 4 Zero-Spill Audit (`cuobjdump`) — 101 target(s), 16094 kernel-arch entries (sm_86)

| Status | Arch | Kernel | File | REGS/cap | SMEM (B) | STACK (B) | LOCAL (B) | STL | LDL |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| FAIL(hot) | `sm_86` | `seppia::kernels::dense::s8tc_gated_mix_kernel<(seppia::weights::DenseFormat)12, 2, (seppia::kernels::l2::Evict)0, 16>` | `seppia_kernels_dense.dir/src/kernels/dense/s8tc_fused.cu.o` | 48/255 | 4096 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::dense::s8tc_gated_mix_kernel<(seppia::weights::DenseFormat)12, 2, (seppia::kernels::l2::Evict)1, 16>` | `seppia_kernels_dense.dir/src/kernels/dense/s8tc_fused.cu.o` | 48/255 | 4096 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::dense::s8tc_gemv_16r_splitk_fused_kernel<(seppia::weights::DenseFormat)12, 3, false, false, (seppia::kernels::l2::Evict)0>` | `seppia_kernels_dense.dir/src/kernels/dense/s8tc.cu.o` | 48/255 | 2052 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::dense::s8tc_gemv_16r_splitk_fused_kernel<(seppia::weights::DenseFormat)12, 3, false, false, (seppia::kernels::l2::Evict)1>` | `seppia_kernels_dense.dir/src/kernels/dense/s8tc.cu.o` | 48/255 | 2052 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::dense::s8tc_gemv_16r_splitk_fused_kernel<(seppia::weights::DenseFormat)12, 3, true, false, (seppia::kernels::l2::Evict)0>` | `seppia_kernels_dense.dir/src/kernels/dense/s8tc.cu.o` | 48/255 | 2052 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::dense::s8tc_gemv_16r_splitk_fused_kernel<(seppia::weights::DenseFormat)12, 3, true, false, (seppia::kernels::l2::Evict)1>` | `seppia_kernels_dense.dir/src/kernels/dense/s8tc.cu.o` | 48/255 | 2052 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::moe::moe_down_fused_generic_kernel<2304, 1152, 128, (seppia::kernels::ExpertFormat)16, true>` | `seppia_kernels_moe.dir/src/kernels/moe/down.cu.o` | 56/96 | 43332 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::moe::wgemm_generic_kernel<2304, 1152, (seppia::kernels::ExpertFormat)18, (seppia::kernels::moe::detail::WgemmMode)0, false, 2304, 32, false>` | `seppia_kernels_moe.dir/src/kernels/moe/wgemm.cu.o` | 128/128 | 4096 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::moe::wgemm_generic_kernel<2304, 1152, (seppia::kernels::ExpertFormat)18, (seppia::kernels::moe::detail::WgemmMode)0, false, 2304, 32, true>` | `seppia_kernels_moe.dir/src/kernels/moe/wgemm.cu.o` | 128/128 | 4096 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::moe::wgemm_generic_kernel<2304, 1152, (seppia::kernels::ExpertFormat)18, (seppia::kernels::moe::detail::WgemmMode)0, true, 2304, 32, false>` | `seppia_kernels_moe.dir/src/kernels/moe/wgemm.cu.o` | 128/128 | 4096 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::kernels::moe::wgemm_generic_kernel<2304, 1152, (seppia::kernels::ExpertFormat)18, (seppia::kernels::moe::detail::WgemmMode)0, true, 2304, 32, true>` | `seppia_kernels_moe.dir/src/kernels/moe/wgemm.cu.o` | 128/128 | 4096 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::models::qwen4::kernels_q4::hc_post_combine_vec8_kernel<false, true, false, true, false, false, 2>` | `seppia_model_qwen4.dir/src/models/qwen4/kernels/ops.cu.o` | 40/255 | 4 | **8** | **0** | **1** | **1** |
| FAIL(hot) | `sm_86` | `seppia::models::qwen4::kernels_q4::hc_post_combine_vec8_kernel<false, true, false, true, true, false, 2>` | `seppia_model_qwen4.dir/src/models/qwen4/kernels/ops.cu.o` | 40/255 | 4 | **8** | **0** | **1** | **1** |

### Hot spills already at their register budget — no free registers left to spill less (4)

| Arch | Kernel | File | REGS/cap | Threads/block |
|---|---|---|---:|---:|
| `sm_86` | `seppia::kernels::moe::wgemm_generic_kernel<2304, 1152, (seppia::kernels::ExpertFormat)18, (seppia::kernels::moe::detail::WgemmMode)0, false, 2304, 32, false>` | `seppia_kernels_moe.dir/src/kernels/moe/wgemm.cu.o` | 128/128 | 256 |
| `sm_86` | `seppia::kernels::moe::wgemm_generic_kernel<2304, 1152, (seppia::kernels::ExpertFormat)18, (seppia::kernels::moe::detail::WgemmMode)0, false, 2304, 32, true>` | `seppia_kernels_moe.dir/src/kernels/moe/wgemm.cu.o` | 128/128 | 256 |
| `sm_86` | `seppia::kernels::moe::wgemm_generic_kernel<2304, 1152, (seppia::kernels::ExpertFormat)18, (seppia::kernels::moe::detail::WgemmMode)0, true, 2304, 32, false>` | `seppia_kernels_moe.dir/src/kernels/moe/wgemm.cu.o` | 128/128 | 256 |
| `sm_86` | `seppia::kernels::moe::wgemm_generic_kernel<2304, 1152, (seppia::kernels::ExpertFormat)18, (seppia::kernels::moe::detail::WgemmMode)0, true, 2304, 32, true>` | `seppia_kernels_moe.dir/src/kernels/moe/wgemm.cu.o` | 128/128 | 256 |

Summary: **13** hot spill(s), **0** allowlisted cold spill(s), **0** reserved stack frame(s) without local traffic, **16094** total kernel-arch entries checked.
**4** hot spill(s) sit on their `EIATTR_MAXREG_COUNT` budget, so only fewer live values or a wider `__launch_bounds__` (fewer blocks per SM) can clear them.

1 target(s) parsed with zero kernel entries (host-only, empty, or stripped object): `seppia_kernels_common.dir/src/kernels/common/l2.cu.o`
