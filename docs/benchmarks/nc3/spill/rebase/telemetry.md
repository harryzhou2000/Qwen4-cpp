# Cached follow-up telemetry

These are the final request lines from each initial Seppia run. The summary uses medians of three runs for resident and 15 GiB cases. All 15 and 8 GiB lines here use the 1 GiB host limit. The full host copies are listed separately in the placement table. See the [individual measurements](coding.csv) and the [medians](README.md). The VRAM value on each line is a device reading at report time.

## Resident target

```text
[seppia:perf] decode_graph=ON(replays=1023) spec_graph=N/A mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=31824 prefilled=8080 generated=1024 accept=0.00/rnd prefill=2.026s decode=6.348s ttft=2.026s total=8.374s vram=19.62/31.99GiB
[seppia:perf] decode_graph=ON(replays=685) spec_graph=N/A mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=64240 prefilled=8079 generated=686 accept=0.00/rnd prefill=2.466s decode=4.438s ttft=2.466s total=6.904s vram=19.62/31.99GiB
```

## Resident with DFlash2

```text
[seppia:perf] decode_graph=N/A spec_graph=ON(replays=484) mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=31824 prefilled=8080 generated=1024 accept=1.19/rnd prefill=2.009s decode=6.192s ttft=2.009s total=8.200s vram=20.82/31.99GiB
[seppia:perf] decode_graph=N/A spec_graph=ON(replays=336) mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=64240 prefilled=8079 generated=686 accept=1.10/rnd prefill=2.469s decode=4.535s ttft=2.469s total=7.004s vram=20.82/31.99GiB
```

## 15 GiB target

```text
[seppia:perf] decode_graph=ON(replays=1023) spec_graph=N/A mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=31824 prefilled=8080 generated=1024 accept=0.00/rnd prefill=5.822s decode=20.621s ttft=5.822s total=26.443s vram=15.70/31.99GiB
[seppia:perf] decode_graph=ON(replays=685) spec_graph=N/A mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=64240 prefilled=8079 generated=686 accept=0.00/rnd prefill=6.999s decode=14.022s ttft=6.999s total=21.021s vram=15.70/31.99GiB
```

## 15 GiB with DFlash2

```text
[seppia:perf] decode_graph=N/A spec_graph=ON(replays=484) mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=31824 prefilled=8080 generated=1024 accept=1.19/rnd prefill=7.457s decode=25.972s ttft=7.457s total=33.429s vram=15.76/31.99GiB
[seppia:perf] decode_graph=N/A spec_graph=ON(replays=336) mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=64240 prefilled=8079 generated=686 accept=1.10/rnd prefill=8.378s decode=17.993s ttft=8.378s total=26.371s vram=15.76/31.99GiB
```

## 8 GiB target

```text
[seppia:perf] decode_graph=ON(replays=1023) spec_graph=N/A mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=31824 prefilled=8080 generated=1024 accept=0.00/rnd prefill=11.675s decode=41.253s ttft=11.675s total=52.929s vram=8.74/31.99GiB
[seppia:perf] decode_graph=ON(replays=685) spec_graph=N/A mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=64240 prefilled=8079 generated=686 accept=0.00/rnd prefill=13.230s decode=27.337s ttft=13.230s total=40.567s vram=8.74/31.99GiB
```

## 8 GiB with DFlash2

```text
[seppia:perf] decode_graph=N/A spec_graph=ON(replays=484) mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=31824 prefilled=8080 generated=1024 accept=1.19/rnd prefill=14.282s decode=52.201s ttft=14.282s total=66.483s vram=8.80/31.99GiB
[seppia:perf] decode_graph=N/A spec_graph=ON(replays=336) mega_graph=N/A wide_suffix=N/A batch_tree=N/A l2_hints=N/A l2_persist=N/A prefill_gemm_pin=N/A sliding_l2_split=N/A moe_mma=N/A kv_format=int8 reuse=checkpoint reused=64240 prefilled=8079 generated=686 accept=1.10/rnd prefill=16.015s decode=35.085s ttft=16.015s total=51.101s vram=8.80/31.99GiB
```
