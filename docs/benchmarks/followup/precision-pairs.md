# Seppia IQ4 HumanEval precision controls

Each score counts first-attempt passes out of 164. Changes compare raw completion hashes. Gains and losses list task IDs. The two-sided exact McNemar p-values are descriptive, without correction for multiple comparisons. See [protocol and interpretation](precision.md).

## Release defaults, relative to FP8 dense and FP8 KV (DFlash2 follows dense)

| Mode | Comparison | Passes | Text changes | Gains | Losses | p |
|---|---|---:|---:|---|---|---:|
| plain-0 | bf16 dense, fp8 KV | 149 → 153 | 61 | 83, 113, 118, 129, 132 | 75 | 0.219 |
| plain-0 | fp8 dense, bf16 KV | 149 → 153 | 60 | 83, 101, 108, 113, 129, 132 | 12, 134 | 0.289 |
| plain-0 | bf16 dense, bf16 KV | 149 → 153 | 71 | 108, 113, 118, 129 | – | 0.125 |
| dflash2-7 | bf16 dense, fp8 KV | 148 → 155 | 67 | 12, 75, 81, 108, 118, 132, 147 | – | 0.016 |
| dflash2-7 | fp8 dense, bf16 KV | 148 → 148 | 65 | 83, 108 | 3, 134 | 1.000 |
| dflash2-7 | bf16 dense, bf16 KV | 148 → 152 | 64 | 12, 75, 81, 83, 147 | 84 | 0.219 |
| mtp-3 | bf16 dense, fp8 KV | 149 → 152 | 66 | 12, 75, 81, 93, 101 | 89, 147 | 0.453 |
| mtp-3 | fp8 dense, bf16 KV | 149 → 151 | 63 | 75, 83, 93 | 3 | 0.625 |
| mtp-3 | bf16 dense, bf16 KV | 149 → 152 | 63 | 12, 81, 83, 118 | 84 | 0.375 |

## DFlash2 with explicit precision controls

| Mode | Comparison | Passes | Text changes | Gains | Losses | p |
|---|---|---:|---:|---|---|---:|
| dflash2-7 | fp8 KV, INT8 draft, FP8 → BF16 dense | 148 → 154 | 69 | 12, 75, 81, 108, 118, 147 | – | 0.031 |
| dflash2-7 | fp8 KV, FP8 dense, INT8 → BF16 draft | 148 → 148 | 8 | – | – | 1.000 |
| dflash2-7 | fp8 KV, BF16 dense, INT8 → BF16 draft | 154 → 155 | 11 | 132 | – | 1.000 |
| dflash2-7 | bf16 KV, INT8 draft, FP8 → BF16 dense | 148 → 153 | 62 | 3, 12, 75, 81, 118, 134, 147 | 84, 108 | 0.180 |
| dflash2-7 | bf16 KV, FP8 dense, INT8 → BF16 draft | 148 → 150 | 16 | 93, 134, 147 | 108 | 0.625 |
| dflash2-7 | bf16 KV, BF16 dense, INT8 → BF16 draft | 153 → 152 | 9 | – | 118 | 1.000 |

## Source builds, FP8 dense and FP8 KV

| Mode | Comparison | Passes | Text changes | Gains | Losses | p |
|---|---|---:|---:|---|---|---:|
| plain-0 | Release → local stock | 149 → 149 | 0 | – | – | 1.000 |
| plain-0 | Local stock → bf16prefill | 149 → 153 | 72 | 83, 93, 101, 113, 118, 129 | 39, 67 | 0.289 |
| dflash2-7 | Release → local stock | 148 → 148 | 0 | – | – | 1.000 |
| dflash2-7 | Local stock → bf16prefill | 148 → 151 | 56 | 75, 83, 93, 147 | 39 | 0.375 |
| dflash2-7 | Local stock → snap32 | 148 → 149 | 35 | 75, 147 | 129 | 1.000 |
| mtp-3 | Release → local stock | 149 → 149 | 0 | – | – | 1.000 |
| mtp-3 | Local stock → bf16prefill | 149 → 151 | 62 | 75, 108, 130 | 67 | 0.625 |
| mtp-3 | Local stock → snap32 | 149 → 151 | 32 | 75, 93 | – | 0.500 |

## BF16 PLE projections only, FP8 target KV and INT8 DFlash2 draft

| Mode | Comparison | Passes | Text changes | Gains | Losses | p |
|---|---|---:|---:|---|---|---:|
| plain-0 | Local stock → BF16 PLE only | 149 → 153 | 61 | 83, 113, 118, 129, 132 | 75 | 0.219 |
| plain-0 | BF16 PLE only → BF16 dense | 153 → 153 | 0 | – | – | 1.000 |
| dflash2-7 | Local stock → BF16 PLE only | 148 → 154 | 69 | 12, 75, 81, 108, 118, 147 | – | 0.031 |
| dflash2-7 | BF16 PLE only → BF16 dense | 154 → 154 | 0 | – | – | 1.000 |
| mtp-3 | Local stock → BF16 PLE only | 149 → 152 | 66 | 12, 75, 81, 93, 101 | 89, 147 | 0.453 |
| mtp-3 | BF16 PLE only → BF16 dense | 152 → 152 | 1 | – | – | 1.000 |

## Speculation relative to plain at the same precision

| Mode | Comparison | Passes | Text changes | Gains | Losses | p |
|---|---|---:|---:|---|---|---:|
| dflash2-7 | fp8 dense, fp8 KV | 149 → 148 | 45 | 113, 129 | 12, 75, 147 | 1.000 |
| mtp-3 | fp8 dense, fp8 KV | 149 → 149 | 47 | 113, 129 | 12, 75 | 1.000 |
| dflash2-7 | bf16 dense, fp8 KV | 153 → 155 | 55 | 75, 81, 108 | 83 | 0.625 |
| mtp-3 | bf16 dense, fp8 KV | 153 → 152 | 54 | 75, 81, 93, 101 | 83, 89, 118, 132, 147 | 1.000 |
| dflash2-7 | fp8 dense, bf16 KV | 153 → 148 | 40 | – | 3, 75, 101, 132, 147 | 0.062 |
| mtp-3 | fp8 dense, bf16 KV | 153 → 151 | 36 | 93, 134 | 3, 101, 108, 132 | 0.688 |
| dflash2-7 | bf16 dense, bf16 KV | 153 → 152 | 55 | 81, 83 | 84, 108, 118 | 1.000 |
| mtp-3 | bf16 dense, bf16 KV | 153 → 152 | 48 | 81, 83 | 75, 84, 108 | 1.000 |
| dflash2-7 | Local stock plain → stock | 149 → 148 | 45 | 113, 129 | 12, 75, 147 | 1.000 |
| mtp-3 | Local stock plain → stock | 149 → 149 | 47 | 113, 129 | 12, 75 | 1.000 |
| dflash2-7 | Local stock plain → snap32 | 149 → 149 | 54 | 113 | 12 | 1.000 |
| mtp-3 | Local stock plain → snap32 | 149 → 151 | 49 | 93, 113, 129 | 12 | 0.625 |
