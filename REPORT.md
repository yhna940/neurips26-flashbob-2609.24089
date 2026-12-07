# FlashBoB Table 1: NVIDIA A100-SXM4-80GB

Source: `results/nvidia_a100_sxm4_80gb.json`. Rule: see the docstring of `make_report.py`.

## Verdict: inconclusive

- N=256 hvp-s latency +24%
- N=1024 bob latency -36%
- N=2048 bob latency -56%
- N=4096 bob latency -57%
- N=8192 bob latency -58%
- N=8192 bob memory -35%
- N=16384 bob latency -58%
- N=16384 bob memory -34%
- N=32768 bob latency -58%
- N=32768 bob memory -34%

## Results

**Verdict: inconclusive** on NVIDIA A100-SXM4-80GB (PyTorch 2.9.1+cu130, Triton 3.5.1, CUDA 13.0).

Measured vs Table 10; the percentage is measured relative to the paper.

| N | method | paper ms | measured ms | paper MiB | measured MiB |
|---:|---|---:|---:|---:|---:|
| 256 | math-sdpa | 1.82 | 2.09 (+15%) | 212 | 222 (+5%) |
| 256 | math-bf16 | — | 1.74 | — | 137 |
| 256 | hvp-m | 1.58 | 1.84 (+17%) | 114 | 125 (+10%) |
| 256 | hvp-s | 1.66 | 2.06 (+24%) | 116 | 126 (+9%) |
| 256 | bob | 0.94 | 1.10 (+17%) | 95 | 86 (-9%) |
| 512 | math-sdpa | 4.95 | 4.90 (-1%) | 668 | 689 (+3%) |
| 512 | math-bf16 | — | 2.47 | — | 389 |
| 512 | hvp-m | 2.31 | 2.51 (+9%) | 315 | 336 (+7%) |
| 512 | hvp-s | 2.33 | 2.50 (+7%) | 318 | 339 (+7%) |
| 512 | bob | 1.29 | 1.09 (-16%) | 171 | 155 (-9%) |
| 1,024 | math-sdpa | 17.66 | 17.59 (-0%) | 2,375 | 2,417 (+2%) |
| 1,024 | math-bf16 | — | 7.15 | — | 1,289 |
| 1,024 | hvp-m | 7.39 | 7.31 (-1%) | 1,045 | 1,087 (+4%) |
| 1,024 | hvp-s | 6.41 | 6.39 (-0%) | 1,051 | 1,093 (+4%) |
| 1,024 | bob | 2.57 | 1.66 (-36%) | 323 | 293 (-9%) |
| 2,048 | math-sdpa | 68.80 | 68.55 (-0%) | 8,957 | 9,041 (+1%) |
| 2,048 | math-bf16 | — | 26.72 | — | 4,677 |
| 2,048 | hvp-m | 28.34 | 27.59 (-3%) | 3,805 | 3,889 (+2%) |
| 2,048 | hvp-s | 22.73 | 22.36 (-2%) | 3,817 | 3,901 (+2%) |
| 2,048 | bob | 7.53 | 3.35 (-56%) | 630 | 569 (-10%) |
| 4,096 | math-sdpa | 265.67 | 265.59 (-0%) | 34,794 | 34,962 (+0%) |
| 4,096 | math-bf16 | — | 107.28 | — | 17,793 |
| 4,096 | hvp-m | 114.89 | 113.79 (-1%) | 14,521 | 14,689 (+1%) |
| 4,096 | hvp-s | 89.14 | 88.20 (-1%) | 14,546 | 14,714 (+1%) |
| 4,096 | bob | 25.80 | 11.01 (-57%) | 1,243 | 1,122 (-10%) |
| 8,192 | math-sdpa | OOM | OOM | OOM | OOM |
| 8,192 | math-bf16 | — | 437.12 | — | 68,290 |
| 8,192 | hvp-m | 468.93 | 468.10 (-0%) | 55,971 | 55,970 (-0%) |
| 8,192 | hvp-s | 356.84 | 355.48 (-0%) | 56,020 | 56,012 (-0%) |
| 8,192 | bob | 95.11 | 40.30 (-58%) | 1,702 | 1,107 (-35%) |
| 16,384 | hvp-m | OOM | OOM | OOM | OOM |
| 16,384 | hvp-s | OOM | OOM | OOM | OOM |
| 16,384 | bob | 365.73 | 154.56 (-58%) | 3,372 | 2,214 (-34%) |
| 32,768 | bob | 1,449.06 | 604.06 (-58%) | 6,744 | 4,428 (-34%) |

FlashBoB speedup (paper ratio in parentheses):

| N | vs math-sdpa (paper) | vs math-bf16 | vs hvp-s (paper) |
|---:|---:|---:|---:|
| 256 | 1.9x (1.9x) | 1.6x | 1.9x (1.8x) |
| 512 | 4.5x (3.8x) | 2.3x | 2.3x (1.8x) |
| 1,024 | 10.6x (6.9x) | 4.3x | 3.9x (2.5x) |
| 2,048 | 20.5x (9.1x) | 8.0x | 6.7x (3.0x) |
| 4,096 | 24.1x (10.3x) | 9.7x | 8.0x (3.5x) |
| 8,192 | — | 10.8x | 8.8x (3.8x) |
| 16,384 | — | — | — |
| 32,768 | — | — | — |

## Not launched

- N=16,384 math-sdpa: Table 10 reports OOM at a shorter length
- N=16,384 math-bf16: Table 10 reports OOM at a shorter length
- N=32,768 math-sdpa: Table 10 reports OOM at a shorter length
- N=32,768 math-bf16: Table 10 reports OOM at a shorter length
- N=32,768 hvp-m: Table 10 reports OOM at a shorter length
- N=32,768 hvp-s: Table 10 reports OOM at a shorter length

## Environment

- gpu_name: NVIDIA A100-SXM4-80GB
- device_mib: 81920.0
- driver: 620.70.06
- python: 3.12.15
- torch: 2.9.1+cu130
- triton: 3.5.1
- cuda_torch: 13.0
- flashbob_commit: 9f54dac36cc85e873f52a027421509fb1f324944
- warmup / iters: 25 / 100

# FlashBoB Table 1: NVIDIA A100 80GB PCIe

Source: `results/nvidia_a100_80gb_pcie.json`. Rule: see the docstring of `make_report.py`.

## Verdict: inconclusive

- N=65536 bob latency -55%
- N=65536 bob memory -34%

## Results

**Verdict: inconclusive** on NVIDIA A100 80GB PCIe (PyTorch 2.9.1+cu130, Triton 3.5.1, CUDA 13.0).

Measured vs Table 10; the percentage is measured relative to the paper.

| N | method | paper ms | measured ms | paper MiB | measured MiB |
|---:|---|---:|---:|---:|---:|
| 65,536 | bob | 5,843.14 | 2,657.16 (-55%) | 13,488 | 8,856 (-34%) |

FlashBoB speedup (paper ratio in parentheses):

| N | vs math-sdpa (paper) | vs math-bf16 | vs hvp-s (paper) |
|---:|---:|---:|---:|
| 65,536 | — | — | — |

## Not launched

- N=65,536 math-sdpa: Table 10 reports OOM at a shorter length
- N=65,536 math-bf16: Table 10 reports OOM at a shorter length
- N=65,536 hvp-m: Table 10 reports OOM at a shorter length
- N=65,536 hvp-s: Table 10 reports OOM at a shorter length

## Environment

- gpu_name: NVIDIA A100 80GB PCIe
- device_mib: 81920.0
- driver: 620.70.06
- python: 3.12.15
- torch: 2.9.1+cu130
- triton: 3.5.1
- cuda_torch: 13.0
- flashbob_commit: 9f54dac36cc85e873f52a027421509fb1f324944
- warmup / iters: 25 / 100
