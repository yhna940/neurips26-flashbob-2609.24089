---
title: FlashBoB, reproduced
emoji: 📐
colorFrom: gray
colorTo: green
sdk: static
app_file: explainer/index.html
pinned: false
license: mit
short_description: Second derivatives through attention, reproduced on an A100
tags:
  - neurips-2026
  - reproducibility
  - modal
---

# FlashBoB reproduction (arXiv 2609.24089)

Independent reproduction of **Table 1 (d=64, A100 80GB)** from
*FlashBoB: I/O-Efficient Exact Backward-over-Backward for Softmax Attention*
([arXiv 2609.24089](https://arxiv.org/abs/2609.24089)), using the authors'
released code ([MingruiLiu-ML-Lab/FlashBoB](https://github.com/MingruiLiu-ML-Lab/FlashBoB)
at `9f54dac`, vendored unmodified in `third_party/FlashBoB`).

- Space (explainer page + this reproduction): [yhna/flashbob-repro-neurips26](https://huggingface.co/spaces/yhna/flashbob-repro-neurips26)
- Kernel package: [yhna/flashbob-kernel](https://huggingface.co/yhna/flashbob-kernel)
- Agent trace: [yhna/agent-trace-flashbob-repro-neurips26](https://huggingface.co/datasets/yhna/agent-trace-flashbob-repro-neurips26)
- Entry point: `reproduce.sh`; summary numbers: [`results.json`](results.json)

## TL;DR

On one A100 80GB (SXM4), with the authors' released code:

- **Every baseline matches Table 10** once the paper's `math` is identified: PyTorch math SDPA and both GradMem HVP kernels land within 3% latency and 4% memory of Table 10 for N>=1,024 (within 25% at the 2 ms cells of N<=512). Every published OOM reproduces: math at N=8,192, and both HVP kernels at N=16,384.
- **FlashBoB is correct and beats every baseline at every length.** It runs to N=32,768 in 4,428 MiB; no other method runs past N=8,192. One extra cell, run on an A100 80GB PCIe, takes it to N=65,536 in 8,856 MiB.
- **FlashBoB itself is faster and leaner than the paper reports.** It takes 0.42-0.45x the published latency at N>=2,048 and 0.66x the published memory at N>=8,192. Its speedups are therefore larger than Table 1: 24x over math at N=4,096 (paper 10.3x) and 8.8x over hvp-s at N=8,192 (paper 3.8x). On the same A100, the paper's PyTorch 2.11 / Triton 3.6 gives identical memory and is only 1-3% faster, so the software version does not explain it; the cause is open.
- **The released benchmark's `math` is not the paper's `math`.** The paper's column is SDPA on the MATH backend (FP32 internally). The released kernel benchmark uses a hand-written BF16 reference that is 2.5x faster, uses half the memory, and still fits at N=8,192 (68 GB). Against that reference FlashBoB is 9.7x faster at N=4,096.
- The pre-registered rule needs every published cell within 20% latency and 15% memory, so the verdict is **inconclusive**. Nothing falsifies the claim; the only cells outside the band are FlashBoB being faster or smaller, plus one sub-2 ms cell at N=256.

![First, what each method keeps in GPU memory for the second backward of attention: PyTorch math stores the N × N attention matrix, while FlashBoB passes small tiles through on-chip memory and keeps two numbers per row. Then the measured peak memory of one second-order step on an A100 80GB as N grows from 256 to 32,768: PyTorch math reaches 34.1 GB at N=4,096 and runs out of memory at N=8,192; FlashBoB stays near 1 GB and finishes N=32,768 in 4.3 GB. At N=4,096 it uses 1.1 GB instead of 34.1 GB and is 24× faster](explainer/hero.gif)

![Two log-log panels over N for PyTorch math, HVP-M, HVP-S, and FlashBoB: peak GPU memory and time per step, our measurements against the paper's values, with out-of-memory marks](explainer/results.svg)

An illustrated walk-through of the method and these results is the page this Space opens on (source in [`explainer/`](explainer/)).

## Takeaway

The claim holds, and then some: FlashBoB beats every baseline at every length and runs well past where they run out of memory. The verdict is "inconclusive" mostly because FlashBoB came out faster and smaller than the paper says, and I still don't know why.

## Why this concept

Attention gets a lot of coverage, but its second derivative, which meta-learning and more advanced optimization methods rely on, rarely does. That gap is what drew me to FlashBoB. What confused me was why FlashAttention's memory trick doesn't simply carry over to the second backward, and what extra state it needs. The page explains why the second backward is expensive: it works through one row by hand to show that only a few numbers per row need to be kept, then shows each tile being rebuilt on chip.

## Claim

On one A100 80GB, with batch 4, 12 heads, head dim 64, a causal mask, and BF16 inputs, FlashBoB computes the exact attention double backward faster than PyTorch math and the GradMem HVP kernels at every length. Math runs out of memory at N=8,192, both HVP kernels at N=16,384, and FlashBoB still runs at N=262,144 (Table 1; Appendix K Table 10).

## Result

<!-- RESULTS:START -->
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
<!-- RESULTS:END -->

Full per-cell detail, skipped cells, and the environment are in [`REPORT.md`](REPORT.md). Raw numbers are in `results/nvidia_a100_sxm4_80gb.json` and per-cell logs in `logs/a100/`.

The FlashBoB cell at N=65,536 was run later, alone, and Modal placed it on an A100 80GB PCIe rather than the SXM4 of the sweep, so it is kept apart (`results/nvidia_a100_80gb_pcie.json`, `logs/a100-pcie/`) and is not part of the verdict. It took 2,657 ms and 8,856 MiB against Table 10's 5,843 ms and 13,488 MiB: 0.45x the time and 0.66x the memory, the same ratios as the SXM4 sweep from N=8,192. The PCIe card has lower memory bandwidth and power limit than the SXM4, so if anything it understates the gap.

## What differs from the paper, and why

### The two `math` references

The released kernel benchmark (`benchmarks/attention`) defines `math` as `softmax(QK^T) V` written with BF16 matmuls. The same repository's model benchmark, and Section 5.3 of the paper, use `F.scaled_dot_product_attention` under `SDPBackend.MATH`, which computes in FP32 for BF16 inputs. `scripts/cell.py` registers the SDPA reference as `math-sdpa` without touching the vendored code, and both are measured. On the A100, only `math-sdpa` reproduces Table 10:

| N | Table 10 `math` | `math-sdpa` | `math-bf16` (released benchmark) |
|---:|---:|---:|---:|
| 1,024 | 17.66 ms / 2,375 MiB | 17.59 ms / 2,417 MiB | 7.15 ms / 1,289 MiB |
| 2,048 | 68.80 ms / 8,957 MiB | 68.55 ms / 9,041 MiB | 26.72 ms / 4,677 MiB |
| 4,096 | 265.67 ms / 34,794 MiB | 265.59 ms / 34,962 MiB | 107.28 ms / 17,793 MiB |
| 8,192 | OOM | OOM | 437.12 ms / 68,290 MiB |

So Table 10's `math` column, and its OOM at N=8,192, describe the SDPA reference. Anyone running the released benchmark gets the lighter BF16 reference, a smaller speedup over math, and no OOM at N=8,192.

### FlashBoB is faster and leaner than Table 10

From N=2,048, FlashBoB's latency is 0.42-0.45x of Table 10, and from N=8,192 its peak is a constant 0.66x, while every baseline in the same harness and process layout matches Table 10. The paper's A100 stack is PyTorch `2.11.0.dev20260123+cu126` and Triton 3.6.0; the released code supports PyTorch 2.8/2.9 and Triton 3.4/3.5, and this run uses 2.9.1 and 3.5.1. To test the software, `scripts/stack_ab_on_modal.py` timed FlashBoB under both stacks back to back on one A100, so the GPU is the same for both (Modal assigned an A100 80GB PCIe): PyTorch 2.9.1 with Triton 3.5.1, against PyTorch 2.11.0 with Triton 3.6.0. The January nightly the paper used is no longer published, so 2.11.0 is the release it led to. Peak memory was identical at every length from N=2,048 to 16,384, and the paper's stack was 1-3% faster, still 0.44-0.45x of Table 10. The software version does not explain the gap. The results are in `results/stack-ab/` and `logs/stack-ab/`, outside the verdict. The released snapshot was uploaded in one commit, so the code that produced Table 10 cannot be compared.

## Reproduce

Needs [`uv`](https://docs.astral.sh/uv/) and a Modal account (`modal token new`).

```bash
./reproduce.sh                                # full sweep on one Modal A100 80GB, about 25 minutes
./reproduce.sh --lengths "4096"               # one length
./reproduce.sh --lengths 65536 --extend       # add a length to the saved sweep
./reproduce.sh --local                        # run on the local NVIDIA GPU instead
./reproduce.sh --check                        # no GPU: personal data, vendored copies, generated files
```

A run writes `results/<gpu>.json`, `logs/`, and `REPORT.md`, and runs `scripts/redact.py` so no home paths, e-mail addresses, or tokens are written. Each (N, method) cell runs in a fresh process. Cells the paper reports as out of memory are launched only at the first such length per method, to test the claim. N>=65,536 is skipped by default because it takes 12 minutes or more per cell.

| path | role |
|---|---|
| `scripts/bench.py` | cell planning, one subprocess per cell |
| `scripts/paper.py` | the published Table 10 values |
| `scripts/cell.py` | runs the vendored benchmark CLI with the `math-sdpa` reference added |
| `scripts/stack_ab_on_modal.py` | FlashBoB under our software stack and the paper's, back to back on one A100 |
| `scripts/run_on_modal.py` | one A100 80GB container for the whole sweep; Triton cache on a Modal Volume |
| `scripts/make_report.py` | verdict rule, `REPORT.md`, and the result block above |
| `scripts/redact.py` | strips personal data from logs and results (`--check` scans tracked files) |
| `results/`, `logs/` | raw results and per-cell logs, one per GPU |
| `third_party/FlashBoB/` | the authors' code, unmodified |
| `explainer/` | the explainer page (static Hugging Face Space), `hero.gif`, and `results.svg`; numbers generated from `results/` |
| `kernel/` | FlashBoB packaged for the Hugging Face `kernels` library, built and published to [`yhna/flashbob-kernel`](https://huggingface.co/yhna/flashbob-kernel) (a model repository: Kernel Hub access is pending); see `kernel/README.md` |

## Verdict rule

Fixed before the A100 run, in `scripts/make_report.py`:

- **falsified**: FlashBoB fails the correctness check, or at N>=1,024 it is slower or larger than the paper's math reference.
- **verified**: on an A100 80GB, every published cell is within 20% latency and 15% peak memory of Table 10, and every published OOM that is launched is out of memory here too.
- **inconclusive**: anything else.

## Limitations

- Only the d=64 A100 half of Table 1. The d=128 half needs a B300.
- N=131,072 and 262,144 (FlashBoB only) were not run, for time: about 50 minutes and 3 hours of A100 per cell. N=65,536 was run once, on a different A100 model (above).
- Latency is the median of 100 iterations in one run. Run-to-run variation is not estimated, as in the paper.
- This uses the released code at `9f54dac`, not the unpublished code behind Table 10.

## License

Code in this repository: MIT (see `LICENSE`). `third_party/FlashBoB`: BSD 3-Clause, copyright the FlashBoB authors (see `third_party/README.md`).
