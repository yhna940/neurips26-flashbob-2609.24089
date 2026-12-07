#!/usr/bin/env python3
"""Run one cell of the vendored attention benchmark, with the paper's math reference added.

The released kernel benchmark (`python -m benchmarks.attention`) defines
`math` as a hand-written BF16 matmul + softmax. The paper's Table 10 `math`
column matches PyTorch SDPA forced onto the MATH backend instead, which
computes in FP32 for BF16 inputs (its peak memory matches Table 10 to the
MiB). This wrapper registers that reference as `math-sdpa` and then runs the
vendored CLI unchanged, so the vendored tree stays an exact upstream copy.

Usage: python scripts/cell.py <arguments of python -m benchmarks.attention>
"""

from __future__ import annotations

import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parent.parent / "third_party" / "FlashBoB"
sys.path[:0] = [str(VENDOR / "src"), str(VENDOR)]

import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

from benchmarks.attention import BACKENDS  # noqa: E402
from benchmarks.attention.__main__ import main  # noqa: E402


def sdpa_math(q, k, v, *, is_causal=False, scale=None, window_size=0, q_offset=None, k_offset=0):
    """PyTorch SDPA on the MATH backend: the reference the paper calls `math`."""
    if window_size or q_offset or k_offset:
        raise ValueError("math-sdpa covers dense square attention only")
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale)


BACKENDS["math-sdpa"] = sdpa_math

if __name__ == "__main__":
    main()
