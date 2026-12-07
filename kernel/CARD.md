---
library_name: kernels
license: bsd-3-clause
tags:
  - kernels
  - attention
  - second-order
  - triton
---

# FlashBoB: exact backward-over-backward for softmax attention

Triton kernels for the **second backward pass through scaled dot-product attention**, the step that Hessian-vector products, Sophia-H style optimizers, and other second-order methods need. FlashBoB computes it exactly without materializing the N x N attention matrix, so memory grows linearly in sequence length.

Paper: [FlashBoB: I/O-Efficient Exact Backward-over-Backward for Softmax Attention](https://arxiv.org/abs/2609.24089). Kernels by the paper's authors, [MingruiLiu-ML-Lab/FlashBoB](https://github.com/MingruiLiu-ML-Lab/FlashBoB) at `9f54dac` (BSD 3-Clause), repackaged for the `kernels` library.

## Usage

This is a plain model repository, not a Kernel Hub (`kernel`-type) repository, so `kernels.get_kernel` cannot load it; download it and load it with `get_local_kernel` (tested with `kernels` 0.19.1). The kernel is pure Triton, so a single build, `build/torch-cuda`, is not tied to one PyTorch or CUDA version; it was tested with PyTorch 2.14.1 and CUDA 13.0.

```python
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from kernels import get_local_kernel

flashbob = get_local_kernel(Path(snapshot_download("yhna/flashbob-kernel")))

q, k, v = (torch.randn(4, 12, 4096, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
out = flashbob.sdpa_bob(q, k, v, is_causal=True)          # drop-in for F.scaled_dot_product_attention

loss = out.float().square().mean()
grads = torch.autograd.grad(loss, (q, k, v), create_graph=True)
hvp = torch.autograd.grad(grads, (q, k, v), [torch.randn_like(g) for g in grads])  # second backward runs FlashBoB
```

`sdpa_bob(q, k, v, *, is_causal=False, scale=None, window_size=0, q_offset=None, k_offset=0)` takes `[B, H, N, D]` tensors in FP16 or BF16 with head dim 32, 64, or 128. It supports square multi-head attention, grouped-query and multi-query attention, and causal sliding windows.

## Measured (A100 80GB, Table 1 shape)

Batch 4, 12 heads, head dim 64, causal, BF16. One step is forward, first backward, and second backward. Median of 100 iterations.

| N | FlashBoB ms | PyTorch math SDPA ms | FlashBoB peak MiB | math peak MiB |
|---:|---:|---:|---:|---:|
| 1,024 | 1.66 | 17.59 | 293 | 2,417 |
| 4,096 | 11.01 | 265.59 | 1,122 | 34,962 |
| 8,192 | 40.30 | out of memory | 1,107 | — |
| 32,768 | 604.06 | out of memory | 4,428 | — |

Numbers come from an independent reproduction of the paper's Table 1 on Modal. FlashBoB was faster and leaner than the paper reports; see the reproduction for the full table and method.

## Differences from upstream

- Imports of `bob` are relative, as the Hub requires.
- Rectangular attention (unequal query and key lengths) always uses upstream's PyTorch fallback, because the flash-attn fast path would add a dependency the Hub does not allow. Square, GQA, and MQA paths are unchanged.

## License

BSD 3-Clause, copyright Anthony Givans, Michael Crawshaw, and Mingrui Liu.
