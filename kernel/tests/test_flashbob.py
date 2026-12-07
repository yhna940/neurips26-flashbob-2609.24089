"""Exact second-order attention: FlashBoB against PyTorch's math reference.

The check differentiates attention twice (the backward-over-backward that
Hessian-vector products need) and compares every first- and second-order
output with the same computation through PyTorch SDPA on the MATH backend.
Tolerances follow the upstream benchmark (atol = rtol = 0.08 for BF16).
"""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def reference(q, k, v, *, is_causal):
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=k.shape[1] != q.shape[1])


def second_order(attention, q, k, v, grad_out, bars, **kwargs):
    out = attention(q, k, v, **kwargs)
    first = torch.autograd.grad(out, (q, k, v), grad_out, create_graph=True)
    second = torch.autograd.grad(first, (q, k, v, grad_out), bars)
    return (out, *first, *second)


def make_inputs(device, b, hq, hkv, n, d, dtype=torch.bfloat16, seed=0):
    gen = torch.Generator(device=device).manual_seed(seed)

    def rand(*shape, grad=False):
        return torch.randn(shape, device=device, dtype=dtype, generator=gen, requires_grad=grad)

    q, k, v = rand(b, hq, n, d, grad=True), rand(b, hkv, n, d, grad=True), rand(b, hkv, n, d, grad=True)
    grad_out = rand(b, hq, n, d, grad=True)
    bars = (rand(b, hq, n, d), rand(b, hkv, n, d), rand(b, hkv, n, d))
    return q, k, v, grad_out, bars


@pytest.mark.kernels_ci
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("is_causal", [True, False])
def test_mha_matches_math(flashbob, device, d, is_causal):
    q, k, v, grad_out, bars = make_inputs(device, 2, 4, 4, 256, d)
    got = second_order(flashbob.sdpa_bob, q, k, v, grad_out, bars, is_causal=is_causal)
    want = second_order(reference, q, k, v, grad_out, bars, is_causal=is_causal)
    for a, b in zip(got, want):
        torch.testing.assert_close(a.float(), b.float(), atol=0.08, rtol=0.08)


@pytest.mark.kernels_ci
def test_gqa_matches_math(flashbob, device):
    q, k, v, grad_out, bars = make_inputs(device, 1, 8, 2, 256, 64)
    got = second_order(flashbob.sdpa_bob, q, k, v, grad_out, bars, is_causal=True)
    want = second_order(reference, q, k, v, grad_out, bars, is_causal=True)
    for a, b in zip(got, want):
        torch.testing.assert_close(a.float(), b.float(), atol=0.08, rtol=0.08)
