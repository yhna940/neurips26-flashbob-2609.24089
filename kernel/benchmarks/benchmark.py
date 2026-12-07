"""Second-order attention step on the FlashBoB paper's Table 1 shape.

One step is forward, first backward with create_graph, and the second
backward, as in Table 1 (batch 4, 12 heads, head dim 64, causal, BF16).
The reference is PyTorch SDPA on the MATH backend, the paper's `math` column.

The runner checks allclose(out, reference, atol=1e-2). BF16 second-order
outputs differ from the FP32 math reference by BF16 rounding (about 0.3%
relative L2), so both sides are divided by the reference's largest magnitude:
the check is "max error under 1% of the output scale". N=1024 keeps the math
reference inside an 8 GB GPU.
"""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from kernels.benchmark import Benchmark


def _math(q, k, v, *, is_causal):
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)


class FlashbobBenchmark(Benchmark):
    seq_len = 1024

    def setup(self):
        gen = torch.Generator(device=self.device).manual_seed(0)
        shape = (4, 12, self.seq_len, 64)

        def rand(grad):
            return torch.randn(shape, device=self.device, dtype=torch.bfloat16,
                               generator=gen, requires_grad=grad)

        self.q, self.k, self.v, self.grad_out = (rand(True) for _ in range(4))
        self.bars = tuple(rand(False) for _ in range(3))
        self.scale = self._step(_math)[0].float().abs().max()

    def _step(self, attention):
        out = attention(self.q, self.k, self.v, is_causal=True)
        first = torch.autograd.grad(out, (self.q, self.k, self.v), self.grad_out, create_graph=True)
        return torch.autograd.grad(first, (self.q, self.k, self.v, self.grad_out), self.bars)

    def benchmark_base(self):
        self.out = self._step(self.kernel.sdpa_bob)[0].float() / self.scale

    def verify_base(self) -> torch.Tensor:
        return self._step(_math)[0].float() / self.scale
