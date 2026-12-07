# Kernel package

This folder packages FlashBoB for the Hugging Face [`kernels`](https://github.com/huggingface/kernels) library.

The build is published as a plain Hugging Face model repository, [`yhna/flashbob-kernel`](https://huggingface.co/yhna/flashbob-kernel), and loaded with `get_local_kernel`:

```python
from pathlib import Path
from huggingface_hub import snapshot_download
from kernels import get_local_kernel

flashbob = get_local_kernel(Path(snapshot_download("yhna/flashbob-kernel")))
```

It is not on the Kernel Hub. Since `kernels` 0.14, `get_kernel` loads only `kernel`-type repositories, and creating one needs Kernel Hub publisher access, which this account does not have yet. The configuration here is ready for it: once access is granted, `kernel-builder build-and-upload` publishes to `yhna/flashbob` (`build.toml`), and `get_kernel("yhna/flashbob", version=1, trust_remote_code=True)` works.

| path | role |
|---|---|
| `torch-ext/flashbob/` | the kernel package, generated from `third_party/FlashBoB/src/bob` by `sync_from_vendor.py` |
| `sync_from_vendor.py` | regenerates `torch-ext/flashbob/` (`--check` fails if it is stale) |
| `build.toml`, `flake.nix`, `flake.lock` | `kernel-builder` configuration, pinned to kernels v0.19.1 |
| `tests/` | second-order correctness against PyTorch's math SDPA |
| `benchmarks/benchmark.py` | `kernels benchmark` workload on the Table 1 shape |
| `CARD.md` | the model card of the Hub repository |
| `upload.py` | uploads `build/` and the card to the Hub repository |

## Build

Build without installing Nix, inside the official builder image. The kernel must sit in a git checkout, because the build records the commit. FlashBoB is pure Triton, so the build is a single `torch-cuda` variant and takes a few minutes:

```bash
docker run --rm -v "$PWD:/work" -w /work/kernel ghcr.io/huggingface/kernel-builder-job:latest bash -c '
  nix profile add github:huggingface/kernels/v0.19.1#packages.x86_64-linux.kernel-builder
  cachix use huggingface
  git config --global --add safe.directory "*"
  kernel-builder build-and-copy -L'
```

## Test and upload

Test the build exactly as users load it. `FLASHBOB_KERNEL_DIR` points the tests at a local folder; without it they download `yhna/flashbob-kernel`:

```bash
FLASHBOB_KERNEL_DIR=$PWD/kernel uv run --with kernels==0.19.1 --with pytest pytest kernel/tests
```

Upload (needs `hf auth login`; the repository is created private): `uv run --with huggingface_hub python kernel/upload.py`.
