#!/usr/bin/env python3
"""Benchmark FlashBoB Table 1 (A100 d=64 panel, Appendix K Table 10).

Shape: batch 4, 12 heads, head dim 64, causal, BF16 inputs. Protocol from
Appendix B: 25 warmup and 100 timed iterations, median CUDA-event latency,
peak from torch.cuda.max_memory_allocated. Each (N, backend) cell runs in a
fresh process through cell.py, so an out-of-memory cell cannot affect the next.

Backends:
- math-sdpa: PyTorch SDPA on the MATH backend, the paper's `math` column
- math-bf16: the hand-written BF16 reference that the released benchmark calls `math`
- hvp-m, hvp-s: GradMem manual and semi-manual HVP kernels
- bob: FlashBoB

Cells the paper reports as out of memory are launched only at the first such
length per backend, to test the OOM claim; longer lengths are skipped. On a
GPU smaller than 80GB, cells whose published peak cannot fit are skipped too.

Writes results/<gpu>.json and one log + CSV per cell under logs/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

from paper import PAPER

ROOT = Path(__file__).resolve().parent.parent  # repository root
VENDOR = ROOT / "third_party" / "FlashBoB"
RESULTS = ROOT / "results"
LOGS = Path(os.environ.get("FLASHBOB_LOG_DIR", ROOT / "logs"))
SHA = "9f54dac36cc85e873f52a027421509fb1f324944"

# Our name -> name in the vendored benchmark CLI.
BACKEND_CODE = {
    "math-sdpa": "math-sdpa",
    "math-bf16": "math",
    "hvp-m": "hvp-manual",
    "hvp-s": "hvp-semi-manual",
    "bob": "bob",
}
BACKEND_ORDER = tuple(BACKEND_CODE)
# The paper has no math-bf16 column; it borrows the math OOM boundary for skipping.
PAPER_COLUMN = {name: name for name in BACKEND_ORDER} | {"math-bf16": "math-sdpa"}

# N=65536 alone is ~12 minutes of A100 time (5.8 s x 125 calls); longer
# lengths take hours. Pass --lengths to run them.
DEFAULT_LENGTHS = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)

# FlashBoB autotunes ~200 Triton configs in a fresh process before its first
# timed call (upstream records 1,909 s at N=32768 when cold). Timing excludes
# it as warmup, but the cell timeout must allow it. A warm Triton cache
# (TRITON_CACHE_DIR with TRITON_CACHE_AUTOTUNING=1) skips the tuning.
BOB_AUTOTUNE_ALLOWANCE_S = int(os.environ.get("FLASHBOB_AUTOTUNE_ALLOWANCE_S", 45 * 60))


def paper_cell(n: int, backend: str) -> tuple[float, float] | None:
    """The published (ms, MiB) for this cell; None for OOM or no column."""
    if backend == "math-bf16":
        return None
    return PAPER[n][backend]


def nvidia_smi(field: str) -> str | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = proc.stdout.strip().splitlines() if proc.returncode == 0 else []
    return lines[0].strip() if lines else None


def skip_reason(n: int, backend: str, device_mib: float) -> str | None:
    """Return why a cell is not launched, or None to launch it."""
    column = PAPER_COLUMN[backend]
    cell = PAPER[n][column]
    if cell is None:
        last_ok = max((m for m in PAPER if PAPER[m][column] is not None), default=None)
        first_oom = min((m for m in PAPER if last_ok is not None and m > last_ok), default=None)
        if n == first_oom:
            return None  # first published OOM length: launch it to test the claim
        return "Table 10 reports OOM at a shorter length"
    margin = 2.0 if backend == "bob" else 1.15
    if cell[1] > device_mib * margin:
        return f"Table 10 peak {cell[1]:.0f} MiB does not fit this GPU ({device_mib:.0f} MiB)"
    return None


def check_enabled(n: int, device_mib: float) -> bool:
    """Keep the correctness reference live where Appendix B says the sweep did.

    The d=64 A100 sweep retains the math reference outputs for N<=4096. On a
    smaller GPU, the check is limited to lengths where that reference fits.
    """
    cell = PAPER[n]["math-sdpa"]
    return n <= 4096 and cell is not None and cell[1] <= device_mib * 0.90


def cell_timeout(n: int, backend: str, warmup: int, iters: int) -> int:
    """Four times the Table 10 duration plus a compile allowance."""
    allowance = BOB_AUTOTUNE_ALLOWANCE_S if backend == "bob" else 180
    cell = PAPER[n][PAPER_COLUMN[backend]]
    if cell is None:
        return allowance
    expected_s = cell[0] / 1000.0 * max(1, warmup + iters)
    if backend == "bob":
        return int(expected_s * 4 + allowance)
    return int(min(12 * 60, max(180, expected_s * 4 + 180)))


def _text(value: object) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def run_cell(n: int, backend: str, warmup: int, iters: int, do_check: bool, timeout_s: int) -> dict:
    tag = f"n{n}-{backend}"
    csv_path = LOGS / f"{tag}.csv"
    log_path = LOGS / f"{tag}.log"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "cell.py"),
        "--mode", "square", "--n", str(n), "--d", "64", "--b", "4", "--h", "12",
        "--dtype", "bf16", "--device", "cuda", "--order", "second",
        "--backends", BACKEND_CODE[backend],
        "--warmup", str(warmup), "--iters", str(iters),
        "--csv", str(csv_path),
        "--check" if do_check else "--no-check",
    ]
    print(f"RUN {tag} check={do_check} timeout={timeout_s}s", flush=True)
    try:
        proc = subprocess.run(cmd, cwd=VENDOR, env={**os.environ, "PYTHONUNBUFFERED": "1"},
                              capture_output=True, text=True, timeout=timeout_s, check=False)
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        proc, timed_out = exc, True
    stdout, stderr = _text(proc.stdout), _text(proc.stderr)
    log_path.write_text(stdout + "\n" + stderr, encoding="utf-8")

    cell = paper_cell(n, backend)
    row: dict = {
        "N": n,
        "backend": backend,
        "check": do_check,
        "log": log_path.name,
        "paper_ms": cell[0] if cell else None,
        "paper_peak_mib": cell[1] if cell else None,
        "paper_status": "not in paper" if backend == "math-bf16" else ("ok" if cell else "OOM"),
    }
    text = (stdout + stderr).lower()
    if timed_out:
        row.update(status="timeout", error=f"exceeded {timeout_s}s")
    elif proc.returncode != 0:
        if "out of memory" in text or "outofmemory" in text:
            status = "oom"
        elif "failed the correctness check" in text:
            status = "correctness_fail"
        else:
            status = "error"
        tail = (stderr or stdout).strip().splitlines()
        row.update(status=status, error=tail[-1] if tail else f"exit {proc.returncode}")
    elif not csv_path.is_file():
        row.update(status="error", error="exited 0 without a CSV")
    else:
        with csv_path.open(encoding="utf-8") as handle:
            measured = list(csv.DictReader(handle))[-1]
        row["status"] = measured.get("status") or "ok"
        row["error"] = measured.get("error") or None
        for key in ("ms", "ms_p20", "ms_p80", "peak_mib"):
            if measured.get(key):
                row[key] = float(measured[key])
        errors = {
            key: float(value) for key, value in measured.items()
            if value and (key.endswith("_max_abs") or key.endswith("_l2_rel"))
        }
        if errors:
            row["errors"] = errors
    print(f"DONE {tag} status={row['status']} ms={row.get('ms')} peak={row.get('peak_mib')}", flush=True)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    parser.add_argument("--backends", nargs="+", choices=BACKEND_ORDER, default=list(BACKEND_ORDER))
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    gpu_name = nvidia_smi("name")
    device_mib = float(nvidia_smi("memory.total") or 0)
    if not gpu_name or not device_mib:
        print("nvidia-smi did not report a GPU", file=sys.stderr)
        return 1
    import torch
    import triton

    LOGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"{gpu_name.lower().replace(' ', '_').replace('-', '_')}.json"
    payload = {
        "paper": {
            "arxiv": "2609.24089",
            "table": "Table 1 left panel; Appendix K Table 10",
            "hardware": "NVIDIA A100 80GB",
            "shape": {"batch": 4, "heads": 12, "head_dim": 64, "causal": True, "dtype": "bf16"},
            "protocol": "25 warmup + 100 CUDA-event iterations, median; torch.cuda.max_memory_allocated",
            "software": "PyTorch 2.11.0.dev20260123+cu126, Triton 3.6.0 (Appendix B, Table 7)",
        },
        "env": {
            "gpu_name": gpu_name,
            "device_mib": device_mib,
            "driver": nvidia_smi("driver_version"),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda_torch": torch.version.cuda,
            "flashbob_commit": SHA,
        },
        "setting": {"warmup": args.warmup, "iters": args.iters},
        "rows": [],
        "skipped": [],
    }

    def flush() -> None:
        out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for n in args.lengths:
        if n not in PAPER:
            payload["skipped"].append({"N": n, "backend": "*", "reason": "N is not in Table 10"})
            continue
        for backend in args.backends:
            reason = skip_reason(n, backend, device_mib)
            if reason:
                payload["skipped"].append({"N": n, "backend": backend, "reason": reason})
                print(f"SKIP n={n} {backend}: {reason}", flush=True)
                continue
            payload["rows"].append(run_cell(
                n, backend, args.warmup, args.iters,
                do_check=check_enabled(n, device_mib),
                timeout_s=cell_timeout(n, backend, args.warmup, args.iters),
            ))
            flush()
    flush()
    print(f"wrote {out}", flush=True)
    failed = [row for row in payload["rows"] if row["status"] in {"error", "correctness_fail"}]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
