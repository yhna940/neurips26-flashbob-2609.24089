#!/usr/bin/env python3
"""Run the full Table 1 sweep on one Modal A100 80GB and save the results locally.

    modal run scripts/run_on_modal.py                      # default lengths 256..32768
    modal run scripts/run_on_modal.py --lengths "4096 8192"
    modal run scripts/run_on_modal.py --lengths 65536 --extend   # add cells to the saved sweep

The sweep runs in one container, so every cell is measured on the same GPU.
Benchmark output streams to the terminal while it runs. When the call
returns, results/<gpu>.json and logs/a100/ are replaced with this run's
files, then redact.py and make_report.py run. With --extend, the new rows
are merged into the saved results/<gpu>.json and the new logs are added to
logs/a100/ instead. Modal does not let a run pick the A100 model; if an
--extend run lands on a different one, its results and logs are kept apart
(results/<that gpu>.json, logs/a100-<model>/).

It uses whichever Modal workspace the local CLI is logged in to
(`modal token new`); no token is stored here. Expected cost is under one
A100-hour (about 25 minutes with a warm Triton cache).

FlashBoB autotunes ~200 Triton configs per fresh process. The Triton cache
lives on the Modal Volume `flashbob-triton-cache`, so only the first run pays
for tuning; delete the volume to measure a cold start.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent  # repository root
LOG_DIR = ROOT / "logs" / "a100"
TRITON_CACHE = "/cache/triton"
DEFAULT_LENGTHS = "256 512 1024 2048 4096 8192 16384 32768"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential")
    .pip_install_from_requirements(
        str(ROOT / "env" / "requirements.txt"),
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .add_local_dir(
        str(ROOT),
        remote_path="/root/repro",
        ignore=[".git", ".venv", "**/__pycache__", "**/*.pyc", "results", "logs"],
    )
)

app = modal.App("flashbob-2609-24089", image=image)
cache = modal.Volume.from_name("flashbob-triton-cache", create_if_missing=True)


# Triton compiles autotune candidates on the CPU, so the container gets 8 cores.
# retries=0: a sweep is never re-run silently and billed twice.
@app.function(gpu="A100-80GB", cpu=8.0, timeout=2 * 60 * 60, volumes={"/cache": cache}, retries=0)
def sweep(lengths: str) -> dict:
    remote = Path("/root/repro")
    Path(TRITON_CACHE).mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "TRITON_CACHE_DIR": TRITON_CACHE,
        "TRITON_CACHE_AUTOTUNING": "1",
        "FLASHBOB_LOG_DIR": str(remote / "logs"),
    }
    lines: list[str] = []
    with subprocess.Popen(
        ["python", "scripts/bench.py", "--lengths", *lengths.split()],
        cwd=remote, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)
    cache.commit()
    read = lambda folder: {  # noqa: E731
        p.name: p.read_text(encoding="utf-8", errors="replace")
        for p in sorted((remote / folder).glob("*")) if p.is_file()
    }
    return {"returncode": proc.returncode, "output": "".join(lines),
            "results": read("results"), "logs": read("logs")}


def merge(saved: dict, new: dict) -> str:
    """Add the new rows to a saved sweep; a re-measured (N, backend) cell replaces the old one."""
    same = ("gpu_name", "python", "torch", "triton", "cuda_torch", "flashbob_commit")
    if any(saved["env"].get(k) != new["env"].get(k) for k in same) or saved["setting"] != new["setting"]:
        raise SystemExit("the new cells ran in a different environment; run the full sweep instead")
    if saved["env"].get("driver") != new["env"].get("driver"):
        saved["env"]["driver_extend"] = new["env"].get("driver")
    lengths = {r["N"] for r in new["rows"] + new["skipped"]}
    saved["rows"] = sorted([r for r in saved["rows"] if r["N"] not in lengths] + new["rows"], key=lambda r: r["N"])
    saved["skipped"] = [r for r in saved["skipped"] if r["N"] not in lengths] + new["skipped"]
    return json.dumps(saved, indent=2) + "\n"


@app.local_entrypoint()
def main(lengths: str = DEFAULT_LENGTHS, extend: bool = False) -> None:
    payload = sweep.remote(lengths)
    (ROOT / "results").mkdir(exist_ok=True)
    log_dir = LOG_DIR
    for name, text in payload["results"].items():
        target = ROOT / "results" / name
        if extend and target.exists():
            text = merge(json.loads(target.read_text(encoding="utf-8")), json.loads(text))
        elif extend:
            # Modal placed the run on a different A100 model; keep it apart from the saved sweep.
            log_dir = ROOT / "logs" / ("a100-" + Path(name).stem.rsplit("_", 1)[-1])
        target.write_text(text, encoding="utf-8")
    if not extend:
        shutil.rmtree(log_dir, ignore_errors=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_name = "bench.log" if log_dir != LOG_DIR or not extend else f"bench-extend-{'-'.join(lengths.split())}.log"
    (log_dir / log_name).write_text(payload["output"], encoding="utf-8")
    for name, text in payload["logs"].items():
        (log_dir / name).write_text(text, encoding="utf-8")
    for script in ("redact.py", "make_report.py"):
        subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=False)
    if payload["returncode"] != 0:
        raise SystemExit(f"bench.py exited with {payload['returncode']}")
