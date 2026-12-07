#!/usr/bin/env python3
"""Time FlashBoB under two software stacks on the same Modal A100, back to back.

    modal run scripts/stack_ab_on_modal.py                    # N = 2048 4096 8192 16384
    modal run scripts/stack_ab_on_modal.py --lengths "4096"

FlashBoB runs 2.2-2.4x faster than Table 10 in our sweep (PyTorch 2.9.1,
Triton 3.5.1, the versions the released code supports). The paper's A100
stack is PyTorch 2.11.0.dev20260123+cu126 with Triton 3.6.0. This script
answers whether the stack explains the gap, on one GPU, so a change in the
A100 model Modal assigns cannot confound it:

- stack A: the reproduction image (PyTorch 2.9.1+cu130, Triton 3.5.1)
- stack B: PyTorch 2.11.0+cu126 and Triton 3.6.0 in a second virtualenv.
  The January 2026 nightly the paper used is no longer published; 2.11.0 is
  the release it led to.

Only FlashBoB cells run (scripts/bench.py --backends bob). Each stack writes
its own JSON and logs under results/stack-ab/ and logs/stack-ab/, outside the
files make_report.py reads, so the verdict is unchanged.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent  # repository root
TRITON_CACHE = "/cache/triton"
PAPER_STACK = "/opt/paper-stack"
STACKS = {"torch2.9.1": "python", "torch2.11.0": f"{PAPER_STACK}/bin/python"}

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential")
    .pip_install_from_requirements(
        str(ROOT / "env" / "requirements.txt"),
        extra_index_url="https://download.pytorch.org/whl/cu130",
    )
    .run_commands(
        f"python -m venv {PAPER_STACK}",
        f"{PAPER_STACK}/bin/pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126",
        f"{PAPER_STACK}/bin/pip install --no-cache-dir triton==3.6.0 numpy",
    )
    .add_local_dir(
        str(ROOT),
        remote_path="/root/repro",
        ignore=[".git", ".venv", "**/__pycache__", "**/*.pyc", "results", "logs"],
    )
)

app = modal.App("flashbob-2609-24089-stack-ab", image=image)
cache = modal.Volume.from_name("flashbob-triton-cache", create_if_missing=True)


@app.function(gpu="A100-80GB", cpu=8.0, timeout=3 * 60 * 60, volumes={"/cache": cache}, retries=0)
def ab(lengths: str) -> dict:
    remote = Path("/root/repro")
    Path(TRITON_CACHE).mkdir(parents=True, exist_ok=True)
    out: dict = {"output": "", "results": {}, "logs": {}, "returncodes": {}}
    for stack, python in STACKS.items():
        log_dir = remote / "logs" / stack
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "TRITON_CACHE_DIR": TRITON_CACHE,
               "TRITON_CACHE_AUTOTUNING": "1", "FLASHBOB_LOG_DIR": str(log_dir)}
        banner = f"=== stack {stack} ({python}) ===\n"
        sys.stdout.write(banner)
        lines = [banner]
        with subprocess.Popen(
            [python, "scripts/bench.py", "--backends", "bob", "--lengths", *lengths.split()],
            cwd=remote, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                lines.append(line)
        cache.commit()
        out["output"] += "".join(lines)
        out["returncodes"][stack] = proc.returncode
        for path in sorted((remote / "results").glob("*.json")):  # one GPU, one file; claim it for this stack
            out["results"][f"{path.stem}-{stack}.json"] = path.read_text(encoding="utf-8")
            path.unlink()
        for path in sorted(log_dir.glob("*")):
            out["logs"][f"{stack}/{path.name}"] = path.read_text(encoding="utf-8", errors="replace")
    return out


@app.local_entrypoint()
def main(lengths: str = "2048 4096 8192 16384") -> None:
    payload = ab.remote(lengths)
    results, logs = ROOT / "results" / "stack-ab", ROOT / "logs" / "stack-ab"
    for folder, files in ((results, payload["results"]), (logs, payload["logs"])):
        for name, text in files.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding="utf-8")
    (logs / "bench.log").write_text(payload["output"], encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "redact.py")], cwd=ROOT, check=False)
    failed = {s: rc for s, rc in payload["returncodes"].items() if rc}
    if failed:
        raise SystemExit(f"bench.py failed for {failed}")
