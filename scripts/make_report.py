#!/usr/bin/env python3
"""Write REPORT.md from results/*.json and refresh the result block in README.md.

Verdict rule, fixed before the A100 run:
- falsified: FlashBoB fails the correctness check, or on the exact shape at
  N>=1024 it is slower than, or uses more memory than, the paper's math
  reference (math-sdpa).
- verified: an A100 80GB run where every cell with a published number lands
  within 20% latency and 15% peak memory of Table 10, and every published
  OOM that was launched is out of memory here too.
- inconclusive: anything else, including any GPU other than an A100 80GB.
"""

from __future__ import annotations

import json
from pathlib import Path

from bench import BACKEND_ORDER

ROOT = Path(__file__).resolve().parent.parent  # repository root
REPORT = ROOT / "REPORT.md"
README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
LATENCY_BAND, MEMORY_BAND, ORDER_FROM_N = 0.20, 0.15, 1024


def ok(rows: list[dict], n: int, backend: str) -> dict | None:
    return next((r for r in rows if r["N"] == n and r["backend"] == backend and r["status"] == "ok"), None)


def is_a100_80gb(env: dict) -> bool:
    return "A100" in (env.get("gpu_name") or "").upper() and (env.get("device_mib") or 0) >= 70000


def judge(payload: dict) -> tuple[str, list[str]]:
    """Return (verdict, reasons)."""
    rows = payload["rows"]
    bad = [r for r in rows if r["backend"] == "bob" and r["status"] == "correctness_fail"]
    if bad:
        return "falsified", [f"FlashBoB failed the correctness check at N={r['N']}: {r['error']}" for r in bad]
    order = []
    for n in sorted({r["N"] for r in rows if r["N"] >= ORDER_FROM_N}):
        bob, math = ok(rows, n, "bob"), ok(rows, n, "math-sdpa")
        if bob and math and (bob["ms"] >= math["ms"] or bob["peak_mib"] > math["peak_mib"]):
            order.append(f"N={n}: FlashBoB {bob['ms']:.2f} ms / {bob['peak_mib']:.0f} MiB vs "
                         f"math {math['ms']:.2f} ms / {math['peak_mib']:.0f} MiB")
    if order:
        return "falsified", order
    if not any(r["backend"] == "bob" and r["status"] == "ok" for r in rows):
        return "inconclusive", ["FlashBoB produced no timing."]
    if not is_a100_80gb(payload["env"]):
        return "inconclusive", [f"{payload['env']['gpu_name']} is not the A100 80GB of Table 1."]
    misses = []
    for r in rows:
        if r["paper_status"] == "ok" and r["status"] == "ok":
            dt = r["ms"] / r["paper_ms"] - 1
            dm = r["peak_mib"] / r["paper_peak_mib"] - 1
            if abs(dt) > LATENCY_BAND:
                misses.append(f"N={r['N']} {r['backend']} latency {dt:+.0%}")
            if abs(dm) > MEMORY_BAND:
                misses.append(f"N={r['N']} {r['backend']} memory {dm:+.0%}")
        elif r["paper_status"] == "ok":
            misses.append(f"N={r['N']} {r['backend']} {r['status']} (published {r['paper_ms']} ms)")
        elif r["paper_status"] == "OOM" and r["status"] != "oom":
            misses.append(f"N={r['N']} {r['backend']} published OOM, measured {r['status']}")
    if misses:
        return "inconclusive", misses
    return "verified", ["Every published cell is within 20% latency and 15% memory, and every launched OOM reproduces."]


def cell(value, digits: int) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def delta(measured, paper) -> str:
    return "" if measured is None or not paper else f" ({measured / paper - 1:+.0%})"


def table(payload: dict) -> str:
    lines = ["| N | method | paper ms | measured ms | paper MiB | measured MiB |",
             "|---:|---|---:|---:|---:|---:|"]
    rank = {name: i for i, name in enumerate(BACKEND_ORDER)}
    for r in sorted(payload["rows"], key=lambda r: (r["N"], rank[r["backend"]])):
        paper_ms = {"OOM": "OOM", "not in paper": "—"}.get(r["paper_status"], cell(r["paper_ms"], 2))
        paper_mib = {"OOM": "OOM", "not in paper": "—"}.get(r["paper_status"], cell(r["paper_peak_mib"], 0))
        if r["status"] == "ok":
            ms = cell(r["ms"], 2) + delta(r["ms"], r["paper_ms"])
            mib = cell(r["peak_mib"], 0) + delta(r["peak_mib"], r["paper_peak_mib"])
        else:
            ms = mib = r["status"].upper() if r["status"] == "oom" else r["status"]
        lines.append(f"| {r['N']:,} | {r['backend']} | {paper_ms} | {ms} | {paper_mib} | {mib} |")
    return "\n".join(lines)


def speedups(payload: dict) -> str:
    rows = payload["rows"]
    lines = ["| N | vs math-sdpa (paper) | vs math-bf16 | vs hvp-s (paper) |", "|---:|---:|---:|---:|"]
    for n in sorted({r["N"] for r in rows}):
        bob = ok(rows, n, "bob")
        if not bob:
            continue
        parts = []
        for ref in ("math-sdpa", "math-bf16", "hvp-s"):
            other = ok(rows, n, ref)
            measured = f"{other['ms'] / bob['ms']:.1f}x" if other else "—"
            paper = ""
            if ref != "math-bf16" and other and other.get("paper_ms") and bob.get("paper_ms"):
                paper = f" ({other['paper_ms'] / bob['paper_ms']:.1f}x)"
            parts.append(measured + paper)
        lines.append(f"| {n:,} | " + " | ".join(parts) + " |")
    return "\n".join(lines)


def summary(payload: dict) -> str:
    verdict, reasons = judge(payload)
    env = payload["env"]
    return "\n".join([
        f"**Verdict: {verdict}** on {env['gpu_name']} "
        f"(PyTorch {env['torch']}, Triton {env['triton']}, CUDA {env['cuda_torch']}).",
        "",
        "Measured vs Table 10; the percentage is measured relative to the paper.",
        "",
        table(payload),
        "",
        "FlashBoB speedup (paper ratio in parentheses):",
        "",
        speedups(payload),
    ])


def render(payload: dict, name: str) -> str:
    verdict, reasons = judge(payload)
    env = payload["env"]
    skipped = "\n".join(f"- N={s['N']:,} {s['backend']}: {s['reason']}" for s in payload["skipped"]) or "- none"
    return "\n".join([
        f"# FlashBoB Table 1: {env['gpu_name']}",
        "",
        f"Source: `results/{name}`. Rule: see the docstring of `make_report.py`.",
        "",
        f"## Verdict: {verdict}",
        "",
        *[f"- {reason}" for reason in reasons],
        "",
        "## Results",
        "",
        summary(payload),
        "",
        "## Not launched",
        "",
        skipped,
        "",
        "## Environment",
        "",
        *[f"- {key}: {value}" for key, value in env.items()],
        f"- warmup / iters: {payload['setting']['warmup']} / {payload['setting']['iters']}",
        "",
    ])


def main() -> int:
    paths = sorted((ROOT / "results").glob("*.json"))
    if not paths:
        print("no results/*.json")
        return 1
    # The full sweep comes first and feeds the README; single-cell runs on another GPU follow it.
    payloads = dict(sorted(((p.name, json.loads(p.read_text(encoding="utf-8"))) for p in paths),
                           key=lambda item: -len(item[1]["rows"])))
    REPORT.write_text("\n".join(render(p, name) for name, p in payloads.items()), encoding="utf-8")
    a100 = [p for p in payloads.values() if is_a100_80gb(p["env"])]
    if a100 and README.is_file():
        text = README.read_text(encoding="utf-8")
        if START in text and END in text:
            head, rest = text.split(START, 1)
            README.write_text(head + START + "\n" + summary(a100[0]) + "\n" + END + rest.split(END, 1)[1],
                              encoding="utf-8")
    print(f"wrote {REPORT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
