#!/usr/bin/env bash
# Reproduce FlashBoB Table 1 (A100 80GB, d=64).
#
#   ./reproduce.sh                            # full sweep on a Modal A100 80GB (needs `modal token new`)
#   ./reproduce.sh --lengths 65536 --extend   # add a length to the saved sweep
#   ./reproduce.sh --local [args]             # scripts/bench.py on the local NVIDIA GPU instead
#   ./reproduce.sh --check                    # no GPU: personal data, vendored copies, generated files
#
# The run paths write results/<gpu>.json, logs/, and REPORT.md, then strip personal data.
set -euo pipefail
cd "$(dirname "$0")"

if [[ "${1:-}" == "--check" ]]; then
  python3 -m py_compile scripts/*.py kernel/*.py explainer/*.py
  python3 scripts/redact.py --check
  python3 kernel/sync_from_vendor.py --check
  # Generated files must already match what results/ produces.
  generated=(REPORT.md README.md explainer/data.js explainer/results.svg)
  before="$(sha256sum "${generated[@]}")"
  python3 scripts/make_report.py >/dev/null
  python3 explainer/build_data.py >/dev/null
  python3 explainer/build_chart.py >/dev/null
  if [[ "$(sha256sum "${generated[@]}")" != "${before}" ]]; then
    echo "REPORT.md, README.md, explainer/data.js, or explainer/results.svg was stale and has been regenerated; review and commit it" >&2
    exit 1
  fi
  echo "all checks passed"
  exit 0
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required (https://docs.astral.sh/uv/)" >&2
  exit 1
fi
uv sync --python 3.12 --quiet

if [[ "${1:-}" == "--local" ]]; then
  shift
  mkdir -p logs/local
  set +e
  FLASHBOB_LOG_DIR=logs/local uv run python scripts/bench.py "$@" 2>&1 | tee logs/local/bench.log
  status=${PIPESTATUS[0]}
  set -e
  uv run python scripts/redact.py
  uv run python scripts/make_report.py
  exit "${status}"
fi

uv run modal run scripts/run_on_modal.py "$@"
