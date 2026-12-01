#!/usr/bin/env bash
# Single-script deterministic local reproduction driver for CPNN (arXiv:2508.21380v5)
# Usage:
#   ./reproduce.sh --smoke        # Fast end-to-end verification (~2 min)
#   ./reproduce.sh --local-core   # Full local Apple M5 Pro core reproduction & audits

set -euo pipefail

MODE="${1:---smoke}"
mkdir -p logs/smoke outputs/steering

if [[ "$MODE" == "--smoke" ]]; then
  echo "=== CPNN Reproduction: SMOKE MODE ==="
  uv run python scripts/01_audit_data.py --skip-stockfish --skip-ccrl-align 2>&1 | tee logs/smoke/01_audit_data.log
  uv run python scripts/02_reproduce_local_core.py --mode smoke --smoke-puzzles 100 --smoke-grad-positions 64 2>&1 | tee logs/smoke/02_local_core.log
  uv run python scripts/03_steering_worker.py \
    --output-dir outputs/steering_smoke \
    --concepts safety \
    --random-vectors 2 \
    --layers input,5,11,13,14 \
    --strengths=-0.5,0.5 \
    --max-puzzles 100 \
    --max-grad-positions 64 \
    --worker-id 0 --num-workers 2 2>&1 | tee logs/smoke/03_worker0.log
  uv run python scripts/03_steering_worker.py \
    --output-dir outputs/steering_smoke \
    --concepts safety \
    --random-vectors 2 \
    --layers input,5,11,13,14 \
    --strengths=-0.5,0.5 \
    --max-puzzles 100 \
    --max-grad-positions 64 \
    --worker-id 1 --num-workers 2 2>&1 | tee logs/smoke/03_worker1.log
  uv run python scripts/03_steering_worker.py \
    --output-dir outputs/steering_smoke \
    --max-puzzles 100 \
    --merge-only 2>&1 | tee logs/smoke/03_merge.log
  echo "=== SMOKE MODE PASSED ==="
elif [[ "$MODE" == "--local-core" ]]; then
  echo "=== CPNN Reproduction: LOCAL CORE MODE ==="
  uv run python scripts/01_audit_data.py 2>&1 | tee logs/01_audit_data.log
  uv run python scripts/02_reproduce_local_core.py --mode full 2>&1 | tee logs/02_local_core.log
  uv run python scripts/04_evaluate_and_plot.py 2>&1 | tee logs/04_evaluate_and_plot.log
  uv run pytest -v 2>&1 | tee logs/pytest.log
  echo "=== LOCAL CORE REPRODUCTION COMPLETE ==="
else
  echo "Usage: $0 [--smoke | --local-core]" >&2
  exit 2
fi
