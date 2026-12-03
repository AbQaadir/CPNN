#!/usr/bin/env bash
# Single-script deterministic reproduction driver for CPNN (arXiv:2508.21380v5)
#
# Usage:
#   ./reproduce.sh --smoke                    # Fast end-to-end verification (~2 min)
#   ./reproduce.sh --local-core               # Local core claim (audits, baseline, L13, plots, tests)
#   ./reproduce.sh --full                     # Same as --local-core with full raw logging
#   ./reproduce.sh --full --all-directions    # Also run the local 16-layer x 4-concept x 50-random sweep
#   ./reproduce.sh --modal-full               # Cloud Strict-FP32 sweep end-to-end, then evaluate & test
#   ./reproduce.sh --modal-full --max-budget-usd 40
#
# Every step streams stdout+stderr to logs/raw/<UTC-run-id>/ and records PASS/FAIL in MANIFEST.md.
# Failed runs are preserved in FAILURES.md and still exit non-zero.

set -euo pipefail

ORIGINAL_ARGS=("$@")
MODE=""
ALL_DIRECTIONS=0
MAX_BUDGET_USD="${MAX_BUDGET_USD:-35.0}"

usage() {
  cat <<'EOF'
Usage: ./reproduce.sh [--smoke | --local-core | --full | --modal-full] [options]

Modes:
  --smoke                 Fast end-to-end verification (~2 min)
  --local-core            Local Apple Silicon core reproduction (audits, baseline, L13, plots, tests)
  --full                  Full local claim reproduction with raw per-step logs
  --modal-full            Full Strict-FP32 16-layer x 54-direction sweep on Modal, then evaluate & test

Options:
  --all-directions        With --full, also run scripts/03_steering_worker.py for all local directions
  --max-budget-usd N      Modal pre-flight budget for --modal-full (default: 35.0)
  -h, --help              Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke|--local-core|--full|--modal-full)
      MODE="$1"
      shift
      ;;
    --all-directions)
      ALL_DIRECTIONS=1
      shift
      ;;
    --max-budget-usd)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --max-budget-usd requires a value" >&2
        exit 2
      fi
      MAX_BUDGET_USD="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$MODE" ]]; then
  MODE="--smoke"
fi

RUN_TS="$(date -u +%Y%m%dT%H%M%SZ)"
RAW_DIR="logs/raw/${RUN_TS}"
MANIFEST="${RAW_DIR}/MANIFEST.md"
FAILURES="${RAW_DIR}/FAILURES.md"
mkdir -p "$RAW_DIR" outputs/steering

STEP_NO=0
: > "$MANIFEST"
: > "$FAILURES"

{
  echo "# CPNN reproduction run — ${RUN_TS}"
  echo ""
  echo "- Mode: \`${MODE}\`"
  echo "- Host: \`$(uname -srm)\`"
  echo "- Command: \`$0 ${ORIGINAL_ARGS[*]}\`"
  echo "- All-directions: \`${ALL_DIRECTIONS}\`"
  echo "- Raw log directory: \`${RAW_DIR}\`"
  echo ""
} >> "$MANIFEST"

# Redact home paths, credentials, and email addresses from streamed logs.
SANITIZE='s#/Users/[A-Za-z0-9._-]+#/Users/<redacted>#g; s#/home/[A-Za-z0-9._-]+#/home/<redacted>#g; s#\bhf_[A-Za-z0-9]{20,}#hf_<redacted>#g; s#\bghp_[A-Za-z0-9]{20,}#ghp_<redacted>#g; s#\bgithub_pat_[A-Za-z0-9_]{20,}#github_pat_<redacted>#g; s#\bsk-[A-Za-z0-9]{20,}#sk-<redacted>#g; s#[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}#<email-redacted>#g'

run_step() {
  local name="$1"
  shift
  STEP_NO=$((STEP_NO + 1))
  local log
  log="${RAW_DIR}/$(printf '%02d' "$STEP_NO")_${name}.log"
  local cmd
  cmd="$(printf '%q ' "$@")"

  echo "=== [${name}] ${cmd} ==="
  {
    echo ""
    echo "### Step ${STEP_NO}: ${name}"
    echo ""
    echo '```bash'
    echo "${cmd}"
    echo '```'
    echo ""
  } >> "$MANIFEST"

  local code=0
  PYTHONUNBUFFERED=1 "$@" 2>&1 | sed -E "$SANITIZE" | tee "$log" || code=$?

  if [[ "$code" -eq 0 ]]; then
    {
      echo "**Status:** PASS"
      echo ""
      echo "**Log:** \`${log}\`"
      echo ""
    } >> "$MANIFEST"
    echo "=== [${name}] PASS (${log}) ==="
  else
    {
      echo "**Status:** FAIL (exit ${code})"
      echo ""
      echo "**Log:** \`${log}\`"
      echo ""
    } >> "$MANIFEST"
    {
      echo "## ${name} — FAILED (exit ${code})"
      echo ""
      echo "- Command: \`${cmd}\`"
      echo "- Log: \`${log}\`"
      echo ""
    } >> "$FAILURES"
    echo "=== [${name}] FAILED (exit ${code}); full output kept at ${log} ===" >&2
  fi
  return "$code"
}

run_local_core() {
  run_step 01_audit_data uv run python scripts/01_audit_data.py
  run_step 02_reproduce_local_core uv run python scripts/02_reproduce_local_core.py --mode full
}

run_local_all_directions() {
  run_step 03_steering_all uv run python scripts/03_steering_worker.py \
    --output-dir outputs/steering \
    --concepts safety \
    --random-vectors 50 \
    --layers all \
    --max-grad-positions 10000
  run_step 03_merge_all uv run python scripts/03_steering_worker.py \
    --output-dir outputs/steering \
    --merge-only
}

run_evaluate_and_test() {
  local prefer_local_full="${1:-0}"
  local sweep_args=()
  if [[ "$prefer_local_full" -eq 1 && -f outputs/steering/sweep.pkl.gz ]]; then
    sweep_args=(--sweep-path outputs/steering/sweep.pkl.gz)
  fi
  if [[ "${#sweep_args[@]}" -gt 0 ]]; then
    run_step 04_evaluate_and_plot uv run python scripts/04_evaluate_and_plot.py "${sweep_args[@]}"
  else
    run_step 04_evaluate_and_plot uv run python scripts/04_evaluate_and_plot.py
  fi
  run_step pytest uv run pytest -v
}

run_modal_full() {
  run_step modal_setup uv run modal run modal_app.py --mode setup
  run_step modal_calibrate uv run modal run modal_app.py --mode calibrate
  run_step modal_gradients uv run modal run modal_app.py --mode gradients
  run_step modal_sweep uv run modal run modal_app.py --mode sweep --max-budget-usd "$MAX_BUDGET_USD"
  run_step modal_merge uv run modal run modal_app.py --mode merge
  run_step modal_download uv run modal run modal_app.py --mode download
}

if [[ "$MODE" == "--smoke" ]]; then
  echo "=== CPNN Reproduction: SMOKE MODE ==="
  run_step 01_audit_data uv run python scripts/01_audit_data.py --skip-stockfish --skip-ccrl-align
  run_step 02_reproduce_local_core uv run python scripts/02_reproduce_local_core.py \
    --mode smoke --smoke-puzzles 100 --smoke-grad-positions 64
  run_step 03_steering_worker0 uv run python scripts/03_steering_worker.py \
    --output-dir outputs/steering_smoke \
    --concepts safety \
    --random-vectors 2 \
    --layers input,5,11,13,14 \
    --strengths=-0.5,0.5 \
    --max-puzzles 100 \
    --max-grad-positions 64 \
    --worker-id 0 --num-workers 2
  run_step 03_steering_worker1 uv run python scripts/03_steering_worker.py \
    --output-dir outputs/steering_smoke \
    --concepts safety \
    --random-vectors 2 \
    --layers input,5,11,13,14 \
    --strengths=-0.5,0.5 \
    --max-puzzles 100 \
    --max-grad-positions 64 \
    --worker-id 1 --num-workers 2
  run_step 03_merge uv run python scripts/03_steering_worker.py \
    --output-dir outputs/steering_smoke \
    --max-puzzles 100 \
    --merge-only
  echo "=== SMOKE MODE PASSED ==="
elif [[ "$MODE" == "--local-core" ]]; then
  echo "=== CPNN Reproduction: LOCAL CORE MODE ==="
  run_local_core
  run_evaluate_and_test
  echo "=== LOCAL CORE REPRODUCTION COMPLETE ==="
elif [[ "$MODE" == "--full" ]]; then
  echo "=== CPNN Reproduction: FULL LOCAL MODE ==="
  run_local_core
  if [[ "$ALL_DIRECTIONS" -eq 1 ]]; then
    echo "=== Running optional all-directions local sweep (long) ==="
    run_local_all_directions
    run_evaluate_and_test 1
  else
    run_evaluate_and_test 0
  fi
  echo "=== FULL LOCAL REPRODUCTION COMPLETE ==="
elif [[ "$MODE" == "--modal-full" ]]; then
  echo "=== CPNN Reproduction: MODAL FULL MODE ==="
  run_modal_full
  run_evaluate_and_test 0
  echo "=== MODAL FULL REPRODUCTION COMPLETE ==="
else
  echo "ERROR: unsupported mode ${MODE}" >&2
  exit 2
fi

{
  echo ""
  echo "Run finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)."
  if [[ -s "$FAILURES" ]]; then
    echo "Some steps failed; see [\`FAILURES.md\`](./FAILURES.md)."
  else
    echo "All steps passed."
  fi
} >> "$MANIFEST"
