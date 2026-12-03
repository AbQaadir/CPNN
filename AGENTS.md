# AGENTS.md — Operational Guide for `CPNN`

## Goal
Reproduce the NeurIPS 2026 × ML Intern Repro Hackathon claim for **"The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network"** (`arXiv:2508.21380v5`):
- Unsteered 10k general puzzle baseline: **`88.6%`**
- Layer 13 `threats_opponent_ph` held-out solve rate (200 random 50/50 splits, $\alpha \in \{\pm 0.25, \dots, \pm 1.5\}$): **`92.43 ± 0.25%`** (vs. 50 matched random-direction controls)
- Separate forgotten transfer set (`8,648 − 53` overlaps = **`8,595`** puzzles), frozen $\alpha = -0.5$: **`71.7%`** recovery

## Exact Commands (`uv`)
- Activate local venv: `source .venv/bin/activate`
- Sync dependencies: `uv sync`
- Add package: `uv add <pkg>` (dev: `uv add --dev <pkg>`)
- Run smoke test end-to-end: `./reproduce.sh --smoke`
- Run local core reproduction: `./reproduce.sh --local-core`
- Run full local claim with raw logs: `./reproduce.sh --full`
- Run full Strict-FP32 Modal sweep end-to-end: `./reproduce.sh --modal-full --max-budget-usd 35`
- Run test suite: `uv run pytest -v`

## Repository Layout
- `src/cpnn/` — Core reproduction library (`assets.py`, `board_cache.py`, `ccrl_sampler.py`, `fast_gpu.py`, `stockfish_audit.py`, `steering.py`, `stats.py`, `plotting.py`).
- `modal_app.py` — Self-contained Modal 1.7 Strict-FP32 orchestrator (35 balanced shards across `8 × L40S`).
- `scripts/` — CLI drivers (`01_audit_data.py`, `02_reproduce_local_core.py`, `03_steering_worker.py`, `04_evaluate_and_plot.py`).
- `tests/` — Automated verification & parity tests (`test_reproduction_core.py`, `test_fast_gpu_parity.py`).
- `reproduce.sh` — Single-script deterministic entry point.
- `VERDICT.md` — Explicit reproducibility verdict (`VERIFIED` / `FALSIFIED` / `INCONCLUSIVE`), verification matrix, and audit proofs.
- `logs/`, `outputs/` — Execution logs, checksums, metrics JSON/CSV, and reproduced Figure 6 plots.
- `data/` — Gitignored downloads (`lc0-original.onnx`, puzzle CSVs/pickles, CCRL PGNs, local Stockfish 8 ARM64 build, `author_ref/`).

## Hard Guardrails
1. **Zero-Shortcut Integrity:** Never report numbers read from `data/author_ref/steering.tar.gz` (`sweep.pkl.gz` or `gradient_vectors.pkl`). `data/author_ref/` is strictly for post-hoc audit diffing (cosine similarity / element-wise parity checks).
2. **Apple Silicon Device Rule:** Never run `lc0-original.onnx` on PyTorch `mps` (known `NaN` outputs). Use `cpu` locally on macOS and `cuda` on Linux GPUs.
3. **Determinism:** Always pin `seed=42` for CCRL sampling & random vectors, `seed=0` for the paper's 200-split MCCV, and `torch.use_deterministic_algorithms(True)`.
4. **Preserve Raw Logs:** Save complete stdout/JSON telemetry for every run under `logs/`.
