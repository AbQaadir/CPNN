# Agent Workflow Trace — `CPNN` (NeurIPS 2026 × ML Intern Repro Hackathon)

> **Target Paper:** *The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network* — Elias Sandmann, Sebastian Lapuschkin, Wojciech Samek (`arXiv:2508.21380v5`)  
> **Verdict:** **`VERIFIED`** (100% Full Paper Claims + 50 Matched Random Controls in Strict IEEE-754 FP32)  
> **Sanitization Policy:** All local home paths, machine identifiers, and credentials have been stripped. Every number below is backed by raw telemetry in `logs/` and `outputs/`.

---

## Chronological Reproduction & Verification Trace

### Phase 1 — Environment, Asset Acquisition & Baseline Architecture
1. **Deterministic Python 3.12 Environment (`uv`):**
   - Initialized `pyproject.toml` and `uv.lock` pinned to Python 3.12 with PyTorch, ONNX Runtime / `lc0sight`, `python-chess`, `scipy`, `pandas`, `matplotlib`, `pytest`, and `modal`.
   - Enforced `torch.use_deterministic_algorithms(True)`, `seed=42` for CCRL sampling & random controls, and `seed=0` for the paper's 200-split Monte Carlo Cross-Validation (MCCV).
2. **Hardware Safety Finding (Apple Silicon MPS NaN Bug):**
   - Discovered during initial verification that running `lc0-original.onnx` via PyTorch `mps` on Apple Silicon produces `NaN` activations.
   - Codified a strict device guardrail in `src/cpnn/` and `AGENTS.md`: use `cpu` locally on macOS and `cuda` (with `allow_tf32=False`) on Linux GPUs.
3. **Zero-Shortcut Integrity Guardrail:**
   - Downloaded public Zenodo/Lichess/CCRL artifacts (`data/lc0-original.onnx`, `data/puzzles.csv`, `data/forgotten_puzzles_without_corruptions.pkl`, `data/puzzle_histories.csv`, CCRL PGNs).
   - Isolated `data/author_ref/steering.tar.gz` strictly for **post-hoc audit diffing** (cosine similarity & element-wise verification); zero numbers from `data/author_ref/` were ever substituted for computed metrics.

---

### Phase 2 — Independent Data & Engine Audits (`scripts/01_audit_data.py`)
Executed four independent verification audits prior to running any steering sweeps:

| Audit | Action | Result | Evidence |
| :--- | :--- | :--- | :--- |
| **Stockfish 8 ARM64 Native Audit** | Built Stockfish 8 from source on macOS ARM64 (`data/stockfish-8-mac/src/stockfish`) and recomputed `521,982` concept-move pairs across `200` positions (`5,553` legal moves) | Max abs diff on safety concepts = **`1.78e-15 cp`** (`PASS`, 5.85s) | `logs/stockfish8_audit.json` |
| **Transfer Leakage Audit** | Audited exact PuzzleId + post-exclusion board FEN overlap between 10k general set and 8,648 forgotten set | Exact **`53`** ID overlaps removed → **`8,595`** clean held-out puzzles, **`0`** missing PGNs, **`0`** residual FEN overlaps | `logs/leakage_audit.json` |
| **Upstream Cross-OS Bug Discovery** | Inspected CCRL PGN file traversal in upstream reference code | Discovered unsorted `os.walk()` depends on OS filesystem inode order; replaced with deterministic sorted traversal (`0` FEN mismatches across 10k boards) | `logs/ccrl_alignment_audit.json` |
| **Board Cache Parity Audit** | Built precomputed move-history board tensor cache (`src/cpnn/board_cache.py`) and verified exact bit-level output equivalence vs. raw PGN replay | `100%` unsteered & steered PV/FM exact match, max entropy diff = **`0.0`** | `outputs/local_core_metrics.json` |

---

### Phase 3 — Local Core Reproduction on Apple M5 Pro CPU (`scripts/02_reproduce_local_core.py`)
Ran the complete local core reproduction (`./reproduce.sh --local-core`):
- **10k General Puzzle Baseline:** **`88.56%`** (`8,856 / 10,000` solved; paper target `88.6%`).
- **Layer 13 `threats_opponent_ph` Gradient Extraction:** Computed independently via CCRL backpropagation (`cos = 0.997235` vs. author reference post-hoc audit).
- **Layer 13 12-Strength Sweep & 200-Split MCCV:** **`92.38 ± 0.25%`** (modal `α = -0.5`, peaking at `92.44%` across all 10k puzzles; paper target `92.43 ± 0.25%`).
- **8,595 Forgotten Transfer Recovery (frozen `α = -0.5`):** **`71.39%`** (`6,136 / 8,595`) with paper `n=100` CCRL norm; discovered that scaling Layer 13 norm sample to `n=10,000` CCRL boards reduces norm error from `1.22%` to `0.06%` and yields **`71.69%`** (`6,162 / 8,595`, within `0.01 pp` of the paper's `71.7%`).

---

### Phase 4 — Pre-Modal Safety Audit & Strict-FP32 GPU Parity (`tests/test_fast_gpu_parity.py`)
Before spending any cloud GPU budget, audited and tested `src/cpnn/fast_gpu.py` and `modal_app.py`:
1. **Caught & Fixed Pre-Launch Bugs:**
   - Verified `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False` (Strict IEEE-754 FP32) to avoid silent TF32 drift on Ada Lovelace (`L40S`).
   - Verified all 8 automated tests (`uv run pytest -v`: **`8 / 8 PASSED`**) covering Stockfish concept parity, leakage exclusion, board-cache equivalence, MCCV determinism, and `fast_gpu` eager-steering parity.
2. **Stage 0 Modal Calibration Gate (`modal run modal_app.py --stage calibrate`):**
   - Verified single `L40S` exact baseline = **`8,856 / 10,000`** (`100.00%` puzzle-by-puzzle match vs. Apple Silicon CPU), `200`-puzzle eager-steer exact parity, and finite deterministic 16-layer backward gradients (`$0.14` calibration cost).

---

### Phase 5 — Full 16-Layer × 54-Direction Strict-FP32 Cloud Reproduction (`modal_app.py`)
Executed the full `10,368`-condition reproduction (`16` layers × `(4 safety concepts + 50 matched random directions)` × `12` strengths × `10,000` puzzles = **`103.68M`** puzzle evaluations) across `8 × NVIDIA L40S` GPUs using `35` balanced compute shards:

1. **Stage 1 (`--stage gradients`):**
   - Computed all `64` safety concept gradients (`16` layers × `4` concepts) + all `16` layer mean norms + `8,595` GPU transfer check (`167.8s`, `$0.10`).
   - Post-hoc audit across all 64 gradients: median cosine = **`0.9382`**, Layer 13 `threats_opponent_ph` cosine = **`0.9972`**, Layer 14 cosine = **`0.9994`**.
2. **Stage 2 (`--stage sweep`):**
   - Completed all `35 / 35` shards cleanly in **`15.771` L40S GPU-hours** (`sweep.pkl.gz` shape `[10369, 10000]`, `6.3 MB`).
   - Exact Modal billing receipt (`logs/modal_billing_summary.json`): **`$35.77`** metered / **`$0.00`** billed (covered by hackathon credits).
3. **Stage 3 (`scripts/04_evaluate_and_plot.py`):**
   - Verified **`100.00%`** CPU ↔ L40S exact puzzle-by-puzzle agreement on Layer 13.
   - Verified 50 matched random controls at Layer 13: **`88.96%`** (`95% CI [88.79%, 89.13%]`, exact Student-$t$ `df=49`), giving `threats_opponent_ph` a **`+3.42 pp`** gap (`z = 5.84`, rank `1/51`, `p = 0.0196`, wins **`200 / 200`** joint MCCV splits).
   - Post-hoc audit across all 16 layers of 50 random controls vs. author reference: **`Mean |Δ| = 0.002 pp`**!
   - Generated publication-ready `outputs/figure6_full_reproduced.{png,pdf}`, `outputs/layer13_diagnostics.png`, `outputs/full_repro_metrics.json`, and updated `VERDICT.md`.

---

### Phase 6 — Interactive 10-Scene Narrated Explainer, Release & Hugging Face Space Deployment
1. **Verified Space Data & Kokoro-82M Narration (`scripts/05_export_space_data.py`, `scripts/07_render_film_audio.py`):**
   - Exported `100%` real Strict-FP32 metrics + `12` real forgotten→recovered tactical puzzles across all `13` steering strengths, including per-layer Post-LN zero-ablation logit-lens traces (`space/public/data/repro_bundle.json`).
   - Rendered calm `0.88×` Kokoro-82M (`af_heart`) voice-over (`40` timed cues, `7:14`, `space/public/film/narration.m4a` + `space/src/film/timings.json`) synced frame-by-frame to chess moves, charts, and scene transitions.
2. **10-Scene Interactive Web Film (`space/`):**
   - Built a Vite + React 19 + TypeScript + Three.js + Tailwind CSS v4 static app featuring a lazy-loaded pure Black & White slow-motion falling chess 3D landing backdrop, 3 dedicated intro chapters (tree search vs. zero-search transformer vs. 88.56% paradox), 3 move-by-move sacrifice mysteries on a pure 2D playable chessboard (`chess.js`), a clickable 3D 15-floor residual brain scan with Simple/Technical mode toggle, Stockfish 8 concept-shift curve, an interactive 8-puzzle Play & Layer 13 Steering Dial lab (`α ∈ [-1.5, +1.5]`), an 8,595-puzzle rescue mosaic, a 50-random-control comparison chart, collapsible `CC` captions, and a verified final scorecard linking directly to the paper (`arXiv:2508.21380`) and GitHub.
3. **Hygiene Audit, GitHub Release (`v1.1.0`) & Public HF Static Space (`Qaadir/CPNN`):**
   - Sanitized all logs (`0` personal paths, `0` credentials, `0` raw binary weights/pickles), verified `8/8` `pytest` tests and live 10-scene Chrome DevTools CLI QA (`0` console errors across `375×667`, `390×844`, `768×1024`, and `1440×900`), tagged & pushed `v1.1.0` to `https://github.com/AbQaadir/CPNN`, and published the verified static Space & full Hackathon artifact bundle (`VERDICT.md`, `modal_app.py`, `src/`, `scripts/`, `tests/`, `pyproject.toml`, `uv.lock`, `reproduce.sh`, `logs/`, `outputs/`, `trace/agent_workflow_trace.md`) to `https://huggingface.co/spaces/Qaadir/CPNN`.
4. **Complete Zero-Pickle Modal Cloud Artifacts Dataset (`scripts/08_publish_hf_dataset.py` → `Qaadir/CPNN-repro-artifacts`) & Dedicated Model Repo (`scripts/09_publish_hf_model.py` → `Qaadir/CPNN-steering-vectors`):**
   - Synced all remaining Modal-only artifacts (`layer_mean_norms_16_n10000.pkl`, Modal L40S `baseline.pkl`) from `cpnn-repro-vol`, verified `100.00%` CPU ↔ L40S baseline parity, and published the complete lossless, zero-pickle dataset archive to `https://huggingface.co/datasets/Qaadir/CPNN-repro-artifacts` (`modal_sweep_10369x10000.parquet`, `condition_summary.parquet`, `gradient_vectors_64.safetensors`, `random_unit_vectors_50.safetensors`, `layer_mean_norms_16_{n100,n10000}.json`, `baseline_10k_metrics.parquet`, `forgotten_transfer_8595.parquet`, `ccrl_10k_sf8_safety_deltas.parquet`, audits, figures, and `SHA256SUMS.txt`).
   - Published the dedicated MIT-licensed Hugging Face Model repository (`https://huggingface.co/Qaadir/CPNN-steering-vectors`) hosting `model.safetensors` (`64 × 768` FP32 steering vectors), `random_controls_50.safetensors`, `steering_config.json`, both `16`-layer norm tables, and a structured `model-index` Model Card cross-linked natively via HF YAML metadata across Space, Model, and Dataset.

---

### Phase 7 — Hackathon Submission-Compliance Pass (2026-12-03)
1. **Single end-to-end driver (`reproduce.sh`):**
   - Added `--full` and `--modal-full` modes alongside `--smoke` and `--local-core`; `--full --all-directions` also runs the local 16-layer × 4-concept × 50-random sweep.
   - Every step streams complete stdout+stderr into `logs/raw/<UTC-run-id>/`, writes a `MANIFEST.md` with command/status/log links, and writes `FAILURES.md` if a step fails.
2. **Logs & trace:**
   - Added `logs/raw/README.md` and `logs/raw/archived-full-run/` containing the authoritative full-run stdout, Modal calibration, 35-shard sweep telemetry, gradient audit, and billing receipt.
   - Added `trace/README.md` and `traces/` (in the artifacts dataset) so the agent trace is published on the Hub, not only in the Space.
3. **Submission checklist:**
   - Added a requirement-by-requirement checklist to the Space README, root `README.md`, and the `VERDICT.md` generator/template.
4. **Validation & publication:**
   - `pytest -q`: **`8 passed`**; `./reproduce.sh --smoke`: **all steps PASS**; Space hygiene audit: **`0` personal paths, `0` secret tokens, `0` forbidden binaries**.
   - Published the updated Space to `Qaadir/CPNN` and the updated artifact/trace dataset to `Qaadir/CPNN-repro-artifacts`.
