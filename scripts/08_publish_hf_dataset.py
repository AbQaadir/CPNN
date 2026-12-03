#!/usr/bin/env python3
"""Export, bit-exact verify, hygiene-audit, and publish ALL CPNN Modal & local compute artifacts as a zero-pickle HF Dataset.

Converts local + Modal Strict-FP32 (8x L40S) outputs into safe, open, industry-standard formats:
  - `data/condition_summary.parquet`               (10,369 rows x 6 cols — powers HF Dataset Viewer)
  - `artifacts/modal_sweep_10369x10000.parquet`    (103,690,000 boolean pass/fail evaluations, ZSTD)
  - `artifacts/gradient_vectors_64.safetensors`    (64 x 768 IEEE-754 FP32 safety steering vectors)
  - `artifacts/random_unit_vectors_50.safetensors` (50 x 768 IEEE-754 FP32 matched random controls, seed=42)
  - `artifacts/layer_mean_norms_16_n100.json`      (16 layer mean L2 norms, paper n=100 protocol; also mirrored at layer_mean_norms_16.json)
  - `artifacts/layer_mean_norms_16_n10000.json`    (16 layer mean L2 norms, full n=10,000 CCRL ablation from Modal)
  - `artifacts/baseline_10k_metrics.parquet`       (10,000 rows: Modal L40S fm, pv, and FP32 policy entropy)
  - `artifacts/forgotten_transfer_8595.parquet`    (8,595 clean forgotten puzzle transfer outcomes)
  - `artifacts/ccrl_10k_sf8_safety_deltas.parquet` (10,000 CCRL positions x legal moves Stockfish 8 safety deltas)
  - `audits/*`, `figures/*`, `LICENSE`, `README.md`, `SHA256SUMS.txt`

Usage:
    # Stage dist_hf_dataset/, run bit-exact round-trip parity & security audits (no upload)
    uv run --with pyarrow python scripts/08_publish_hf_dataset.py --dry-run

    # Publish verified dist_hf_dataset/ to public HF Dataset Qaadir/CPNN-repro-artifacts
    uv run --with pyarrow python scripts/08_publish_hf_dataset.py --publish --repo-id Qaadir/CPNN-repro-artifacts
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cpnn.steering import SAFETY_CONCEPTS, get_random_unit_vectors

MODAL_DIR = REPO_ROOT / "outputs" / "steering_modal"
LOCAL_STEER_DIR = REPO_ROOT / "outputs" / "steering"
DATA_DIR = REPO_ROOT / "data"
STAGE_DIR = REPO_ROOT / "dist_hf_dataset"

FORBIDDEN_EXTS = {".pkl", ".gz", ".onnx", ".pgn", ".zst", ".tar", ".env", ".pt", ".pth", ".bin"}
FORBIDDEN_PATTERNS = [
    ("personal macOS home path", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{20,}")),
    ("GitHub classic token", re.compile(r"\bghp_[A-Za-z0-9]{20,}")),
    ("GitHub fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("Modal token ID", re.compile(r"\bak-[A-Za-z0-9]{18,}")),
    ("Modal token secret", re.compile(r"\bas-[A-Za-z0-9]{18,}")),
    ("OpenAI-style secret key", re.compile(r"\bsk-[A-Za-z0-9]{20,}")),
]
TEXT_EXTS = {".md", ".txt", ".json", ".csv", ".py", ".yml", ".yaml"}

DATASET_README_CONTENT = """---
license: mit
pretty_name: "CPNN — Strict-FP32 Modal Steering Artifacts (arXiv:2508.21380v5)"
task_categories:
  - other
tags:
  - chess
  - mechanistic-interpretability
  - leela-chess-zero
  - activation-steering
  - neurips-2026
  - reproducibility
configs:
  - config_name: condition_summary
    default: true
    data_files:
      - split: train
        path: data/condition_summary.parquet
---

# ♟️ CPNN — Complete Strict-FP32 Modal Reproduction Artifacts

> **NeurIPS 2026 × ML Intern Repro Hackathon** · **Paper:** *The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network* (Sandmann, Lapuschkin, Samek — [`arXiv:2508.21380v5`](https://arxiv.org/abs/2508.21380))  
> **Verdict:** **`VERIFIED`** · **Precision:** Strict IEEE-754 FP32 (`allow_tf32=False`) · **Compute:** `8 × NVIDIA L40S` on Modal (`15.771` GPU-hr, `$35.77` metered / `$0.00` billed)  
> **Interactive 10-Scene Film & Explorer Space:** https://huggingface.co/spaces/Qaadir/CPNN  
> **Dedicated Steering Vectors Model Repo (`model.safetensors`):** https://huggingface.co/Qaadir/CPNN-steering-vectors  
> **Full Source Repository (`v1.1.0`):** https://github.com/AbQaadir/CPNN

This dataset publishes the **complete, lossless, zero-pickle** archive of every primary output and intermediate provenance artifact from our independent `103.68M`-evaluation Modal cloud and Stockfish 8 reproduction, so any judge or researcher can audit every statistic, MCCV split, random control, steering vector, transfer puzzle, and Stockfish 8 concept delta without re-running `15.8` GPU-hours of inference.

## Headline Reproduced Numbers (Zero-Shortcut Integrity)
- **Unsteered 10k General Baseline:** **`88.56%`** (`8,856 / 10,000` full PV · `9,177 / 10,000` first-move · `100.00%` CPU ↔ L40S exact match; paper: `88.6%`)
- **Layer 13 `Threats (opp.)` 200-Split MCCV:** **`92.38 ± 0.25%`** (`200/200` joint wins, modal strength `α = -0.5`; paper: `92.43 ± 0.25%`)
- **50 Matched Random Controls (All 16 Layers):** Layer 13 = **`88.96%`** (`95% CI [88.79%, 89.13%]`, gap **`+3.42 pp`**, `z = 5.84`, rank `1/51`, `p = 0.0196`)
- **8,595 Clean Forgotten Transfer Recovery (`α = -0.5`):** **`71.39%`** (`6,136 / 8,595` with paper `n=100` CCRL norm) / **`71.69%`** (`6,162 / 8,595` with full `n=10,000` CCRL norm; paper: `71.7%`)
- **Independent Gradient Alignment (10,000 CCRL Positions, `seed=42`):** Layer 13 `threats_opponent_ph` cosine similarity = **`0.9972`** · Stockfish 8 safety-delta parity max abs diff = **`3.55e-15 cp`**

## Repository Layout (100% Zero-Pickle Open Formats)
| Path | Format | Contents |
| :--- | :---: | :--- |
| `data/condition_summary.parquet` | Apache Parquet | Tidy `10,369 × 6` summary table (`concept`, `concept_group`, `layer`, `strength`, `n_solved`, `solve_rate_pct`) — browsable directly in the HF Dataset Viewer |
| `artifacts/modal_sweep_10369x10000.parquet` | Apache Parquet (ZSTD) | Complete bit-exact **`10,369 × 10,000`** boolean pass/fail matrix (`103,690,000` Strict-FP32 puzzle outcomes: baseline + 4 safety concepts + 50 random controls × 16 layers × 12 strengths — lossless merge of all 864 Modal shards) |
| `artifacts/gradient_vectors_64.safetensors` | Safetensors (FP32) | All **64 independently extracted `768-d` FP32 safety steering vectors** (`4` safety concepts × `16` layers, keyed as `{concept}__{layer}`) |
| `artifacts/random_unit_vectors_50.safetensors` | Safetensors (FP32) | All **50 matched random unit control vectors** (`seed=42`, `50 × 768` IEEE-754 FP32, keyed `random_v0`..`random_v49`, unit L2 norm) |
| `artifacts/layer_mean_norms_16_n100.json` | JSON | Exact **16 layer mean L2 activation norms** under the paper's **`n = 100`** CCRL protocol (`L13 = 3.4458`; also mirrored at `artifacts/layer_mean_norms_16.json` for backwards compatibility) |
| `artifacts/layer_mean_norms_16_n10000.json` | JSON | Exact **16 layer mean L2 activation norms** across all **`n = 10,000`** CCRL positions from Modal (`L13 = 3.5104`, yielding `71.69%` transfer recovery) |
| `artifacts/baseline_10k_metrics.parquet` | Apache Parquet (ZSTD) | Per-puzzle Modal L40S unsteered baseline telemetry across all `10,000` puzzles (`puzzle_id`, `fm_correct`, `pv_solved`, `policy_entropy_fp32`) |
| `artifacts/forgotten_transfer_8595.parquet` | Apache Parquet (ZSTD) | Per-puzzle outcomes on the exact **`8,595`** leakage-free forgotten transfer set (`8,648 − 53` overlaps, `0` FEN leaks): `puzzle_id`, `unsteered_pv`, `steered_pv_l13_alpha_m05_n100` (`6,136 / 8,595 = 71.39%`; `n=10,000` norm yields `6,162 / 8,595 = 71.69%` in `audits/modal_gradients_audit.json`) |
| `artifacts/ccrl_10k_sf8_safety_deltas.parquet` | Apache Parquet (ZSTD) | All **`10,000`** independently sampled CCRL FENs (`seed=42`) and their per-legal-move freshly computed Stockfish 8 safety concept deltas (`threats_opponent_ph`, `threats_mine_ph`, `king_safety_opponent_ph`, `king_safety_mine_ph`) |
| `audits/` | JSON + Markdown | `VERDICT.md`, agent workflow trace, `full_repro_metrics.json`, `local_core_metrics.json`, Modal billing receipt/summary, calibration, 35-shard sweep telemetry, gradient cosine audit, Stockfish 8 parity (`3.55e-15 cp`), CCRL alignment, leakage audit, and asset checksums |
| `traces/` | Markdown | Public agent trace (`agent_workflow_trace.md`) plus trace publishing and redaction notes (`README.md`) |
| `figures/` | PNG + PDF | Reproduced Figure 6 (`figure6_full_reproduced.png/.pdf`) and Layer 13 diagnostics (`layer13_diagnostics.png`) |
| `SHA256SUMS.txt` | Text | Cryptographic SHA-256 manifest covering every published file |

## Quick Python Usage (Zero Pickle Required)

```python
import json
import pandas as pd
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

REPO = "Qaadir/CPNN-repro-artifacts"

# 1. Condition-level summary table (10,369 rows)
summary = pd.read_parquet(hf_hub_download(REPO, "data/condition_summary.parquet", repo_type="dataset"))
print(summary.query("concept == 'threats_opponent_ph' and layer == '13'"))

# 2. Full bit-exact 10,369 x 10,000 boolean sweep matrix (103.69M evaluations)
sweep = pd.read_parquet(hf_hub_download(REPO, "artifacts/modal_sweep_10369x10000.parquet", repo_type="dataset"))
sweep = sweep.set_index(["concept", "layer", "strength"])
print("Matrix shape:", sweep.shape, "Baseline:", sweep.loc[("baseline", "none", 0.0)].mean())

# 3. All 64 FP32 safety steering vectors & 50 matched random unit controls
vectors = load_file(hf_hub_download(REPO, "artifacts/gradient_vectors_64.safetensors", repo_type="dataset"))
rand50 = load_file(hf_hub_download(REPO, "artifacts/random_unit_vectors_50.safetensors", repo_type="dataset"))
v_l13 = vectors["threats_opponent_ph__13"]  # torch.Size([768]), float32

# 4. Both 16-layer mean L2 activation norm tables (n=100 paper protocol & n=10,000 ablation)
norms_n100 = json.loads(open(hf_hub_download(REPO, "artifacts/layer_mean_norms_16_n100.json", repo_type="dataset")).read())
norms_n10k = json.loads(open(hf_hub_download(REPO, "artifacts/layer_mean_norms_16_n10000.json", repo_type="dataset")).read())
print("Layer 13 mean norm: n=100 ->", norms_n100["13"], "| n=10,000 ->", norms_n10k["13"])

# 5. Per-puzzle 10k baseline telemetry, 8,595 forgotten transfer, and 10k Stockfish 8 deltas
baseline_10k = pd.read_parquet(hf_hub_download(REPO, "artifacts/baseline_10k_metrics.parquet", repo_type="dataset"))
transfer_8595 = pd.read_parquet(hf_hub_download(REPO, "artifacts/forgotten_transfer_8595.parquet", repo_type="dataset"))
sf8_deltas = pd.read_parquet(hf_hub_download(REPO, "artifacts/ccrl_10k_sf8_safety_deltas.parquet", repo_type="dataset"))
print("Baseline PV:", baseline_10k["pv_solved"].mean(), "| Transfer (n=100):", transfer_8595["steered_pv_l13_alpha_m05_n100"].mean())
print("SF8 move-delta rows:", len(sf8_deltas), "across", sf8_deltas["position_idx"].nunique(), "CCRL positions")
```
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def classify_concept(concept: str) -> str:
    if concept == "baseline":
        return "baseline"
    if concept.startswith("random_v"):
        return "random_control"
    return "safety_concept"


def export_dataset_bundle() -> tuple[Path, dict[str, Any]]:
    sweep_src = MODAL_DIR / "sweep.pkl.gz"
    vecs_src = MODAL_DIR / "gradient_vectors_64.pkl"
    norms_n100_src = MODAL_DIR / "layer_mean_norms_16.pkl"
    norms_n10k_src = MODAL_DIR / "layer_mean_norms_16_n10000.pkl"
    baseline_modal_src = MODAL_DIR / "baseline_modal.pkl"
    baseline_local_src = LOCAL_STEER_DIR / "baseline.pkl"
    transfer_src = LOCAL_STEER_DIR / "transfer_L13_reproduced.pkl"
    ccrl_boards_src = DATA_DIR / "ccrl_boards_independent_seed42.pkl"
    sf8_deltas_src = DATA_DIR / "fresh_sf8_safety_deltas_10k.pkl"

    for p in (
        sweep_src,
        vecs_src,
        norms_n100_src,
        norms_n10k_src,
        baseline_modal_src,
        baseline_local_src,
        transfer_src,
        ccrl_boards_src,
        sf8_deltas_src,
    ):
        if not p.exists():
            raise FileNotFoundError(f"Required artifact missing: {p}")

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    (STAGE_DIR / "data").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "artifacts").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "audits").mkdir(parents=True, exist_ok=True)
    (STAGE_DIR / "figures").mkdir(parents=True, exist_ok=True)

    print("Loading Modal Strict-FP32 & local reproduction artifacts...")
    with gzip.open(sweep_src, "rb") as f:
        sweep_df: pd.DataFrame = pickle.load(f)
    with vecs_src.open("rb") as f:
        grad_vecs: dict[tuple[str, str], torch.Tensor] = pickle.load(f)
    with norms_n100_src.open("rb") as f:
        layer_norms_n100: dict[str, float] = pickle.load(f)
    with norms_n10k_src.open("rb") as f:
        layer_norms_n10k: dict[str, float] = pickle.load(f)
    with baseline_modal_src.open("rb") as f:
        baseline_modal: dict[str, Any] = pickle.load(f)
    with baseline_local_src.open("rb") as f:
        baseline_local: dict[str, Any] = pickle.load(f)
    with transfer_src.open("rb") as f:
        transfer_obj: dict[str, Any] = pickle.load(f)

    # 1. Tidy condition summary table for HF Dataset Viewer (10,369 rows x 6 cols)
    n_puzzles = sweep_df.shape[1]
    n_solved = sweep_df.to_numpy(dtype=np.uint8).sum(axis=1, dtype=np.int32)
    idx_df = sweep_df.index.to_frame(index=False)
    summary_df = pd.DataFrame(
        {
            "concept": idx_df["concept"].astype(str),
            "concept_group": [classify_concept(str(c)) for c in idx_df["concept"]],
            "layer": idx_df["layer"].astype(str),
            "strength": idx_df["strength"].astype(np.float64),
            "n_solved": n_solved,
            "solve_rate_pct": np.round((n_solved / n_puzzles) * 100.0, 4),
        }
    )
    summary_path = STAGE_DIR / "data" / "condition_summary.parquet"
    summary_df.to_parquet(summary_path, engine="pyarrow", compression="zstd", index=False)

    # 2. Complete lossless 10,369 x 10,000 boolean matrix in ZSTD Apache Parquet
    full_reset = sweep_df.reset_index()
    full_reset["concept"] = full_reset["concept"].astype(str)
    full_reset["layer"] = full_reset["layer"].astype(str)
    full_reset["strength"] = full_reset["strength"].astype(np.float64)
    full_parquet_path = STAGE_DIR / "artifacts" / "modal_sweep_10369x10000.parquet"
    full_reset.to_parquet(full_parquet_path, engine="pyarrow", compression="zstd", index=False)

    # 3. All 64 IEEE-754 FP32 safety steering vectors in Safetensors
    st_tensors: dict[str, torch.Tensor] = {}
    for (concept, layer), tensor in grad_vecs.items():
        key = f"{concept}__{layer}"
        st_tensors[key] = tensor.detach().cpu().to(torch.float32).contiguous()
    st_path = STAGE_DIR / "artifacts" / "gradient_vectors_64.safetensors"
    safetensors_save_file(
        st_tensors,
        str(st_path),
        metadata={
            "paper": "arXiv:2508.21380v5",
            "precision": "IEEE-754 float32 (allow_tf32=False)",
            "ccrl_seed": "42",
            "ccrl_n_positions": "10000",
            "key_format": "{concept}__{layer}",
        },
    )

    # 4. All 50 matched random unit control vectors (seed=42, 768-d FP32)
    rand_vecs = get_random_unit_vectors(50, seed=42)
    rand_tensors = {k: v.detach().cpu().to(torch.float32).contiguous() for k, v in rand_vecs.items()}
    rand_st_path = STAGE_DIR / "artifacts" / "random_unit_vectors_50.safetensors"
    safetensors_save_file(
        rand_tensors,
        str(rand_st_path),
        metadata={
            "paper": "arXiv:2508.21380v5",
            "precision": "IEEE-754 float32",
            "seed": "42",
            "n_vectors": "50",
            "unit_norm": "true",
        },
    )

    # 5. Both 16-layer mean L2 activation norm tables (n=100 paper protocol + n=10,000 full CCRL)
    norms_n100_clean = {str(k): float(v) for k, v in layer_norms_n100.items()}
    norms_n10k_clean = {str(k): float(v) for k, v in layer_norms_n10k.items()}
    (STAGE_DIR / "artifacts" / "layer_mean_norms_16.json").write_text(
        json.dumps(norms_n100_clean, indent=2) + "\n", encoding="utf-8"
    )
    (STAGE_DIR / "artifacts" / "layer_mean_norms_16_n100.json").write_text(
        json.dumps(norms_n100_clean, indent=2) + "\n", encoding="utf-8"
    )
    (STAGE_DIR / "artifacts" / "layer_mean_norms_16_n10000.json").write_text(
        json.dumps(norms_n10k_clean, indent=2) + "\n", encoding="utf-8"
    )

    # 6. Per-puzzle Modal L40S unsteered 10k baseline telemetry (fm, pv, entropy)
    puzzle_ids_10k = [str(c) for c in sweep_df.columns]
    baseline_df = pd.DataFrame(
        {
            "puzzle_id": puzzle_ids_10k,
            "fm_correct": np.asarray(baseline_modal["fm"], dtype=np.bool_),
            "pv_solved": np.asarray(baseline_modal["pv"], dtype=np.bool_),
            "policy_entropy_fp32": np.asarray(baseline_modal["entropy"], dtype=np.float32),
        }
    )
    baseline_df.to_parquet(
        STAGE_DIR / "artifacts" / "baseline_10k_metrics.parquet",
        engine="pyarrow",
        compression="zstd",
        index=False,
    )

    # 7. Per-puzzle 8,595 clean forgotten-puzzle transfer outcomes
    transfer_df = pd.DataFrame(
        {
            "puzzle_id": [str(pid) for pid in transfer_obj["puzzle_ids"]],
            "unsteered_pv": np.asarray(transfer_obj["unsteered_pv"], dtype=np.bool_),
            "steered_pv_l13_alpha_m05_n100": np.asarray(transfer_obj["steered_pv"], dtype=np.bool_),
        }
    )
    transfer_df.to_parquet(
        STAGE_DIR / "artifacts" / "forgotten_transfer_8595.parquet",
        engine="pyarrow",
        compression="zstd",
        index=False,
    )

    # 8. Independent 10,000-position CCRL FENs + fresh Stockfish 8 safety concept deltas
    print("Exporting 10,000 CCRL FENs + fresh Stockfish 8 safety deltas to ZSTD Parquet...")
    with ccrl_boards_src.open("rb") as f:
        ccrl_boards = pickle.load(f)
    with sf8_deltas_src.open("rb") as f:
        sf8_deltas = pickle.load(f)
    assert len(ccrl_boards) == len(sf8_deltas) == 10_000, (
        f"Expected 10,000 CCRL boards and SF8 deltas, got {len(ccrl_boards)} / {len(sf8_deltas)}"
    )

    pos_idx_col: list[int] = []
    fen_col: list[str] = []
    move_col: list[str] = []
    c_cols: dict[str, list[float]] = {c: [] for c in SAFETY_CONCEPTS}

    for pos_i, (board, move_map) in enumerate(zip(ccrl_boards, sf8_deltas)):
        fen = board.fen() if hasattr(board, "fen") else str(board)
        for mv_uci, concept_dict in move_map.items():
            pos_idx_col.append(pos_i)
            fen_col.append(fen)
            move_col.append(str(mv_uci))
            for c in SAFETY_CONCEPTS:
                c_cols[c].append(float(concept_dict[c]))

    sf8_df = pd.DataFrame(
        {
            "position_idx": np.asarray(pos_idx_col, dtype=np.int32),
            "fen": fen_col,
            "move_uci": move_col,
            **{c: np.asarray(c_cols[c], dtype=np.float64) for c in SAFETY_CONCEPTS},
        }
    )
    sf8_df.to_parquet(
        STAGE_DIR / "artifacts" / "ccrl_10k_sf8_safety_deltas.parquet",
        engine="pyarrow",
        compression="zstd",
        index=False,
    )

    # 9. Audits, telemetry, billing receipt, VERDICT, workflow trace, and publication plots
    audit_files = [
        (REPO_ROOT / "VERDICT.md", STAGE_DIR / "audits" / "VERDICT.md"),
        (REPO_ROOT / "trace" / "agent_workflow_trace.md", STAGE_DIR / "audits" / "agent_workflow_trace.md"),
        (REPO_ROOT / "trace" / "agent_workflow_trace.md", STAGE_DIR / "traces" / "agent_workflow_trace.md"),
        (REPO_ROOT / "trace" / "README.md", STAGE_DIR / "traces" / "README.md"),
        (REPO_ROOT / "outputs" / "full_repro_metrics.json", STAGE_DIR / "audits" / "full_repro_metrics.json"),
        (REPO_ROOT / "outputs" / "local_core_metrics.json", STAGE_DIR / "audits" / "local_core_metrics.json"),
        (REPO_ROOT / "logs" / "modal_billing_receipt.json", STAGE_DIR / "audits" / "modal_billing_receipt.json"),
        (REPO_ROOT / "logs" / "modal_billing_summary.json", STAGE_DIR / "audits" / "modal_billing_summary.json"),
        (REPO_ROOT / "logs" / "modal_calibration.json", STAGE_DIR / "audits" / "modal_calibration.json"),
        (REPO_ROOT / "logs" / "modal_gradients_audit.json", STAGE_DIR / "audits" / "modal_gradients_audit.json"),
        (REPO_ROOT / "logs" / "modal_sweep_telemetry.json", STAGE_DIR / "audits" / "modal_sweep_telemetry.json"),
        (REPO_ROOT / "logs" / "stockfish8_audit.json", STAGE_DIR / "audits" / "stockfish8_audit.json"),
        (REPO_ROOT / "logs" / "ccrl_alignment_audit.json", STAGE_DIR / "audits" / "ccrl_alignment_audit.json"),
        (REPO_ROOT / "logs" / "leakage_audit.json", STAGE_DIR / "audits" / "leakage_audit.json"),
        (REPO_ROOT / "logs" / "asset_checksums.json", STAGE_DIR / "audits" / "asset_checksums.json"),
        (REPO_ROOT / "outputs" / "figure6_full_reproduced.png", STAGE_DIR / "figures" / "figure6_full_reproduced.png"),
        (REPO_ROOT / "outputs" / "figure6_full_reproduced.pdf", STAGE_DIR / "figures" / "figure6_full_reproduced.pdf"),
        (REPO_ROOT / "outputs" / "layer13_diagnostics.png", STAGE_DIR / "figures" / "layer13_diagnostics.png"),
        (REPO_ROOT / "LICENSE", STAGE_DIR / "LICENSE"),
    ]
    for src, dst in audit_files:
        if not src.exists():
            raise FileNotFoundError(f"Expected audit/figure file missing: {src}")
        copy_file(src, dst)

    # 10. HF Dataset Card README.md
    (STAGE_DIR / "README.md").write_text(DATASET_README_CONTENT, encoding="utf-8")

    # 11. SHA256SUMS.txt manifest covering every staged file
    manifest_lines: list[str] = []
    for p in sorted(STAGE_DIR.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(STAGE_DIR).as_posix()
            manifest_lines.append(f"{sha256_file(p)}  {rel}")
    (STAGE_DIR / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    refs = {
        "sweep_df": sweep_df,
        "grad_vecs": grad_vecs,
        "rand_vecs": rand_vecs,
        "norms_n100": layer_norms_n100,
        "norms_n10k": layer_norms_n10k,
        "baseline_modal": baseline_modal,
        "baseline_local": baseline_local,
        "transfer_obj": transfer_obj,
        "sf8_df": sf8_df,
    }
    return STAGE_DIR, refs


def run_verification_and_audit(stage_dir: Path, refs: dict[str, Any]) -> None:
    print(f"=== Running Bit-Exact Round-Trip Parity & Security Audit on {stage_dir.relative_to(REPO_ROOT)} ===")

    orig_sweep: pd.DataFrame = refs["sweep_df"]
    orig_vecs: dict[tuple[str, str], torch.Tensor] = refs["grad_vecs"]
    orig_rand: dict[str, torch.Tensor] = refs["rand_vecs"]
    orig_n100: dict[str, float] = refs["norms_n100"]
    orig_n10k: dict[str, float] = refs["norms_n10k"]
    baseline_modal: dict[str, Any] = refs["baseline_modal"]
    baseline_local: dict[str, Any] = refs["baseline_local"]
    transfer_obj: dict[str, Any] = refs["transfer_obj"]
    orig_sf8_df: pd.DataFrame = refs["sf8_df"]

    # A. Bit-exact sweep matrix verification (all 103,690,000 booleans!)
    reloaded_full = pd.read_parquet(stage_dir / "artifacts" / "modal_sweep_10369x10000.parquet", engine="pyarrow")
    reloaded_full = reloaded_full.set_index(["concept", "layer", "strength"])
    assert reloaded_full.shape == orig_sweep.shape, f"Shape mismatch: {reloaded_full.shape} != {orig_sweep.shape}"
    assert list(reloaded_full.columns) == list(orig_sweep.columns), "PuzzleId column order mismatch!"
    assert reloaded_full.index.equals(orig_sweep.index), "MultiIndex mismatch!"
    orig_arr = orig_sweep.to_numpy(dtype=np.bool_)
    rel_arr = reloaded_full.to_numpy(dtype=np.bool_)
    n_diff = int(np.count_nonzero(orig_arr != rel_arr))
    assert n_diff == 0, f"Sweep matrix cell mismatch: {n_diff} cells differ!"
    print(f"  [PASS] modal_sweep_10369x10000.parquet: 100.00% bit-exact ({orig_arr.size:,} booleans, 0 diffs)")

    # B. Condition summary verification
    reloaded_sum = pd.read_parquet(stage_dir / "data" / "condition_summary.parquet", engine="pyarrow")
    assert len(reloaded_sum) == len(orig_sweep), f"Summary row mismatch: {len(reloaded_sum)}"
    base_row = reloaded_sum[reloaded_sum["concept"] == "baseline"]
    assert len(base_row) == 1 and int(base_row["n_solved"].iloc[0]) == 8856, "Baseline summary mismatch!"
    assert np.array_equal(reloaded_sum["n_solved"].to_numpy(), orig_arr.sum(axis=1)), "Summary row sums mismatch!"
    print(f"  [PASS] condition_summary.parquet: {len(reloaded_sum):,} rows verified (baseline = 8,856 / 10,000 = 88.56%)")

    # C. Bit-exact 64 x 768 FP32 safety steering vectors verification
    reloaded_vecs = safetensors_load_file(str(stage_dir / "artifacts" / "gradient_vectors_64.safetensors"))
    assert len(reloaded_vecs) == len(orig_vecs) == 64, f"Vector count mismatch: {len(reloaded_vecs)}"
    max_vec_diff = 0.0
    for (concept, layer), orig_t in orig_vecs.items():
        key = f"{concept}__{layer}"
        assert key in reloaded_vecs, f"Missing tensor key: {key}"
        rel_t = reloaded_vecs[key]
        assert rel_t.dtype == torch.float32 and rel_t.shape == (768,), f"Bad tensor {key}: {rel_t.dtype} {rel_t.shape}"
        diff = float((rel_t - orig_t.detach().cpu().to(torch.float32)).abs().max().item())
        max_vec_diff = max(max_vec_diff, diff)
    assert max_vec_diff == 0.0, f"Steering vector float drift detected: {max_vec_diff}"
    print(f"  [PASS] gradient_vectors_64.safetensors: 64 x 768 FP32 exact match (max_abs_diff = {max_vec_diff:.1f})")

    # D. Bit-exact 50 x 768 FP32 matched random unit control vectors verification
    reloaded_rand = safetensors_load_file(str(stage_dir / "artifacts" / "random_unit_vectors_50.safetensors"))
    assert len(reloaded_rand) == 50, f"Random vector count mismatch: {len(reloaded_rand)}"
    max_rand_diff = 0.0
    max_unit_err = 0.0
    for k, orig_t in orig_rand.items():
        rel_t = reloaded_rand[k]
        assert rel_t.dtype == torch.float32 and rel_t.shape == (768,), f"Bad random tensor {k}"
        max_rand_diff = max(max_rand_diff, float((rel_t - orig_t.detach().cpu().to(torch.float32)).abs().max().item()))
        max_unit_err = max(max_unit_err, abs(float(rel_t.norm().item()) - 1.0))
    assert max_rand_diff == 0.0 and max_unit_err < 1e-6, (
        f"Random vector check failed: diff={max_rand_diff}, unit_err={max_unit_err}"
    )
    print(
        f"  [PASS] random_unit_vectors_50.safetensors: 50 x 768 FP32 exact match "
        f"(max_diff = {max_rand_diff:.1f}, max_unit_err = {max_unit_err:.2e})"
    )

    # E. Bit-exact 16 layer norms verification (both n=100 and n=10,000)
    for fname, expected in (
        ("layer_mean_norms_16.json", orig_n100),
        ("layer_mean_norms_16_n100.json", orig_n100),
        ("layer_mean_norms_16_n10000.json", orig_n10k),
    ):
        rel_norms = json.loads((stage_dir / "artifacts" / fname).read_text(encoding="utf-8"))
        assert len(rel_norms) == len(expected) == 16, f"Norm count mismatch in {fname}: {len(rel_norms)}"
        max_norm_diff = max(abs(float(rel_norms[str(k)]) - float(v)) for k, v in expected.items())
        assert max_norm_diff == 0.0, f"Layer norm drift in {fname}: {max_norm_diff}"
        print(f"  [PASS] {fname}: 16/16 exact match (L13 = {rel_norms['13']:.6f}, max_diff = 0.0)")

    # F. Per-puzzle Modal L40S 10k baseline telemetry verification (and CPU <-> L40S parity)
    rel_base = pd.read_parquet(stage_dir / "artifacts" / "baseline_10k_metrics.parquet", engine="pyarrow")
    assert len(rel_base) == 10_000, f"Baseline row mismatch: {len(rel_base)}"
    assert np.array_equal(rel_base["pv_solved"].to_numpy(dtype=np.bool_), orig_sweep.loc[("baseline", "none", 0.0)].to_numpy(dtype=np.bool_)), (
        "Baseline PV mismatch vs sweep baseline row!"
    )
    assert np.array_equal(rel_base["pv_solved"].to_numpy(dtype=np.bool_), np.asarray(baseline_local["pv"], dtype=np.bool_)), (
        "Modal L40S vs local CPU baseline PV mismatch!"
    )
    assert np.array_equal(rel_base["fm_correct"].to_numpy(dtype=np.bool_), np.asarray(baseline_local["fm"], dtype=np.bool_)), (
        "Modal L40S vs local CPU baseline FM mismatch!"
    )
    ent_diff = float(np.max(np.abs(rel_base["policy_entropy_fp32"].to_numpy() - np.asarray(baseline_modal["entropy"], dtype=np.float32))))
    assert ent_diff == 0.0, f"Entropy round-trip diff: {ent_diff}"
    print(
        f"  [PASS] baseline_10k_metrics.parquet: 10,000 rows verified "
        f"(PV = {int(rel_base['pv_solved'].sum()):,}, FM = {int(rel_base['fm_correct'].sum()):,}, 100.00% CPU<->L40S parity)"
    )

    # G. Per-puzzle 8,595 forgotten transfer verification
    rel_tr = pd.read_parquet(stage_dir / "artifacts" / "forgotten_transfer_8595.parquet", engine="pyarrow")
    assert len(rel_tr) == 8595, f"Transfer row mismatch: {len(rel_tr)}"
    assert int(rel_tr["unsteered_pv"].sum()) == 0, "Expected 0 unsteered solved on forgotten transfer set!"
    assert int(rel_tr["steered_pv_l13_alpha_m05_n100"].sum()) == 6136, "Expected 6,136 recovered (n=100 norm)!"
    assert np.array_equal(
        rel_tr["steered_pv_l13_alpha_m05_n100"].to_numpy(dtype=np.bool_),
        np.asarray(transfer_obj["steered_pv"], dtype=np.bool_),
    ), "Transfer steered_pv round-trip mismatch!"
    print("  [PASS] forgotten_transfer_8595.parquet: 8,595 clean puzzles verified (0 unsteered -> 6,136 / 71.39% rescued)")

    # H. 10,000 CCRL FENs + Stockfish 8 safety deltas verification
    rel_sf8 = pd.read_parquet(stage_dir / "artifacts" / "ccrl_10k_sf8_safety_deltas.parquet", engine="pyarrow")
    assert len(rel_sf8) == len(orig_sf8_df), f"SF8 row count mismatch: {len(rel_sf8)} != {len(orig_sf8_df)}"
    assert int(rel_sf8["position_idx"].nunique()) == 10_000, "Expected 10,000 unique CCRL positions!"
    assert not rel_sf8.isna().any().any(), "Unexpected NaN values in Stockfish 8 safety deltas!"
    max_sf8_diff = max(
        float(np.max(np.abs(rel_sf8[c].to_numpy() - orig_sf8_df[c].to_numpy())))
        for c in SAFETY_CONCEPTS
    )
    assert max_sf8_diff == 0.0, f"SF8 float64 round-trip drift: {max_sf8_diff}"
    print(
        f"  [PASS] ccrl_10k_sf8_safety_deltas.parquet: {len(rel_sf8):,} move rows across 10,000 CCRL FENs "
        f"(0 NaNs, max_diff = {max_sf8_diff:.1f})"
    )

    # I. Zero-pickle & security hygiene audit across all staged files
    errors: list[str] = []
    total_bytes = 0
    file_count = 0
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file():
            continue
        file_count += 1
        rel = p.relative_to(stage_dir)
        total_bytes += p.stat().st_size

        if p.suffix.lower() in FORBIDDEN_EXTS or p.name.endswith(".pkl.gz") or p.name.endswith(".tar.gz"):
            errors.append(f"FORBIDDEN FILE EXTENSION: {rel}")

        if p.suffix.lower() in TEXT_EXTS or p.name == "LICENSE":
            content = p.read_text(encoding="utf-8", errors="ignore")
            for label, pat in FORBIDDEN_PATTERNS:
                m = pat.search(content)
                if m:
                    errors.append(f"SECURITY VIOLATION ({label}) in {rel}: {m.group(0)!r}")

    total_mb = total_bytes / (1024 * 1024)
    print(f"  Staged dataset files: {file_count} · Total size: {total_mb:.2f} MB")
    if errors:
        for e in errors:
            print(f"  [FAIL] {e}")
        sys.exit(1)
    print("[PASS] 0 pickles, 0 forbidden binaries, 0 personal paths, 0 secret tokens!")


def publish_to_hf(stage_dir: Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    whoami = api.whoami()
    print(f"Authenticated on Hugging Face as: {whoami.get('name')}")
    print(f"Creating/verifying public HF Dataset: https://huggingface.co/datasets/{repo_id}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=False,
        exist_ok=True,
    )
    print(f"Uploading {stage_dir.name}/ -> hf://datasets/{repo_id} ...")
    commit_info = api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Publish complete CPNN Strict-FP32 Modal & Stockfish 8 artifacts (Parquet, Safetensors, Norms, Transfer, Audits)",
        delete_patterns=["**"],
    )
    print(f"Published successfully! Commit: {commit_info.commit_url}")
    print(f"Live Dataset URL: https://huggingface.co/datasets/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export, verify, and publish CPNN Modal artifacts as an HF Dataset.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Export, verify parity & hygiene only (no upload).")
    mode.add_argument("--publish", action="store_true", help="Export, verify, and publish to Hugging Face Datasets.")
    parser.add_argument(
        "--repo-id",
        default="Qaadir/CPNN-repro-artifacts",
        help="Target HF Dataset repo id (default: Qaadir/CPNN-repro-artifacts).",
    )
    args = parser.parse_args()

    stage_dir, refs = export_dataset_bundle()
    run_verification_and_audit(stage_dir, refs)

    if args.dry_run:
        print(f"Dry-run complete! Staged zero-pickle Dataset ready at: {stage_dir.relative_to(REPO_ROOT)}")
        return

    publish_to_hf(stage_dir, args.repo_id)


if __name__ == "__main__":
    main()
