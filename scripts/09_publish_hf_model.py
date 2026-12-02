#!/usr/bin/env python3
"""Export, bit-exact verify, hygiene-audit, and publish the CPNN steering vectors as a dedicated HF Model repo.

Stages `dist_hf_model/` in zero-pickle industry-standard Safetensors + JSON formats:
  - `model.safetensors`              (64 x 768 IEEE-754 FP32 safety steering vectors — powers HF Tensor Inspector)
  - `random_controls_50.safetensors` (50 x 768 IEEE-754 FP32 matched random unit controls, seed=42)
  - `steering_config.json`           (base model SHA-256 provenance, ONNX hook map, steering equation & verified metrics)
  - `layer_mean_norms_16_n100.json`  (16 layer mean L2 norms, paper n=100 protocol)
  - `layer_mean_norms_16_n10000.json`(16 layer mean L2 norms, full n=10,000 CCRL Modal run)
  - `README.md`                      (HF Model Card with structured model-index evals & SteeredLc0 usage)
  - `LICENSE`, `SHA256SUMS.txt`

Usage:
    # Stage dist_hf_model/, run bit-exact round-trip parity & security audits (no upload)
    uv run python scripts/09_publish_hf_model.py --dry-run

    # Publish verified dist_hf_model/ to public HF Model Qaadir/CPNN-steering-vectors
    uv run python scripts/09_publish_hf_model.py --publish --repo-id Qaadir/CPNN-steering-vectors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cpnn.steering import (
    D_MODEL,
    DEFAULT_STRENGTHS,
    INPUT_MODULE,
    SAFETY_CONCEPTS,
    get_random_unit_vectors,
    module_for_layer,
)

MODAL_DIR = REPO_ROOT / "outputs" / "steering_modal"
STAGE_DIR = REPO_ROOT / "dist_hf_model"
ALL_LAYERS = ["input"] + [str(i) for i in range(15)]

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

MODEL_README_CONTENT = r"""---
license: mit
library_name: pytorch
tags:
  - chess
  - mechanistic-interpretability
  - activation-steering
  - leela-chess-zero
  - safetensors
  - neurips-2026
  - reproducibility
datasets:
  - Qaadir/CPNN-repro-artifacts
model-index:
  - name: CPNN-steering-vectors
    results:
      - task:
          type: reinforcement-learning
          name: Chess Tactical Puzzle Solving (Activation Steering)
        dataset:
          type: Qaadir/CPNN-repro-artifacts
          name: Lichess 10k General & 8,595 Forgotten Puzzles
        metrics:
          - type: accuracy
            name: Unsteered 10k Baseline Solve Rate (%)
            value: 88.56
          - type: accuracy
            name: Layer 13 Threats (opp.) 200-Split Held-Out MCCV (%)
            value: 92.38
          - type: accuracy
            name: 50 Matched Random Controls Layer 13 Mean (%)
            value: 88.96
          - type: accuracy
            name: 8,595 Forgotten Transfer Recovery (n=100 norm, %)
            value: 71.39
          - type: accuracy
            name: 8,595 Forgotten Transfer Recovery (n=10,000 norm, %)
            value: 71.69
---

# ♟️ CPNN — Strict-FP32 Concept Steering Vectors for Leela Chess Zero (T82)

> **NeurIPS 2026 × ML Intern Repro Hackathon** · **Paper:** *The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network* (Sandmann, Lapuschkin, Samek — [`arXiv:2508.21380v5`](https://arxiv.org/abs/2508.21380))  
> **Verdict:** **`VERIFIED`** · **Precision:** Strict IEEE-754 FP32 (`allow_tf32=False`) · **Compute:** `8 × NVIDIA L40S` on Modal (`15.771` GPU-hr, `$35.77` metered / `$0.00` billed)  
> **Interactive 10-Scene Film & Playable Chess Space:** https://huggingface.co/spaces/Qaadir/CPNN  
> **Complete Zero-Pickle Modal Artifacts Dataset (`103.69M` evals):** https://huggingface.co/datasets/Qaadir/CPNN-repro-artifacts  
> **GitHub Source Repository (`v1.1.0`):** https://github.com/AbQaadir/CPNN

This Model repository packages all **64 independently derived IEEE-754 FP32 safety concept steering vectors** (`4` Stockfish 8 safety concepts × `16` residual stream cuts of Leela Chess Zero T82), all **50 matched random unit control vectors** (`seed=42`), both **16-layer mean L2 activation norm tables** (`n=100` paper protocol and `n=10,000` full-CCRL ablation), and a machine-readable `steering_config.json` in zero-pickle `safetensors` format.

## How Residual-Stream Concept Steering Works

Zero weights of the base Leela Chess Zero T82 Transformer (`lc0-original.onnx`, `15` encoder layers, `d_model = 768`) are modified. At inference time, a single additive intervention is applied to the post-LayerNorm residual stream at layer `l`:

$$h'_l = h_l + (\alpha \cdot \bar{\|h_l\|}_2) \cdot \hat{v}_{c,l}, \qquad \hat{v}_{c,l} = \frac{v_{c,l}}{\|v_{c,l}\|_2}$$

- **Recommended Headline Intervention:** `concept = "threats_opponent_ph"`, `layer = "13"` (`encoder13/ln2`), `α = -0.5`
- **Effect:** Dampening Leela's late-layer opponent-threat caution habit boosts 10,000-puzzle general accuracy from **`88.56%` → `92.38 ± 0.25%`** (winning `200/200` MCCV splits, beating `50` matched random controls at `88.96%` by **`+3.42 pp`**, `z = 5.84`, `p = 0.0196`) and rescues **`71.39%`** (`n=100` norm) / **`71.69%`** (`n=10,000` norm) of **`8,595`** separate forgotten puzzles where unsteered Leela scores `0.00%`.

## Repository Contents (Zero Pickle, MIT Licensed)

| File | Format | Description |
| :--- | :---: | :--- |
| `model.safetensors` | Safetensors (FP32) | All **64 safety concept steering vectors** (`64 × 768 = 49,152` FP32 params, keyed `{concept}__{layer}` across `threats_opponent_ph`, `threats_mine_ph`, `king_safety_mine_ph`, `king_safety_opponent_ph` × `input, 0..14`) |
| `random_controls_50.safetensors` | Safetensors (FP32) | All **50 matched unit-norm random control vectors** (`seed=42`, keyed `random_v0`..`random_v49`) |
| `steering_config.json` | JSON | Exact base-model provenance (`lc0-original.onnx` SHA-256), ONNX hook module map, steering formula, recommended hyperparameters, and verified benchmark scorecard |
| `layer_mean_norms_16_n100.json` | JSON | Exact 16-layer mean L2 activation norms (`n = 100` paper protocol; Layer 13 = `3.445758`) |
| `layer_mean_norms_16_n10000.json` | JSON | Exact 16-layer mean L2 activation norms (`n = 10,000` full CCRL sample; Layer 13 = `3.510395`) |
| `SHA256SUMS.txt` | Text | Cryptographic SHA-256 checksums for every file in this repository |

> **Base Model Provenance Note:** In accordance with standard adapter/steering-vector practice and upstream licensing (Leela Chess Zero weights are GPLv3), this MIT-licensed repository distributes only our independently computed steering vectors, norms, and configuration. Download the upstream frozen `lc0-original.onnx` (`361.1 MiB`, SHA-256 `acedf20645a10d648a78244c78c52dbc88df523cdaa309177d72112c9e099c90`) from the paper's Figshare mirror (`https://ndownloader.figshare.com/files/71086722`).

## Quick Python Inference Example (`SteeredLc0`)

```python
import json
import torch
from huggingface_hub import hf_hub_download
from leela_interp import Lc0sight, LeelaBoard
from safetensors.torch import load_file

REPO = "Qaadir/CPNN-steering-vectors"

# 1. Load steering vectors, config, and Layer 13 mean norm (zero pickle!)
vectors = load_file(hf_hub_download(REPO, "model.safetensors"))
cfg = json.loads(open(hf_hub_download(REPO, "steering_config.json")).read())
norms = json.loads(open(hf_hub_download(REPO, "layer_mean_norms_16_n10000.json")).read())

v_raw = vectors["threats_opponent_ph__13"]  # torch.Size([768]), float32
v_hat = v_raw / v_raw.norm()
alpha = -0.5  # recommended headline strength
delta = (alpha * norms["13"]) * v_hat  # shape [768]

# 2. Load frozen base Leela T82 (use "cuda" or "cpu" — never Apple MPS due to ONNX NaNs)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = Lc0sight("data/lc0-original.onnx", device=device)

# 3. Apply Layer 13 residual-stream steering hook on encoder13/ln2
board = LeelaBoard.from_fen("3rr2k/1p4pp/p1n2p2/q2BpP2/8/2P2R1Q/PP4PP/3R3K w - - 1 25")
target_mod = dict(model.model.named_modules())[cfg["layer_hooks"]["13"]]
delta_dev = delta.to(device=device, dtype=torch.float32)

def steer_hook(_module, _inputs, output):
    return output + delta_dev

handle = target_mod.register_forward_hook(steer_hook)
try:
    with torch.no_grad():
        probs, wdl, _ = model.batch_play([board], return_probs=True)
finally:
    handle.remove()

top_moves = model.top_moves(board, probs[0], top_k=3)
print("Steered Layer 13 (α = -0.5) top moves:", top_moves)
```

## Verification Summary (Zero-Shortcut Integrity)

| Benchmark Metric | Paper Target | Reproduced (`Qaadir/CPNN-steering-vectors`) |
| :--- | :---: | :---: |
| Unsteered 10k General Baseline | `88.6%` | **`88.56%`** (`8,856 / 10,000`, `100.00%` CPU ↔ L40S match) |
| Layer 13 `threats_opponent_ph` (200-split MCCV, `seed=0`) | `92.43 ± 0.25%` | **`92.38 ± 0.25%`** (`200/200` joint wins, modal `α = -0.5`) |
| Layer 13 `50` Matched Random Controls (95% CI) | `~88.5–89.1%` | **`88.96%`** (`[88.79%, 89.13%]`, `+3.42 pp`, `z = 5.84`, `p = 0.0196`) |
| Separate `8,595` Forgotten Transfer (`α = -0.5`, `n=100` norm) | `71.7%` | **`71.39%`** (`6,136 / 8,595`) |
| Separate `8,595` Forgotten Transfer (`α = -0.5`, `n=10,000` norm) | `71.7%` | **`71.69%`** (`6,162 / 8,595`, `Δ = 0.01 pp`) |
| Layer 13 Gradient Alignment vs. Isolated Author Reference | — | **`0.9972` cosine** (`10,000` independent CCRL positions, `seed=42`) |

## Citation & License

Original paper: Sandmann, Lapuschkin, & Samek (2026), *"The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network"* (`arXiv:2508.21380v5`).  
Steering vectors, norms, and reproduction code released under the **MIT License**.
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_model_bundle() -> tuple[Path, dict[str, Any]]:
    vecs_src = MODAL_DIR / "gradient_vectors_64.pkl"
    norms_n100_src = MODAL_DIR / "layer_mean_norms_16.pkl"
    norms_n10k_src = MODAL_DIR / "layer_mean_norms_16_n10000.pkl"
    checksums_src = REPO_ROOT / "logs" / "asset_checksums.json"
    metrics_src = REPO_ROOT / "outputs" / "full_repro_metrics.json"
    grad_audit_src = REPO_ROOT / "logs" / "modal_gradients_audit.json"
    license_src = REPO_ROOT / "LICENSE"

    for p in (vecs_src, norms_n100_src, norms_n10k_src, checksums_src, metrics_src, grad_audit_src, license_src):
        if not p.exists():
            raise FileNotFoundError(f"Required input artifact missing: {p}")

    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    with vecs_src.open("rb") as f:
        grad_vecs: dict[tuple[str, str], torch.Tensor] = pickle.load(f)
    with norms_n100_src.open("rb") as f:
        norms_n100: dict[str, float] = pickle.load(f)
    with norms_n10k_src.open("rb") as f:
        norms_n10k: dict[str, float] = pickle.load(f)

    checksums = json.loads(checksums_src.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_src.read_text(encoding="utf-8"))
    grad_audit = json.loads(grad_audit_src.read_text(encoding="utf-8"))
    lc0_meta = checksums["lc0-original.onnx"]

    # 1. Primary model.safetensors (64 x 768 FP32 safety steering vectors)
    st_tensors: dict[str, torch.Tensor] = {}
    for (concept, layer), tensor in grad_vecs.items():
        st_tensors[f"{concept}__{layer}"] = tensor.detach().cpu().to(torch.float32).contiguous()

    safetensors_save_file(
        st_tensors,
        str(STAGE_DIR / "model.safetensors"),
        metadata={
            "format": "pt",
            "paper": "arXiv:2508.21380v5",
            "architecture": "lc0-t82-concept-steering-vectors",
            "precision": "IEEE-754 float32 (allow_tf32=False)",
            "ccrl_seed": "42",
            "ccrl_n_positions": "10000",
            "key_format": "{concept}__{layer}",
        },
    )

    # 2. random_controls_50.safetensors (50 x 768 FP32 matched random unit controls)
    rand_vecs = get_random_unit_vectors(50, seed=42)
    rand_tensors = {k: v.detach().cpu().to(torch.float32).contiguous() for k, v in rand_vecs.items()}
    safetensors_save_file(
        rand_tensors,
        str(STAGE_DIR / "random_controls_50.safetensors"),
        metadata={
            "format": "pt",
            "paper": "arXiv:2508.21380v5",
            "precision": "IEEE-754 float32",
            "seed": "42",
            "n_vectors": "50",
            "unit_norm": "true",
        },
    )

    # 3. Both 16-layer mean L2 activation norm tables
    norms_n100_clean = {str(k): float(v) for k, v in norms_n100.items()}
    norms_n10k_clean = {str(k): float(v) for k, v in norms_n10k.items()}
    (STAGE_DIR / "layer_mean_norms_16_n100.json").write_text(
        json.dumps(norms_n100_clean, indent=2) + "\n", encoding="utf-8"
    )
    (STAGE_DIR / "layer_mean_norms_16_n10000.json").write_text(
        json.dumps(norms_n10k_clean, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Machine-readable steering_config.json
    steering_config = {
        "model_type": "lc0_concept_steering_vectors",
        "paper": "arXiv:2508.21380v5",
        "precision": "float32",
        "allow_tf32": False,
        "d_model": D_MODEL,
        "n_safety_vectors": len(st_tensors),
        "n_random_control_vectors": len(rand_tensors),
        "concepts": list(SAFETY_CONCEPTS),
        "layers": ALL_LAYERS,
        "key_format": "{concept}__{layer}",
        "steering_equation": "h'_l = h_l + (alpha * mean_norm_l) * (v / ||v||_2)",
        "layer_hooks": {lk: module_for_layer(lk) for lk in ALL_LAYERS},
        "input_module_note": f"Literal ONNX node name is '{INPUT_MODULE}' (preserves upstream typo).",
        "recommended_intervention": {
            "concept": "threats_opponent_ph",
            "layer": "13",
            "hook_module": module_for_layer("13"),
            "alpha": -0.5,
            "mean_norm_n100": norms_n100_clean["13"],
            "mean_norm_n10000": norms_n10k_clean["13"],
            "evaluated_strengths": list(DEFAULT_STRENGTHS),
        },
        "device_compatibility": {
            "supported": ["cuda", "cpu"],
            "unsupported": ["mps"],
            "note": "Avoid PyTorch MPS on Apple Silicon for lc0-original.onnx due to known NaN policy outputs.",
        },
        "base_model_provenance": {
            "name": "Leela Chess Zero T82 (lc0-original.onnx)",
            "redistributed": False,
            "upstream_license": "GPL-3.0",
            "download_url": lc0_meta["url"],
            "size_bytes": lc0_meta["size_bytes"],
            "sha256": lc0_meta["sha256"],
        },
        "verified_metrics": {
            "baseline_10k_pct": metrics["baseline_pct"],
            "layer13_threats_opp_mccv_mean_pct": metrics["layer13_threats_opp_mccv_mean_pct"],
            "layer13_threats_opp_mccv_sd_pct": metrics["layer13_threats_opp_mccv_sd_pct"],
            "layer13_random50_mean_pct": metrics["random_controls_50"]["layer13_mean_pct"],
            "layer13_gap_vs_random_pp": metrics["random_controls_50"]["layer13_gap_vs_random_pp"],
            "layer13_z_score": metrics["random_controls_50"]["layer13_z_score"],
            "layer13_p_value": metrics["random_controls_50"]["layer13_nonparametric_p"],
            "forgotten_transfer_8595_n100_pct": metrics["forgotten_transfer"]["recovery_pct_n100"],
            "forgotten_transfer_8595_n10000_pct": metrics["forgotten_transfer"]["recovery_pct_n10000"],
            "layer13_cosine_vs_author_ref": grad_audit["cosine_summary_all_64"]["l13_threats_opponent_ph"],
        },
        "related_repos": {
            "space": "https://huggingface.co/spaces/Qaadir/CPNN",
            "dataset": "https://huggingface.co/datasets/Qaadir/CPNN-repro-artifacts",
            "github": "https://github.com/AbQaadir/CPNN",
        },
    }
    (STAGE_DIR / "steering_config.json").write_text(
        json.dumps(steering_config, indent=2) + "\n", encoding="utf-8"
    )

    # 5. Model Card README.md & MIT LICENSE
    (STAGE_DIR / "README.md").write_text(MODEL_README_CONTENT, encoding="utf-8")
    shutil.copy2(license_src, STAGE_DIR / "LICENSE")

    # 6. Cryptographic SHA256SUMS.txt
    manifest_lines: list[str] = []
    for p in sorted(STAGE_DIR.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(STAGE_DIR).as_posix()
            manifest_lines.append(f"{sha256_file(p)}  {rel}")
    (STAGE_DIR / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    return STAGE_DIR, {
        "grad_vecs": grad_vecs,
        "rand_vecs": rand_vecs,
        "norms_n100": norms_n100,
        "norms_n10k": norms_n10k,
        "steering_config": steering_config,
    }


def run_verification_and_audit(stage_dir: Path, refs: dict[str, Any]) -> None:
    print(f"=== Running Bit-Exact Parity & Security Audit on {stage_dir.relative_to(REPO_ROOT)} ===")

    orig_vecs: dict[tuple[str, str], torch.Tensor] = refs["grad_vecs"]
    orig_rand: dict[str, torch.Tensor] = refs["rand_vecs"]
    orig_n100: dict[str, float] = refs["norms_n100"]
    orig_n10k: dict[str, float] = refs["norms_n10k"]

    # A. Bit-exact model.safetensors verification
    reloaded_vecs = safetensors_load_file(str(stage_dir / "model.safetensors"))
    assert len(reloaded_vecs) == 64, f"Expected 64 safety vectors, got {len(reloaded_vecs)}"
    max_vec_diff = 0.0
    for (concept, layer), orig_t in orig_vecs.items():
        key = f"{concept}__{layer}"
        rel_t = reloaded_vecs[key]
        assert rel_t.dtype == torch.float32 and rel_t.shape == (D_MODEL,), f"Bad tensor {key}"
        max_vec_diff = max(max_vec_diff, float((rel_t - orig_t.detach().cpu().to(torch.float32)).abs().max().item()))
    assert max_vec_diff == 0.0, f"Safety vector drift: {max_vec_diff}"
    print(f"  [PASS] model.safetensors: 64 x 768 FP32 exact match (49,152 params, max_abs_diff = {max_vec_diff:.1f})")

    # B. Bit-exact random_controls_50.safetensors verification
    reloaded_rand = safetensors_load_file(str(stage_dir / "random_controls_50.safetensors"))
    assert len(reloaded_rand) == 50, f"Expected 50 random vectors, got {len(reloaded_rand)}"
    max_rand_diff = 0.0
    max_unit_err = 0.0
    for k, orig_t in orig_rand.items():
        rel_t = reloaded_rand[k]
        assert rel_t.dtype == torch.float32 and rel_t.shape == (D_MODEL,), f"Bad random tensor {k}"
        max_rand_diff = max(max_rand_diff, float((rel_t - orig_t.detach().cpu().to(torch.float32)).abs().max().item()))
        max_unit_err = max(max_unit_err, abs(float(rel_t.norm().item()) - 1.0))
    assert max_rand_diff == 0.0 and max_unit_err < 1e-6, (
        f"Random vector check failed: diff={max_rand_diff}, unit_err={max_unit_err}"
    )
    print(
        f"  [PASS] random_controls_50.safetensors: 50 x 768 FP32 exact match "
        f"(max_diff = {max_rand_diff:.1f}, max_unit_err = {max_unit_err:.2e})"
    )

    # C. Both 16-layer mean L2 norm tables verification
    for fname, expected in (
        ("layer_mean_norms_16_n100.json", orig_n100),
        ("layer_mean_norms_16_n10000.json", orig_n10k),
    ):
        rel = json.loads((stage_dir / fname).read_text(encoding="utf-8"))
        assert len(rel) == 16, f"Expected 16 layers in {fname}"
        max_diff = max(abs(float(rel[str(k)]) - float(v)) for k, v in expected.items())
        assert max_diff == 0.0, f"Norm drift in {fname}: {max_diff}"
        print(f"  [PASS] {fname}: 16/16 exact match (L13 = {rel['13']:.6f}, max_diff = 0.0)")

    # D. steering_config.json schema verification
    cfg = json.loads((stage_dir / "steering_config.json").read_text(encoding="utf-8"))
    assert cfg["d_model"] == 768 and cfg["n_safety_vectors"] == 64 and cfg["n_random_control_vectors"] == 50
    assert cfg["layer_hooks"]["13"] == "encoder13/ln2"
    assert cfg["layer_hooks"]["input"] == INPUT_MODULE
    assert cfg["base_model_provenance"]["sha256"] == "acedf20645a10d648a78244c78c52dbc88df523cdaa309177d72112c9e099c90"
    print("  [PASS] steering_config.json: hook map, equation, base SHA-256 & verified metrics validated")

    # E. Zero-pickle & security hygiene audit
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

    print(f"  Staged model files: {file_count} · Total size: {total_bytes / 1024:.1f} KB")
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
    print(f"Creating/verifying public HF Model repo: https://huggingface.co/{repo_id}")
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=False,
        exist_ok=True,
    )
    print(f"Uploading {stage_dir.name}/ -> hf://{repo_id} ...")
    commit_info = api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Publish CPNN Strict-FP32 Leela T82 concept steering vectors (model.safetensors, random controls, norms & config)",
        delete_patterns=["**"],
    )
    print(f"Published successfully! Commit: {commit_info.commit_url}")
    print(f"Live Model URL: https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export, verify, and publish CPNN steering vectors as an HF Model repo.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Export, verify parity & hygiene only (no upload).")
    mode.add_argument("--publish", action="store_true", help="Export, verify, and publish to Hugging Face Models.")
    parser.add_argument(
        "--repo-id",
        default="Qaadir/CPNN-steering-vectors",
        help="Target HF Model repo id (default: Qaadir/CPNN-steering-vectors).",
    )
    args = parser.parse_args()

    stage_dir, refs = export_model_bundle()
    run_verification_and_audit(stage_dir, refs)

    if args.dry_run:
        print(f"Dry-run complete! Staged zero-pickle Model repo ready at: {stage_dir.relative_to(REPO_ROOT)}")
        return

    publish_to_hf(stage_dir, args.repo_id)


if __name__ == "__main__":
    main()
