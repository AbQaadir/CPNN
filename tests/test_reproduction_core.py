"""Automated verification test suite for CPNN local reproduction."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from cpnn.assets import REPO_ROOT
from cpnn.stats import BASELINE, heldout_mccv, summarize_random_baseline_ci

DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"
LOGS_DIR = REPO_ROOT / "logs"


def test_lean_repo_has_no_paper_content() -> None:
    assert not (REPO_ROOT / "paper").exists(), "paper/ directory should be removed"
    assert not (REPO_ROOT / "docs").exists(), "docs/ directory should be removed"


def test_mccv_statistical_engine_synthetic() -> None:
    """Deterministic unit test verifying 50/50 split selection, tie-breaking, and 95% CI."""
    n_puzzles = 200
    rng = np.random.default_rng(7)
    base = rng.random(n_puzzles) < 0.85
    better = rng.random(n_puzzles) < 0.95
    worse = rng.random(n_puzzles) < 0.70

    rows = [worse, better]
    keys = [("threats_opponent_ph", "13", -1.0), ("threats_opponent_ph", "13", -0.5)]
    for i in range(10):
        rows.append(rng.random(n_puzzles) < 0.86)
        keys.append((f"random_v{i}", "13", 0.25))
    rows.append(base)
    keys.append(BASELINE)

    idx = pd.MultiIndex.from_tuples(keys, names=["concept", "layer", "strength"])
    df = pd.DataFrame(np.stack(rows), index=idx, columns=[f"P{i}" for i in range(n_puzzles)])

    per_cell, headline = heldout_mccv(df, n_splits=50, seed=0)
    row = per_cell[(per_cell["concept"] == "threats_opponent_ph") & (per_cell["layer"] == "13")].iloc[0]
    assert row["most_selected_strength"] == -0.5
    assert 0.90 < row["heldout_mean"] < 1.0
    assert len(headline) == 50

    rnd_ci = summarize_random_baseline_ci(per_cell, ["13"], n_random=10)
    assert len(rnd_ci) == 1
    assert rnd_ci.iloc[0]["ci95_lo_pct"] < rnd_ci.iloc[0]["mean_pct"] < rnd_ci.iloc[0]["ci95_hi_pct"]


def test_leakage_and_stockfish8_audits_passed() -> None:
    leak_path = LOGS_DIR / "leakage_audit.json"
    assert leak_path.is_file(), "Run Phase 1 audit first"
    leak = json.loads(leak_path.read_text(encoding="utf-8"))
    assert leak["n_general"] == 10_000
    assert leak["n_forgotten_raw"] == 8_648
    assert leak["n_puzzle_id_overlap"] == 53
    assert leak["n_heldout_clean"] == 8_595
    assert leak["n_missing_pgn_histories"] == 0
    assert leak["matches_paper_53_and_8595"] is True

    sf_path = LOGS_DIR / "stockfish8_audit.json"
    assert sf_path.is_file(), "Missing Stockfish 8 audit log"
    sf = json.loads(sf_path.read_text(encoding="utf-8"))
    assert sf["passed_1e4_tolerance"] is True
    assert sf["max_abs_diff_safety_concepts_cp"] < 1e-4


def test_local_core_reproduced_metrics_and_artifacts() -> None:
    metrics_path = OUTPUTS_DIR / "local_core_metrics.json"
    assert metrics_path.is_file(), "Run Phase 2/3 local core reproduction first"
    m = json.loads(metrics_path.read_text(encoding="utf-8"))

    # BoardCache bit-for-bit parity
    parity = m["board_cache_parity"]
    assert parity["unsteered_pv_fm_exact_match"] is True
    assert parity["steered_pv_fm_exact_match"] is True

    # Headline numbers within strict reproduction tolerances (independent CCRL sample)
    assert abs(m["baseline"]["solve_rate_pct"] - 88.6) <= 0.15
    assert abs(m["forgotten_transfer"]["recovery_rate_pct"] - 71.7) <= 0.50
    assert abs(m["layer13_sweep"]["mccv_200_seed0_mean_pct"] - 92.43) <= 0.15
    assert abs(m["layer13_sweep"]["mccv_200_seed0_sd_pct"] - 0.25) <= 0.05

    # From-scratch independent CCRL gradient cosine similarity audit
    grad = m["gradient_recomputation"]
    if "posthoc_audit_cosine_vs_author_ref" in grad:
        assert grad["posthoc_audit_cosine_vs_author_ref"] >= 0.99

    # Outputs & Verdict exist
    assert (OUTPUTS_DIR / "figure6_local_reproduced.png").is_file()
    assert (OUTPUTS_DIR / "layer13_diagnostics.png").is_file()
    assert (REPO_ROOT / "VERDICT.md").is_file()


def test_full_modal_strict_fp32_reproduction_and_random_controls() -> None:
    """Verify complete 16-layer x 54-direction Modal Strict-FP32 sweep & 50 random controls."""
    full_path = OUTPUTS_DIR / "full_repro_metrics.json"
    assert full_path.is_file(), "Missing outputs/full_repro_metrics.json"
    f = json.loads(full_path.read_text(encoding="utf-8"))

    assert f["sweep_shape"] == [10369, 10000]
    assert f["precision"] == "strict_ieee_fp32"
    assert f["baseline_solved"] == 8856
    assert abs(f["layer13_threats_opp_mccv_mean_pct"] - 92.43) <= 0.15
    assert abs(f["layer13_threats_opp_mccv_sd_pct"] - 0.25) <= 0.05

    rnd = f["random_controls_50"]
    assert rnd["n_random_vectors"] == 50
    assert rnd["n_layers"] == 16
    assert rnd["layer13_rank"] == "1/51"
    assert rnd["layer13_gap_vs_random_pp"] >= 3.0
    assert rnd["layer13_z_score"] >= 5.0
    assert rnd["layer13_nonparametric_p"] < 0.02

    # Joint 200-split selection across all 768 safety settings
    assert f["joint_headline_mccv"]["l13_threats_opp_win_splits"] == 200

    # Norm-sample sensitivity ablation recovers exact 71.7% target
    trans = f["forgotten_transfer"]
    assert abs(trans["recovery_pct_n100"] - 71.7) <= 0.50
    assert abs(trans["recovery_pct_n10000"] - 71.7) <= 0.05

    # Publication full Figure 6 exists
    assert (OUTPUTS_DIR / "figure6_full_reproduced.png").is_file()
    assert (OUTPUTS_DIR / "figure6_full_reproduced.pdf").is_file()
