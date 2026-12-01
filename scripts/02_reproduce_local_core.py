#!/usr/bin/env python3
"""Phase 2B & Phase 3 Local Core Claim Reproduction on Apple M5 Pro CPU:
  1. Bit-for-bit BoardCache parity test vs naive LeelaBoard.from_pgn (100 puzzles)
  2. Unsteered baseline on all 10,000 general puzzles (target: 88.6%)
  3. From-scratch recomputation of Layer 13 `threats_opponent_ph` gradient vector
     & Layer 13 mean activation norm over 10,000 CCRL positions (seed=42)
     + post-hoc cosine-similarity audit vs data/author_ref/
  4. Separate forgotten transfer evaluation on all 8,595 clean forgotten puzzles
     (alpha=0.0 vs frozen alpha=-0.5 * norm["13"]) (target: 71.7% recovery)
     + bonus FEN-dedup sensitivity check
  5. Layer 13 `threats_opponent_ph` 12-strength sweep on all 10,000 puzzles
     (checkpointed after every strength -> zero lost work!)
     -> 200-split MCCV (seed=0) + 5-seed robustness (target: 92.43 +/- 0.25%)
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch
from leela_interp import Lc0sight

from cpnn.assets import REPO_ROOT
from cpnn.board_cache import PuzzleBoardCache
from cpnn.stockfish_audit import compute_fresh_safety_deltas, ensure_stockfish8_binary
from cpnn.stats import (
    BASELINE,
    build_clean_forgotten_transfer_set,
    heldout_mccv,
    multi_seed_mccv_robustness,
    puzzle_groups,
)
from cpnn.steering import (
    DEFAULT_STRENGTHS,
    combine_sweep_dir,
    compute_concept_gradient_full,
    compute_layer_mean_norms,
    ensure_determinism,
    evaluate_steered_cached,
    evaluate_steered_naive,
    select_device,
)

DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"
STEERING_DIR = OUTPUTS_DIR / "steering"
CONDITIONS_DIR = STEERING_DIR / "conditions"
LOGS_DIR = REPO_ROOT / "logs"

TARGET_CONCEPT = "threats_opponent_ph"
TARGET_LAYER = "13"


def run_parity_gate(model: Lc0sight, general_df: pd.DataFrame, cache: PuzzleBoardCache, n_parity: int = 100) -> Dict[str, object]:
    """Assert 100.00% bit-for-bit equality between BoardCache and naive PGN parsing."""
    df_sub = general_df.iloc[:n_parity].reset_index(drop=True)
    cache_sub = cache.slice(n_parity)

    t0 = time.time()
    naive_base = evaluate_steered_naive(model, df_sub, None, None, 0.0)
    t_naive_base = time.time() - t0

    t0 = time.time()
    cached_base = evaluate_steered_cached(model, cache_sub, None, None, 0.0)
    t_cached_base = time.time() - t0

    rng = np.random.RandomState(123)
    test_vec = torch.from_numpy((rng.randn(768) / np.linalg.norm(rng.randn(768))).astype(np.float32))
    # Deterministic unit vector
    v_raw = np.random.RandomState(123).randn(768).astype(np.float32)
    test_vec = torch.from_numpy(v_raw / np.linalg.norm(v_raw))

    t0 = time.time()
    naive_steer = evaluate_steered_naive(model, df_sub, test_vec, 13, -10.0)
    t_naive_steer = time.time() - t0

    t0 = time.time()
    cached_steer = evaluate_steered_cached(model, cache_sub, test_vec, 13, -10.0)
    t_cached_steer = time.time() - t0

    base_exact = bool(np.array_equal(naive_base["pv"], cached_base["pv"]) and np.array_equal(naive_base["fm"], cached_base["fm"]))
    steer_exact = bool(np.array_equal(naive_steer["pv"], cached_steer["pv"]) and np.array_equal(naive_steer["fm"], cached_steer["fm"]))
    ent_max_diff = float(max(np.max(np.abs(naive_base["entropy"] - cached_base["entropy"])), np.max(np.abs(naive_steer["entropy"] - cached_steer["entropy"]))))

    report = {
        "n_puzzles": n_parity,
        "unsteered_pv_fm_exact_match": base_exact,
        "steered_pv_fm_exact_match": steer_exact,
        "max_entropy_abs_diff": ent_max_diff,
        "naive_base_sec": round(t_naive_base, 2),
        "cached_base_sec": round(t_cached_base, 2),
        "naive_steer_sec": round(t_naive_steer, 2),
        "cached_steer_sec": round(t_cached_steer, 2),
        "speedup_factor": round((t_naive_base + t_naive_steer) / max(t_cached_base + t_cached_steer, 1e-6), 2),
    }
    assert base_exact and steer_exact, f"BoardCache parity FAILED: {report}"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2B/3 Local Core Claim Reproduction")
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--smoke-puzzles", type=int, default=100)
    parser.add_argument("--smoke-grad-positions", type=int, default=64)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--skip-transfer", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    args = parser.parse_args()

    ensure_determinism(42)
    device = select_device(args.device)
    STEERING_DIR.mkdir(parents=True, exist_ok=True)
    CONDITIONS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    is_smoke = args.mode == "smoke"
    tag = "smoke" if is_smoke else "full"
    print(f"=== Running Phase 2B/3 Local Core Reproduction (mode={tag}, device={device}) ===")

    t0 = time.time()
    model = Lc0sight(str(DATA_DIR / "lc0-original.onnx"), device=device)
    print(f"Loaded lc0-original.onnx on {device} in {time.time() - t0:.1f}s")

    general_df = pd.read_csv(DATA_DIR / "puzzles.csv")
    if is_smoke:
        general_df = general_df.iloc[: args.smoke_puzzles].reset_index(drop=True)

    print(f"Pre-parsing {len(general_df)} general puzzles into PuzzleBoardCache...")
    t0 = time.time()
    general_cache = PuzzleBoardCache.from_dataframe(general_df, model)
    t_cache = time.time() - t0
    print(f"Built PuzzleBoardCache ({len(general_cache)} puzzles) in {t_cache:.1f}s")

    metrics: Dict[str, object] = {
        "mode": tag,
        "device": str(device),
        "n_general_puzzles": len(general_df),
        "board_cache_build_sec": round(t_cache, 2),
    }

    # --- [1] Bit-for-bit BoardCache Parity Gate ---
    print("\n=== [1/5] Bit-for-Bit BoardCache Parity Gate ===")
    parity = run_parity_gate(model, general_df, general_cache, n_parity=min(100, len(general_df)))
    metrics["board_cache_parity"] = parity
    print(json.dumps(parity, indent=2))

    # --- [2] Unsteered Baseline ---
    print(f"\n=== [2/5] Unsteered Baseline ({len(general_df)} puzzles) ===")
    baseline_path = STEERING_DIR / (f"baseline_{tag}.pkl" if is_smoke else "baseline.pkl")
    if baseline_path.exists():
        with baseline_path.open("rb") as f:
            cand = pickle.load(f)
        if len(cand["pv"]) == len(general_df):
            base_res = cand
            t_base = 0.0
            print(f"  [cached] {baseline_path.relative_to(REPO_ROOT)}")
        else:
            baseline_path.unlink()
    if not baseline_path.exists():
        t0 = time.time()
        base_res = evaluate_steered_cached(model, general_cache, None, None, 0.0, batch_size=args.batch_size, show_progress=True)
        t_base = time.time() - t0
        with baseline_path.open("wb") as f:
            pickle.dump(base_res, f)
    base_pct = 100.0 * float(base_res["pv"].mean())
    print(f"  Unsteered baseline PV solve rate: {base_pct:.2f}% ({int(base_res['pv'].sum())}/{len(base_res['pv'])}) in {t_base:.1f}s")
    metrics["baseline"] = {
        "solve_rate_pct": round(base_pct, 4),
        "n_solved": int(base_res["pv"].sum()),
        "n_total": int(len(base_res["pv"])),
        "elapsed_sec": round(t_base, 2),
        "paper_target_pct": 88.6,
    }
    if not is_smoke:
        assert abs(base_pct - 88.6) < 0.25, f"Baseline {base_pct:.2f}% deviated from 88.6% target!"

    # --- [3] Recompute Layer 13 Gradient Vector & Layer Norm from Scratch ---
    print(f"\n=== [3/5] Recomputing Layer {TARGET_LAYER} {TARGET_CONCEPT} Gradient & Mean Norm from Raw CCRL ===")
    grad_path = STEERING_DIR / (f"gradient_L13_{tag}.pkl" if is_smoke else "gradient_vectors_local.pkl")
    norm_path = STEERING_DIR / (f"norms_L13_{tag}.pkl" if is_smoke else "layer_mean_norms_local.pkl")

    if grad_path.exists() and norm_path.exists():
        with grad_path.open("rb") as f:
            grad_cache = pickle.load(f)
        with norm_path.open("rb") as f:
            layer_norms = pickle.load(f)
        t_grad = 0.0
        print(f"  [cached] {grad_path.relative_to(REPO_ROOT)} & {norm_path.relative_to(REPO_ROOT)}")
    else:
        with (DATA_DIR / "ccrl_boards_independent_seed42.pkl").open("rb") as f:
            ccrl_boards = pickle.load(f)
        sf_bin = ensure_stockfish8_binary(DATA_DIR)
        if is_smoke:
            ccrl_boards = ccrl_boards[: args.smoke_grad_positions]
            concept_deltas_fresh = compute_fresh_safety_deltas(
                ccrl_boards, sf_bin, DATA_DIR / "fresh_sf8_safety_deltas_smoke.pkl", max_workers=8
            )
        else:
            concept_deltas_fresh = compute_fresh_safety_deltas(
                ccrl_boards, sf_bin, DATA_DIR / "fresh_sf8_safety_deltas_10k.pkl", max_workers=10
            )

        t0 = time.time()
        vec_l13 = compute_concept_gradient_full(
            model, ccrl_boards, concept_deltas_fresh, TARGET_CONCEPT, int(TARGET_LAYER), show_progress=True
        )
        norms = compute_layer_mean_norms(model, ccrl_boards, [int(TARGET_LAYER)], n_sample=min(100, len(ccrl_boards)))
        t_grad = time.time() - t0
        grad_cache = {(TARGET_CONCEPT, TARGET_LAYER): vec_l13}
        layer_norms = norms
        with grad_path.open("wb") as f:
            pickle.dump(grad_cache, f)
        with norm_path.open("wb") as f:
            pickle.dump(layer_norms, f)

    vec_l13 = grad_cache[(TARGET_CONCEPT, TARGET_LAYER)]
    norm_l13 = float(layer_norms[TARGET_LAYER])
    grad_audit: Dict[str, object] = {
        "concept": TARGET_CONCEPT,
        "layer": TARGET_LAYER,
        "recomputed_vector_l2_norm": float(vec_l13.norm().item()),
        "recomputed_layer_mean_norm": norm_l13,
        "elapsed_sec": round(t_grad, 2),
    }
    # Post-hoc audit comparison against isolated author reference (if present)
    ref_grad_path = DATA_DIR / "author_ref" / "steering" / "gradient_vectors.pkl"
    ref_norm_path = DATA_DIR / "author_ref" / "steering" / "layer_mean_norms.pkl"
    if ref_grad_path.exists() and ref_norm_path.exists():
        with ref_grad_path.open("rb") as f:
            ref_grads = pickle.load(f)
        with ref_norm_path.open("rb") as f:
            ref_norms = pickle.load(f)
        ref_vec = ref_grads[(TARGET_CONCEPT, TARGET_LAYER)].detach().cpu().float()
        cos_sim = float(torch.nn.functional.cosine_similarity(vec_l13.unsqueeze(0), ref_vec.unsqueeze(0)).item())
        ref_norm_13 = float(ref_norms[TARGET_LAYER])
        grad_audit["posthoc_audit_cosine_vs_author_ref"] = round(cos_sim, 6)
        grad_audit["posthoc_audit_norm_rel_err_vs_author_ref"] = round(abs(norm_l13 - ref_norm_13) / max(ref_norm_13, 1e-12), 6)
    metrics["gradient_recomputation"] = grad_audit
    print(json.dumps(grad_audit, indent=2))

    # --- [4] Forgotten Transfer Set (8,595 Separate Puzzles) ---
    if not args.skip_transfer:
        print("\n=== [4/5] Separate Forgotten Transfer Evaluation (8,595 Clean Puzzles, α = -0.5) ===")
        full_general_df = pd.read_csv(DATA_DIR / "puzzles.csv")
        forgotten_df = pd.read_pickle(DATA_DIR / "forgotten_puzzles_without_corruptions.pkl")
        heldout_df, leak_audit = build_clean_forgotten_transfer_set(
            full_general_df, forgotten_df, DATA_DIR / "puzzle_histories.csv"
        )
        if is_smoke:
            heldout_df = heldout_df.iloc[: args.smoke_puzzles].reset_index(drop=True)

        transfer_path = STEERING_DIR / (f"transfer_L13_{tag}.pkl" if is_smoke else "transfer_L13_reproduced.pkl")
        if transfer_path.exists():
            with transfer_path.open("rb") as f:
                transfer_res = pickle.load(f)
            t_trans = 0.0
            print(f"  [cached] {transfer_path.relative_to(REPO_ROOT)}")
        else:
            t0 = time.time()
            heldout_cache = PuzzleBoardCache.from_dataframe(heldout_df, model)
            unsteered_f = evaluate_steered_cached(model, heldout_cache, None, None, 0.0, batch_size=args.batch_size, show_progress=True)
            steered_f = evaluate_steered_cached(
                model, heldout_cache, vec_l13, int(TARGET_LAYER), -0.5 * norm_l13, batch_size=args.batch_size, show_progress=True
            )
            t_trans = time.time() - t0
            transfer_res = {
                "puzzle_ids": heldout_df["PuzzleId"].astype(str).tolist(),
                "fen_overlaps_general": heldout_df["fen_overlaps_general"].to_numpy(dtype=bool),
                "unsteered_pv": unsteered_f["pv"],
                "steered_pv": steered_f["pv"],
            }
            with transfer_path.open("wb") as f:
                pickle.dump(transfer_res, f)

        unsteered_pv = transfer_res["unsteered_pv"]
        steered_pv = transfer_res["steered_pv"]
        fen_ov = transfer_res["fen_overlaps_general"]
        rec_rate = 100.0 * float(steered_pv[~unsteered_pv].mean())
        # Bonus check: recovery rate excluding any FEN-level overlaps too
        clean_fen_mask = (~unsteered_pv) & (~fen_ov)
        rec_rate_fen_clean = 100.0 * float(steered_pv[clean_fen_mask].mean()) if clean_fen_mask.any() else rec_rate

        transfer_summary = {
            "n_heldout_puzzles": int(len(unsteered_pv)),
            "n_unsteered_solved": int(unsteered_pv.sum()),
            "n_unsteered_forgotten": int((~unsteered_pv).sum()),
            "n_recovered": int(steered_pv[~unsteered_pv].sum()),
            "recovery_rate_pct": round(rec_rate, 4),
            "recovery_rate_after_bonus_fen_dedup_pct": round(rec_rate_fen_clean, 4),
            "paper_target_pct": 71.7,
            "elapsed_sec": round(t_trans, 2),
        }
        metrics["forgotten_transfer"] = transfer_summary
        print(json.dumps(transfer_summary, indent=2))

    # --- [5] Layer 13 12-Strength Sweep + 200-Split MCCV ---
    if not args.skip_sweep:
        print(f"\n=== [5/5] Layer 13 {TARGET_CONCEPT} 12-Strength Sweep ({len(general_df)} puzzles) ===")
        cond_dir = (STEERING_DIR / "conditions_smoke") if is_smoke else CONDITIONS_DIR
        cond_dir.mkdir(parents=True, exist_ok=True)
        strengths = [-0.5, 0.5] if is_smoke else list(DEFAULT_STRENGTHS)

        strength_rates: Dict[str, float] = {}
        sweep_t0 = time.time()
        for alpha in strengths:
            out_pkl = cond_dir / f"{TARGET_CONCEPT}_L{TARGET_LAYER}_s{alpha}.pkl"
            if out_pkl.exists():
                with out_pkl.open("rb") as f:
                    cand_r = pickle.load(f)
                if len(cand_r["pv"]) == len(general_df):
                    res = cand_r
                    dt = 0.0
                    status = "cached"
                else:
                    out_pkl.unlink()
            if not out_pkl.exists():
                t_a = time.time()
                res = evaluate_steered_cached(
                    model, general_cache, vec_l13, int(TARGET_LAYER), alpha * norm_l13, batch_size=args.batch_size
                )
                dt = time.time() - t_a
                with out_pkl.open("wb") as f:
                    pickle.dump(res, f)
                status = f"{dt:.1f}s"
            rate = float(res["pv"].mean())
            strength_rates[str(alpha)] = round(100.0 * rate, 4)
            print(f"  L13 α={alpha:+5.2f} -> {100.0 * rate:.2f}% ({int(res['pv'].sum())}/{len(res['pv'])}) [{status}]")

        sweep_df = combine_sweep_dir(cond_dir, baseline_path, general_cache.puzzle_ids)
        sweep_out = STEERING_DIR / (f"sweep_L13_{tag}.pkl.gz" if is_smoke else "sweep_L13_reproduced.pkl.gz")
        sweep_df.to_pickle(sweep_out)

        per_cell, _ = heldout_mccv(sweep_df, n_splits=200, seed=0)
        row_l13 = per_cell[(per_cell["concept"] == TARGET_CONCEPT) & (per_cell["layer"] == TARGET_LAYER)].iloc[0]
        robustness = multi_seed_mccv_robustness(sweep_df, TARGET_CONCEPT, TARGET_LAYER, seeds=(0, 1, 2, 3, 4))

        # Fixed alpha = -0.5 breakdown on general dataset
        base_bool = sweep_df.loc[BASELINE].to_numpy()
        fixed_bool = sweep_df.loc[(TARGET_CONCEPT, TARGET_LAYER, -0.5)].to_numpy()
        l13_summary: Dict[str, object] = {
            "strength_rates_pct": strength_rates,
            "mccv_200_seed0_mean_pct": round(100.0 * float(row_l13["heldout_mean"]), 4),
            "mccv_200_seed0_sd_pct": round(100.0 * float(row_l13["heldout_sd"]), 4),
            "most_selected_strength": float(row_l13["most_selected_strength"]),
            "paper_target_mccv": "92.43 +/- 0.25%",
            "multi_seed_robustness": robustness,
            "fixed_alpha_minus05_all_pct": round(100.0 * float(fixed_bool.mean()), 4),
            "fixed_alpha_minus05_gained": int((fixed_bool & ~base_bool).sum()),
            "fixed_alpha_minus05_regressed": int((base_bool & ~fixed_bool).sum()),
            "sweep_elapsed_sec": round(time.time() - sweep_t0, 2),
        }
        if not is_smoke and (DATA_DIR / "puzzle_results.csv").exists():
            gen_forgotten, gen_never = puzzle_groups(DATA_DIR / "puzzle_results.csv")
            l13_summary["fixed_general_forgotten_recovery_pct"] = round(100.0 * float(fixed_bool[gen_forgotten].mean()), 4)
            l13_summary["fixed_general_never_solved_recovery_pct"] = round(100.0 * float(fixed_bool[gen_never].mean()), 4)

        # Post-hoc audit diff vs author's Figshare sweep.pkl.gz (strictly diagnostic!)
        ref_sweep_path = DATA_DIR / "author_ref" / "steering" / "sweep.pkl.gz"
        if not is_smoke and ref_sweep_path.exists():
            ref_sweep = pd.read_pickle(ref_sweep_path)
            diffs = {}
            for key in sweep_df.index:
                if key in ref_sweep.index:
                    agree = float((sweep_df.loc[key].to_numpy() == ref_sweep.loc[key].to_numpy()).mean())
                    diffs[str(key)] = round(100.0 * agree, 4)
            l13_summary["posthoc_audit_agreement_vs_author_sweep_pct"] = diffs

        metrics["layer13_sweep"] = l13_summary
        print("\nLayer 13 MCCV & Fixed α=-0.5 Summary:")
        print(json.dumps(l13_summary, indent=2))

    summary_path = OUTPUTS_DIR / (f"local_core_metrics_{tag}.json" if is_smoke else "local_core_metrics.json")
    summary_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved metrics -> {summary_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
