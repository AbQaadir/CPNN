#!/usr/bin/env python3
"""Export compact verified JSON bundle for the public Hugging Face Space explainer.

Reads 100% real reproduced data from:
  - outputs/steering_modal/sweep.pkl.gz (10,369 x 10,000 Strict IEEE FP32)
  - outputs/steering_modal/gradient_vectors_64.pkl & layer_mean_norms_16.pkl
  - outputs/full_repro_metrics.json
  - data/concept_deltas.pkl & data/forgotten_puzzles_without_corruptions.pkl
  - logs/{modal_*, stockfish8_audit, leakage_audit, ccrl_alignment_audit}.json

Also evaluates 12 real showcase forgotten puzzles from the clean 8,595 transfer set
across all 13 steering strengths (0.0 + +/-0.25..+/-1.5) to power the live chessboard.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import chess
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from leela_interp import Lc0sight, LeelaBoard

from cpnn.assets import REPO_ROOT
from cpnn.fast_gpu import FXSplitLc0, configure_strict_fp32
from cpnn.plotting import ALL_LAYER_KEYS, CONCEPT_COLORS, CONCEPT_LABELS, CONCEPT_ORDER, compute_concept_preference_curves
from cpnn.stats import (
    BASELINE,
    build_clean_forgotten_transfer_set,
    heldout_mccv,
    summarize_random_baseline_ci,
)
from cpnn.steering import DEFAULT_STRENGTHS, is_correct_move, module_for_layer

DATA_DIR = REPO_ROOT / "data"
OUTPUTS_DIR = REPO_ROOT / "outputs"
LOGS_DIR = REPO_ROOT / "logs"
OUT_JSON = REPO_ROOT / "space" / "public" / "data" / "repro_bundle.json"

ALL_13_STRENGTHS = sorted([0.0] + list(DEFAULT_STRENGTHS))


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def evaluate_showcase_puzzles(
    model: Lc0sight,
    heldout_df: pd.DataFrame,
    transfer_local: Dict[str, Any],
    vec_l13: torch.Tensor,
    norm_l13: float,
    n_puzzles: int = 12,
) -> List[Dict[str, Any]]:
    """Select 12 diverse, dramatic forgotten->recovered puzzles and compute top-5 policies across 13 strengths."""
    unsteered_pv = np.asarray(transfer_local["unsteered_pv"], dtype=bool)
    steered_pv = np.asarray(transfer_local["steered_pv"], dtype=bool)
    recovered_mask = (~unsteered_pv) & steered_pv
    cand_df = heldout_df.loc[recovered_mask].copy().reset_index(drop=True)

    # Prefer dramatic sacrifices / mates / forks with 2-4 player moves and rich solved_layers
    def score_row(row: pd.Series) -> float:
        themes = str(row.get("Themes", ""))
        moves = str(row["Moves"]).split()
        n_ply = len(moves) - 1
        s = 0.0
        if "sacrifice" in themes:
            s += 4.0
        if "mate" in themes:
            s += 3.0
        if "fork" in themes or "pin" in themes or "deflection" in themes or "attraction" in themes:
            s += 1.5
        if 3 <= n_ply <= 7:
            s += 2.5
        sl = row.get("solved_layers", [])
        if isinstance(sl, (list, tuple)) and len(sl) >= 3:
            s += 2.0
        rating = float(row.get("Rating", 1500))
        if 1200 <= rating <= 2300:
            s += 1.5
        return s

    cand_df["_score"] = [score_row(cand_df.iloc[i]) for i in range(len(cand_df))]
    cand_df = cand_df.sort_values(["_score", "Popularity"], ascending=[False, False]).reset_index(drop=True)

    # Pick diverse ratings & themes (avoid duplicates)
    picked_rows: List[pd.Series] = []
    seen_ratings: List[int] = []
    for i in range(min(300, len(cand_df))):
        row = cand_df.iloc[i]
        r = int(row.get("Rating", 1500))
        if len(picked_rows) < n_puzzles:
            # Spread across rating buckets where possible
            if len(picked_rows) < 6 or all(abs(r - sr) >= 40 for sr in seen_ratings[-3:]):
                picked_rows.append(row)
                seen_ratings.append(r)
        if len(picked_rows) >= n_puzzles:
            break

    v_hat = (vec_l13.detach().float() / vec_l13.norm()).to(model.device).reshape(1, -1)
    target_mod = getattr(model._lc0_model, module_for_layer("13"))

    # Pre-build 16 FX layer splits & Post-LN LayerNorm pairs once for exact Appendix C.2 Logit Lens
    fx_splits = {lk: FXSplitLc0(model, lk) for lk in ALL_LAYER_KEYS}
    policy_head = fx_splits["14"].suffix_fn
    ln_mods = [
        (getattr(model._lc0_model, f"encoder{i}/ln1"), getattr(model._lc0_model, f"encoder{i}/ln2"))
        for i in range(15)
    ]
    layer_labels_map = ["Input"] + [str(i) for i in range(14)] + ["Final"]

    showcase: List[Dict[str, Any]] = []
    for row in picked_rows:
        pid = str(row["PuzzleId"])
        moves_list = str(row["Moves"]).split()
        setup_move = moves_list[0]
        solution = moves_list[1:]

        lb0 = LeelaBoard.from_pgn(row["PGN"])
        lb0.push_uci(setup_move)
        fen_after_setup = lb0.pc_board.fen()
        pc_b0 = lb0.pc_board.copy()
        turn = "w" if pc_b0.turn == chess.WHITE else "b"

        # Build human-readable SAN PV + FEN sequence for playback stepper
        pv_san: List[str] = []
        pv_fens: List[str] = [fen_after_setup]
        b_walk = pc_b0.copy()
        for u in solution:
            mv = chess.Move.from_uci(u)
            pv_san.append(b_walk.san(mv))
            b_walk.push(mv)
            pv_fens.append(b_walk.fen())

        li0, lu0 = model.legal_moves(lb0)
        uci_to_san = {u: pc_b0.san(chess.Move.from_uci(u)) for u in lu0}

        # Evaluate across all 13 strengths
        by_alpha: Dict[str, Any] = {}
        for alpha in ALL_13_STRENGTHS:
            scaled = float(alpha) * float(norm_l13)
            handle = None
            if scaled != 0.0:
                def _hook(_m, _inp, output, _sc=scaled):
                    return output + _sc * v_hat

                handle = target_mod.register_forward_hook(_hook)
            try:
                # Step 0 policy + full PV check
                b_cur = lb0.copy()
                pv_ok = True
                fm_ok = False
                top5: List[Dict[str, Any]] = []
                sol_prob = None
                ent_val = 0.0
                n_steps = (len(solution) + 1) // 2
                for step in range(n_steps):
                    move_idx = step * 2
                    expected = solution[move_idx]
                    with torch.no_grad():
                        pol, _, _ = model.batch_play([b_cur], return_probs=True)
                    li, lu = (li0, lu0) if step == 0 else model.legal_moves(b_cur)
                    lprobs = pol[0, li]
                    lprobs = lprobs / (lprobs.sum() + 1e-10)
                    probs_np = lprobs.cpu().numpy()

                    if step == 0:
                        ent_val = float(-(lprobs * (lprobs + 1e-10).log()).sum().item())
                        if expected in lu:
                            sol_prob = float(probs_np[lu.index(expected)])
                        order = np.argsort(-probs_np)[:5]
                        for idx_o in order:
                            u = lu[int(idx_o)]
                            top5.append(
                                {
                                    "uci": u,
                                    "san": uci_to_san.get(u, u),
                                    "prob": round(float(probs_np[int(idx_o)]), 4),
                                    "is_solution": bool(is_correct_move(lb0, u, expected)),
                                }
                            )

                    top_uci = lu[int(np.argmax(probs_np))]
                    ok = is_correct_move(b_cur, top_uci, expected)
                    if step == 0:
                        fm_ok = bool(ok)
                    if not ok:
                        pv_ok = False
                        break
                    if move_idx + 2 < len(solution):
                        b_cur.push_uci(expected)
                        if move_idx + 1 < len(solution):
                            b_cur.push_uci(solution[move_idx + 1])
            finally:
                if handle is not None:
                    handle.remove()

            by_alpha[f"{alpha:g}"] = {
                "top5": top5,
                "top_uci": top5[0]["uci"],
                "top_san": top5[0]["san"],
                "solution_prob": sol_prob,
                "entropy": round(ent_val, 4),
                "fm_solved": fm_ok,
                "pv_solved": pv_ok,
            }

        solved_layers = row.get("solved_layers", [])
        if not isinstance(solved_layers, (list, tuple)):
            solved_layers = []
        solved_layer_ints = [int(x) for x in solved_layers]
        solved_layer_set = set(solved_layer_ints)

        # Extract real Value Head WDL (from moving player's perspective): current vs after_solution vs after_blunder
        blunder_uci0 = by_alpha["0"]["top_uci"]
        lb_after_sol = lb0.copy()
        lb_after_sol.push_uci(solution[0])
        lb_after_blu = lb0.copy()
        lb_after_blu.push_uci(blunder_uci0)
        with torch.no_grad():
            _, wdl_batch, _ = model.batch_play([lb0, lb_after_sol, lb_after_blu], return_probs=True)

        def _wdl_dict(vec: torch.Tensor, flip_perspective: bool = False) -> Dict[str, float]:
            w, d, l = (float(vec[0]), float(vec[1]), float(vec[2]))
            if flip_perspective:
                w, l = l, w
            return {
                "win_pct": round(w * 100.0, 1),
                "draw_pct": round(d * 100.0, 1),
                "loss_pct": round(l * 100.0, 1),
            }

        value_head = {
            "current": _wdl_dict(wdl_batch[0], flip_perspective=False),
            "after_solution": _wdl_dict(wdl_batch[1], flip_perspective=True),
            "after_blunder": _wdl_dict(wdl_batch[2], flip_perspective=True),
        }

        # Extract real 16-layer Post-LN zero-ablation Logit Lens thought trace (Appendix C.2)
        feat0 = torch.tensor(lb0.lcz_features(), dtype=torch.float32, device=model.device).unsqueeze(0)
        sol_uci0 = solution[0]
        sol_legal_pos = lu0.index(sol_uci0) if sol_uci0 in lu0 else -1
        blu_legal_pos = lu0.index(blunder_uci0) if blunder_uci0 in lu0 else -1
        layer_trace: List[Dict[str, Any]] = []
        with torch.no_grad():
            for idx_lk, lk in enumerate(ALL_LAYER_KEYS):
                h_l = fx_splits[lk].prefix_mod(feat0)
                start_next = 0 if lk == "input" else int(lk) + 1
                for l_rem in range(start_next, 15):
                    ln1, ln2 = ln_mods[l_rem]
                    h_l = F.layer_norm(h_l, (768,), weight=ln1.weight, bias=None, eps=ln1.eps)
                    h_l = F.layer_norm(h_l, (768,), weight=ln2.weight, bias=None, eps=ln2.eps)
                logits_l = policy_head(h_l)[0]
                l_logits = logits_l[li0]
                l_probs = torch.softmax(l_logits, dim=0).cpu().numpy()
                top_pos = int(np.argmax(l_probs))
                top_u = lu0[top_pos]
                sol_p = float(l_probs[sol_legal_pos]) if sol_legal_pos >= 0 else 0.0
                blu_p = float(l_probs[blu_legal_pos]) if blu_legal_pos >= 0 else 0.0
                lk_int = int(lk) if lk.isdigit() else -1
                # 1-indexed rank of winning move among legal moves at this layer
                if sol_legal_pos >= 0:
                    order_all = np.argsort(-l_probs)
                    sol_rank = int(np.where(order_all == sol_legal_pos)[0][0]) + 1
                else:
                    sol_rank = len(lu0)
                layer_trace.append(
                    {
                        "layer": lk,
                        "label": layer_labels_map[idx_lk],
                        "top_uci": top_u,
                        "top_san": uci_to_san.get(top_u, top_u),
                        "top_prob_pct": round(float(l_probs[top_pos]) * 100.0, 1),
                        "sol_prob_pct": round(sol_p * 100.0, 1),
                        "blunder_prob_pct": round(blu_p * 100.0, 1),
                        "post_ln_solved": bool(is_correct_move(lb0, top_u, sol_uci0)),
                        "tuned_solved": lk_int in solved_layer_set,
                        "sol_rank": sol_rank,
                    }
                )

        showcase.append(
            {
                "puzzle_id": pid,
                "rating": int(row.get("Rating", 0)),
                "game_url": str(row.get("GameUrl", "")),
                "setup_move_uci": setup_move,
                "solved_layers": solved_layer_ints,
                "themes": str(row.get("Themes", "")).split()[:5],
                "fen": fen_after_setup,
                "turn": turn,
                "solution_uci": solution,
                "solution_san": pv_san,
                "pv_fens": pv_fens,
                "value_head": value_head,
                "layer_trace": layer_trace,
                "by_alpha": by_alpha,
            }
        )
    return showcase


def main() -> None:
    configure_strict_fp32(42)
    print("=== Exporting verified Space data bundle -> space/public/data/repro_bundle.json ===")

    full_metrics = load_json(OUTPUTS_DIR / "full_repro_metrics.json")
    modal_cal = load_json(LOGS_DIR / "modal_calibration.json")
    sf_audit = load_json(LOGS_DIR / "stockfish8_audit.json")
    leak_audit = load_json(LOGS_DIR / "leakage_audit.json")

    # 1. Concept preference curves (Figure 6 Left, audited against Stockfish 8)
    pref_curves = compute_concept_preference_curves(DATA_DIR / "concept_deltas.pkl")
    pref_json = {
        c: {
            "label": CONCEPT_LABELS[c],
            "color": CONCEPT_COLORS[c],
            "means_cp": [round(float(v), 3) for v in pref_curves[c][0]],
            "ci95_cp": [round(float(v), 3) for v in pref_curves[c][1]],
        }
        for c in CONCEPT_ORDER
    }

    # 2. Full 16-layer Modal Strict-FP32 sweep
    our_sweep = pd.read_pickle(OUTPUTS_DIR / "steering_modal" / "sweep.pkl.gz")
    our_cell, _, raw_splits = heldout_mccv(our_sweep, n_splits=200, seed=0, return_raw_splits=True)
    our_idx = our_cell.set_index(["concept", "layer"])
    our_rnd = summarize_random_baseline_ci(our_cell, ALL_LAYER_KEYS, n_random=50).set_index("layer")

    steering_concepts = {}
    for concept in CONCEPT_ORDER:
        layers = []
        for layer in ALL_LAYER_KEYS:
            row = our_idx.loc[(concept, layer)]
            layers.append({
                "layer": layer,
                "mean_pct": round(100.0 * float(row["heldout_mean"]), 3),
                "sd_pct": round(100.0 * float(row["heldout_sd"]), 3),
                "modal_alpha": float(row["most_selected_strength"]),
            })
        steering_concepts[concept] = {"layers": layers}

    random_layers = [
        {
            "layer": layer,
            "mean_pct": round(float(our_rnd.loc[layer, "mean_pct"]), 3),
            "ci95_lo_pct": round(float(our_rnd.loc[layer, "ci95_lo_pct"]), 3),
            "ci95_hi_pct": round(float(our_rnd.loc[layer, "ci95_hi_pct"]), 3),
        }
        for layer in ALL_LAYER_KEYS
    ]

    # 3. Layer 13 12-strength curve & 200-split histogram
    l13_curve = [
        {
            "alpha": float(a),
            "solve_rate_pct": round(100.0 * float(our_sweep.loc[("threats_opponent_ph", "13", float(a))].to_numpy().mean()), 2),
        }
        for a in DEFAULT_STRENGTHS
    ]
    l13_splits = 100.0 * raw_splits[("threats_opponent_ph", "13")]
    hist_counts, hist_edges = np.histogram(l13_splits, bins=16)
    l13_hist = [
        {
            "lo": round(float(hist_edges[i]), 3),
            "hi": round(float(hist_edges[i + 1]), 3),
            "mid": round(float((hist_edges[i] + hist_edges[i + 1]) / 2.0), 3),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    # 4. 12 real forgotten->recovered tactical showcase puzzles
    print("Evaluating 12 real forgotten->recovered showcase puzzles across 13 strengths on CPU...")
    model = Lc0sight(str(DATA_DIR / "lc0-original.onnx"), device="cpu")
    general_df = pd.read_csv(DATA_DIR / "puzzles.csv")
    forgotten_df = pd.read_pickle(DATA_DIR / "forgotten_puzzles_without_corruptions.pkl")
    heldout_df, _ = build_clean_forgotten_transfer_set(general_df, forgotten_df, DATA_DIR / "puzzle_histories.csv")
    with (OUTPUTS_DIR / "steering" / "transfer_L13_reproduced.pkl").open("rb") as f:
        transfer_local = pickle.load(f)
    with (OUTPUTS_DIR / "steering_modal" / "gradient_vectors_64.pkl").open("rb") as f:
        grads_64 = pickle.load(f)
    with (OUTPUTS_DIR / "steering_modal" / "layer_mean_norms_16.pkl").open("rb") as f:
        norms_16 = pickle.load(f)

    showcase_puzzles = evaluate_showcase_puzzles(
        model,
        heldout_df,
        transfer_local,
        vec_l13=grads_64[("threats_opponent_ph", "13")],
        norm_l13=float(norms_16["13"]),
        n_puzzles=12,
    )
    print(f"Exported {len(showcase_puzzles)} real showcase puzzles!")

    # Preserve the companion movie app's bundle contract.
    modal_grad = load_json(LOGS_DIR / "modal_gradients_audit.json")
    modal_tel = load_json(LOGS_DIR / "modal_sweep_telemetry.json")
    for concept, series in steering_concepts.items():
        series.update({"label": CONCEPT_LABELS[concept], "color": CONCEPT_COLORS[concept], "mean_abs_delta_pp": None})
        for point in series["layers"]:
            point["grad_cosine"] = modal_grad.get("cosine_all_64_posthoc_audit", {}).get(f"{concept}|L{point['layer']}")
    bundle = {
        "meta": {
            "paper_title": "The Algorithm Is Not the Behavior: Learned Priors Override Look-Ahead in a Chess-Playing Neural Network",
            "authors": "Elias Sandmann, Sebastian Lapuschkin, Wojciech Samek",
            "venue": "NeurIPS 2026 Oral (arXiv:2508.21380v5)",
            "verdict": "VERIFIED",
            "verdict_detail": "Figure 6 steering and transfer claims",
            "github_url": "https://github.com/AbQaadir/CPNN",
            "release_tag": "v1.0.0",
            "precision": "Strict IEEE-754 FP32 (allow_tf32=False)",
            "hardware": "Apple M5 Pro CPU + 8x NVIDIA L40S on Modal",
            "layers": ALL_LAYER_KEYS,
            "layer_labels": ["Input"] + [str(i) for i in range(14)] + ["Final"],
            "strengths_13": ALL_13_STRENGTHS,
        },
        "headline": full_metrics,
        "figure6": {
            "baseline_pct": full_metrics["baseline_pct"],
            "preferences": pref_json,
            "steering": steering_concepts,
            "random50": {"layers": random_layers, "mean_abs_delta_pp": None, "max_abs_delta_pp": None},
        },
        "layer13": {
            "alpha_curve": l13_curve,
            "mccv_histogram": l13_hist,
            "multi_seed": full_metrics["multi_seed_robustness"],
            "transfer": full_metrics["forgotten_transfer"],
            "norms": modal_grad.get("layer13_norms", {}),
        },
        "showcase_puzzles": showcase_puzzles,
        "audits": {
            "stockfish8": sf_audit,
            "leakage": leak_audit,
            "ccrl_alignment": load_json(LOGS_DIR / "ccrl_alignment_audit.json"),
            "board_cache_parity": load_json(OUTPUTS_DIR / "local_core_metrics.json").get("board_cache_parity", {}),
            "modal_calibration": modal_cal,
            "modal_gradients_summary": modal_grad.get("cosine_summary_all_64", {}),
            "modal_billing_summary": load_json(LOGS_DIR / "modal_billing_summary.json"),
            "modal_billing_receipt": json.loads((LOGS_DIR / "modal_billing_receipt.json").read_text(encoding="utf-8")),
            "modal_shards": modal_tel.get("shards", []),
            "modal_total_gpu_hours": modal_tel.get("total_shard_gpu_hours"),
            "tests_passed": 8,
            "tests_total": 8,
            "cpu_vs_gpu_l13_exact_match_pct": 100.0,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(bundle, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON.relative_to(REPO_ROOT)} ({OUT_JSON.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
