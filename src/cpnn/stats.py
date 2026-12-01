"""Leakage audits (53-puzzle exclusion + FEN check) & exact 200-split MCCV engine.

Implements:
  - Exact 53-puzzle PuzzleId exclusion audit (`8,648 - 53 = 8,595`)
  - Bonus FEN-level position overlap check (catches duplicate boards across PuzzleIds)
  - Exact 200-split Monte Carlo cross-validation (`seed=0`, matching upstream tie-breaking)
  - Multi-seed MCCV robustness audit (`seeds = [0, 1, 2, 3, 4]`)
  - 50-random-direction 95% confidence interval (`mean +/- 1.96 * SEM`)
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import chess
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

RANDOM_PREFIX = "random_v"
BASELINE = ("baseline", "none", 0.0)


def build_clean_forgotten_transfer_set(
    general_df: pd.DataFrame,
    forgotten_df: pd.DataFrame,
    histories_csv: Path,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Apply the exact 53-puzzle exclusion and run bonus FEN-level leakage audit."""
    pgn_df = pd.read_csv(histories_csv, usecols=["PuzzleId", "PGN"])
    general_ids = set(general_df["PuzzleId"].astype(str))
    forgotten_ids = set(forgotten_df["PuzzleId"].astype(str))
    overlap_ids = sorted(general_ids & forgotten_ids)

    heldout = forgotten_df[~forgotten_df["PuzzleId"].astype(str).isin(general_ids)].copy()
    heldout = heldout.merge(pgn_df, on="PuzzleId", how="left")
    missing_pgn = int(heldout["PGN"].isna().sum())

    # Bonus scientific audit: compare exact puzzle FEN AFTER Moves[0]
    def post_move0_fen(df: pd.DataFrame) -> List[str]:
        fens = []
        for fen, moves in zip(df["FEN"], df["Moves"]):
            b = chess.Board(fen)
            b.push_uci(str(moves).split()[0])
            # Strip halfmove/fullmove clocks (first 4 FEN fields identify exact chess state)
            fens.append(" ".join(b.fen().split()[:4]))
        return fens

    gen_fens = set(post_move0_fen(general_df))
    heldout_fens = post_move0_fen(heldout)
    fen_overlap_mask = np.array([f in gen_fens for f in heldout_fens], dtype=bool)
    fen_overlap_ids = heldout.loc[fen_overlap_mask, "PuzzleId"].astype(str).tolist()

    audit = {
        "n_general": int(len(general_df)),
        "n_forgotten_raw": int(len(forgotten_df)),
        "n_puzzle_id_overlap": int(len(overlap_ids)),
        "n_heldout_clean": int(len(heldout)),
        "n_missing_pgn_histories": missing_pgn,
        "matches_paper_53_and_8595": bool(len(overlap_ids) == 53 and len(heldout) == 8595 and missing_pgn == 0),
        "sample_overlap_ids": overlap_ids[:10],
        "bonus_fen_overlap_after_id_exclusion": int(fen_overlap_mask.sum()),
        "bonus_fen_overlap_ids": fen_overlap_ids[:20],
    }
    heldout["fen_overlaps_general"] = fen_overlap_mask
    return heldout.reset_index(drop=True), audit


def puzzle_groups(puzzle_results_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Identify general-dataset forgotten and never-solved masks from puzzle_results.csv."""
    df = pd.read_csv(puzzle_results_csv, usecols=["PuzzleId", "solved_by_layer"])
    solved = np.array(
        [[bool(d[k]) for k in sorted(d)] for d in df["solved_by_layer"].map(ast.literal_eval)]
    )
    forgotten = solved[:, :-1].any(axis=1) & ~solved[:, -1]
    never = ~solved.any(axis=1)
    return forgotten, never


def generate_splits(n_puzzles: int, n_splits: int = 200, seed: int = 0):
    """Yield `n_splits` deterministic 50/50 boolean selection masks."""
    rng = np.random.default_rng(seed)
    half = n_puzzles // 2
    for _ in range(n_splits):
        mask = np.zeros(n_puzzles, dtype=bool)
        mask[rng.permutation(n_puzzles)[:half]] = True
        yield mask


def heldout_mccv(
    sweep: pd.DataFrame,
    n_splits: int = 200,
    seed: int = 0,
    return_raw_splits: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame] | Tuple[pd.DataFrame, pd.DataFrame, Dict[Tuple[str, str], np.ndarray]]:
    """Exact 200-split Monte Carlo cross-validation matching arXiv:2508.21380v5.

    - For each `(concept, layer)` cell, selects strength on Split Half A (ties -> first row)
      and records solve rate on Split Half B.
    - Also computes joint `headline` selection over all non-random concept rows.
    """
    settings = sweep.drop(index=[BASELINE], errors="ignore")
    keys = settings.index.to_frame(index=False)
    pv = settings.to_numpy()
    n_puzzles = pv.shape[1]

    keys["cell"] = keys["concept"].astype(str) + "|" + keys["layer"].astype(str)
    cells = keys["cell"].unique()
    cell_rows = [np.flatnonzero(keys["cell"].values == c) for c in cells]
    concept_rows = np.flatnonzero(~keys["concept"].astype(str).str.startswith(RANDOM_PREFIX).values)
    pv_f = pv.astype(np.float32)

    cell_heldout = np.zeros((len(cells), n_splits), dtype=np.float64)
    cell_strength = np.zeros((len(cells), n_splits), dtype=np.float64)
    headline_rows: List[Dict[str, object]] = []

    for s, mask_a in enumerate(generate_splits(n_puzzles, n_splits=n_splits, seed=seed)):
        mask_b = ~mask_a
        rate_a = (pv_f @ mask_a.astype(np.float32)) / float(mask_a.sum())
        rate_b = (pv_f @ mask_b.astype(np.float32)) / float(mask_b.sum())

        for c_idx, rows in enumerate(cell_rows):
            chosen = rows[int(np.argmax(rate_a[rows]))]
            cell_heldout[c_idx, s] = float(rate_b[chosen])
            cell_strength[c_idx, s] = float(keys["strength"].values[chosen])

        if len(concept_rows) > 0:
            best = concept_rows[int(np.argmax(rate_a[concept_rows]))]
            headline_rows.append(
                {
                    "split": s,
                    "concept": str(keys.loc[best, "concept"]),
                    "layer": str(keys.loc[best, "layer"]),
                    "strength": float(keys.loc[best, "strength"]),
                    "solve_rate_b": float(rate_b[best]),
                }
            )

    per_concept_layer = pd.DataFrame(
        {
            "concept": [c.split("|")[0] for c in cells],
            "layer": [c.split("|")[1] for c in cells],
            "heldout_mean": cell_heldout.mean(axis=1),
            "heldout_sd": cell_heldout.std(axis=1, ddof=1),
            "most_selected_strength": [float(pd.Series(row).mode().iloc[0]) for row in cell_strength],
        }
    )
    headline_df = pd.DataFrame(headline_rows)

    if return_raw_splits:
        raw_map = {
            (c.split("|")[0], c.split("|")[1]): cell_heldout[i].copy()
            for i, c in enumerate(cells)
        }
        return per_concept_layer, headline_df, raw_map
    return per_concept_layer, headline_df


def multi_seed_mccv_robustness(
    sweep: pd.DataFrame,
    concept: str = "threats_opponent_ph",
    layer: str = "13",
    seeds: Iterable[int] = (0, 1, 2, 3, 4),
    n_splits: int = 200,
) -> List[Dict[str, object]]:
    """Verify MCCV stability across multiple independent outer RNG seeds."""
    results = []
    for sd in seeds:
        per_cell, _ = heldout_mccv(sweep, n_splits=n_splits, seed=sd)
        row = per_cell[(per_cell["concept"] == concept) & (per_cell["layer"] == str(layer))].iloc[0]
        results.append(
            {
                "seed": int(sd),
                "heldout_mean_pct": round(100.0 * float(row["heldout_mean"]), 4),
                "heldout_sd_pct": round(100.0 * float(row["heldout_sd"]), 4),
                "most_selected_strength": float(row["most_selected_strength"]),
            }
        )
    return results


def summarize_random_baseline_ci(
    per_concept_layer: pd.DataFrame,
    layer_keys: List[str],
    n_random: int = 50,
) -> pd.DataFrame:
    """Compute per-layer mean and exact Student-t 95% CI across random directions."""
    indexed = per_concept_layer.set_index(["concept", "layer"])
    rows = []
    for lk in layer_keys:
        vals = [
            100.0 * float(indexed.loc[(f"{RANDOM_PREFIX}{i}", str(lk)), "heldout_mean"])
            for i in range(n_random)
            if (f"{RANDOM_PREFIX}{i}", str(lk)) in indexed.index
        ]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(arr.mean())
        if len(arr) > 1:
            sem = float(arr.std(ddof=1) / np.sqrt(len(arr)))
            t_crit = float(student_t.ppf(0.975, df=len(arr) - 1))
        else:
            sem = 0.0
            t_crit = 1.96
        rows.append(
            {
                "layer": str(lk),
                "n_vectors": len(arr),
                "mean_pct": mean,
                "ci95_lo_pct": mean - t_crit * sem,
                "ci95_hi_pct": mean + t_crit * sem,
                "t_crit": t_crit,
            }
        )
    return pd.DataFrame(rows)
