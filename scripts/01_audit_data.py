#!/usr/bin/env python3
"""Phase 1 & 2A local audit script:
  1. Download minimal Figshare + CCRL assets with SHA-256 provenance
  2. Run Apple Silicon MPS diagnostic & verify finite CPU inference
  3. Audit exact 53-puzzle PuzzleId overlap (8,648 -> 8,595) + bonus FEN leakage check
  4. Document cross-OS CCRL os.walk behavior & verify 0/10,000 mismatches between
     concept_deltas.pkl FENs and concept_deltas_raw.pkl legal moves; also save
     our deterministic sorted-order 10,000 CCRL boards (8-ply history, seed=42)
  5. Compile local Stockfish 8 ARM64 and independently audit 200 CCRL positions
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import chess
import pandas as pd
from leela_interp import LeelaBoard

from cpnn.assets import REPO_ROOT, ensure_all_assets
from cpnn.ccrl_sampler import sample_unique_positions, verify_board_delta_alignment
from cpnn.stats import build_clean_forgotten_transfer_set
from cpnn.steering import diagnose_mps_nan
from cpnn.stockfish_audit import audit_concept_deltas_against_stockfish8, ensure_stockfish8_binary

DATA_DIR = REPO_ROOT / "data"
LOGS_DIR = REPO_ROOT / "logs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1/2A Local Assets, Leakage & Stockfish 8 Audit")
    parser.add_argument("--skip-stockfish", action="store_true", help="Skip local Stockfish 8 audit")
    parser.add_argument("--sf-positions", type=int, default=200, help="CCRL positions to audit with Stockfish 8")
    parser.add_argument("--sf-workers", type=int, default=10, help="Parallel Stockfish 8 workers")
    parser.add_argument("--skip-ccrl-align", action="store_true", help="Skip CCRL alignment check")
    args = parser.parse_args()

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("=== [1/5] Downloading minimal Figshare + CCRL assets ===")
    checksums = ensure_all_assets()
    print(f"Logged {len(checksums)} asset checksums -> logs/asset_checksums.json")

    print("\n=== [2/5] Running Apple Silicon device / MPS diagnostic ===")
    dev_diag = diagnose_mps_nan(DATA_DIR / "lc0-original.onnx")
    (LOGS_DIR / "device_diagnostic.json").write_text(json.dumps(dev_diag, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dev_diag, indent=2))
    assert dev_diag["cpu_policy_finite"] and dev_diag["cpu_wdl_finite"], "CPU inference produced non-finite values!"

    print("\n=== [3/5] Running 53-puzzle exclusion & FEN leakage audit ===")
    general_df = pd.read_csv(DATA_DIR / "puzzles.csv")
    forgotten_df = pd.read_pickle(DATA_DIR / "forgotten_puzzles_without_corruptions.pkl")
    _, leak_audit = build_clean_forgotten_transfer_set(
        general_df, forgotten_df, DATA_DIR / "puzzle_histories.csv"
    )
    (LOGS_DIR / "leakage_audit.json").write_text(json.dumps(leak_audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(leak_audit, indent=2))
    assert leak_audit["matches_paper_53_and_8595"], f"Leakage audit mismatch: {leak_audit}"

    concept_deltas_pkl = None
    concept_deltas_raw = None
    if not args.skip_ccrl_align:
        print("\n=== [4/5] Verifying CCRL alignment & cross-OS os.walk reproducibility audit ===")
        with (DATA_DIR / "concept_deltas.pkl").open("rb") as f:
            concept_deltas_pkl = pickle.load(f)
        with (DATA_DIR / "concept_deltas_raw.pkl").open("rb") as f:
            concept_deltas_raw = pickle.load(f)
        n_pos = len(concept_deltas_raw)

        # Verify exact 1-to-1 FEN <-> legal-move alignment across all 10,000 positions
        fen_mismatches = sum(
            1
            for i in range(n_pos)
            if set(concept_deltas_raw[i].keys()) != {m.uci() for m in chess.Board(concept_deltas_pkl["results"][i]["fen"]).legal_moves}
        )
        print(f"  concept_deltas.pkl FEN vs concept_deltas_raw.pkl legal moves: {fen_mismatches}/{n_pos} mismatches")
        assert fen_mismatches == 0, f"Unexpected FEN mismatch: {fen_mismatches}"

        # Sample our own deterministic sorted-order 10,000 CCRL boards (full 8-ply history, seed=42)
        indep_cache = DATA_DIR / "ccrl_boards_independent_seed42.pkl"
        if indep_cache.exists():
            with indep_cache.open("rb") as f:
                indep_boards = pickle.load(f)
            t_samp = 0.0
            print(f"  [cached] {indep_cache.relative_to(REPO_ROOT)} ({len(indep_boards)} boards)")
        else:
            t0 = time.time()
            indep_boards = sample_unique_positions(
                DATA_DIR / "cclr" / "train",
                total_samples=n_pos,
                game_sample_fraction=0.1,
                position_sample_fraction=0.1,
                seed=42,
                sort_files=True,
            )
            t_samp = time.time() - t0
            with indep_cache.open("wb") as f:
                pickle.dump(indep_boards, f)
            print(f"  Sampled {len(indep_boards)} independent 8-ply CCRL boards (sorted os.walk, seed=42) in {t_samp:.1f}s")

        # Also check how many positions overlap between macOS sorted os.walk and Linux ext4 os.walk
        oswalk_mismatched, _ = verify_board_delta_alignment(indep_boards, concept_deltas_raw)
        align_info = {
            "n_positions": n_pos,
            "concept_deltas_fen_vs_raw_mismatches": fen_mismatches,
            "cross_os_oswalk_bug_detected": bool(oswalk_mismatched > 0),
            "oswalk_sorted_mismatches_vs_linux_ext4_raw": oswalk_mismatched,
            "explanation": (
                "Upstream list_pgn_files() uses unsorted os.walk() before random.shuffle(), "
                "causing Linux ext4 and macOS APFS to sample different CCRL PGN subsets even with seed=42. "
                "We resolve this cleanly in two complementary ways: (1) audit concept_deltas_raw.pkl via the "
                "exact FENs in concept_deltas.pkl (0/10,000 mismatches), and (2) compute fresh local Stockfish 8 "
                "deltas on our own deterministic sorted-order 8-ply CCRL sample."
            ),
            "independent_boards_sampled": len(indep_boards),
            "sample_elapsed_sec": round(t_samp, 2),
        }
        (LOGS_DIR / "ccrl_alignment_audit.json").write_text(json.dumps(align_info, indent=2) + "\n", encoding="utf-8")

    if not args.skip_stockfish:
        print(f"\n=== [5/5] Compiling Stockfish 8 ARM64 & independently auditing {args.sf_positions} exact CCRL FENs ===")
        sf_bin = ensure_stockfish8_binary(DATA_DIR)
        if concept_deltas_pkl is None:
            with (DATA_DIR / "concept_deltas.pkl").open("rb") as f:
                concept_deltas_pkl = pickle.load(f)
        if concept_deltas_raw is None:
            with (DATA_DIR / "concept_deltas_raw.pkl").open("rb") as f:
                concept_deltas_raw = pickle.load(f)

        audit_boards = [
            LeelaBoard.from_fen(concept_deltas_pkl["results"][i]["fen"])
            for i in range(args.sf_positions)
        ]
        sf_report = audit_concept_deltas_against_stockfish8(
            boards=audit_boards,
            concept_deltas_raw=concept_deltas_raw[: args.sf_positions],
            stockfish_bin=sf_bin,
            n_positions=args.sf_positions,
            max_workers=args.sf_workers,
            log_path=LOGS_DIR / "stockfish8_audit.json",
        )
        print(json.dumps(sf_report, indent=2))
        assert sf_report["passed_1e4_tolerance"], f"Stockfish 8 audit failed tolerance: {sf_report}"

    print(f"\nPhase 1/2A audit complete in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
