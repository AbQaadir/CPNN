"""Exact hierarchical CCRL position sampler matching arXiv:2508.21380v5 (Appendix N/O).

Samples unique positions (with full 8-ply history) using:
  1. Shuffle PGN files in `directory` under `random.seed(seed)`.
  2. Sample 10% of classical-start games per PGN file.
  3. Sample 10% of non-terminal (>=2 legal moves) positions per game.
  4. Deduplicate via `LeelaBoard` hash key until `total_samples` reached.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import chess
import chess.pgn
from leela_interp import LeelaBoard


def list_pgn_files(directory: str | Path, sort_files: bool = False) -> List[str]:
    """Recursively list all .pgn files in `directory`."""
    pgn_paths: List[str] = []
    for root, dirs, files in os.walk(str(directory)):
        if sort_files:
            dirs.sort()
            files.sort()
        for fname in files:
            if fname.lower().endswith(".pgn"):
                pgn_paths.append(os.path.join(root, fname))
    return pgn_paths


def sample_games_from_file(pgn_file_path: str, sample_fraction: float = 0.1) -> List[chess.pgn.Game]:
    """Sample classical-start games uniformly from a single PGN file."""
    games: List[chess.pgn.Game] = []
    with open(pgn_file_path, "r", encoding="utf-8", errors="replace") as pgn_file:
        while True:
            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break
            if "FEN" in game.headers and game.headers["FEN"].strip() != chess.STARTING_FEN:
                continue
            games.append(game)
    if not games:
        return []
    n_sample = max(1, int(len(games) * sample_fraction))
    return random.sample(games, n_sample)


def sample_positions_from_game(game: chess.pgn.Game, sample_fraction: float = 0.1) -> List[LeelaBoard]:
    """Sample non-terminal positions (>=2 legal moves) from a chess game."""
    positions: List[LeelaBoard] = []
    mainline_moves = list(game.mainline_moves())
    total_positions = len(mainline_moves) + 1
    n_pos = max(1, int(total_positions * sample_fraction))
    indices = random.sample(range(total_positions), min(n_pos, total_positions))

    for idx in indices:
        lb = LeelaBoard()
        for move in mainline_moves[:idx]:
            lb.push(move)
        if lb.pc_board.is_game_over() or lb.pc_board.legal_moves.count() < 2:
            continue
        positions.append(lb)
    return positions


def sample_unique_positions(
    directory: str | Path,
    total_samples: int = 10_000,
    game_sample_fraction: float = 0.1,
    position_sample_fraction: float = 0.1,
    seed: Optional[int] = 42,
    sort_files: bool = False,
) -> List[LeelaBoard]:
    """Sample `total_samples` unique LeelaBoard positions (with 8-ply history)."""
    if seed is not None:
        random.seed(seed)

    unique_list: List[LeelaBoard] = []
    seen: Set[LeelaBoard] = set()

    all_pgn_files = list_pgn_files(directory, sort_files=sort_files)
    if not all_pgn_files:
        raise FileNotFoundError(f"No .pgn files found under {directory}")
    random.shuffle(all_pgn_files)

    for pgn_path in all_pgn_files:
        games = sample_games_from_file(pgn_path, sample_fraction=game_sample_fraction)
        for game in games:
            positions = sample_positions_from_game(game, sample_fraction=position_sample_fraction)
            for lb in positions:
                if lb not in seen:
                    seen.add(lb)
                    unique_list.append(lb.copy(history=8))
                    if len(unique_list) >= total_samples:
                        return unique_list
    return unique_list


def verify_board_delta_alignment(
    boards: List[LeelaBoard],
    concept_deltas: List[Dict[str, Dict[str, float]]],
) -> Tuple[int, int]:
    """Verify sampled boards match legal move keys in `concept_deltas_raw.pkl`.

    Returns (mismatched_count, total_checked).
    """
    n = min(len(boards), len(concept_deltas))
    mismatched = sum(
        1
        for b, d in zip(boards[:n], concept_deltas[:n])
        if set(d.keys()) != {m.uci() for m in b.pc_board.legal_moves}
    )
    return mismatched, n
