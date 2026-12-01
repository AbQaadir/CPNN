"""Independent Stockfish 8 ARM64 HCE evaluator & concept_deltas_raw.pkl audit.

Closes the legitimacy gap by compiling the modified Stockfish 8 binary locally
on Apple Silicon (`ARCH=apple-silicon COMP=clang`) and independently recomputing
perspective-normalized Stockfish 8 concept deltas on sampled CCRL positions to
verify exact centipawn agreement against Figshare's `concept_deltas_raw.pkl`.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import chess
import numpy as np
from leela_interp import LeelaBoard

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
STOCKFISH8_MAC_REPO = "https://github.com/hartigel/stockfish-8-mac.git"
STOCKFISH8_LINUX_REPO = "https://github.com/hartigel/stockfish-8-linux.git"

SAFETY_CONCEPTS = [
    "threats_opponent_ph",
    "threats_mine_ph",
    "king_safety_mine_ph",
    "king_safety_opponent_ph",
]

# Exact ordered Stockfish 8 concept keys (94 terms incl. total_eval)
STOCKFISH_CONCEPT_KEYS = [
    "material_t_mg", "material_t_eg", "material_t_ph",
    "imbalance_t_mg", "imbalance_t_eg", "imbalance_t_ph",
    "pawns_t_mg", "pawns_t_eg", "pawns_t_ph",
    "knights_white_mg", "knights_white_eg", "knights_white_ph",
    "knights_black_mg", "knights_black_eg", "knights_black_ph",
    "knights_t_mg", "knights_t_eg", "knights_t_ph",
    "bishops_white_mg", "bishops_white_eg", "bishops_white_ph",
    "bishops_black_mg", "bishops_black_eg", "bishops_black_ph",
    "bishops_t_mg", "bishops_t_eg", "bishops_t_ph",
    "rooks_white_mg", "rooks_white_eg", "rooks_white_ph",
    "rooks_black_mg", "rooks_black_eg", "rooks_black_ph",
    "rooks_t_mg", "rooks_t_eg", "rooks_t_ph",
    "queens_white_mg", "queens_white_eg", "queens_white_ph",
    "queens_black_mg", "queens_black_eg", "queens_black_ph",
    "queens_t_mg", "queens_t_eg", "queens_t_ph",
    "mobility_white_mg", "mobility_white_eg", "mobility_white_ph",
    "mobility_black_mg", "mobility_black_eg", "mobility_black_ph",
    "mobility_t_mg", "mobility_t_eg", "mobility_t_ph",
    "king_safety_white_mg", "king_safety_white_eg", "king_safety_white_ph",
    "king_safety_black_mg", "king_safety_black_eg", "king_safety_black_ph",
    "king_safety_t_mg", "king_safety_t_eg", "king_safety_t_ph",
    "threats_white_mg", "threats_white_eg", "threats_white_ph",
    "threats_black_mg", "threats_black_eg", "threats_black_ph",
    "threats_t_mg", "threats_t_eg", "threats_t_ph",
    "passed_pawns_white_mg", "passed_pawns_white_eg", "passed_pawns_white_ph",
    "passed_pawns_black_mg", "passed_pawns_black_eg", "passed_pawns_black_ph",
    "passed_pawns_t_mg", "passed_pawns_t_eg", "passed_pawns_t_ph",
    "space_white_mg", "space_white_eg", "space_white_ph",
    "space_black_mg", "space_black_eg", "space_black_ph",
    "space_t_mg", "space_t_eg", "space_t_ph",
    "total_t_mg", "total_t_eg", "total_t_ph",
    "total_eval",
]


def convert_to_mine_opponent_perspective(
    stockfish_concepts: Dict[str, float],
    white_to_move: bool,
) -> Dict[str, float]:
    """Convert Stockfish white/black HCE terms to current-player mine/opponent POV."""
    result: Dict[str, float] = {}
    for key in STOCKFISH_CONCEPT_KEYS:
        val = float(stockfish_concepts[key])
        if "_white_" in key:
            if white_to_move:
                result[key.replace("_white_", "_mine_")] = val
            else:
                result[key.replace("_white_", "_opponent_")] = -val
        elif "_black_" in key:
            if white_to_move:
                result[key.replace("_black_", "_opponent_")] = -val
            else:
                result[key.replace("_black_", "_mine_")] = val
        elif "_t_" in key or key == "total_eval":
            result[key] = val if white_to_move else -val
        else:
            raise ValueError(f"Unexpected Stockfish concept key: {key}")
    return result


def ensure_stockfish8_binary(data_dir: Path | None = None) -> Path:
    """Clone and compile modified Stockfish 8 locally inside gitignored data/."""
    data_dir = (data_dir or (REPO_ROOT / "data")).resolve()
    is_mac = platform.system() == "Darwin"
    repo_url = STOCKFISH8_MAC_REPO if is_mac else STOCKFISH8_LINUX_REPO
    sf_dir = data_dir / ("stockfish-8-mac" if is_mac else "stockfish-8-linux")
    sf_bin = sf_dir / "src" / "stockfish"

    if sf_bin.is_file():
        print(f"  [cached] Stockfish 8 binary: {sf_bin.relative_to(REPO_ROOT)}")
        return sf_bin

    if not sf_dir.exists():
        print(f"  [clone] {repo_url} -> {sf_dir.relative_to(REPO_ROOT)} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(sf_dir)],
            check=True,
        )

    build_cmd = (
        ["make", "-j", "build", "ARCH=apple-silicon", "COMP=clang"]
        if is_mac
        else ["make", "-j", "build", "ARCH=x86-64-modern"]
    )
    print(f"  [build] Compiling Stockfish 8 ({' '.join(build_cmd)}) ...")
    subprocess.run(build_cmd, cwd=str(sf_dir / "src"), check=True)
    if not sf_bin.is_file():
        raise FileNotFoundError(f"Stockfish 8 build completed but binary missing at {sf_bin}")
    return sf_bin


class Stockfish8Evaluator:
    """Persistent UCI subprocess wrapper around modified Stockfish 8 (`eval` -> `EVAL_END`)."""

    def __init__(self, stockfish_path: str | Path) -> None:
        self.process = subprocess.Popen(
            [str(stockfish_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.process.stdin is not None and self.process.stdout is not None
        self._send("uci")
        self._wait("uciok")
        self._send("isready")
        self._wait("readyok")

    def _send(self, cmd: str) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(f"{cmd}\n")
        self.process.stdin.flush()

    def _wait(self, marker: str, timeout: float = 10.0) -> List[str]:
        assert self.process.stdout is not None
        t0 = time.time()
        lines: List[str] = []
        while time.time() - t0 < timeout:
            if self.process.poll() is not None:
                raise RuntimeError("Stockfish 8 process terminated unexpectedly")
            line = self.process.stdout.readline().strip()
            if line:
                lines.append(line)
                if marker in line:
                    return lines
        raise TimeoutError(f"Timed out waiting for '{marker}' from Stockfish 8")

    def evaluate_fen(self, fen: str) -> Dict[str, float]:
        self._send("ucinewgame")
        self._send(f"position fen {fen}")
        self._send("isready")
        self._wait("readyok")
        self._send("eval")
        lines = self._wait("EVAL_END")
        out: Dict[str, float] = {}
        for line in lines:
            if "=" in line:
                k, v = line.split("=", 1)
                try:
                    out[k.strip()] = float(v.strip())
                except ValueError:
                    pass
        return out

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            try:
                self._send("quit")
                self.process.wait(timeout=2.0)
            except Exception:
                self.process.kill()
                self.process.wait()


_WORKER_SF: Optional[Stockfish8Evaluator] = None


def _init_worker(sf_path: str) -> None:
    global _WORKER_SF
    _WORKER_SF = Stockfish8Evaluator(sf_path)


def _eval_position_deltas(fen: str) -> Dict[str, Dict[str, float]]:
    """Compute perspective-normalized concept deltas for all legal moves from `fen`."""
    assert _WORKER_SF is not None
    board = chess.Board(fen)
    mover_white = board.turn == chess.WHITE

    base_raw = _WORKER_SF.evaluate_fen(fen)
    base_pov = convert_to_mine_opponent_perspective(base_raw, white_to_move=mover_white)

    move_deltas: Dict[str, Dict[str, float]] = {}
    for mv in board.legal_moves:
        board.push(mv)
        next_raw = _WORKER_SF.evaluate_fen(board.fen())
        board.pop()
        # Normalize resulting position to the ORIGINAL mover's perspective!
        next_pov = convert_to_mine_opponent_perspective(next_raw, white_to_move=mover_white)
        move_deltas[mv.uci()] = {k: next_pov[k] - base_pov[k] for k in base_pov}
    return move_deltas


def audit_concept_deltas_against_stockfish8(
    boards: List[LeelaBoard],
    concept_deltas_raw: List[Dict[str, Dict[str, float]]],
    stockfish_bin: Path,
    n_positions: int = 200,
    max_workers: int = 8,
    log_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Independently recompute Stockfish 8 deltas on `n_positions` CCRL boards
    and compare every legal move and safety concept against `concept_deltas_raw.pkl`."""
    t0 = time.time()
    n = min(n_positions, len(boards), len(concept_deltas_raw))
    fens = [b.pc_board.fen() for b in boards[:n]]

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(str(stockfish_bin),),
    ) as pool:
        recomputed = list(pool.map(_eval_position_deltas, fens))

    total_moves = 0
    total_comparisons = 0
    max_abs_diff_all = 0.0
    max_abs_diff_safety = 0.0
    abs_diffs_safety: List[float] = []
    missing_moves = 0

    for idx in range(n):
        ref_pos = concept_deltas_raw[idx]
        rec_pos = recomputed[idx]
        if set(ref_pos.keys()) != set(rec_pos.keys()):
            missing_moves += len(set(ref_pos.keys()) ^ set(rec_pos.keys()))
        for uci, rec_concepts in rec_pos.items():
            if uci not in ref_pos:
                continue
            total_moves += 1
            ref_concepts = ref_pos[uci]
            for k, rec_val in rec_concepts.items():
                if k not in ref_concepts:
                    continue
                diff = abs(float(rec_val) - float(ref_concepts[k]))
                total_comparisons += 1
                if diff > max_abs_diff_all:
                    max_abs_diff_all = diff
                if k in SAFETY_CONCEPTS:
                    abs_diffs_safety.append(diff)
                    if diff > max_abs_diff_safety:
                        max_abs_diff_safety = diff

    elapsed = time.time() - t0
    report = {
        "n_positions_audited": n,
        "total_legal_moves_checked": total_moves,
        "total_concept_move_pairs_checked": total_comparisons,
        "missing_move_keys": missing_moves,
        "max_abs_diff_all_concepts_cp": max_abs_diff_all,
        "max_abs_diff_safety_concepts_cp": max_abs_diff_safety,
        "mean_abs_diff_safety_concepts_cp": float(np.mean(abs_diffs_safety)) if abs_diffs_safety else 0.0,
        "passed_1e4_tolerance": bool(missing_moves == 0 and max_abs_diff_safety < 1e-4 and max_abs_diff_all < 1e-4),
        "elapsed_seconds": round(elapsed, 2),
        "stockfish_binary": str(stockfish_bin.relative_to(REPO_ROOT)),
    }
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _eval_position_safety_only(fen: str) -> Dict[str, Dict[str, float]]:
    """Compute perspective-normalized Stockfish 8 deltas for the 4 safety concepts."""
    full = _eval_position_deltas(fen)
    return {
        uci: {k: v for k, v in concepts.items() if k in SAFETY_CONCEPTS}
        for uci, concepts in full.items()
    }


def compute_fresh_safety_deltas(
    boards: List[LeelaBoard],
    stockfish_bin: Path,
    out_pkl: Path,
    max_workers: int = 10,
) -> List[Dict[str, Dict[str, float]]]:
    """Compute 100% fresh Stockfish 8 safety concept deltas from scratch on `boards`."""
    import pickle
    from tqdm import tqdm

    if out_pkl.exists():
        with out_pkl.open("rb") as f:
            cached = pickle.load(f)
        if len(cached) == len(boards):
            print(f"  [cached] {out_pkl.relative_to(REPO_ROOT)} ({len(cached)} positions)")
            return cached

    t0 = time.time()
    fens = [b.pc_board.fen() for b in boards]
    print(f"Computing fresh Stockfish 8 safety deltas on {len(fens)} positions ({max_workers} workers)...")
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(str(stockfish_bin),),
    ) as pool:
        results = list(tqdm(pool.map(_eval_position_safety_only, fens, chunksize=16), total=len(fens), mininterval=2.0))

    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with out_pkl.open("wb") as f:
        pickle.dump(results, f)
    print(f"Saved {len(results)} fresh Stockfish 8 safety deltas -> {out_pkl.relative_to(REPO_ROOT)} in {time.time() - t0:.1f}s")
    return results
