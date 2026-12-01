"""Core concept gradient computation, residual-stream activation steering,
unsteered baseline, and forgotten-puzzle transfer evaluation.

Matches arXiv:2508.21380v5 (Section 3.3 & Appendix O):
  - Input hook:   attn_body/ma_gating/rehape2  (literal ONNX node name)
  - Layer hooks:  encoder{0..14}/ln2
  - Steering:     h'_l = h_l + (alpha * mean_norm_l) * v_hat
  - Device rule:  CUDA if available, else CPU (never MPS due to Lc0 NaN outputs).
"""

from __future__ import annotations

import os
import pickle
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from leela_interp import Lc0sight, LeelaBoard
from tqdm import tqdm

from cpnn.board_cache import PuzzleBoardCache
from cpnn.stats import BASELINE, RANDOM_PREFIX

INPUT_MODULE = "attn_body/ma_gating/rehape2"
INPUT_TAG = "input"
D_MODEL = 768
GRADIENT_BATCH_SIZE = 32
DEFAULT_STRENGTHS = [
    -1.5, -1.25, -1.0, -0.75, -0.5, -0.25,
     0.25,  0.5,  0.75,  1.0,  1.25,  1.5,
]
SAFETY_CONCEPTS = [
    "threats_opponent_ph",
    "threats_mine_ph",
    "king_safety_mine_ph",
    "king_safety_opponent_ph",
]
NAME_RE = re.compile(r"^(?P<concept>.+)_L(?P<layer>input|\d+)_s(?P<strength>-?[\d.]+)\.pkl$")


def module_for_layer(layer: str | int) -> str:
    if str(layer) == INPUT_TAG:
        return INPUT_MODULE
    return f"encoder{int(layer)}/ln2"


def ensure_determinism(seed: int = 42) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def select_device(override: Optional[str] = None) -> torch.device:
    """Return CUDA if available, otherwise CPU (explicitly avoiding Apple MPS NaNs)."""
    if override is not None:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def default_puzzle_batch_size(device: torch.device) -> int:
    return 2048 if device.type == "cuda" else 256


def diagnose_mps_nan(model_path: str | Path) -> Dict[str, object]:
    """Empirically verify whether PyTorch MPS produces NaNs on lc0-original.onnx."""
    info: Dict[str, object] = {
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "selected_local_device": str(select_device()),
    }
    board = LeelaBoard()
    # CPU finite check
    cpu_model = Lc0sight(str(model_path), device="cpu")
    with torch.no_grad():
        pol_cpu, wdl_cpu, _ = cpu_model.batch_play([board], return_probs=True)
    info["cpu_policy_finite"] = bool(torch.isfinite(pol_cpu).all().item())
    info["cpu_wdl_finite"] = bool(torch.isfinite(wdl_cpu).all().item())
    del cpu_model

    if info["mps_available"]:
        try:
            mps_model = Lc0sight(str(model_path), device="mps")
            with torch.no_grad():
                pol_mps, wdl_mps, _ = mps_model.batch_play([board], return_probs=True)
            info["mps_policy_has_nan"] = bool(torch.isnan(pol_mps).any().item())
            info["mps_wdl_has_nan"] = bool(torch.isnan(wdl_mps).any().item())
            del mps_model
        except Exception as exc:
            info["mps_error"] = repr(exc)
    return info


def get_random_unit_vectors(n: int, seed: int = 42, d_model: int = D_MODEL) -> Dict[str, torch.Tensor]:
    """Generate `n` reproducible isotropic Gaussian unit vectors in R^768."""
    rng = np.random.RandomState(seed)
    vectors: Dict[str, torch.Tensor] = {}
    for i in range(n):
        v = rng.randn(d_model).astype(np.float32)
        v = v / np.linalg.norm(v)
        vectors[f"{RANDOM_PREFIX}{i}"] = torch.from_numpy(v)
    return vectors


def is_correct_move(board: LeelaBoard, top_move: str, expected_move: str) -> bool:
    if top_move == expected_move:
        return True
    bc = board.copy()
    bc.push_uci(top_move)
    return bc.pc_board.is_checkmate()


# ---------------------------------------------------------------------------
# From-scratch gradient & layer-norm computation
# ---------------------------------------------------------------------------

def compute_concept_gradient_batch(
    model: Lc0sight,
    boards: Sequence[LeelaBoard],
    concept_deltas: Sequence[Dict[str, Dict[str, float]]],
    concept_key: str,
    layer: str | int,
) -> torch.Tensor:
    """Compute mean gradient of policy-weighted concept delta w.r.t. residual stream."""
    mod_name = module_for_layer(layer)
    captured: Dict[str, torch.Tensor] = {}

    def capture_hook(_module, _inp, output):
        output.requires_grad_(True)
        captured["act"] = output
        return output

    target = getattr(model._lc0_model, mod_name)
    handle = target.register_forward_hook(capture_hook)
    try:
        policy, _, _ = model.batch_play(list(boards), return_probs=True)
    finally:
        handle.remove()

    weighted_delta = torch.tensor(0.0, device=model.device)
    for i, board in enumerate(boards):
        board_policy = policy[i]
        board_deltas = concept_deltas[i]
        legal_indices, legal_uci = model.legal_moves(board)
        delta_vals = [
            float(board_deltas[u][concept_key])
            if (u in board_deltas and concept_key in board_deltas[u])
            else 0.0
            for u in legal_uci
        ]
        delta_t = torch.tensor(delta_vals, device=model.device, dtype=torch.float32)
        idx_t = torch.tensor(legal_indices, device=model.device, dtype=torch.long)
        weighted_delta = weighted_delta + (board_policy[idx_t] * delta_t).sum()

    weighted_delta.backward()
    grads = captured["act"].grad
    if grads is None:
        raise RuntimeError(f"No gradients captured at {mod_name} for {concept_key}")

    # Average over batch & 64 square tokens -> shape (768,)
    if grads.ndim == 3:
        mean_grad = grads.mean(dim=(0, 1))
    elif grads.ndim == 2:
        mean_grad = grads.mean(dim=0)
    else:
        mean_grad = grads.reshape(-1, D_MODEL).mean(dim=0)
    return mean_grad.detach().cpu().float()


def compute_concept_gradient_full(
    model: Lc0sight,
    boards: Sequence[LeelaBoard],
    concept_deltas: Sequence[Dict[str, Dict[str, float]]],
    concept_key: str,
    layer: str | int,
    batch_size: int = GRADIENT_BATCH_SIZE,
    show_progress: bool = True,
) -> torch.Tensor:
    """Recompute a single (concept, layer) steering gradient vector across all CCRL boards."""
    all_batch_grads: List[torch.Tensor] = []
    n = len(boards)
    iterator = range(0, n, batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc=f"grad {concept_key} L{layer}", mininterval=2.0)
    for start in iterator:
        b_slice = boards[start : start + batch_size]
        d_slice = concept_deltas[start : start + batch_size]
        g = compute_concept_gradient_batch(model, b_slice, d_slice, concept_key, layer)
        all_batch_grads.append(g)
    return torch.stack(all_batch_grads).mean(dim=0)


def compute_layer_mean_norms(
    model: Lc0sight,
    boards: Sequence[LeelaBoard],
    layers: Sequence[str | int],
    n_sample: int = 100,
) -> Dict[str, float]:
    """Compute per-layer mean activation L2 norm across `boards[:n_sample]`."""
    sample = list(boards[:n_sample])
    norms: Dict[str, float] = {}
    for layer in layers:
        mod_name = module_for_layer(layer)
        vals: List[float] = []
        target = getattr(model._lc0_model, mod_name)
        for board in sample:
            captured: Dict[str, torch.Tensor] = {}

            def hook_fn(_m, _inp, out, _c=captured):
                _c["act"] = out.detach()
                return out

            handle = target.register_forward_hook(hook_fn)
            try:
                with torch.no_grad():
                    model.batch_play([board], return_probs=True)
            finally:
                handle.remove()
            vals.append(float(captured["act"].norm(dim=-1).mean().item()))
        norms[str(layer)] = float(np.mean(vals))
    return norms


# ---------------------------------------------------------------------------
# Puzzle evaluation (fast cached path + naive reference path for parity tests)
# ---------------------------------------------------------------------------

def evaluate_steered_cached(
    model: Lc0sight,
    cache: PuzzleBoardCache,
    steering_vector: Optional[torch.Tensor],
    layer: Optional[str | int],
    scaled_alpha: float,
    batch_size: Optional[int] = None,
    show_progress: bool = False,
) -> Dict[str, np.ndarray]:
    """Evaluate full-PV solve rate using pre-parsed PuzzleBoardCache (zero PGN re-parsing).

    When `steering_vector is None` or `scaled_alpha == 0.0`, runs unsteered without hooks.
    """
    bs_size = batch_size or default_puzzle_batch_size(model.device)
    use_hook = steering_vector is not None and layer is not None and scaled_alpha != 0.0

    hook_fn = None
    target_mod = None
    if use_hook:
        assert steering_vector is not None and layer is not None
        v_hat = (steering_vector / steering_vector.norm()).to(model.device).reshape(1, -1)

        def _hook(_m, _inp, output):
            return output + scaled_alpha * v_hat

        hook_fn = _hook
        target_mod = getattr(model._lc0_model, module_for_layer(layer))

    n = len(cache)
    fm = np.zeros(n, dtype=bool)
    pv = np.array([it.valid for it in cache.items], dtype=bool)
    entropy = np.zeros(n, dtype=np.float64)

    # Step 0 uses immutable cached boards directly (no .copy() until step 0 succeeds!)
    active_boards: Dict[int, LeelaBoard] = {}

    for step in range(cache.max_steps):
        move_idx = step * 2
        if step == 0:
            active_indices = [
                i for i, it in enumerate(cache.items)
                if it.valid and move_idx < len(it.solution)
            ]
        else:
            active_indices = [
                i for i in active_boards
                if pv[i] and move_idx < len(cache.items[i].solution)
            ]
        if not active_indices:
            break

        batch_iter = range(0, len(active_indices), bs_size)
        if show_progress and step == 0:
            batch_iter = tqdm(batch_iter, desc="step0", leave=False)

        for start in batch_iter:
            b_idx = active_indices[start : start + bs_size]
            boards = [
                cache.items[i].board if step == 0 else active_boards[i]
                for i in b_idx
            ]
            handle = (
                target_mod.register_forward_hook(hook_fn)
                if (use_hook and target_mod is not None and hook_fn is not None)
                else None
            )
            try:
                with torch.no_grad():
                    policy, _, _ = model.batch_play(boards, return_probs=True)
            finally:
                if handle is not None:
                    handle.remove()

            for j, pi in enumerate(b_idx):
                it = cache.items[pi]
                board_cur = boards[j]
                assert board_cur is not None
                expected = it.solution[move_idx]

                if step == 0:
                    assert it.step0_legal_indices is not None and it.step0_legal_uci is not None
                    li, lu = it.step0_legal_indices, it.step0_legal_uci
                    legal_probs = policy[j, li]
                    legal_probs = legal_probs / (legal_probs.sum() + 1e-10)
                    entropy[pi] = float(-(legal_probs * (legal_probs + 1e-10).log()).sum().item())
                else:
                    li, lu = model.legal_moves(board_cur)

                top_move = lu[int(policy[j][li].argmax().item())]
                if is_correct_move(board_cur, top_move, expected):
                    if step == 0:
                        fm[pi] = True
                    # Only copy & advance board if another player turn remains
                    oi = move_idx + 1
                    next_player_idx = move_idx + 2
                    if next_player_idx < len(it.solution):
                        b_next = board_cur.copy() if step == 0 else board_cur
                        b_next.push_uci(expected)
                        if oi < len(it.solution):
                            b_next.push_uci(it.solution[oi])
                        active_boards[pi] = b_next
                else:
                    pv[pi] = False

    return {"fm": fm, "pv": pv, "entropy": entropy}


def evaluate_steered_naive(
    model: Lc0sight,
    puzzles_df: pd.DataFrame,
    steering_vector: Optional[torch.Tensor],
    layer: Optional[str | int],
    scaled_alpha: float,
    batch_size: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Unoptimized reference implementation matching upstream `evaluate_steered` line-for-line
    (used strictly for bit-for-bit parity verification against `evaluate_steered_cached`)."""
    bs_size = batch_size or default_puzzle_batch_size(model.device)
    use_hook = steering_vector is not None and layer is not None and scaled_alpha != 0.0
    hook_fn = None
    target_mod = None
    if use_hook:
        assert steering_vector is not None and layer is not None
        v_hat = (steering_vector / steering_vector.norm()).to(model.device).reshape(1, -1)

        def _hook(_m, _inp, output):
            return output + scaled_alpha * v_hat

        hook_fn = _hook
        target_mod = getattr(model._lc0_model, module_for_layer(layer))

    puzzles = []
    for idx in range(len(puzzles_df)):
        row = puzzles_df.iloc[idx]
        try:
            board = LeelaBoard.from_pgn(row["PGN"])
            moves_list = str(row["Moves"]).split()
            board.push_uci(moves_list[0])
            puzzles.append({"board": board, "solution": moves_list[1:], "fm": False, "pv": True, "entropy": 0.0, "valid": True})
        except Exception:
            puzzles.append({"board": None, "solution": [], "fm": False, "pv": False, "entropy": 0.0, "valid": False})

    max_steps = max(((len(p["solution"]) + 1) // 2 for p in puzzles if p["valid"]), default=0)
    for step in range(max_steps):
        move_idx = step * 2
        active = [(i, p) for i, p in enumerate(puzzles) if p["valid"] and p["pv"] and move_idx < len(p["solution"])]
        if not active:
            break
        for start in range(0, len(active), bs_size):
            batch = active[start : start + bs_size]
            boards = [p["board"] for _, p in batch]
            handle = (
                target_mod.register_forward_hook(hook_fn)
                if (use_hook and target_mod is not None and hook_fn is not None)
                else None
            )
            try:
                with torch.no_grad():
                    policy, _, _ = model.batch_play(boards, return_probs=True)
            finally:
                if handle is not None:
                    handle.remove()
            for j, (_pi, p) in enumerate(batch):
                expected = p["solution"][move_idx]
                li, lu = model.legal_moves(p["board"])
                if step == 0:
                    legal_probs = policy[j, li]
                    legal_probs = legal_probs / (legal_probs.sum() + 1e-10)
                    p["entropy"] = float(-(legal_probs * (legal_probs + 1e-10).log()).sum().item())
                top = lu[int(policy[j][li].argmax().item())]
                if is_correct_move(p["board"], top, expected):
                    if step == 0:
                        p["fm"] = True
                    p["board"].push_uci(expected)
                    oi = move_idx + 1
                    if oi < len(p["solution"]):
                        p["board"].push_uci(p["solution"][oi])
                else:
                    p["pv"] = False

    return {
        "fm": np.array([p["fm"] for p in puzzles], dtype=bool),
        "pv": np.array([p["pv"] for p in puzzles], dtype=bool),
        "entropy": np.array([p["entropy"] for p in puzzles], dtype=np.float64),
    }


def combine_sweep_dir(conditions_dir: Path, baseline_path: Path, puzzle_ids: Sequence[str]) -> pd.DataFrame:
    """Combine per-condition pickle files + baseline.pkl into a single MultiIndex DataFrame."""
    keys: List[Tuple[str, str, float]] = []
    rows: List[np.ndarray] = []
    for path in sorted(conditions_dir.glob("*_L*_s*.pkl")):
        m = NAME_RE.match(path.name)
        if m is None:
            continue
        with path.open("rb") as f:
            rows.append(pickle.load(f)["pv"].astype(bool))
        keys.append((m["concept"], m["layer"], float(m["strength"])))
    with baseline_path.open("rb") as f:
        rows.append(pickle.load(f)["pv"].astype(bool))
    keys.append(BASELINE)
    index = pd.MultiIndex.from_tuples(keys, names=["concept", "layer", "strength"])
    return pd.DataFrame(np.stack(rows), index=index, columns=pd.Index(list(puzzle_ids), name="PuzzleId"))
