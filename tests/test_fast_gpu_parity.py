"""Local CPU bit-for-bit parity tests for `cpnn.fast_gpu` (Stage 0 Pre-Modal Gate).

Must pass 100% locally before launching any Modal GPU container:
  1. FXSplitLc0 logits match Lc0sight across cuts (`input, 0, 7, 13, 14`) & dynamic B.
  2. TensorizedPuzzleCache + evaluate_layer_packed_gpu matches evaluate_steered_cached
     100.00% bit-for-bit on `pv`/`fm` (and <1e-5 entropy diff) across 100 real puzzles.
  3. compute_all_layer_gradients_single_pass & compute_all_layer_mean_norms_fast match
     reference single-layer functions within <1e-5 across all tested layers.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from leela_interp import Lc0sight, LeelaBoard

from cpnn.assets import REPO_ROOT
from cpnn.board_cache import PuzzleBoardCache
from cpnn.fast_gpu import (
    ALL_LAYERS,
    FXSplitLc0,
    TensorizedPuzzleCache,
    compute_all_layer_gradients_single_pass,
    compute_all_layer_mean_norms_fast,
    configure_strict_fp32,
    evaluate_layer_packed_gpu,
)
from cpnn.steering import (
    compute_concept_gradient_full,
    compute_layer_mean_norms,
    evaluate_steered_cached,
    get_random_unit_vectors,
)

DATA_DIR = REPO_ROOT / "data"


@pytest.fixture(scope="module")
def cpu_model() -> Lc0sight:
    configure_strict_fp32(42)
    return Lc0sight(str(DATA_DIR / "lc0-original.onnx"), device="cpu")


def test_fx_split_logits_match_lc0sight(cpu_model: Lc0sight) -> None:
    """Verify exact logit parity for 2D (B*64, 768) FX suffix-split across cuts & batch sizes."""
    raw = cpu_model._lc0_model._module
    for layer in ["input", "0", "7", "13", "14"]:
        split = FXSplitLc0(cpu_model, layer=layer, use_compile=False)
        for batch_n in (1, 7):
            x = cpu_model.make_inputs([LeelaBoard()] * batch_n)
            with torch.no_grad():
                pol_ref, _, _ = raw(x)
                h_3d = split.compute_prefix_cache(x, batch_size=batch_n)
                assert tuple(h_3d.shape) == (batch_n, 64, 768)
                pol_split = split.run_suffix_3d(h_3d)
                max_diff = float((pol_ref - pol_split).abs().max().item())
            assert max_diff < 1e-5, f"Logit mismatch at layer={layer} B={batch_n}: {max_diff}"


def test_tensorized_packed_eval_bit_for_bit_parity(cpu_model: Lc0sight, tmp_path: Path) -> None:
    """Verify 100.00% bit-for-bit pv/fm parity + save/load roundtrip on 100 real puzzles."""
    df = pd.read_csv(DATA_DIR / "puzzles.csv").iloc[:100].reset_index(drop=True)
    ref_cache = PuzzleBoardCache.from_dataframe(df, cpu_model)
    t_cache = TensorizedPuzzleCache.from_dataframe(df, cpu_model)

    # Verify save/load roundtrip
    cache_file = tmp_path / "puzzles_cache.pt"
    t_cache.save(cache_file)
    t_cache = TensorizedPuzzleCache.load(cache_file)
    assert t_cache.n_puzzles == 100
    assert t_cache.n_positions >= 100

    vecs = get_random_unit_vectors(2, seed=42)
    v0, v1 = vecs["random_v0"], vecs["random_v1"]

    # Test unsteered + steered across early, mid, and late cuts (including multi-strength pack!)
    test_cases = [
        ("input", [("baseline", 0.0, None, 0.0), ("random_v0", -1.5, v0, -5.0)]),
        ("7", [("random_v1", 1.0, v1, 3.5)]),
        ("13", [("random_v0", -0.5, v0, -1.75), ("random_v0", 0.75, v0, 2.65), ("random_v1", -1.0, v1, -3.5)]),
        ("14", [("random_v1", -1.0, v1, -4.0)]),
    ]

    for layer, conds in test_cases:
        split = FXSplitLc0(cpu_model, layer=layer, use_compile=False)
        fast_res = evaluate_layer_packed_gpu(
            split, t_cache, conds, batch_size=64, pack_size=3, show_progress=False
        )
        for name, alpha, vec, scaled_alpha in conds:
            ref_res = evaluate_steered_cached(
                cpu_model,
                ref_cache,
                vec,
                None if vec is None else layer,
                scaled_alpha,
                batch_size=64,
            )
            got = fast_res[(name, float(alpha))]
            assert np.array_equal(got["pv"], ref_res["pv"]), f"PV mismatch at L{layer} {name} s={alpha}"
            assert np.array_equal(got["fm"], ref_res["fm"]), f"FM mismatch at L{layer} {name} s={alpha}"
            ent_diff = float(np.max(np.abs(got["entropy"] - ref_res["entropy"])))
            assert ent_diff < 1e-5, f"Entropy diff {ent_diff} at L{layer} {name} s={alpha}"


def test_single_pass_multilayer_gradients_and_norms_parity(cpu_model: Lc0sight) -> None:
    """Verify single-pass 16-layer gradient & norm computation match single-layer reference."""
    with (DATA_DIR / "ccrl_boards_independent_seed42.pkl").open("rb") as f:
        boards = pickle.load(f)[:16]
    with (DATA_DIR / "fresh_sf8_safety_deltas_10k.pkl").open("rb") as f:
        deltas = pickle.load(f)[:16]

    fast_grads = compute_all_layer_gradients_single_pass(
        cpu_model,
        boards,
        deltas,
        concept_key="threats_opponent_ph",
        layers=ALL_LAYERS,
        batch_size=8,
        show_progress=False,
    )
    assert len(fast_grads) == 16

    for lk in ["input", "0", "7", "13", "14"]:
        ref_g = compute_concept_gradient_full(
            cpu_model,
            boards,
            deltas,
            concept_key="threats_opponent_ph",
            layer=lk,
            batch_size=8,
            show_progress=False,
        )
        got_g = fast_grads[lk]
        max_diff = float((got_g - ref_g).abs().max().item())
        cos = float(torch.nn.functional.cosine_similarity(got_g.unsqueeze(0), ref_g.unsqueeze(0)).item())
        assert max_diff < 1e-5, f"Grad max_diff={max_diff} at L{lk}"
        assert cos > 0.999999, f"Grad cosine={cos} at L{lk}"

    # Verify fast multi-layer mean norms
    check_layers = ["input", "7", "13", "14"]
    fast_norms = compute_all_layer_mean_norms_fast(
        cpu_model, boards, layers=check_layers, n_sample=10, batch_size=5
    )
    ref_norms = compute_layer_mean_norms(cpu_model, boards, layers=check_layers, n_sample=10)
    for lk in check_layers:
        assert abs(fast_norms[lk] - ref_norms[lk]) < 1e-5, (
            f"Norm mismatch at L{lk}: {fast_norms[lk]} vs {ref_norms[lk]}"
        )
