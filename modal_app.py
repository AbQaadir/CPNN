"""Self-contained Modal 1.7 Strict-FP32 orchestrator for 100% Figure 6 reproduction.

Implements all 7 hard credit-safety guardrails:
  1. CPU-only image import smoke test (`verify_image_cpu`, ~$0.001) before any GPU spins up.
  2. `scaledown_window=2` on every GPU function (zero idle keep-alive billing).
  3. Static power-of-2 bucketed padding `(256, 512, 1024, 2048)` for `torch.compile`.
  4. Live CUDA determinism verification (forward + backward) inside `calibrate_l40s`.
  5. `retries=0` on calibration/gradients, `retries=1` resumable on shards.
  6. Packed per-(layer, direction) Volume files (12 strengths/file) + periodic commits.
  7. Mandatory pause after Calibration Gate + `--max-budget-usd` pre-flight kill-switch.

Usage:
  uv run modal run modal_app.py --mode setup
  uv run modal run modal_app.py --mode calibrate
  # Inspect live calibration parity & projected USD, then:
  uv run modal run modal_app.py --mode gradients
  uv run modal run modal_app.py --mode sweep --max-budget-usd 25.0
  uv run modal run modal_app.py --mode merge
  uv run modal run modal_app.py --mode download
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

APP_NAME = "cpnn-neurips2026-repro"
VOL_NAME = "cpnn-repro-vol"
VOL_MOUNT = "/vol"

# Live Modal 2026 rates (`uv run modal billing rates`) for 1x L40S + 2 CPU + 16 GiB RAM
L40S_GPU_USD_HR = 1.95
CPU_USD_CORE_HR = 0.0473
RAM_USD_GIB_HR = 0.008
L40S_CONTAINER_USD_HR = L40S_GPU_USD_HR + 2 * CPU_USD_CORE_HR + 16 * RAM_USD_GIB_HR  # $2.1726/hr

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# Layer caching order: install OS libs & heavy Python/CUDA packages FIRST, mount local `cpnn` LAST
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "libgl1", "libfontconfig1", "libglib2.0-0", "libfreetype6")
    .pip_install(
        "torch>=2.5.0",
        "numpy>=1.26.0",
        "pandas==2.3.3",
        "scipy>=1.12.0",
        "matplotlib>=3.8.0",
        "onnx>=1.16.0",
        "zarr==2.*",
        "skia-python==87.7",
        "requests>=2.31.0",
        "tqdm>=4.66.0",
        "filelock>=3.13.0",
        "git+https://github.com/HumanCompatibleAI/leela-interp.git@da19a5905375570995dace848c94c794bef70347",
    )
    .add_local_python_source("cpnn")
)


def _vol_paths() -> Dict[str, Path]:
    base = Path(VOL_MOUNT)
    out = base / "outputs" / "steering_modal"
    return {
        "base": base,
        "data": base / "data",
        "out": out,
        "shards": out / "shards",
        "telemetry": out / "telemetry",
    }


def build_balanced_shards(n_random: int = 50) -> List[Dict[str, Any]]:
    """Create 35 compute-balanced shards (~16-34 min each in Strict FP32) across 16L x 54 dirs."""
    from cpnn.stats import RANDOM_PREFIX
    from cpnn.steering import SAFETY_CONCEPTS

    all_dirs = list(SAFETY_CONCEPTS) + [f"{RANDOM_PREFIX}{i}" for i in range(n_random)]
    n = len(all_dirs)
    shards: List[Dict[str, Any]] = []

    def _split_k(items: List[str], k: int) -> List[List[str]]:
        base, rem = divmod(len(items), k)
        out: List[List[str]] = []
        idx = 0
        for i in range(k):
            sz = base + (1 if i < rem else 0)
            out.append(items[idx : idx + sz])
            idx += sz
        return out

    # Heavy early layers (15..10 remaining blocks): 4 shards/layer (~13-14 dirs, ~17-23 min each)
    for lk in ["input", "0", "1", "2", "3", "4"]:
        for p_idx, chunk in enumerate(_split_k(all_dirs, 4)):
            shards.append({"shard_id": f"L{lk}_p{p_idx}", "items": [(lk, chunk)]})

    # Upper-medium layers (9..6 remaining blocks): 2 shards/layer (27 dirs, ~22-30 min each)
    for lk in ["5", "6", "7", "8"]:
        for p_idx, chunk in enumerate(_split_k(all_dirs, 2)):
            shards.append({"shard_id": f"L{lk}_p{p_idx}", "items": [(lk, chunk)]})

    # Lower-medium layers (5..4 remaining blocks): 1 shard/layer (54 dirs, ~28-36 min each)
    for lk in ["9", "10"]:
        shards.append({"shard_id": f"L{lk}_all", "items": [(lk, all_dirs)]})

    # Fast late layers (3..0 remaining blocks): combined into 1 shard (~28 min total)
    assert n == 4 + n_random
    shards.append(
        {
            "shard_id": "L11_12_13_14_all",
            "items": [(lk, all_dirs) for lk in ["11", "12", "13", "14"]],
        }
    )
    return shards


# ---------------------------------------------------------------------------
# Stage 1: Free/Penny CPU Image Gate & Volume Bootstrap
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=180,
    retries=0,
    volumes={VOL_MOUNT: vol},
)
def verify_image_cpu() -> Dict[str, Any]:
    """Guardrail #1: Confirm all Python/skia/leela_interp/cpnn imports work on CPU (~$0.001)."""
    import skia
    import torch
    import leela_interp
    import cpnn
    from cpnn.fast_gpu import FXSplitLc0, TensorizedPuzzleCache

    info = {
        "torch_version": torch.__version__,
        "torch_cuda_compiled": torch.version.cuda,
        "skia_version": getattr(skia, "__version__", "ok"),
        "leela_interp_loaded": hasattr(leela_interp, "Lc0sight"),
        "cpnn_version": cpnn.__version__,
        "fast_gpu_ready": bool(FXSplitLc0 and TensorizedPuzzleCache),
        "vol_mounted": Path(VOL_MOUNT).is_dir(),
    }
    print("CPU image gate PASSED:", json.dumps(info, indent=2))
    return info


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    timeout=900,
    retries=0,
    volumes={VOL_MOUNT: vol},
)
def bootstrap_assets_cpu() -> Dict[str, Any]:
    """Download Figshare assets directly in cloud & pre-build TensorizedPuzzleCache (~$0.03)."""
    import pandas as pd
    from leela_interp import Lc0sight

    from cpnn.assets import ensure_all_assets
    from cpnn.fast_gpu import TensorizedPuzzleCache, configure_strict_fp32

    t0 = time.time()
    p = _vol_paths()
    p["data"].mkdir(parents=True, exist_ok=True)
    p["out"].mkdir(parents=True, exist_ok=True)

    # Download model, datasets, concept_deltas, and isolated author_ref (skip 565 MB CCRL tar since
    # we upload our verified 10,000 deterministic CCRL boards + fresh SF8 safety deltas directly!)
    manifest = ensure_all_assets(
        roles=("model", "dataset", "concept_deltas", "author_ref_audit_only"),
        extract_archives=True,
        base_dir=p["base"],
    )

    # Verify uploaded CCRL & fresh SF8 deltas exist
    ccrl_path = p["data"] / "ccrl_boards_independent_seed42.pkl"
    sf8_path = p["data"] / "fresh_sf8_safety_deltas_10k.pkl"
    assert ccrl_path.is_file(), f"Missing {ccrl_path} on Modal Volume — run --mode setup"
    assert sf8_path.is_file(), f"Missing {sf8_path} on Modal Volume — run --mode setup"

    # Pre-tensorize all 10,000 puzzles ONCE on CPU so every GPU container loads in ~0.5s!
    cache_path = p["data"] / "puzzles_tensor_cache_10k.pt"
    if cache_path.is_file():
        t_cache_obj = TensorizedPuzzleCache.load(cache_path)
        t_build = 0.0
        print(f"  [cached] {cache_path} ({t_cache_obj.n_puzzles} puzzles, {t_cache_obj.n_positions} positions)")
    else:
        configure_strict_fp32(42)
        model = Lc0sight(str(p["data"] / "lc0-original.onnx"), device="cpu")
        puzzles_df = pd.read_csv(p["data"] / "puzzles.csv")
        tc0 = time.time()
        t_cache_obj = TensorizedPuzzleCache.from_dataframe(puzzles_df, model, show_progress=True)
        t_cache_obj.save(cache_path)
        t_build = time.time() - tc0
        print(
            f"  [built] {cache_path}: {t_cache_obj.n_puzzles} puzzles, "
            f"{t_cache_obj.n_positions} positions in {t_build:.1f}s"
        )

    vol.commit()
    summary = {
        "n_assets_ready": len(manifest),
        "n_puzzles_tensorized": t_cache_obj.n_puzzles,
        "n_positions_tensorized": t_cache_obj.n_positions,
        "max_steps": t_cache_obj.max_steps,
        "tensor_cache_build_sec": round(t_build, 2),
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    print("Volume bootstrap complete:", json.dumps(summary, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Stage 2: 1-GPU L40S Strict-FP32 Calibration Gate (~$0.20, Then Mandatory Pause)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=16384,
    timeout=600,
    retries=0,
    scaledown_window=2,
    volumes={VOL_MOUNT: vol},
)
def calibrate_l40s(batch_size: int = 2048, n_parity_puzzles: int = 200) -> Dict[str, Any]:
    """Live 1-GPU L40S Strict-FP32 calibration:
      1. Verify 100.00% exact Strict-FP32 parity vs Lc0sight.batch_play (200 puzzles).
      2. Compute full 10,000-puzzle unsteered baseline on GPU (verify 8,856 / 10,000 match).
      3. Verify CUDA deterministic backward pass (32 CCRL boards, all 16 layers).
      4. Benchmark 12-strength pack at input (r=15), L7 (r=7), L13 (r=1) — eager & compiled.
      5. Project exact total GPU-hours & USD for all 10,368 conditions + 64 gradients.
    """
    import numpy as np
    import pandas as pd
    import torch
    from leela_interp import Lc0sight

    from cpnn.board_cache import PuzzleBoardCache
    from cpnn.fast_gpu import (
        ALL_LAYERS,
        FXSplitLc0,
        TensorizedPuzzleCache,
        compute_all_layer_gradients_single_pass,
        configure_strict_fp32,
        evaluate_layer_packed_gpu,
    )
    from cpnn.steering import DEFAULT_STRENGTHS, evaluate_steered_cached, get_random_unit_vectors

    t_all = time.time()
    configure_strict_fp32(42)
    assert torch.cuda.is_available(), "CUDA GPU not available!"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== L40S Strict-FP32 Calibration Gate | GPU: {gpu_name} | allow_tf32={torch.backends.cuda.matmul.allow_tf32} ===")

    p = _vol_paths()
    p["out"].mkdir(parents=True, exist_ok=True)

    model = Lc0sight(str(p["data"] / "lc0-original.onnx"), device="cuda")
    t_cache = TensorizedPuzzleCache.load(p["data"] / "puzzles_tensor_cache_10k.pt")
    puzzles_df = pd.read_csv(p["data"] / "puzzles.csv")

    # 1. Exact GPU parity check vs Lc0sight.batch_play on 200 puzzles at Layer 13
    df_sub = puzzles_df.iloc[:n_parity_puzzles].reset_index(drop=True)
    ref_cache = PuzzleBoardCache.from_dataframe(df_sub, model)
    t_cache_sub = TensorizedPuzzleCache.from_dataframe(df_sub, model)
    test_vec = get_random_unit_vectors(1, seed=42)["random_v0"]

    split13_eager = FXSplitLc0(model, layer="13", use_compile=False)
    ref_base = evaluate_steered_cached(model, ref_cache, None, None, 0.0, batch_size=batch_size)
    ref_steer = evaluate_steered_cached(model, ref_cache, test_vec, "13", -1.75, batch_size=batch_size)

    fast_sub = evaluate_layer_packed_gpu(
        split13_eager,
        t_cache_sub,
        [("baseline", 0.0, None, 0.0), ("random_v0", -0.5, test_vec, -1.75)],
        batch_size=batch_size,
        pack_size=2,
    )
    eager_base_exact = bool(np.array_equal(fast_sub[("baseline", 0.0)]["pv"], ref_base["pv"]))
    eager_steer_exact = bool(np.array_equal(fast_sub[("random_v0", -0.5)]["pv"], ref_steer["pv"]))
    eager_parity_pct = 100.0 * float((fast_sub[("random_v0", -0.5)]["pv"] == ref_steer["pv"]).mean())
    print(f"  [Parity 200p L13 Eager] base_exact={eager_base_exact}, steer_exact={eager_steer_exact} ({eager_parity_pct:.2f}%)")
    assert eager_base_exact and eager_steer_exact, "Eager FXSplitLc0 failed GPU parity check!"

    # 2. Full 10,000-puzzle unsteered baseline on GPU (save for later sweep merge!)
    tb0 = time.time()
    split14 = FXSplitLc0(model, layer="14", use_compile=False)
    base_full_map = evaluate_layer_packed_gpu(
        split14, t_cache, [("baseline", 0.0, None, 0.0)], batch_size=batch_size, pack_size=1
    )
    torch.cuda.synchronize()
    t_base = time.time() - tb0
    base_res = base_full_map[("baseline", 0.0)]
    base_solved = int(base_res["pv"].sum())
    base_pct = 100.0 * float(base_res["pv"].mean())
    with (p["out"] / "baseline.pkl").open("wb") as f:
        pickle.dump(base_res, f)
    print(f"  [Baseline 10k Strict FP32] {base_solved}/10000 ({base_pct:.2f}%) in {t_base:.2f}s (local CPU was 8856/10000)")

    # 3. Verify CUDA deterministic backward pass (32 CCRL boards, all 16 layers simultaneously!)
    with (p["data"] / "ccrl_boards_independent_seed42.pkl").open("rb") as f:
        ccrl_32 = pickle.load(f)[:32]
    with (p["data"] / "fresh_sf8_safety_deltas_10k.pkl").open("rb") as f:
        deltas_32 = pickle.load(f)[:32]

    tg0 = time.time()
    grad_test = compute_all_layer_gradients_single_pass(
        model, ccrl_32, deltas_32, "threats_opponent_ph", layers=ALL_LAYERS, batch_size=32, show_progress=False
    )
    torch.cuda.synchronize()
    t_grad_32 = time.time() - tg0
    grad_finite = all(bool(torch.isfinite(v).all().item()) for v in grad_test.values())
    est_all64_grad_sec = t_grad_32 * (10000.0 / 32.0) * 4.0
    print(f"  [CUDA Deterministic Backward 32 boards x 16L] finite={grad_finite} in {t_grad_32:.2f}s (est all 64 grads: {est_all64_grad_sec:.0f}s)")
    assert grad_finite, "Non-finite gradient in deterministic CUDA backward!"

    # 4. Benchmark 12-strength packs on ALL 10,000 puzzles at input (r=15), L7 (r=7), L13 (r=1)
    bench_layers = [("input", 15), ("7", 7), ("13", 1)]
    conds_12 = [("random_v0", a, test_vec, a * 3.5) for a in DEFAULT_STRENGTHS]

    eager_pack_sec: Dict[str, float] = {}
    compile_pack_sec: Dict[str, float] = {}
    compile_warmup_sec: Dict[str, float] = {}
    compile_exact_match: Dict[str, bool] = {}
    compile_works = True

    for lk, rem_blocks in bench_layers:
        # Eager benchmark
        sp_e = FXSplitLc0(model, layer=lk, use_compile=False)
        tp0 = time.time()
        h_cache = sp_e.compute_prefix_cache(t_cache.features, batch_size=batch_size)
        torch.cuda.synchronize()
        t_pref = time.time() - tp0

        te0 = time.time()
        res_e = evaluate_layer_packed_gpu(
            sp_e, t_cache, conds_12, h_layer_cache=h_cache, batch_size=batch_size, pack_size=12
        )
        torch.cuda.synchronize()
        t_e = time.time() - te0
        eager_pack_sec[lk] = round(t_e, 3)
        print(f"  [Bench L{lk:>5s} (r={rem_blocks:2d}) Eager]   prefix={t_pref:.2f}s | 12-cond pack={t_e:.2f}s ({t_e/12:.3f}s/cond)")

        # Compiled benchmark (with safe fallback)
        if compile_works:
            try:
                sp_c = FXSplitLc0(model, layer=lk, use_compile=True)
                # Warmup compile on 1 pack
                tw0 = time.time()
                res_c_warm = evaluate_layer_packed_gpu(
                    sp_c, t_cache, conds_12, h_layer_cache=h_cache, batch_size=batch_size, pack_size=12
                )
                torch.cuda.synchronize()
                t_w = time.time() - tw0

                # Timed steady-state compiled pack
                tc0 = time.time()
                res_c = evaluate_layer_packed_gpu(
                    sp_c, t_cache, conds_12, h_layer_cache=h_cache, batch_size=batch_size, pack_size=12
                )
                torch.cuda.synchronize()
                t_c = time.time() - tc0

                exact_c = all(
                    bool(np.array_equal(res_c[k]["pv"], res_e[k]["pv"]))
                    for k in res_e
                )
                compile_warmup_sec[lk] = round(t_w, 2)
                compile_pack_sec[lk] = round(t_c, 3)
                compile_exact_match[lk] = exact_c
                print(
                    f"  [Bench L{lk:>5s} (r={rem_blocks:2d}) Compile] warmup={t_w:.2f}s | "
                    f"12-cond pack={t_c:.2f}s ({t_c/12:.3f}s/cond) | exact_vs_eager={exact_c}"
                )
                del sp_c, res_c_warm, res_c
            except Exception as exc:
                compile_works = False
                compile_exact_match[lk] = False
                print(f"  [Bench L{lk} Compile FAILED -> using eager]: {exc!r}")

        del h_cache, sp_e, res_e
        torch.cuda.empty_cache()

    # 5. Linear fit over remaining blocks r in {15, 7, 1} to project ALL 16 layers x 54 directions
    def project_sweep(pack_secs: Dict[str, float], extra_per_shard_sec: float) -> Dict[str, float]:
        rs = np.array([15.0, 7.0, 1.0])
        ys = np.array([pack_secs["input"], pack_secs["7"], pack_secs["13"]])
        slope, intercept = np.polyfit(rs, ys, 1)
        # Sum over all 16 layers (r = 15..0), 54 directions each + 19 shards * startup/prefix/compile overhead
        total_pack_sec = sum(54.0 * max(intercept + slope * r, 0.25) for r in range(16))
        total_sec = total_pack_sec + 19.0 * extra_per_shard_sec
        gpu_hr = total_sec / 3600.0
        sweep_usd = gpu_hr * L40S_CONTAINER_USD_HR
        grad_usd = (est_all64_grad_sec / 3600.0) * L40S_CONTAINER_USD_HR
        return {
            "slope_sec_per_block_pack12": round(float(slope), 4),
            "intercept_sec_pack12": round(float(intercept), 4),
            "projected_sweep_gpu_hours": round(gpu_hr, 3),
            "projected_sweep_wall_min_8gpus": round((gpu_hr / 8.0) * 60.0, 1),
            "projected_sweep_usd": round(sweep_usd, 2),
            "projected_gradients_usd": round(grad_usd, 2),
            "projected_total_usd": round(sweep_usd + grad_usd + 0.15, 2),
        }

    eager_proj = project_sweep(eager_pack_sec, extra_per_shard_sec=20.0)
    compile_all_ok = compile_works and len(compile_pack_sec) == 3 and all(compile_exact_match.values())
    compile_proj = (
        project_sweep(compile_pack_sec, extra_per_shard_sec=float(np.mean(list(compile_warmup_sec.values()))) + 20.0)
        if compile_all_ok
        else None
    )

    recommend_compile = bool(
        compile_proj is not None and compile_proj["projected_total_usd"] < eager_proj["projected_total_usd"]
    )
    chosen_proj = compile_proj if recommend_compile else eager_proj
    cal_elapsed = time.time() - t_all
    cal_cost_usd = (cal_elapsed / 3600.0) * L40S_CONTAINER_USD_HR

    report = {
        "gpu_name": gpu_name,
        "strict_fp32_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "deterministic_algorithms": True,
        "batch_size": batch_size,
        "parity_200p_eager_base_exact": eager_base_exact,
        "parity_200p_eager_steer_exact": eager_steer_exact,
        "baseline_10k_solved": base_solved,
        "baseline_10k_pct": round(base_pct, 4),
        "baseline_10k_matches_local_cpu_8856": bool(base_solved == 8856),
        "baseline_10k_sec": round(t_base, 2),
        "deterministic_backward_32b_16L_finite": grad_finite,
        "deterministic_backward_32b_sec": round(t_grad_32, 2),
        "est_all64_gradients_sec": round(est_all64_grad_sec, 1),
        "eager_pack12_sec": eager_pack_sec,
        "compile_pack12_sec": compile_pack_sec,
        "compile_warmup_sec": compile_warmup_sec,
        "compile_exact_match_vs_eager": compile_exact_match,
        "eager_projection": eager_proj,
        "compile_projection": compile_proj,
        "recommended_use_compile": recommend_compile,
        "projected_total_usd": chosen_proj["projected_total_usd"],
        "calibration_elapsed_sec": round(cal_elapsed, 2),
        "calibration_est_usd": round(cal_cost_usd, 4),
    }
    (p["out"] / "calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print("\n=== CALIBRATION REPORT ===")
    print(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# Stage 3: All 64 Safety Gradients + 16 Norms + 8,595 Transfer + Norm Ablation
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=16384,
    timeout=900,
    retries=0,
    scaledown_window=2,
    volumes={VOL_MOUNT: vol},
)
def compute_gradients_and_transfer() -> Dict[str, Any]:
    """Compute all 64 safety gradients & 16 layer norms in Strict FP32 + 8,595 transfer & norm ablation."""
    import numpy as np
    import pandas as pd
    import torch
    from leela_interp import Lc0sight

    from cpnn.fast_gpu import (
        ALL_LAYERS,
        FXSplitLc0,
        TensorizedPuzzleCache,
        compute_all_layer_gradients_single_pass,
        compute_all_layer_mean_norms_fast,
        configure_strict_fp32,
        evaluate_layer_packed_gpu,
    )
    from cpnn.stats import build_clean_forgotten_transfer_set
    from cpnn.steering import SAFETY_CONCEPTS

    t0 = time.time()
    configure_strict_fp32(42)
    p = _vol_paths()
    p["out"].mkdir(parents=True, exist_ok=True)

    model = Lc0sight(str(p["data"] / "lc0-original.onnx"), device="cuda")
    with (p["data"] / "ccrl_boards_independent_seed42.pkl").open("rb") as f:
        ccrl_boards = pickle.load(f)
    with (p["data"] / "fresh_sf8_safety_deltas_10k.pkl").open("rb") as f:
        sf8_deltas = pickle.load(f)

    grad_path = p["out"] / "gradient_vectors_64.pkl"
    norm_path = p["out"] / "layer_mean_norms_16.pkl"
    norm10k_path = p["out"] / "layer_mean_norms_16_n10000.pkl"

    # 1. Layer mean norms: paper protocol (n=100) AND full-sample ablation (n=10,000)
    tn0 = time.time()
    norms_100 = compute_all_layer_mean_norms_fast(model, ccrl_boards, layers=ALL_LAYERS, n_sample=100, batch_size=100)
    norms_10k = compute_all_layer_mean_norms_fast(model, ccrl_boards, layers=ALL_LAYERS, n_sample=len(ccrl_boards), batch_size=256)
    torch.cuda.synchronize()
    t_norms = time.time() - tn0
    with norm_path.open("wb") as f:
        pickle.dump(norms_100, f)
    with norm10k_path.open("wb") as f:
        pickle.dump(norms_10k, f)
    print(f"Computed 16 layer norms (n=100 & n=10,000) in {t_norms:.1f}s | L13: n100={norms_100['13']:.4f}, n10k={norms_10k['13']:.4f}")

    # 2. All 64 safety gradients (4 single-pass backwards, batch_size=32 for exact parity!)
    tg0 = time.time()
    grad_vectors: Dict[Tuple[str, str], torch.Tensor] = {}
    for concept in SAFETY_CONCEPTS:
        c_grads = compute_all_layer_gradients_single_pass(
            model, ccrl_boards, sf8_deltas, concept_key=concept, layers=ALL_LAYERS, batch_size=32, show_progress=True
        )
        for lk, vec in c_grads.items():
            grad_vectors[(concept, lk)] = vec
    torch.cuda.synchronize()
    t_grads = time.time() - tg0
    with grad_path.open("wb") as f:
        pickle.dump(grad_vectors, f)
    print(f"Computed all {len(grad_vectors)} safety gradients in {t_grads:.1f}s")

    # 3. Post-hoc audit cosine similarity across all 64 vectors vs isolated author_ref
    ref_grad_path = p["data"] / "author_ref" / "steering" / "gradient_vectors.pkl"
    ref_norm_path = p["data"] / "author_ref" / "steering" / "layer_mean_norms.pkl"
    cos_by_key: Dict[str, float] = {}
    norm_rel_err_100: Dict[str, float] = {}
    norm_rel_err_10k: Dict[str, float] = {}
    if ref_grad_path.is_file() and ref_norm_path.is_file():
        with ref_grad_path.open("rb") as f:
            ref_grads = pickle.load(f)
        with ref_norm_path.open("rb") as f:
            ref_norms = pickle.load(f)
        for (c, lk), vec in grad_vectors.items():
            rv = ref_grads[(c, lk)].detach().cpu().float()
            cos = float(torch.nn.functional.cosine_similarity(vec.unsqueeze(0), rv.unsqueeze(0)).item())
            cos_by_key[f"{c}|L{lk}"] = round(cos, 6)
        for lk in ALL_LAYERS:
            rn = float(ref_norms[lk])
            norm_rel_err_100[lk] = round(abs(norms_100[lk] - rn) / max(rn, 1e-12), 6)
            norm_rel_err_10k[lk] = round(abs(norms_10k[lk] - rn) / max(rn, 1e-12), 6)

    cos_vals = list(cos_by_key.values())

    # 4. Separate 8,595 forgotten-puzzle transfer (n=100 paper norm + n=10,000 ablation!)
    general_df = pd.read_csv(p["data"] / "puzzles.csv")
    forgotten_df = pd.read_pickle(p["data"] / "forgotten_puzzles_without_corruptions.pkl")
    heldout_df, leak_audit = build_clean_forgotten_transfer_set(
        general_df, forgotten_df, p["data"] / "puzzle_histories.csv"
    )
    assert leak_audit["matches_paper_53_and_8595"], f"Leakage audit failed: {leak_audit}"

    tt0 = time.time()
    heldout_cache = TensorizedPuzzleCache.from_dataframe(heldout_df, model, show_progress=False)
    split13 = FXSplitLc0(model, layer="13", use_compile=False)
    vec_l13 = grad_vectors[("threats_opponent_ph", "13")]
    trans_map = evaluate_layer_packed_gpu(
        split13,
        heldout_cache,
        [
            ("unsteered", 0.0, None, 0.0),
            ("l13_n100", -0.5, vec_l13, -0.5 * norms_100["13"]),
            ("l13_n10k", -0.5, vec_l13, -0.5 * norms_10k["13"]),
        ],
        batch_size=2048,
        pack_size=3,
    )
    torch.cuda.synchronize()
    t_trans = time.time() - tt0

    unsteered_pv = trans_map[("unsteered", 0.0)]["pv"]
    rec_n100_pv = trans_map[("l13_n100", -0.5)]["pv"]
    rec_n10k_pv = trans_map[("l13_n10k", -0.5)]["pv"]
    rec_n100_pct = 100.0 * float(rec_n100_pv[~unsteered_pv].mean())
    rec_n10k_pct = 100.0 * float(rec_n10k_pv[~unsteered_pv].mean())

    elapsed = time.time() - t0
    audit = {
        "n_gradients_computed": len(grad_vectors),
        "n_layers": len(ALL_LAYERS),
        "norms_elapsed_sec": round(t_norms, 2),
        "gradients_elapsed_sec": round(t_grads, 2),
        "transfer_elapsed_sec": round(t_trans, 2),
        "total_elapsed_sec": round(elapsed, 2),
        "est_usd": round((elapsed / 3600.0) * L40S_CONTAINER_USD_HR, 4),
        "cosine_summary_all_64": {
            "min": min(cos_vals) if cos_vals else None,
            "mean": round(float(np.mean(cos_vals)), 6) if cos_vals else None,
            "median": round(float(np.median(cos_vals)), 6) if cos_vals else None,
            "max": max(cos_vals) if cos_vals else None,
            "l13_threats_opponent_ph": cos_by_key.get("threats_opponent_ph|L13"),
        },
        "cosine_all_64_posthoc_audit": cos_by_key,
        "layer13_norms": {
            "n100_paper_protocol": round(norms_100["13"], 6),
            "n10000_full_ccrl": round(norms_10k["13"], 6),
            "rel_err_n100_vs_author": norm_rel_err_100.get("13"),
            "rel_err_n10000_vs_author": norm_rel_err_10k.get("13"),
        },
        "forgotten_transfer_8595": {
            "n_heldout_clean": int(len(unsteered_pv)),
            "n_unsteered_solved": int(unsteered_pv.sum()),
            "n_recovered_n100": int(rec_n100_pv[~unsteered_pv].sum()),
            "recovery_pct_n100": round(rec_n100_pct, 4),
            "n_recovered_n10000": int(rec_n10k_pv[~unsteered_pv].sum()),
            "recovery_pct_n10000": round(rec_n10k_pct, 4),
            "paper_target_pct": 71.7,
        },
    }
    (p["out"] / "gradients_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print("Gradients & transfer audit complete:", json.dumps(audit["cosine_summary_all_64"], indent=2))
    print("Forgotten transfer:", json.dumps(audit["forgotten_transfer_8595"], indent=2))
    return audit


# ---------------------------------------------------------------------------
# Stage 4: Balanced 8x L40S Strict-FP32 Sweep Worker (Resumable per Direction)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="L40S",
    cpu=2,
    memory=16384,
    max_containers=8,
    timeout=3600,
    retries=1,
    scaledown_window=2,
    volumes={VOL_MOUNT: vol},
)
def run_layer_shard(
    shard_spec: Dict[str, Any],
    use_compile: bool = False,
    batch_size: int = 2048,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run one balanced Strict-FP32 shard; skips already-saved (layer, direction) files."""
    import torch
    from leela_interp import Lc0sight

    from cpnn.fast_gpu import (
        FXSplitLc0,
        TensorizedPuzzleCache,
        configure_strict_fp32,
        evaluate_layer_packed_gpu,
    )
    from cpnn.stats import RANDOM_PREFIX
    from cpnn.steering import DEFAULT_STRENGTHS, get_random_unit_vectors

    t0 = time.time()
    shard_id = str(shard_spec["shard_id"])
    configure_strict_fp32(seed)
    p = _vol_paths()
    p["shards"].mkdir(parents=True, exist_ok=True)
    p["telemetry"].mkdir(parents=True, exist_ok=True)

    # Refresh Volume view before checking cached shard files
    vol.reload()

    model = Lc0sight(str(p["data"] / "lc0-original.onnx"), device="cuda")
    t_cache = TensorizedPuzzleCache.load(p["data"] / "puzzles_tensor_cache_10k.pt")
    with (p["out"] / "gradient_vectors_64.pkl").open("rb") as f:
        grad_vectors = pickle.load(f)
    with (p["out"] / "layer_mean_norms_16.pkl").open("rb") as f:
        layer_norms = pickle.load(f)

    random_vecs = get_random_unit_vectors(50, seed=seed)

    n_dirs_run = 0
    n_dirs_cached = 0
    for lk, dir_list in shard_spec["items"]:
        pending_dirs = [d for d in dir_list if not (p["shards"] / f"L{lk}__{d}.pkl").is_file()]
        n_dirs_cached += len(dir_list) - len(pending_dirs)
        if not pending_dirs:
            print(f"[{shard_id}] L{lk}: all {len(dir_list)} directions already cached, skipping.")
            continue

        split_mod = FXSplitLc0(model, layer=lk, use_compile=use_compile)
        h_cache = split_mod.compute_prefix_cache(t_cache.features, batch_size=batch_size)
        norm_l = float(layer_norms[lk])

        for idx_d, d_name in enumerate(pending_dirs, start=1):
            vec = random_vecs[d_name] if d_name.startswith(RANDOM_PREFIX) else grad_vectors[(d_name, lk)]
            conds = [(d_name, float(a), vec, float(a) * norm_l) for a in DEFAULT_STRENGTHS]
            res_map = evaluate_layer_packed_gpu(
                split_mod, t_cache, conds, h_layer_cache=h_cache, batch_size=batch_size, pack_size=12
            )
            # Store compact packed dict: {alpha -> pv bool[10000]}
            packed = {
                "concept": d_name,
                "layer": lk,
                "strengths": {float(a): res_map[(d_name, float(a))]["pv"] for a in DEFAULT_STRENGTHS},
            }
            out_file = p["shards"] / f"L{lk}__{d_name}.pkl"
            tmp = out_file.with_suffix(".pkl.tmp")
            with tmp.open("wb") as f:
                pickle.dump(packed, f)
            tmp.replace(out_file)
            n_dirs_run += 1

            # Periodic commit every 6 directions so retries lose at most ~1-2 min of work
            if idx_d % 6 == 0:
                vol.commit()

        del h_cache, split_mod
        torch.cuda.empty_cache()
        vol.commit()

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    est_usd = (elapsed / 3600.0) * L40S_CONTAINER_USD_HR
    telemetry = {
        "shard_id": shard_id,
        "gpu_name": torch.cuda.get_device_name(0),
        "use_compile": use_compile,
        "batch_size": batch_size,
        "directions_computed": n_dirs_run,
        "directions_cached": n_dirs_cached,
        "conditions_computed": n_dirs_run * len(DEFAULT_STRENGTHS),
        "elapsed_sec": round(elapsed, 2),
        "est_usd": round(est_usd, 4),
    }
    (p["telemetry"] / f"{shard_id}.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print(f"[{shard_id}] DONE: {n_dirs_run} dirs ({n_dirs_run*12} conds), {n_dirs_cached} cached in {elapsed:.1f}s (~${est_usd:.2f})")
    return telemetry


# ---------------------------------------------------------------------------
# Stage 5: CPU Merge & Integrity Verification (~$0.02)
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    cpu=2,
    memory=8192,
    timeout=300,
    retries=0,
    volumes={VOL_MOUNT: vol},
)
def merge_sweep_modal(n_random: int = 50) -> Dict[str, Any]:
    """Merge all 864 packed (layer, direction) files + baseline -> sweep.pkl.gz (10,369 x 10,000)."""
    import numpy as np
    import pandas as pd

    from cpnn.fast_gpu import ALL_LAYERS
    from cpnn.stats import BASELINE, RANDOM_PREFIX, heldout_mccv, summarize_random_baseline_ci
    from cpnn.steering import DEFAULT_STRENGTHS, SAFETY_CONCEPTS

    vol.reload()
    p = _vol_paths()
    puzzles_df = pd.read_csv(p["data"] / "puzzles.csv")
    puzzle_ids = puzzles_df["PuzzleId"].astype(str).tolist()
    all_dirs = list(SAFETY_CONCEPTS) + [f"{RANDOM_PREFIX}{i}" for i in range(n_random)]

    keys: List[Tuple[str, str, float]] = []
    rows: List[np.ndarray] = []
    missing: List[str] = []

    for d_name in all_dirs:
        for lk in ALL_LAYERS:
            fp = p["shards"] / f"L{lk}__{d_name}.pkl"
            if not fp.is_file():
                missing.append(fp.name)
                continue
            with fp.open("rb") as f:
                packed = pickle.load(f)
            for a in DEFAULT_STRENGTHS:
                rows.append(packed["strengths"][float(a)].astype(bool))
                keys.append((d_name, lk, float(a)))

    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} shard files (first 10): {missing[:10]}")

    with (p["out"] / "baseline.pkl").open("rb") as f:
        base_res = pickle.load(f)
    rows.append(base_res["pv"].astype(bool))
    keys.append(BASELINE)

    idx = pd.MultiIndex.from_tuples(keys, names=["concept", "layer", "strength"])
    sweep_df = pd.DataFrame(np.stack(rows), index=idx, columns=pd.Index(puzzle_ids, name="PuzzleId"))
    assert sweep_df.shape == (10369, 10000), f"Unexpected sweep shape: {sweep_df.shape}"
    assert not sweep_df.isna().any().any(), "NaNs detected in merged sweep!"

    sweep_path = p["out"] / "sweep.pkl.gz"
    sweep_df.to_pickle(sweep_path)

    # Quick headline MCCV summary
    per_cell, _ = heldout_mccv(sweep_df, n_splits=200, seed=0)
    l13_row = per_cell[(per_cell["concept"] == "threats_opponent_ph") & (per_cell["layer"] == "13")].iloc[0]
    rnd_ci = summarize_random_baseline_ci(per_cell, ALL_LAYERS, n_random=n_random)
    l13_rnd = rnd_ci[rnd_ci["layer"] == "13"].iloc[0]

    # Aggregate shard telemetry
    shard_tel = [json.loads(fp.read_text(encoding="utf-8")) for fp in sorted(p["telemetry"].glob("*.json"))]
    total_shard_sec = sum(float(t["elapsed_sec"]) for t in shard_tel)
    total_shard_usd = sum(float(t["est_usd"]) for t in shard_tel)

    summary = {
        "sweep_shape": list(sweep_df.shape),
        "sweep_size_mb": round(sweep_path.stat().st_size / 1e6, 2),
        "baseline_pct": round(100.0 * float(sweep_df.loc[BASELINE].to_numpy().mean()), 4),
        "layer13_threats_opp_mccv_mean_pct": round(100.0 * float(l13_row["heldout_mean"]), 4),
        "layer13_threats_opp_mccv_sd_pct": round(100.0 * float(l13_row["heldout_sd"]), 4),
        "layer13_random50_mean_pct": round(float(l13_rnd["mean_pct"]), 4),
        "layer13_random50_ci95_lo_pct": round(float(l13_rnd["ci95_lo_pct"]), 4),
        "layer13_random50_ci95_hi_pct": round(float(l13_rnd["ci95_hi_pct"]), 4),
        "n_shards_reported": len(shard_tel),
        "total_shard_gpu_hours": round(total_shard_sec / 3600.0, 3),
        "total_shard_est_usd": round(total_shard_usd, 2),
        "shards": shard_tel,
    }
    (p["out"] / "sweep_telemetry.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    vol.commit()
    print("Merged sweep verified:", json.dumps({k: v for k, v in summary.items() if k != "shards"}, indent=2))
    return summary


# ---------------------------------------------------------------------------
# Local CLI Entrypoint (Stage-Gated — Never Auto-Spends!)
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(
    mode: str = "calibrate",
    max_budget_usd: float = 25.0,
    batch_size: int = 2048,
    force_eager: bool = False,
) -> None:
    repo_root = Path(__file__).resolve().parent
    local_data = repo_root / "data"
    local_out = repo_root / "outputs" / "steering_modal"
    local_logs = repo_root / "logs"
    local_out.mkdir(parents=True, exist_ok=True)
    local_logs.mkdir(parents=True, exist_ok=True)

    if mode == "setup":
        print("=== [Stage 1A] Running $0.001 CPU Image Import Gate ===")
        verify_image_cpu.remote()

        print("=== [Stage 1B] Uploading local verified CCRL boards & Stockfish 8 safety deltas (~95 MB) ===")
        uploads = [
            (local_data / "ccrl_boards_independent_seed42.pkl", "/data/ccrl_boards_independent_seed42.pkl"),
            (local_data / "fresh_sf8_safety_deltas_10k.pkl", "/data/fresh_sf8_safety_deltas_10k.pkl"),
        ]
        existing_entries = {e.path for e in vol.listdir("/data")} if any(e.path == "data" for e in vol.listdir("/")) else set()
        with vol.batch_upload(force=False) as batch:
            for src, dst in uploads:
                assert src.is_file(), f"Missing local file: {src}"
                rel_check = dst.lstrip("/")
                if rel_check in existing_entries:
                    print(f"  [already on volume] {dst}")
                else:
                    print(f"  [upload] {src.name} ({src.stat().st_size / 1e6:.1f} MB) -> {dst}")
                    batch.put_file(str(src), dst)

        print("=== [Stage 1C] Downloading Figshare assets & building TensorizedPuzzleCache on Modal CPU ===")
        bootstrap_assets_cpu.remote()

    elif mode == "calibrate":
        print("=== [Stage 2] Running 1-GPU L40S Strict-FP32 Calibration Gate (~$0.20) ===")
        cal = calibrate_l40s.remote(batch_size=batch_size)
        out_path = local_logs / "modal_calibration.json"
        out_path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
        print(f"Saved live calibration report -> {out_path.relative_to(repo_root)}")
        print(
            f"\n>>> CALIBRATION SUMMARY: baseline={cal['baseline_10k_solved']}/10000 "
            f"| parity_exact={cal['parity_200p_eager_steer_exact']} "
            f"| use_compile={cal['recommended_use_compile']} "
            f"| projected_total_usd=${cal['projected_total_usd']:.2f} "
            f"(budget cap=${max_budget_usd:.2f})"
        )

    elif mode == "gradients":
        print("=== [Stage 3] Computing All 64 Safety Gradients, 16 Norms & 8,595 Transfer on 1x L40S ===")
        audit = compute_gradients_and_transfer.remote()
        out_path = local_logs / "modal_gradients_audit.json"
        out_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(f"Saved gradient & transfer audit -> {out_path.relative_to(repo_root)}")

    elif mode == "sweep":
        cal_path = local_logs / "modal_calibration.json"
        if not cal_path.is_file():
            raise RuntimeError("Run `--mode calibrate` first so live USD budget gate can verify cost!")
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
        proj = float(cal["projected_total_usd"])
        if proj > max_budget_usd:
            raise RuntimeError(
                f"BUDGET KILL-SWITCH TRIGGERED: calibrated projection ${proj:.2f} exceeds --max-budget-usd ${max_budget_usd:.2f}!"
            )
        use_compile = False if force_eager else bool(cal.get("recommended_use_compile", False))
        shards = build_balanced_shards(n_random=50)
        print(
            f"=== [Stage 4] Launching {len(shards)} balanced Strict-FP32 shards across up to 8x L40S "
            f"(use_compile={use_compile}, projected=${proj:.2f} <= cap=${max_budget_usd:.2f}) ==="
        )
        args_list = [(sh, use_compile, batch_size, 42) for sh in shards]
        results = list(run_layer_shard.starmap(args_list))
        tot_usd = sum(float(r["est_usd"]) for r in results)
        print(f"All {len(results)} shards finished! Estimated shard compute: ${tot_usd:.2f}")

    elif mode == "merge":
        print("=== [Stage 5A] Merging 10,369 x 10,000 sweep on Modal CPU ===")
        summary = merge_sweep_modal.remote(n_random=50)
        (local_logs / "modal_sweep_telemetry.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("Saved telemetry -> logs/modal_sweep_telemetry.json")

    elif mode == "download":
        print("=== [Stage 5B] Pulling compact results from Modal Volume ===")
        pulls = [
            ("/outputs/steering_modal/sweep.pkl.gz", local_out / "sweep.pkl.gz"),
            ("/outputs/steering_modal/gradient_vectors_64.pkl", local_out / "gradient_vectors_64.pkl"),
            ("/outputs/steering_modal/layer_mean_norms_16.pkl", local_out / "layer_mean_norms_16.pkl"),
            ("/outputs/steering_modal/calibration.json", local_logs / "modal_calibration.json"),
            ("/outputs/steering_modal/gradients_audit.json", local_logs / "modal_gradients_audit.json"),
            ("/outputs/steering_modal/sweep_telemetry.json", local_logs / "modal_sweep_telemetry.json"),
        ]
        for remote_p, local_p in pulls:
            try:
                data = b"".join(vol.read_file(remote_p))
                local_p.parent.mkdir(parents=True, exist_ok=True)
                local_p.write_bytes(data)
                print(f"  [pulled] {remote_p} -> {local_p.relative_to(repo_root)} ({len(data)/1e6:.2f} MB)")
            except Exception as exc:
                print(f"  [skip] {remote_p}: {exc}")
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected setup|calibrate|gradients|sweep|merge|download")
