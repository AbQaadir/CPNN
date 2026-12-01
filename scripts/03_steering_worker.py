#!/usr/bin/env python3
"""Sharded steering sweep worker (works identically locally AND ready for later cloud fan-out).

Supports:
  --concepts safety | <comma-list> | none
  --random-vectors N  (seeded isotropic Gaussian unit vectors random_v0..N-1)
  --layers all | <comma-list incl. 'input'>
  --strengths <comma-list>
  --worker-id W --num-workers K  (modulo split over directions)
  --max-puzzles M  (for fast local smoke sweeps)
  --merge-only     (combines cached conditions + baseline into sweep.pkl.gz)
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import List

import filelock
import pandas as pd
import torch
from leela_interp import Lc0sight

from cpnn.assets import REPO_ROOT
from cpnn.board_cache import PuzzleBoardCache
from cpnn.stats import RANDOM_PREFIX
from cpnn.steering import (
    DEFAULT_STRENGTHS,
    INPUT_TAG,
    SAFETY_CONCEPTS,
    combine_sweep_dir,
    compute_concept_gradient_full,
    compute_layer_mean_norms,
    ensure_determinism,
    evaluate_steered_cached,
    get_random_unit_vectors,
    select_device,
)

DATA_DIR = REPO_ROOT / "data"


def parse_layers(spec: str) -> List[str]:
    if spec == "all":
        return [INPUT_TAG] + [str(i) for i in range(15)]
    return [p.strip() for p in spec.split(",") if p.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="Resumable sharded steering & random-control sweep worker")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "steering_smoke")
    p.add_argument("--concepts", type=str, default="safety")
    p.add_argument("--random-vectors", type=int, default=2)
    p.add_argument("--layers", type=str, default="input,5,11,13,14")
    p.add_argument("--strengths", type=str, default=",".join(str(s) for s in DEFAULT_STRENGTHS))
    p.add_argument("--max-puzzles", type=int, default=None, help="Limit puzzles for local smoke sweeps")
    p.add_argument("--max-grad-positions", type=int, default=None, help="Limit CCRL positions for smoke gradients")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--merge-only", action="store_true")
    args = p.parse_args()

    ensure_determinism(args.seed)
    out_dir: Path = args.output_dir
    cond_dir = out_dir / "conditions"
    cond_dir.mkdir(parents=True, exist_ok=True)

    puzzles_df = pd.read_csv(DATA_DIR / "puzzles.csv")
    if args.max_puzzles is not None:
        puzzles_df = puzzles_df.iloc[: args.max_puzzles].reset_index(drop=True)

    baseline_path = out_dir / "baseline.pkl"
    if args.merge_only:
        sweep_df = combine_sweep_dir(cond_dir, baseline_path, puzzles_df["PuzzleId"].astype(str).tolist())
        sweep_path = out_dir / "sweep.pkl.gz"
        sweep_df.to_pickle(sweep_path)
        print(f"Merged {len(sweep_df)} rows x {sweep_df.shape[1]} puzzles -> {sweep_path}")
        return

    if args.concepts == "safety":
        concepts = list(SAFETY_CONCEPTS)
    elif args.concepts == "none":
        concepts = []
    else:
        concepts = [c.strip() for c in args.concepts.split(",") if c.strip()]

    random_vecs = get_random_unit_vectors(args.random_vectors, seed=args.seed) if args.random_vectors > 0 else {}
    all_directions = concepts + list(random_vecs.keys())
    my_directions = [d for i, d in enumerate(all_directions) if i % args.num_workers == args.worker_id]
    layers = parse_layers(args.layers)
    strengths = [float(s) for s in args.strengths.split(",")]

    device = select_device(args.device)
    print(f"[Worker {args.worker_id}/{args.num_workers}] device={device} | dirs={my_directions} | layers={layers} | n_strengths={len(strengths)} | n_puzzles={len(puzzles_df)}")

    model = Lc0sight(str(DATA_DIR / "lc0-original.onnx"), device=device)
    cache = PuzzleBoardCache.from_dataframe(puzzles_df, model)

    # Ensure baseline exists
    lock_base = filelock.FileLock(str(out_dir / "baseline.lock"), timeout=600)
    with lock_base:
        if not baseline_path.exists():
            base_res = evaluate_steered_cached(model, cache, None, None, 0.0, batch_size=args.batch_size)
            with baseline_path.open("wb") as f:
                pickle.dump(base_res, f)

    # Ensure gradients & norms exist for this worker's directions
    grad_path = out_dir / "gradient_vectors.pkl"
    norm_path = out_dir / "layer_mean_norms.pkl"
    grad_lock = filelock.FileLock(str(out_dir / "gradients.lock"), timeout=600)

    with grad_lock:
        grad_cache = pickle.load(grad_path.open("rb")) if grad_path.exists() else {}
        layer_norms = pickle.load(norm_path.open("rb")) if norm_path.exists() else {}

    need_ccrl = any(
        (not d.startswith(RANDOM_PREFIX) and (d, l) not in grad_cache)
        for d in my_directions
        for l in layers
    ) or any(l not in layer_norms for l in layers)

    ccrl_boards = None
    concept_deltas_raw = None
    if need_ccrl:
        with (DATA_DIR / "ccrl_boards_independent_seed42.pkl").open("rb") as f:
            ccrl_boards = pickle.load(f)
        deltas_path = DATA_DIR / "fresh_sf8_safety_deltas_10k.pkl"
        if not deltas_path.exists():
            deltas_path = DATA_DIR / "fresh_sf8_safety_deltas_smoke.pkl"
        with deltas_path.open("rb") as f:
            concept_deltas_raw = pickle.load(f)
        if args.max_grad_positions is not None:
            ccrl_boards = ccrl_boards[: args.max_grad_positions]
            concept_deltas_raw = concept_deltas_raw[: args.max_grad_positions]

    missing_norm_layers = [l for l in layers if l not in layer_norms]
    if missing_norm_layers:
        assert ccrl_boards is not None
        new_norms = compute_layer_mean_norms(model, ccrl_boards, missing_norm_layers, n_sample=min(100, len(ccrl_boards)))
        with grad_lock:
            cur_norms = pickle.load(norm_path.open("rb")) if norm_path.exists() else {}
            cur_norms.update(new_norms)
            with norm_path.open("wb") as f:
                pickle.dump(cur_norms, f)
            layer_norms = cur_norms

    for d in my_directions:
        for l in layers:
            key = (d, l)
            if key in grad_cache:
                continue
            if d.startswith(RANDOM_PREFIX):
                vec = random_vecs[d].clone()
            else:
                assert ccrl_boards is not None and concept_deltas_raw is not None
                vec = compute_concept_gradient_full(model, ccrl_boards, concept_deltas_raw, d, l, show_progress=False)
            with grad_lock:
                cur = pickle.load(grad_path.open("rb")) if grad_path.exists() else {}
                cur[key] = vec
                with grad_path.open("wb") as f:
                    pickle.dump(cur, f)
                grad_cache = cur

    # Run assigned sweep conditions
    t0 = time.time()
    n_run = 0
    n_cached = 0
    for d in my_directions:
        for l in layers:
            vec = grad_cache[(d, l)]
            norm_l = float(layer_norms[l])
            for alpha in strengths:
                cond_path = cond_dir / f"{d}_L{l}_s{alpha}.pkl"
                if cond_path.exists():
                    n_cached += 1
                    continue
                res = evaluate_steered_cached(
                    model, cache, vec, l, alpha * norm_l, batch_size=args.batch_size
                )
                tmp = cond_path.with_suffix(".pkl.tmp")
                with tmp.open("wb") as f:
                    pickle.dump(res, f)
                tmp.replace(cond_path)
                n_run += 1

    elapsed = time.time() - t0
    telemetry = {
        "worker_id": args.worker_id,
        "num_workers": args.num_workers,
        "device": str(device),
        "n_puzzles": len(puzzles_df),
        "directions": my_directions,
        "layers": layers,
        "n_strengths": len(strengths),
        "conditions_computed": n_run,
        "conditions_cached": n_cached,
        "elapsed_sec": round(elapsed, 2),
        "sec_per_condition": round(elapsed / max(n_run, 1), 3),
    }
    (out_dir / f"worker_{args.worker_id}_telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    print(f"[Worker {args.worker_id}] Done: {n_run} computed, {n_cached} cached in {elapsed:.1f}s ({telemetry['sec_per_condition']} s/cond)")


if __name__ == "__main__":
    main()
