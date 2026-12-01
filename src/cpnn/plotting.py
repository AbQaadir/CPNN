"""Pure-matplotlib Figure 6 & Layer 13 MCCV publication-quality renderer.

Requires ZERO system LaTeX installation while matching the exact visual style,
colors, phase boundaries (Input..5, 5..11, 11..Final), and error bands of
Figure 6 in arXiv:2508.21380v5.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cpnn.stats import BASELINE, heldout_mccv, summarize_random_baseline_ci
from cpnn.steering import INPUT_TAG

CONCEPT_ORDER = [
    "king_safety_opponent_ph",
    "threats_mine_ph",
    "king_safety_mine_ph",
    "threats_opponent_ph",
]
CONCEPT_LABELS = {
    "king_safety_opponent_ph": "King safety (opp.)",
    "threats_mine_ph": "Threats (mine)",
    "king_safety_mine_ph": "King safety (mine)",
    "threats_opponent_ph": "Threats (opp.)",
}
CONCEPT_COLORS = {
    "king_safety_opponent_ph": "#E69F00",
    "threats_mine_ph": "#CC79A7",
    "king_safety_mine_ph": "#0984E3",
    "threats_opponent_ph": "#00B894",
}
BASELINE_COLOR = "#D63031"
RANDOM_COLOR = "#495057"

ALL_LAYER_KEYS = [INPUT_TAG] + [str(i) for i in range(15)]
X_LABELS = ["Input"] + [str(i) for i in range(14)] + ["Final"]
SELECTED_TICKS = [0, 3, 6, 9, 12, 15]  # Input, 2, 5, 8, 11, Final
SELECTED_LABELS = ["Input", "2", "5", "8", "11", "Final"]


def _shade_phases(ax: plt.Axes) -> None:
    """Shade the three computational phases (Input..5, 5..11, 11..Final)."""
    ax.axvspan(0, 6, color="#E9ECEF", alpha=0.55, zorder=0)
    ax.axvspan(6, 12, color="#F8F9FA", alpha=0.55, zorder=0)
    ax.axvspan(12, 15, color="#E9ECEF", alpha=0.55, zorder=0)
    for boundary in (6, 12):
        ax.axvline(boundary, color="#ADB5BD", linestyle="--", linewidth=0.9, zorder=1)


def compute_concept_preference_curves(concept_deltas_pkl: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Compute mean and 95% CI (centipawns) per layer for the 4 safety concepts from concept_deltas.pkl."""
    with concept_deltas_pkl.open("rb") as f:
        data = pickle.load(f)
    results = data["results"]
    layer_keys = sorted(results[0]["layer_evaluations"].keys())
    n_pos = len(results)
    n_layers = len(layer_keys)

    curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for c in CONCEPT_ORDER:
        mat = np.zeros((n_pos, n_layers), dtype=np.float64)
        for i, pos in enumerate(results):
            le = pos["layer_evaluations"]
            for j, lk in enumerate(layer_keys):
                mat[i, j] = float(le[lk].get(c, 0.0))
        # Convert Stockfish pawns -> centipawns (x100, matching Figure 6 y-axis)
        mat *= 100.0
        means = mat.mean(axis=0)
        # 95% CI (large N=10,000 -> t_{0.975} ~= 1.9602)
        se = mat.std(axis=0, ddof=1) / np.sqrt(n_pos)
        ci = 1.9602 * se
        curves[c] = (means, ci)
    return curves


def plot_figure6(
    concept_deltas_pkl: Path,
    sweep: pd.DataFrame,
    out_png: Path,
    out_pdf: Optional[Path] = None,
    title_suffix: str = "",
) -> Dict[str, object]:
    """Render publication Figure 6 in exact 3-column layout matching arXiv:2508.21380v5:
      Left box:  Shared `Concept` legend
      Center:    Concept preferences (`Δc_ℓ` in centipawns, 95% CI)
      Right:     Steering effects (held-out solve rate %, 200 splits ± 1 SD + 50 random 95% CI)
    """
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    pref_curves = compute_concept_preference_curves(concept_deltas_pkl)
    per_cell, _ = heldout_mccv(sweep, n_splits=200, seed=0)
    held = per_cell.set_index(["concept", "layer"])
    baseline_pct = 100.0 * float(sweep.loc[BASELINE].to_numpy().mean())
    rnd_df = summarize_random_baseline_ci(per_cell, ALL_LAYER_KEYS, n_random=50)

    fig = plt.figure(figsize=(12.8, 3.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.46, 1.0, 1.02], wspace=0.35)
    ax_leg = fig.add_subplot(gs[0, 0])
    ax_l = fig.add_subplot(gs[0, 1])
    ax_r = fig.add_subplot(gs[0, 2])
    x = np.arange(16)

    # --- Left Column: Shared Concept Legend Box (matching Figure 6) ---
    ax_leg.axis("off")
    concept_handles = [
        plt.Line2D([0], [0], color=CONCEPT_COLORS[c], linewidth=1.8, label=CONCEPT_LABELS[c])
        for c in CONCEPT_ORDER
    ]
    leg = ax_leg.legend(
        handles=concept_handles,
        title="Concept",
        loc="center",
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        facecolor="#F8F9FA",
        fontsize=9.0,
        title_fontsize=9.5,
        handlelength=1.6,
        borderpad=0.8,
        labelspacing=0.55,
    )
    leg.get_title().set_fontweight("bold")

    # --- Center Panel: Concept preferences ---
    _shade_phases(ax_l)
    ax_l.axhline(0.0, color="#6C757D", linestyle="--", linewidth=0.85, zorder=1)
    for c in CONCEPT_ORDER:
        means, ci = pref_curves[c]
        ax_l.plot(x, means, color=CONCEPT_COLORS[c], linewidth=1.7, zorder=3)
        ax_l.fill_between(x, means - ci, means + ci, color=CONCEPT_COLORS[c], alpha=0.22, zorder=2)

    ax_l.set_title("Concept preferences", fontsize=11, fontweight="bold")
    ax_l.set_xlabel("Layer")
    ax_l.set_ylabel(r"$\Delta c_\ell$ (centipawn)")
    ax_l.set_xlim(0, 15)
    ax_l.set_xticks(SELECTED_TICKS)
    ax_l.set_xticklabels(SELECTED_LABELS)
    ax_l.set_yticks([-20, -10, 0, 10])
    ax_l.grid(axis="y", linestyle=":", alpha=0.5)

    # --- Right Panel: Steering effects ---
    _shade_phases(ax_r)
    right_handles = []
    h_base = ax_r.axhline(
        baseline_pct,
        color=BASELINE_COLOR,
        linestyle="--",
        linewidth=1.25,
        label="Unsteered model",
        zorder=2,
    )
    right_handles.append(h_base)

    # Random baseline band if present
    if not rnd_df.empty:
        rx = [ALL_LAYER_KEYS.index(lk) for lk in rnd_df["layer"]]
        (h_rnd,) = ax_r.plot(
            rx,
            rnd_df["mean_pct"],
            color=RANDOM_COLOR,
            linewidth=1.25,
            label="Random direction",
            zorder=3,
        )
        ax_r.fill_between(
            rx,
            rnd_df["ci95_lo_pct"],
            rnd_df["ci95_hi_pct"],
            color=RANDOM_COLOR,
            alpha=0.24,
            zorder=2,
        )
        right_handles.append(h_rnd)

    plotted_concepts = []
    for c in CONCEPT_ORDER:
        xs, ys, sds = [], [], []
        for idx_l, lk in enumerate(ALL_LAYER_KEYS):
            if (c, lk) in held.index:
                xs.append(idx_l)
                ys.append(100.0 * float(held.loc[(c, lk), "heldout_mean"]))
                sds.append(100.0 * float(held.loc[(c, lk), "heldout_sd"]))
        if not xs:
            continue
        plotted_concepts.append(c)
        xs_a, ys_a, sds_a = np.array(xs), np.array(ys), np.array(sds)
        if len(xs_a) > 1:
            ax_r.plot(xs_a, ys_a, color=CONCEPT_COLORS[c], linewidth=1.7, zorder=4)
            ax_r.fill_between(xs_a, ys_a - sds_a, ys_a + sds_a, color=CONCEPT_COLORS[c], alpha=0.22, zorder=3)
        else:
            h_pt = ax_r.errorbar(
                xs_a,
                ys_a,
                yerr=sds_a,
                fmt="o",
                markersize=6.5,
                capsize=4,
                color=CONCEPT_COLORS[c],
                label=f"{CONCEPT_LABELS[c]} (L{ALL_LAYER_KEYS[xs_a[0]]}: {ys_a[0]:.2f}±{sds_a[0]:.2f}%)",
                zorder=5,
            )
            right_handles.append(h_pt)

    ax_r.set_title(f"Steering effects{title_suffix}", fontsize=11, fontweight="bold")
    ax_r.set_xlabel("Layer")
    ax_r.set_ylabel("Solve rate (%)")
    ax_r.set_xlim(0, 15)
    ax_r.set_xticks(SELECTED_TICKS)
    ax_r.set_xticklabels(SELECTED_LABELS)
    ax_r.set_ylim(87.5, 94.5)
    ax_r.set_yticks([88, 90, 92, 94])
    ax_r.grid(axis="y", linestyle=":", alpha=0.5)
    ax_r.legend(
        handles=right_handles,
        loc="upper left",
        frameon=True,
        framealpha=0.92,
        edgecolor="#CCCCCC",
        fontsize=8.5,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight")
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return {
        "out_png": str(out_png),
        "baseline_pct": round(baseline_pct, 4),
        "plotted_concepts": plotted_concepts,
        "has_random_band": not rnd_df.empty,
    }


def plot_layer13_diagnostic(
    strength_rates: Dict[float, float],
    mccv_splits_pct: np.ndarray,
    baseline_pct: float,
    transfer_recovery_pct: float,
    out_png: Path,
    transfer_recovery_n10k_pct: Optional[float] = None,
) -> None:
    """Plot Layer 13 alpha-response curve + 200-split MCCV histogram + transfer bar."""
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel 1: Alpha response curve at Layer 13
    ax = axes[0]
    alphas = sorted(strength_rates.keys())
    rates = [100.0 * strength_rates[a] for a in alphas]
    ax.axhline(baseline_pct, color=BASELINE_COLOR, linestyle="--", linewidth=1.2, label=f"Unsteered ({baseline_pct:.2f}%)")
    ax.plot(alphas, rates, "o-", color=CONCEPT_COLORS["threats_opponent_ph"], linewidth=1.8, markersize=5)
    best_a = max(strength_rates, key=lambda k: strength_rates[k])
    ax.scatter([best_a], [100.0 * strength_rates[best_a]], color="#E69F00", s=85, zorder=5, label=f"Peak α={best_a} ({100.0*strength_rates[best_a]:.2f}%)")
    ax.set_title("Layer 13 Threats (opp.) vs. α", fontweight="bold")
    ax.set_xlabel("Steering strength α")
    ax.set_ylabel("General 10k solve rate (%)")
    ax.grid(linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)

    # Panel 2: 200-split MCCV held-out distribution
    ax = axes[1]
    mean_v = float(np.mean(mccv_splits_pct))
    sd_v = float(np.std(mccv_splits_pct, ddof=1))
    ax.hist(mccv_splits_pct, bins=18, color=CONCEPT_COLORS["threats_opponent_ph"], alpha=0.72, edgecolor="white")
    ax.axvline(mean_v, color="#1D3557", linewidth=1.8, label=f"Reproduced: {mean_v:.2f}±{sd_v:.2f}%")
    ax.axvline(92.43, color="#E69F00", linestyle="--", linewidth=1.5, label="Paper target: 92.43±0.25%")
    ax.set_title("200 Random 50/50 Splits (seed=0)", fontweight="bold")
    ax.set_xlabel("Held-out solve rate (%)")
    ax.set_ylabel("Count (out of 200 splits)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.0)

    # Panel 3: Held-out Forgotten Transfer (n=8,595)
    ax = axes[2]
    if transfer_recovery_n10k_pct is not None:
        labels = ["Unsteered\n(8,595)", "Steered\n(n=100)", "Steered\n(n=10k)", "Paper\nTarget"]
        vals = [0.0, transfer_recovery_pct, transfer_recovery_n10k_pct, 71.7]
        colors = [BASELINE_COLOR, CONCEPT_COLORS["threats_opponent_ph"], "#0984E3", "#E69F00"]
    else:
        labels = ["Unsteered\n(8,595)", "Steered α=-0.5\n(Reproduced)", "Paper\nTarget"]
        vals = [0.0, transfer_recovery_pct, 71.7]
        colors = [BASELINE_COLOR, CONCEPT_COLORS["threats_opponent_ph"], "#E69F00"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.0)
    ax.set_title("Forgotten Transfer (8,595 clean)", fontweight="bold")
    ax.set_ylabel("Recovered puzzles (%)")
    ax.set_ylim(0, 86)
    ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
