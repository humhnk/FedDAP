# plot_fig_sphere_ablation1_fixed_alpha_legacy.py -- sphere_scatter
# Ablation 1 (fixed alpha grid) figure, LEGACY style (Times New Roman serif
# + STIX mathtext).
#
# Core finding: the adaptive sphere_scatter coefficient (main_sphere)
# outperforms EVERY fixed-alpha value in the grid {0.1,0.3,0.5,0.7,0.9}, at
# EVERY heterogeneity level (Dirichlet delta) -- i.e. it beats the oracle
# grid-search sweep everywhere, not just on average.
#
# Design: x-axis is the ACTUAL numeric alpha value (continuous), not a
# categorical index. Each delta's "adaptive (ours)" star is placed at its
# own real mean alpha_k (computed from main_sphere data), so different
# deltas' stars land at different x-positions reflecting their own
# personalization coefficient -- NOT all pinned to one extended x position.
# The star is connected by TWO dotted segments to its two nearest grid
# neighbors in the fixed-alpha grid {0.1,0.3,0.5,0.7,0.9} -- e.g. if the
# star's x is 0.55, it is connected to both the 0.5 and 0.7 grid points (not
# just to the grid's rightmost endpoint). If the star's x falls outside the
# grid range, it connects only to the single nearest endpoint.
# Each delta gets a distinct, easily distinguishable color (not a
# light-to-dark gradient of the same hue). Legend is placed at lower right.

#
# No top suptitle (removed per user request, applies to all 6 figures).
#
# Data source: aggregated_results/all_per_client_log_merged_no_ablationR.xlsx,
# round==150, ablation_arm in {fixed_alpha_0.1..0.9, main_sphere}. Missing
# points are skipped, never interpolated or fabricated.
#
# Usage:
#   python plot_fig_sphere_ablation1_fixed_alpha_legacy.py \
#       --xlsx ./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx \
#       --out_dir ./figures

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "Liberation Serif",
                              "DejaVu Serif"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 14
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 16
plt.rcParams["xtick.labelsize"] = 14
plt.rcParams["ytick.labelsize"] = 14.5
plt.rcParams["legend.fontsize"] = 12.5
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["legend.frameon"] = True
plt.rcParams["legend.framealpha"] = 0.9

# Distinct, easily distinguishable colors per delta (not shades of one hue).
DELTA_COLORS = ["#B64342", "#0F4D92", "#42949E", "#9A4D8E", "#5A8F3C"]


def load_data(xlsx_path, rnd=200):
    df = pd.read_excel(xlsx_path)
    return df[df["round"] == rnd].copy()


def main():
    parser = argparse.ArgumentParser(
        description="sphere_scatter Ablation 1 fixed-alpha sweep figure (legacy serif+STIX style)")
    parser.add_argument("--xlsx", type=str,
                        default="./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx")
    parser.add_argument("--out_dir", type=str, default="./figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    last = load_data(args.xlsx)

    fixed_arms = ["fixed_alpha_0.1", "fixed_alpha_0.3", "fixed_alpha_0.5",
                 "fixed_alpha_0.7", "fixed_alpha_0.9"]
    fixed_alphas = [0.1, 0.3, 0.5, 0.7, 0.9]
    sub = last[last["ablation_arm"].isin(fixed_arms)].copy()
    sub["fixed_alpha"] = sub["ablation_arm"].str.replace(
        "fixed_alpha_", "", regex=False).astype(float)

    # main_sphere now has 3 seeds (0, 1, 42) while the fixed_alpha_* grid
    # arms remain single-seed (seed=42 only). To keep the adaptive-method
    # comparison point meaningful and consistent with the grid's seed, use
    # ONLY seed=42 from main_sphere here (not an average across seeds mixed
    # with a single-seed grid, which would compare non-matching conditions).
    main = last[(last["ablation_arm"] == "main_sphere") & (last["seed"] == 42)]
    deltas = sorted(sub["delta"].unique())


    fig, ax = plt.subplots(figsize=(8.6, 6.2))

    for i, d in enumerate(deltas):
        color = DELTA_COLORS[i % len(DELTA_COLORS)]
        y_grid = [sub[(sub.delta == d) & (sub.fixed_alpha == a)]["acc_local_k"].mean()
                 for a in fixed_alphas]
        main_d = main[main.delta == d]
        x_adapt = main_d["alpha_k"].mean()   # real mean alpha_k for this delta
        y_adapt = main_d["acc_local_k"].mean()

        ax.plot(fixed_alphas, y_grid, marker="o", color=color, lw=2.4, ms=8,
               ls="-", label=f"$\\delta$={d:g}", zorder=3)

        # Dotted connectors from the star to its nearest grid neighbor(s).
        # If x_adapt falls strictly inside the grid range, connect to BOTH
        # the left and right neighboring grid points (e.g. x_adapt=0.55
        # connects to both 0.5 and 0.7). If x_adapt falls outside the grid
        # range, connect only to the single nearest endpoint.
        if x_adapt <= fixed_alphas[0]:
            neighbor_idxs = [0]
        elif x_adapt >= fixed_alphas[-1]:
            neighbor_idxs = [len(fixed_alphas) - 1]
        else:
            right_idx = next(j for j, a in enumerate(fixed_alphas) if a > x_adapt)
            neighbor_idxs = [right_idx - 1, right_idx]

        for j in neighbor_idxs:
            ax.plot([fixed_alphas[j], x_adapt], [y_grid[j], y_adapt],
                   color=color, lw=1.6, ls=":", zorder=2)

        ax.plot([x_adapt], [y_adapt], marker="*", color=color, ms=18,
               markeredgecolor="black", markeredgewidth=0.8, zorder=4)


    ax.set_xlabel("Personalization coefficient $\\alpha$ "
                 "(fixed grid, or adaptive mean $\\alpha_k$; $\\star$=ours)",
                 fontsize=15.5, fontweight="bold")
    ax.set_ylabel("Mean local accuracy (\\%)", fontsize=16, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)

    leg = ax.legend(loc="lower right", framealpha=0.9, edgecolor="0.7",
                    fontsize=12, ncol=1)
    for text in leg.get_texts():
        text.set_fontweight("bold")

    fig.tight_layout()

    out_base = os.path.join(args.out_dir, "fig_sphere_ablation1_fixed_alpha_legacy_style")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[legacy style] Saved: {out_base}.svg / .png")


if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
