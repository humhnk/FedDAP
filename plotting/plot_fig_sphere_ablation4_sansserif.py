# plot_fig_sphere_ablation4_sansserif.py -- sphere_scatter Ablation 4
# individual-shift figure, SANS-SERIF nature-figure skill style variant.
#
# Same data, same panels, same layout as plot_fig_sphere_ablation4_legacy.py
# -- only font family / legend framing differ, for a clean visual comparison.
#
# Usage:
#   python plot_fig_sphere_ablation4_sansserif.py \
#       --xlsx ./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx \
#       --out_dir ./figures

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["font.size"] = 14
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 16
plt.rcParams["axes.titlesize"] = 14.5
plt.rcParams["xtick.labelsize"] = 14.5
plt.rcParams["ytick.labelsize"] = 14.5
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["legend.frameon"] = False

HERO = "#B64342"
NEUTRAL = "#767676"
X_LABEL = "Dirichlet delta"


def add_panel_label(ax, label, x=-0.08, y=1.03, fontsize=14):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
           fontweight="bold", color="black", ha="left", va="bottom")


def load_merged(xlsx_path, rnd=150):
    df = pd.read_excel(xlsx_path)
    last = df[df["round"] == rnd]
    m = last[last.ablation_arm == "main_sphere"][
        ["delta", "client_id", "alpha_k", "V_k"]]
    nr = last[last.ablation_arm == "no_r2"][
        ["delta", "client_id", "alpha_k", "V_k"]]
    merged = m.merge(nr, on=["delta", "client_id"], suffixes=("_main", "_nr"))
    merged["alpha_shift"] = merged["alpha_k_nr"] - merged["alpha_k_main"]
    merged["V_ratio"] = merged["V_k_nr"] / merged["V_k_main"]
    return merged


def _boxplot_with_jitter(ax, merged, col, deltas, ref_line, color,
                         rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    box_data = [merged[merged.delta == d][col].values for d in deltas]
    bp = ax.boxplot(box_data, positions=range(len(deltas)), widths=0.5,
                    patch_artist=True, showmeans=False, zorder=3)
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.8)
    for i, d in enumerate(deltas):
        vals = merged[merged.delta == d][col].values
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=color,
                  s=35, alpha=0.85, edgecolors="black", linewidths=0.5,
                  zorder=4)
    ax.axhline(ref_line, color="black", lw=1.2, ls="--", alpha=0.6, zorder=2)
    ax.set_xticks(range(len(deltas)))
    ax.set_xticklabels([f"{d:g}" for d in deltas])


def main():
    parser = argparse.ArgumentParser(
        description="sphere_scatter Ablation 4 individual-shift figure "
                    "(sans-serif skill style)")
    parser.add_argument("--xlsx", type=str,
                        default="./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx")
    parser.add_argument("--out_dir", type=str, default="./figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    merged = load_merged(args.xlsx)
    deltas = sorted(merged["delta"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))

    ax = axes[0]
    _boxplot_with_jitter(ax, merged, "alpha_shift", deltas, 0.0, HERO,
                         rng_seed=0)
    ax.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax.set_ylabel("alpha_k(no_r2) - alpha_k(main)", fontsize=15,
                 fontweight="bold")
    add_panel_label(ax, "a")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, axis="y")
    ax.set_title("Per-client alpha_k shift", y=-0.32, pad=18,
                fontsize=14.5, fontweight="bold")

    ax = axes[1]
    _boxplot_with_jitter(ax, merged, "V_ratio", deltas, 1.0, NEUTRAL,
                         rng_seed=1)
    ax.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax.set_ylabel("V_k(no_r2) / V_k(main)", fontsize=15, fontweight="bold")
    add_panel_label(ax, "b")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, axis="y")
    ax.set_title("Per-client V_k ratio", y=-0.32, pad=18, fontsize=14.5,
                fontweight="bold")

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.30, bottom=0.28)



    out_base = os.path.join(args.out_dir, "fig_sphere_ablation4_sansserif_style")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[sans-serif style] Saved: {out_base}.svg / .png")


if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
