# plot_fig_sphere_ablation4_legacy.py -- sphere_scatter Ablation 4
# (replace the per-client, per-round 1/R^2 correction with a single global
# constant scatter_lambda = mean(1/R^2), probed once via a short
# accuracy-blind GPU run) individual-shift figure, LEGACY style variant
# (Times New Roman serif + STIX mathtext). Note: the internal data-loading
# code still filters on ablation_arm=="no_r2" (unchanged column/string
# values in the source xlsx) -- only the DISPLAYED figure text below has
# been updated to describe this correctly as "mean(1/R^2)" rather than
# "drop 1/R^2" or "no_r2".

#
# Deliberately uses boxplot + jittered scatter, NOT a bar chart of means --
# the core finding for this ablation is "population mean shift ~0, but
# individual-client shift is large and bidirectional", which a bar chart of
# means would visually erase. See
# writing/feddap_theory_sphere_scatter_section3*.md Sec 3.6 and the ablation-4
# expected-results discussion (individual R^2 mismatch, not a population bias
# like Ablation 3's B_k inflation).
#
# Panels:
#   (a) alpha_shift = alpha_k(no_r2) - alpha_k(main_sphere), per client, per
#       delta -- boxplot with jittered scatter overlay, 0-line reference.
#   (b) V_ratio = V_k(no_r2) / V_k(main_sphere), per client, per delta --
#       boxplot with jittered scatter overlay, 1.0-line reference.
#
# Data source: aggregated_results/all_per_client_log_merged_no_ablationR.xlsx,
# round==150, ablation_arm in {"main_sphere","no_r2"}, merged on (delta,
# client_id). Missing (delta, client_id) pairs are dropped from the merge,
# never interpolated.
#
# Usage:
#   python plot_fig_sphere_ablation4_legacy.py \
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
plt.rcParams["axes.titlesize"] = 14.5
plt.rcParams["xtick.labelsize"] = 14.5
plt.rcParams["ytick.labelsize"] = 14.5
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 1.0

FEDDAP_COLOR = "#B64342"
NEUTRAL = "#767676"
X_LABEL = "Dirichlet $\\delta$"


def load_merged(xlsx_path, rnd=200):
    df = pd.read_excel(xlsx_path)
    last = df[df["round"] == rnd]
    # Both main_sphere and no_r2 now have 3 seeds (0, 1, 42) -- merge key
    # MUST include seed, otherwise a cross-join across seeds would multiply
    # rows incorrectly. Note: no_r2's seed=0 and seed=1 runs are missing
    # delta=1.0 (only seed=42 has it) -- the merge naturally drops those
    # unmatched rows (never interpolated/fabricated), so delta=1.0 will
    # have fewer points (n=10, seed=42 only) than the other deltas (n=30,
    # all 3 seeds).
    m = last[last.ablation_arm == "main_sphere"][
        ["delta", "client_id", "seed", "alpha_k", "V_k"]]
    nr = last[last.ablation_arm == "no_r2"][
        ["delta", "client_id", "seed", "alpha_k", "V_k"]]
    merged = m.merge(nr, on=["delta", "client_id", "seed"],
                     suffixes=("_main", "_nr"))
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
                    "(legacy serif+STIX style)")
    parser.add_argument("--xlsx", type=str,
                        default="./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx")
    parser.add_argument("--out_dir", type=str, default="./figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    merged = load_merged(args.xlsx)
    deltas = sorted(merged["delta"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))

    ax = axes[0]
    _boxplot_with_jitter(ax, merged, "alpha_shift", deltas, 0.0,
                         FEDDAP_COLOR, rng_seed=0)
    ax.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax.set_ylabel(r"$\alpha_k(\mathbf{mean}(1/R^2))-\alpha_k(\mathbf{main})$",
                 fontsize=15, fontweight="bold")

    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, axis="y")
    # Subplot title placed BELOW the plot, per user request (not a top
    # suptitle).
    ax.set_title("(a) Per-client $\\alpha_k$ shift", y=-0.32, pad=18,
                fontsize=14.5, fontweight="bold")

    ax = axes[1]
    _boxplot_with_jitter(ax, merged, "V_ratio", deltas, 1.0, NEUTRAL,
                         rng_seed=1)
    ax.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax.set_ylabel(r"$D_k(\mathbf{mean}(1/R^2))/D_k(\mathbf{main})$", fontsize=15,
                 fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, axis="y")
    ax.set_title("(b) Per-client $D_k$ ratio", y=-0.32, pad=18,
                fontsize=14.5, fontweight="bold")



    fig.tight_layout()
    fig.subplots_adjust(wspace=0.30, bottom=0.28)



    out_base = os.path.join(args.out_dir, "fig_sphere_ablation4_legacy_style")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[legacy style] Saved: {out_base}.svg / .png")

    # Print the summary stats used in the paper text, for cross-checking.
    print("\nalpha_shift mean/std by delta:")
    print(merged.groupby("delta")["alpha_shift"].agg(["mean", "std"]))
    print("\nV_ratio min/median/max by delta:")
    print(merged.groupby("delta")["V_ratio"].agg(["min", "median", "max"]))


if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
