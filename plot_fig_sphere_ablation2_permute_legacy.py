# plot_fig_sphere_ablation2_permute_legacy.py -- sphere_scatter Ablation 2
# (alpha permutation across clients) figure, LEGACY style (Times New Roman
# serif + STIX mathtext).
#
# Core finding: permuting the assignment of alpha_k values across clients
# (same population distribution of alpha, but scrambled client<->alpha
# matching) degrades local accuracy at every heterogeneity level -- i.e. the
# SPECIFIC per-client matching (not just the population distribution of
# alpha values) carries real value. Real-data effect size: main_sphere beats
# permuted by +2.2 to +5.3 percentage points depending on delta.
#
# Design: per-client paired accuracy difference (main_sphere - permuted),
# boxplot + jittered scatter per delta, 0-line reference -- consistent with
# the Ablation 3/4 visual convention (boxplot+jitter to preserve per-client
# spread, not just population means).
#
# Data source: aggregated_results/all_per_client_log_merged_no_ablationR.xlsx,
# round==150, ablation_arm in {"main_sphere","permuted"}, merged on (delta,
# client_id). Missing (delta, client_id) pairs are dropped from the merge,
# never interpolated.
#
# Usage:
#   python plot_fig_sphere_ablation2_permute_legacy.py \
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
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["xtick.labelsize"] = 14.5
plt.rcParams["ytick.labelsize"] = 14.5
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 1.0

FEDDAP_COLOR = "#B64342"
X_LABEL = "Dirichlet $\\delta$"


def load_merged(xlsx_path, rnd=150):
    df = pd.read_excel(xlsx_path)
    last = df[df["round"] == rnd]
    m = last[last.ablation_arm == "main_sphere"][
        ["delta", "client_id", "acc_local_k"]]
    p = last[last.ablation_arm == "permuted"][
        ["delta", "client_id", "acc_local_k"]]
    merged = m.merge(p, on=["delta", "client_id"], suffixes=("_main", "_perm"))
    merged["acc_diff"] = merged["acc_local_k_main"] - merged["acc_local_k_perm"]
    return merged


def main():
    parser = argparse.ArgumentParser(
        description="sphere_scatter Ablation 2 permutation effect figure "
                    "(legacy serif+STIX style)")
    parser.add_argument("--xlsx", type=str,
                        default="./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx")
    parser.add_argument("--out_dir", type=str, default="./figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    merged = load_merged(args.xlsx)
    deltas = sorted(merged["delta"].unique())

    fig, ax = plt.subplots(figsize=(8.4, 6.2))

    rng = np.random.default_rng(2)
    box_data = [merged[merged.delta == d]["acc_diff"].values for d in deltas]
    bp = ax.boxplot(box_data, positions=range(len(deltas)), widths=0.5,
                    patch_artist=True, showmeans=False, zorder=3)
    for patch in bp["boxes"]:
        patch.set_facecolor(FEDDAP_COLOR)
        patch.set_alpha(0.35)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.8)
    for i, d in enumerate(deltas):
        vals = merged[merged.delta == d]["acc_diff"].values
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=FEDDAP_COLOR,
                  s=35, alpha=0.85, edgecolors="black", linewidths=0.5,
                  zorder=4)
    ax.axhline(0.0, color="black", lw=1.2, ls="--", alpha=0.6, zorder=2)
    ax.set_xticks(range(len(deltas)))
    ax.set_xticklabels([f"{d:g}" for d in deltas])

    ax.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax.set_ylabel("Acc(main) $-$ Acc(permuted) (\\%)", fontsize=16,
                 fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, axis="y")


    fig.tight_layout()

    out_base = os.path.join(args.out_dir, "fig_sphere_ablation2_permute_legacy_style")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[legacy style] Saved: {out_base}.svg / .png")

    print("\nacc_diff (main - permuted) mean/std by delta:")
    print(merged.groupby("delta")["acc_diff"].agg(["mean", "std", "min", "max"]))


if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
