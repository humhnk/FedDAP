# plot_fig_sphere_mechanism_sansserif.py -- sphere_scatter mechanism figure,
# SANS-SERIF style variant (Arial/DejaVu Sans/Liberation Sans), following the
# nature-figure skill's MANDATORY font rule (api.md) for comparison against
# the legacy serif+STIX style used by the existing 4 FedDAP figures.
#
# REDESIGN (Option 1, per user decision "selection 1" after reviewing the
# original 2x2 4-panel version): the paper has moved away from the
# bias-variance framing entirely, so biasvar_ratio and clipped_to_alpha_max
# (both bias-variance/saturation artifacts) are removed. This is now a
# SINGLE figure with a dual Y-axis:
#   - Left axis ("squared distance"): median B_k (hero red, solid) and
#     median V_k (teal, dashed) vs delta, plotted on the SAME axis because
#     the theory's core claim is that they now sit on the same magnitude
#     scale.
#   - Right axis ("alpha_k"): mean_alpha +/- std (violet, solid, noticeably
#     THICKER linewidth than the two left-axis lines so it visually stands
#     out), with a shaded +/- std band.
#
# Same data source and filtering as plot_fig_sphere_mechanism_legacy.py --
# ONLY the font family / rcParams differ, so the two outputs are a clean
# apples-to-apples visual comparison.
#
# Usage:
#   python plot_fig_sphere_mechanism_sansserif.py \
#       --xlsx ./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx \
#       --out_dir ./figures

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# MANDATORY nature-figure skill font + SVG rules (api.md, lines 132-135):
# sans-serif family, svg.fonttype='none' for editable text.
# --------------------------------------------------------------------------
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["font.size"] = 14
plt.rcParams["axes.labelweight"] = "bold"
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 16
plt.rcParams["axes.titlesize"] = 15
plt.rcParams["xtick.labelsize"] = 14.5
plt.rcParams["ytick.labelsize"] = 14.5
plt.rcParams["legend.fontsize"] = 13
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["legend.frameon"] = False   # skill default: frameless legends

# nature-figure skill PALETTE (api.md)
PALETTE = {
    "blue_main": "#0F4D92",
    "red_strong": "#B64342",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "neutral_mid": "#767676",
}
HERO = PALETTE["red_strong"]      # median B_k
TEAL = PALETTE["teal"]            # median V_k
VIOLET = PALETTE["violet"]        # mean_alpha (+/- std), right axis

X_LABEL = "Dirichlet delta"


def load_data(xlsx_path, arm="main_sphere", rnd=150):
    df = pd.read_excel(xlsx_path)
    sub = df[(df["ablation_arm"] == arm) & (df["round"] == rnd)].copy()
    return sub


def main():
    parser = argparse.ArgumentParser(
        description="sphere_scatter mechanism figure (sans-serif skill style, Option 1: dual Y-axis)")
    parser.add_argument("--xlsx", type=str,
                        default="./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx")
    parser.add_argument("--out_dir", type=str, default="./figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    sub = load_data(args.xlsx)
    deltas = sorted(sub["delta"].unique())

    B_med = np.array([sub[sub.delta == d]["B_k"].median() for d in deltas])
    V_med = np.array([sub[sub.delta == d]["V_k"].median() for d in deltas])
    alpha_mean = np.array([sub[sub.delta == d]["alpha_k"].mean() for d in deltas])
    alpha_std = np.array([sub[sub.delta == d]["alpha_k"].std() for d in deltas])

    fig, ax_left = plt.subplots(figsize=(8.4, 6.2))
    ax_right = ax_left.twinx()

    # Left axis: median B_k, median V_k (same magnitude scale -- core claim).
    ln1 = ax_left.plot(deltas, B_med, marker="s", color=HERO, lw=2.6, ms=9,
                       ls="-", label="median B_k", zorder=3)
    ln2 = ax_left.plot(deltas, V_med, marker="^", color=TEAL, lw=2.6, ms=9,
                       ls="--", label="median V_k", zorder=3)
    ax_left.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax_left.set_ylabel("Squared distance (median B_k, V_k)", fontsize=15.5,
                       fontweight="bold")
    ax_left.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax_left.spines["top"].set_visible(False)

    # Right axis: mean_alpha +/- std, thicker + shaded band to visually
    # separate it from the two left-axis lines.
    ln3 = ax_right.plot(deltas, alpha_mean, marker="o", color=VIOLET, lw=4.0,
                        ms=10, ls="-", label="mean alpha_k (+/- std)",
                        zorder=4)
    ax_right.fill_between(deltas, alpha_mean - alpha_std, alpha_mean + alpha_std,
                          color=VIOLET, alpha=0.18, zorder=1)
    ax_right.set_ylabel("alpha_k", fontsize=16, fontweight="bold", color=VIOLET)
    ax_right.tick_params(axis="y", colors=VIOLET)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_color(VIOLET)

    lines = ln1 + ln2 + ln3
    labels = [ln.get_label() for ln in lines]
    leg = ax_left.legend(lines, labels, loc="best", fontsize=12.5)
    for text in leg.get_texts():
        text.set_fontweight("bold")

    fig.tight_layout()


    out_base = os.path.join(args.out_dir, "fig_sphere_mechanism_sansserif_style")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[sans-serif style] Saved: {out_base}.svg / .png")


if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
