# plot_fig_sphere_ablation3vs4_compare_legacy.py -- side-by-side comparison
# of Ablation 3 (frozen prototype -> B_k channel) vs Ablation 4 (drop 1/R^2
# -> per-individual fine correction) effect STRUCTURE, LEGACY style (Times
# New Roman serif + STIX mathtext).
#
# Core contrast the paper wants to emphasize:
#   - Ablation 3 (static_proto): B_k inflates in the SAME direction for
#     every client (a genuine population-level bias, z-score of the mean
#     shift over std is O(1.6-2.5), i.e. a systematic, detectable effect).
#   - Ablation 4 (no_r2): alpha_shift has population mean close to zero
#     (|z-score| < 0.5 at every delta) but individual-client std is large
#     (3-7x the mean magnitude) and BIDIRECTIONAL -- a per-individual fine
#     correction, not a population-level bias.
#
# This figure puts both z-score profiles (mean/std of the *_ratio or *_shift
# statistic, standardized) on the SAME axis across delta, to visually
# contrast "clean systematic bias" (Ablation 3, B_k) against "near-zero-mean,
# individually large" (Ablation 4, alpha_shift).
#
# Design: single panel, x-axis = delta, y-axis = standardized effect size
# (mean/std, or (mean-1)/std for ratio-type statistics), one line for each
# ablation's key statistic, with a 0-reference line. Values ABOVE ~1 in
# magnitude indicate a population-level, statistically detectable shift;
# values near 0 indicate a "mean cancels out" individual-level effect.
#
# Data source: aggregated_results/all_per_client_log_merged_no_ablationR.xlsx,
# round==150, merged per (delta, client_id) for each ablation arm pair.
# Missing pairs are dropped from the merge, never interpolated.
#
# Usage:
#   python plot_fig_sphere_ablation3vs4_compare_legacy.py \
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
plt.rcParams["legend.fontsize"] = 13
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["legend.frameon"] = True
plt.rcParams["legend.framealpha"] = 0.9

FEDDAP_COLOR = "#B64342"   # Ablation 3: B_k shift (systematic bias)
VIOLET = "#9A4D8E"         # Ablation 4: alpha_k shift (individual, mean~0)
X_LABEL = "Dirichlet $\\delta$"


def load_data(xlsx_path, rnd=200):
    df = pd.read_excel(xlsx_path)
    last = df[df["round"] == rnd]

    # Ablation 3: B_k ratio, static_proto / main_sphere. Both arms now have
    # 3 seeds (0, 1, 42) -- merge key MUST include seed to avoid a 3x
    # cross-join across unrelated seed pairs.
    m3 = last[last.ablation_arm == "main_sphere"][
        ["delta", "client_id", "seed", "B_k"]]
    sp = last[last.ablation_arm == "static_proto"][
        ["delta", "client_id", "seed", "B_k"]]
    merged3 = m3.merge(sp, on=["delta", "client_id", "seed"],
                       suffixes=("_main", "_sp"))
    merged3["B_ratio"] = merged3["B_k_sp"] / merged3["B_k_main"]

    # Ablation 4: alpha_k shift, no_r2 - main_sphere. Both arms now have 3
    # seeds (0, 1, 42) -- merge key includes seed. no_r2's seed=0/1 runs
    # are missing delta=1.0 (only seed=42 has it there); the merge
    # naturally drops those unmatched rows (never interpolated/fabricated).
    m4 = last[last.ablation_arm == "main_sphere"][
        ["delta", "client_id", "seed", "alpha_k"]]
    nr = last[last.ablation_arm == "no_r2"][
        ["delta", "client_id", "seed", "alpha_k"]]
    merged4 = m4.merge(nr, on=["delta", "client_id", "seed"],
                       suffixes=("_main", "_nr"))
    merged4["alpha_shift"] = merged4["alpha_k_nr"] - merged4["alpha_k_main"]

    return merged3, merged4




def _per_seed_z(merged, value_col, ref_value, deltas):
    """Compute per-(delta, seed) z-scores (mean/std of value_col within
    that seed's clients, standardized against ref_value), so individual
    seeds can be plotted separately -- this is what makes the multi-seed
    structure of the underlying data VISIBLE in the figure, instead of
    being silently pooled away inside a single per-delta mean/std.
    """
    rows = []
    for d in deltas:
        sub_d = merged[merged.delta == d]
        for s in sorted(sub_d["seed"].unique()):
            vals = sub_d[sub_d.seed == s][value_col].values
            if len(vals) < 2:
                continue
            mean_v = vals.mean()
            std_v = vals.std()
            if std_v == 0:
                continue
            z = (mean_v - ref_value) / std_v
            rows.append((d, s, z))
    return pd.DataFrame(rows, columns=["delta", "seed", "z"])


def main():
    parser = argparse.ArgumentParser(
        description="Ablation 3 vs Ablation 4 effect-struct" \
        "ure comparison "
                    "(legacy serif+STIX style)")
    parser.add_argument("--xlsx", type=str,
                        default="./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx")
    parser.add_argument("--out_dir", type=str, default="./figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    merged3, merged4 = load_data(args.xlsx)
    deltas = sorted(merged3["delta"].unique())

    # Pooled z-score (across all seeds combined) -- the main summary line,
    # unchanged from before.
    g3 = merged3.groupby("delta")["B_ratio"].agg(["mean", "std"])
    g3["z"] = (g3["mean"] - 1.0) / g3["std"]
    g4 = merged4.groupby("delta")["alpha_shift"].agg(["mean", "std"])
    g4["z"] = g4["mean"] / g4["std"]

    # Per-seed z-scores -- makes the multi-seed structure of the data
    # visible: each individual seed's z-score is plotted as a small marker
    # near its delta position (slightly jittered in x so overlapping seeds
    # at the same delta don't sit exactly on top of each other), so the
    # reader can see whether the 3 seeds agree with each other or scatter
    # widely around the pooled line.
    seed3 = _per_seed_z(merged3, "B_ratio", 1.0, deltas)
    seed4 = _per_seed_z(merged4, "alpha_shift", 0.0, deltas)

    fig, ax = plt.subplots(figsize=(8.4, 6.2))

    delta_to_x = {d: i for i, d in enumerate(deltas)}
    jitter_offsets = {0: -0.10, 1: 0.0, 42: 0.10}

    # Per-seed scatter (small, semi-transparent, drawn first / lower zorder)
    for _, row in seed3.iterrows():
        x = delta_to_x[row["delta"]] + jitter_offsets.get(int(row["seed"]), 0.0)
        ax.scatter(x, row["z"], marker="s", s=45, color=FEDDAP_COLOR,
                  alpha=0.45, edgecolors="black", linewidths=0.4, zorder=2)
    for _, row in seed4.iterrows():
        x = delta_to_x[row["delta"]] + jitter_offsets.get(int(row["seed"]), 0.0)
        ax.scatter(x, row["z"], marker="^", s=45, color=VIOLET, alpha=0.45,
                  edgecolors="black", linewidths=0.4, zorder=2)

    # Pooled mean line (main summary, drawn on top / higher zorder).
    x_main = [delta_to_x[d] for d in deltas]
    ax.plot(x_main, [g3.loc[d, "z"] for d in deltas], marker="s",
           color=FEDDAP_COLOR, lw=2.8, ms=10, ls="-", zorder=4,
           label="Ablation 3: $B_k$ ratio shift\n(static prototype), pooled")
    ax.plot(x_main, [g4.loc[d, "z"] for d in deltas], marker="^",
           color=VIOLET, lw=2.8, ms=10, ls="-", zorder=4,
           label="Ablation 4: $\\alpha_k$ shift\n(const. $\\mathbf{mean}(1/R^2)$), pooled")

    ax.axhline(0.0, color="black", lw=1.2, ls="--", alpha=0.6, zorder=1)

    ax.set_xticks(x_main)
    ax.set_xticklabels([f"{d:g}" for d in deltas])
    ax.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax.set_ylabel("Standardized population shift (mean/std)", fontsize=15.5,
                 fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)

    # Fixed y-axis range [-1.5, 4]: gives clear empty space at the BOTTOM
    # for the explanatory note box (placed near y~-1.0..-1.5, well below
    # the lowest data point) and clear empty space at the TOP for the
    # legend (placed in the upper area, well above the highest data
    # point), so neither overlaps the plotted lines/markers.
    ax.set_ylim(-1.5, 4.0)

    # Small note clarifying what the faint scatter markers represent --
    # placed at the BOTTOM of the panel, in the extended negative
    # headroom.
    ax.text(0.02, 0.02,
           "faint markers: per-seed (0, 1, 42) z-score;\n"
           "bold lines: pooled (all-seed) z-score",
           transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5,
           fontweight="bold", style="italic",
           bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                     edgecolor="0.6", alpha=0.9))


    # Legend placed at the TOP of the panel (in the extended headroom
    # above the highest data point), not overlapping the lines.
    leg = ax.legend(loc="upper left", framealpha=0.9, edgecolor="0.7",
                    fontsize=12, ncol=1)

    for text in leg.get_texts():
        text.set_fontweight("bold")

    fig.tight_layout()

    out_base = os.path.join(args.out_dir, "fig_sphere_ablation3vs4_compare_legacy_style")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[legacy style] Saved: {out_base}.svg / .png")

    print("\nAblation 3 (B_ratio) POOLED z-score by delta:")
    print(g3)
    print("\nAblation 3 (B_ratio) PER-SEED z-score by delta:")
    print(seed3.to_string(index=False))
    print("\nAblation 4 (alpha_shift) POOLED z-score by delta:")
    print(g4)
    print("\nAblation 4 (alpha_shift) PER-SEED z-score by delta:")
    print(seed4.to_string(index=False))



if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
