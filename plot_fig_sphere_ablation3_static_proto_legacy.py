# plot_fig_sphere_ablation3_static_proto_legacy.py -- sphere_scatter
# Ablation 3 (freeze global prototypes after round 1) orthogonality figure,
# LEGACY style (Times New Roman serif + STIX mathtext).
#
# Core finding: freezing the global prototype only ever touches B_k (via a
# stale global prototype comparison target); V_k is computed purely from a
# client's own current-round features and never reads global_protos, so it
# should be provably unaffected. This is the primary "single-variable
# ablation" sanity check for Ablation 3:
#   - B_ratio = B_k(static_proto) / B_k(main_sphere) -- expected: clean,
#     consistent INFLATION (all same direction, mean +277%~+381% i.e.
#     ratio ~3.7-4.8x), a genuine population-level bias.
#   - V_ratio = V_k(static_proto) / V_k(main_sphere) -- expected: noise-level
#     scatter around 1.0 (no systematic shift), contrasting sharply with
#     B_ratio's clean population-level inflation.
#
# Design: 1x2 panel, (a) B_ratio boxplot+jitter (log-scale y, ref line at 1),
# (b) V_ratio boxplot+jitter (linear y, ref line at 1) -- deliberately using
# boxplot+jitter (not a bar of means) to also show the per-client spread,
# consistent with the Ablation 4 figure's visual convention.
#
# Data source: aggregated_results/all_per_client_log_merged_no_ablationR.xlsx,
# round==150, ablation_arm in {"main_sphere","static_proto"}, merged on
# (delta, client_id). Missing (delta, client_id) pairs are dropped from the
# merge, never interpolated.
#
# Usage:
#   python plot_fig_sphere_ablation3_static_proto_legacy.py \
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

FEDDAP_COLOR = "#B64342"   # B_ratio -- inflated (bias-carrying quantity)
NEUTRAL = "#767676"        # V_ratio -- unaffected (noise-level)
X_LABEL = "Dirichlet $\\delta$"


def load_merged(xlsx_path, rnd=200):
    df = pd.read_excel(xlsx_path)
    last = df[df["round"] == rnd]
    # Both main_sphere and static_proto now have 3 seeds (0, 1, 42) --
    # merge key MUST include seed, otherwise a cross-join across seeds
    # would multiply n=150 into n=450 (3x too many rows, each mixing
    # unrelated seed pairs).
    m = last[last.ablation_arm == "main_sphere"][
        ["delta", "client_id", "seed", "B_k", "V_k"]]
    sp = last[last.ablation_arm == "static_proto"][
        ["delta", "client_id", "seed", "B_k", "V_k"]]
    merged = m.merge(sp, on=["delta", "client_id", "seed"],
                     suffixes=("_main", "_sp"))
    merged["B_ratio"] = merged["B_k_sp"] / merged["B_k_main"]
    merged["V_ratio"] = merged["V_k_sp"] / merged["V_k_main"]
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
        description="sphere_scatter Ablation 3 orthogonality figure "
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
    _boxplot_with_jitter(ax, merged, "B_ratio", deltas, 1.0, FEDDAP_COLOR,
                         rng_seed=0)
    ax.set_yscale("log")
    ax.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax.set_ylabel("$B_k$(static$\\_$proto) / $B_k$(main)", fontsize=15,
                 fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, axis="y")
    # Subplot title placed BELOW the plot (negative y in axes-fraction
    # coordinates), per user request -- not a top suptitle.
    ax.set_title("(a) $B_k$ ratio -- clean, population-level inflation",
                y=-0.32, pad=18, fontsize=13.5, fontweight="bold")

    ax = axes[1]
    _boxplot_with_jitter(ax, merged, "V_ratio", deltas, 1.0, NEUTRAL,
                         rng_seed=1)
    ax.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax.set_ylabel("$D_k$(static$\\_$proto) / $D_k$(main)", fontsize=15,
                 fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, axis="y")
    ax.set_title("(b) $D_k$ ratio -- unaffected, noise-level scatter",
                y=-0.32, pad=18, fontsize=13.5, fontweight="bold")


    fig.tight_layout()
    fig.subplots_adjust(wspace=0.30, bottom=0.28)



    out_base = os.path.join(args.out_dir, "fig_sphere_ablation3_static_proto_legacy_style")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[legacy style] Saved: {out_base}.svg / .png")

    print("\nB_ratio mean/std by delta:")
    print(merged.groupby("delta")["B_ratio"].agg(["mean", "std"]))
    print("\nV_ratio mean/std by delta:")
    print(merged.groupby("delta")["V_ratio"].agg(["mean", "std"]))


if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
