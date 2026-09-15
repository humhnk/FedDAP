# plot_fig_sphere_ablation2_pairing_value_legacy.py -- sphere_scatter
# Ablation 2 "alpha pairing value" two-panel figure, LEGACY style (Times New
# Roman serif + STIX mathtext).
#
# This figure is designed to make the Ablation 2 argument in one place:
# permuting which alpha_k value goes to which client does NOT change the
# population distribution of alpha (same values, scrambled assignment), but
# DOES hurt personalized accuracy -- i.e. the SPECIFIC client<->alpha_k
# pairing carries real value, not just the alpha values themselves.
#
# Panels:
#   (a) Overlapping distribution of alpha_k: main_sphere vs. permuted,
#       pooled across all deltas and clients (KDE-smoothed histogram
#       overlay). This panel's job is to visually demonstrate that the two
#       distributions are statistically indistinguishable -- confirmed via a
#       two-sample Kolmogorov-Smirnov test on the real data (printed to
#       stdout, also usable in the caption): KS statistic ~0.08, p~0.998,
#       i.e. no evidence the permutation altered the alpha distribution.
#   (b) Per-client paired personalized-accuracy difference
#       (main_sphere - permuted), by Dirichlet delta -- boxplot with
#       jittered scatter overlay, 0-line reference (same design as the
#       previous single-panel Ablation 2 figure this supersedes).
#
# Data source: aggregated_results/all_per_client_log_merged_no_ablationR.xlsx,
# round==150, ablation_arm in {"main_sphere","permuted"}. Both arms now have
# 3 seeds (0, 1, 42) x 5 deltas x 10 clients = 150 rows each. Panel (a) uses
# all rows pooled across seeds/deltas/clients (n=150 each); panel (b) merges
# on (delta, client_id, seed) -- i.e. paired per-seed, per-client comparison
# -- dropping any unmatched pairs (never interpolated or fabricated).

#
# Usage:
#   python plot_fig_sphere_ablation2_pairing_value_legacy.py \
#       --xlsx ./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx \
#       --out_dir ./figures

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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
plt.rcParams["legend.fontsize"] = 13
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["legend.frameon"] = True
plt.rcParams["legend.framealpha"] = 0.9

FEDDAP_COLOR = "#B64342"   # main_sphere
NEUTRAL = "#767676"        # permuted
X_LABEL = "Dirichlet $\\delta$"


def load_data(xlsx_path, rnd=200):
    df = pd.read_excel(xlsx_path)
    last = df[df["round"] == rnd]
    main_alpha = last[last.ablation_arm == "main_sphere"]["alpha_k"].values
    perm_alpha = last[last.ablation_arm == "permuted"]["alpha_k"].values

    # Merge on (delta, client_id, seed) -- now that both arms have 3 seeds
    # (0, 1, 42), the pairing must also match on seed, not just delta and
    # client_id, otherwise a client_id from seed=0's main arm could get
    # incorrectly paired with the same client_id from seed=1's permuted arm.
    m = last[last.ablation_arm == "main_sphere"][
        ["delta", "client_id", "seed", "acc_local_k"]]
    p = last[last.ablation_arm == "permuted"][
        ["delta", "client_id", "seed", "acc_local_k"]]
    merged = m.merge(p, on=["delta", "client_id", "seed"],
                     suffixes=("_main", "_perm"))
    merged["acc_diff"] = merged["acc_local_k_main"] - merged["acc_local_k_perm"]

    return main_alpha, perm_alpha, merged



def main():
    parser = argparse.ArgumentParser(
        description="sphere_scatter Ablation 2 alpha pairing-value figure "
                    "(legacy serif+STIX style)")
    parser.add_argument("--xlsx", type=str,
                        default="./aggregated_results/all_per_client_log_merged_no_ablationR.xlsx")
    parser.add_argument("--out_dir", type=str, default="./figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    main_alpha, perm_alpha, merged = load_data(args.xlsx)
    deltas = sorted(merged["delta"].unique())

    # Two-sample KS test: confirms the permutation preserves the alpha_k
    # distribution (real-data statistical test, not eyeballed).
    ks_stat, ks_p = stats.ks_2samp(main_alpha, perm_alpha)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6))

    # (a) Overlapping alpha_k distribution: main vs. permuted, pooled.
    # Simple overlapping semi-transparent filled histograms (alpha=0.5),
    # back to the original design. Y-axis headroom is increased (see
    # set_ylim below) so the legend box has clear empty space and does not
    # sit on top of the histogram/KDE data.
    ax = axes[0]
    bins = np.linspace(
        min(main_alpha.min(), perm_alpha.min()),
        max(main_alpha.max(), perm_alpha.max()), 16)
    ax.hist(main_alpha, bins=bins, color=FEDDAP_COLOR, alpha=0.5,
           density=True, label="main (unpermuted)", edgecolor="black",
           linewidth=0.6)
    ax.hist(perm_alpha, bins=bins, color=NEUTRAL, alpha=0.5, density=True,
           label="permuted", edgecolor="black", linewidth=0.6)

    # KDE overlay for a smoother visual comparison of the two distributions.
    kde_x = np.linspace(bins[0], bins[-1], 200)
    kde_main = stats.gaussian_kde(main_alpha)(kde_x)
    kde_perm = stats.gaussian_kde(perm_alpha)(kde_x)
    ax.plot(kde_x, kde_main, color=FEDDAP_COLOR, lw=2.4, ls="-")
    ax.plot(kde_x, kde_perm, color=NEUTRAL, lw=2.4, ls="--")

    ax.set_xlabel("$\\alpha_k$", fontsize=16, fontweight="bold")
    ax.set_ylabel("Density", fontsize=16, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, axis="y")

    # Fixed y-axis max of 7 (density scale) -- gives comfortable headroom
    # above the tallest bar/KDE peak (max density ~5.4) so the legend
    # (upper right) and the KS-test text box (upper left) both sit in empty
    # space, never overlapping the histogram/KDE data below.
    ax.set_ylim(0, 7)


    ax.text(0.03, 0.97, f"KS test: $D$={ks_stat:.3f}, $p$={ks_p:.3f}",
           transform=ax.transAxes, ha="left", va="top", fontsize=12.5,
           fontweight="bold",
           bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                     edgecolor="0.6", alpha=0.9))
    leg = ax.legend(loc="upper right", framealpha=0.9, edgecolor="0.7",
                    fontsize=12)
    for text in leg.get_texts():
        text.set_fontweight("bold")
    ax.set_title("(a) $\\alpha_k$ distribution: main vs. permuted",
                y=-0.32, pad=18, fontsize=14, fontweight="bold")



    # (b) Per-client paired accuracy difference (main - permuted), by delta.
    # NaN handling: a small number of (delta, client_id) pairs have a
    # missing acc_local_k in the source data (e.g. delta=0.3, client_id=0 is
    # NaN on the permuted arm) -- these NaNs are dropped per-delta-group
    # before boxplot computation (never interpolated/fabricated), otherwise
    # a single NaN in a group silently breaks that group's quartile
    # calculation and boxplot draws no box at all for that delta.
    ax = axes[1]
    rng = np.random.default_rng(2)
    box_data = [merged[merged.delta == d]["acc_diff"].dropna().values
               for d in deltas]
    n_dropped = [int(merged[merged.delta == d]["acc_diff"].isna().sum())
                for d in deltas]
    for d, n in zip(deltas, n_dropped):
        if n > 0:
            print(f"[warning] delta={d:g}: dropped {n} client(s) with "
                 f"missing acc_diff (NaN in source data, not fabricated)")
    # showfliers=False: the boxplot's own default black-circle outlier
    # markers are redundant with (and visually clash against) the manually
    # drawn colored jittered scatter below, which already shows every real
    # data point including outliers.
    bp = ax.boxplot(box_data, positions=range(len(deltas)), widths=0.5,
                    patch_artist=True, showmeans=False, showfliers=False,
                    zorder=3)
    for patch in bp["boxes"]:
        patch.set_facecolor(FEDDAP_COLOR)
        patch.set_alpha(0.35)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.8)
    for i, d in enumerate(deltas):
        vals = merged[merged.delta == d]["acc_diff"].dropna().values
        jitter = rng.uniform(-0.15, 0.15, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=FEDDAP_COLOR,
                  s=35, alpha=0.85, edgecolors="black", linewidths=0.5,
                  zorder=4)

    ax.axhline(0.0, color="black", lw=1.2, ls="--", alpha=0.6, zorder=2)
    ax.set_xticks(range(len(deltas)))
    ax.set_xticklabels([f"{d:g}" for d in deltas])
    ax.set_xlabel(X_LABEL, fontsize=16, fontweight="bold")
    ax.set_ylabel("Acc(main) $-$ Acc(permuted) (\\%)", fontsize=15,
                 fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.6, axis="y")

    # Extend the y-axis headroom above the tallest boxplot/scatter point so
    # the Wilcoxon text box (upper left) sits in empty space and never
    # overlaps the boxes/jittered points below.
    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo, y_hi + (y_hi - y_lo) * 0.28)

    # Paired significance test across ALL (delta, client, seed) triples --
    # confirms the pooled acc_diff > 0 effect is not just a single-seed
    # artifact now that 3 seeds are available.
    all_diffs = merged["acc_diff"].dropna().values
    w_stat, w_p = stats.wilcoxon(all_diffs)
    ax.text(0.03, 0.97, f"Wilcoxon: $p$={w_p:.1e} ($n$={len(all_diffs)})",
           transform=ax.transAxes, ha="left", va="top", fontsize=12,
           fontweight="bold",
           bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                     edgecolor="0.6", alpha=0.9))

    ax.set_title("(b) Personalized accuracy difference vs. $\\delta$",
                y=-0.32, pad=18, fontsize=14, fontweight="bold")



    fig.tight_layout()
    fig.subplots_adjust(wspace=0.30, bottom=0.28)

    out_base = os.path.join(args.out_dir, "fig_sphere_ablation2_pairing_value_legacy_style")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[legacy style] Saved: {out_base}.svg / .png")

    print(f"\nKS test (alpha_k, main vs permuted, pooled n={len(main_alpha)} "
         f"each): D={ks_stat:.4f}, p={ks_p:.4f}")

    print(f"main alpha_k mean/std: {main_alpha.mean():.4f} / {main_alpha.std():.4f}")
    print(f"permuted alpha_k mean/std: {perm_alpha.mean():.4f} / {perm_alpha.std():.4f}")
    print("\nacc_diff (main - permuted) mean/std by delta:")
    print(merged.groupby("delta")["acc_diff"].agg(["mean", "std", "min", "max"]))


if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
