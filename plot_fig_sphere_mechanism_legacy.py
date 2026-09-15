#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
plot_fig_sphere_mechanism_legacy.py

Generate the Sphere-Scatter mechanism figure using the visual style of the
existing legacy FedDAP figures:

    - Times New Roman or compatible serif font
    - STIX mathematical symbols
    - No top title
    - Dual Y axes
    - Left axis:
        mean semantic mismatch B_k
        mean directional dispersion V_k
    - Right axis:
        Mean adaptive mixing coefficient alpha_k

The script reads client-level records from:

    aggregated_results/all_per_client_log_merged_no_ablationR.xlsx

By default, the input and output paths are resolved relative to the directory
containing this Python script. Therefore, the script can be executed from any
working directory.

Example:

    source /opt/acc-venv/bin/activate

    /opt/acc-venv/bin/python \
        /home/nxg02059/acc_folder/paper/code/feddap/\
plot_fig_sphere_mechanism_legacy.py

Explicit paths:

    /opt/acc-venv/bin/python \
        /home/nxg02059/acc_folder/paper/code/feddap/\
plot_fig_sphere_mechanism_legacy.py \
        --xlsx /home/nxg02059/acc_folder/paper/code/feddap/\
aggregated_results/all_per_client_log_merged_no_ablationR.xlsx \
        --out_dir /home/nxg02059/acc_folder/paper/code/feddap/figures \
        --arm main_sphere \
        --round 150

If --round is omitted, the script automatically uses the latest available
round for the selected experiment arm.
"""

from __future__ import annotations
from matplotlib.lines import Line2D
import argparse
from pathlib import Path

import matplotlib

# Use a non-interactive backend for servers without a graphical environment.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ==========================================================================
# 1. Default paths
# ==========================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_XLSX = (
    SCRIPT_DIR
    / "aggregated_results"
    / "all_per_client_log_merged_no_ablationR.xlsx"
)

DEFAULT_OUT_DIR = SCRIPT_DIR / "figures"


# ==========================================================================
# 2. Figure style
# ==========================================================================

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "Liberation Serif",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.linewidth": 1.0,
        "xtick.labelsize": 14.5,
        "ytick.labelsize": 14.5,
        "legend.fontsize": 12.5,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "axes.spines.top": False,
        "savefig.dpi": 300,
    }
)


# ==========================================================================
# 3. Colors and constants
# ==========================================================================

HERO_RED = "#B64342"
TEAL = "#42949E"
VIOLET = "#9A4D8E"

LEFT_LABEL_SIZE = 16
RIGHT_LABEL_SIZE = 16
LEFT_TICK_SIZE = 14.5
RIGHT_TICK_SIZE = 14.5

X_LABEL = r"Dirichlet $\delta$"

OUTPUT_NAME = "fig_sphere_mechanism_legacy_style"

REQUIRED_COLUMNS = {
    "ablation_arm",
    "round",
    "delta",
    "B_k",
    "V_k",
    "alpha_k",
}


# ==========================================================================
# 4. Helper functions
# ==========================================================================

def resolve_input_path(path_value: str | Path) -> Path:
    """
    Expand and resolve an input path.

    Relative paths supplied through the command line are interpreted relative
    to the current working directory. The default input path is already based
    on SCRIPT_DIR and is therefore independent of the working directory.
    """
    return Path(path_value).expanduser().resolve()


def validate_columns(df: pd.DataFrame) -> None:
    """Check whether the required columns exist in the input workbook."""
    missing_columns = sorted(REQUIRED_COLUMNS.difference(df.columns))

    if missing_columns:
        available_columns = ", ".join(map(str, df.columns))

        raise ValueError(
            "The Excel file does not contain all required columns.\n"
            f"Missing columns: {', '.join(missing_columns)}\n"
            f"Available columns: {available_columns}"
        )


def select_round(
    df: pd.DataFrame,
    arm: str,
    requested_round: int | None,
) -> int:
    """
    Select the communication round.

    If requested_round is None, the latest available round for the requested
    arm is selected automatically.
    """
    arm_rows = df.loc[df["ablation_arm"] == arm]

    if arm_rows.empty:
        available_arms = sorted(
            df["ablation_arm"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            f"No data found for ablation_arm={arm!r}.\n"
            f"Available experiment arms: {available_arms}"
        )

    available_rounds = sorted(
        arm_rows["round"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    if not available_rounds:
        raise ValueError(
            f"No valid communication rounds were found for arm={arm!r}."
        )

    if requested_round is None:
        selected_round = int(max(available_rounds))

        print(
            "[INFO] No --round value was provided. "
            f"Using the latest available round: {selected_round}"
        )

        return selected_round

    if requested_round not in available_rounds:
        raise ValueError(
            f"Round {requested_round} is unavailable for arm={arm!r}.\n"
            f"Available rounds: {available_rounds}"
        )

    return int(requested_round)


def load_data(
    xlsx_path: str | Path,
    arm: str = "main_sphere",
    requested_round: int | None = None,
    sheet_name: str | int = 0,
) -> tuple[pd.DataFrame, int]:
    """
    Load the workbook, validate columns, and return the requested subset.
    """
    resolved_path = resolve_input_path(xlsx_path)

    if not resolved_path.is_file():
        raise FileNotFoundError(
            "Excel file not found.\n"
            f"Resolved input path: {resolved_path}\n\n"
            "Check whether the file name is correct, or provide the full path "
            "with the --xlsx argument."
        )

    print(f"[INFO] Reading Excel file: {resolved_path}")

    try:
        df = pd.read_excel(
            resolved_path,
            sheet_name=sheet_name,
            engine="openpyxl",
        )
    except ImportError as exc:
        raise ImportError(
            "The openpyxl package is required to read .xlsx files.\n"
            "Install it in the active environment with:\n"
            "  pip install openpyxl"
        ) from exc

    validate_columns(df)

    # Convert all required numerical columns explicitly.
    numeric_columns = [
        "round",
        "delta",
        "B_k",
        "V_k",
        "alpha_k",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    selected_round = select_round(
        df=df,
        arm=arm,
        requested_round=requested_round,
    )

    sub = df.loc[
        (df["ablation_arm"] == arm)
        & (df["round"] == selected_round)
    ].copy()

    before_drop = len(sub)

    sub = sub.dropna(
        subset=[
            "delta",
            "B_k",
            "V_k",
            "alpha_k",
        ]
    )

    removed_rows = before_drop - len(sub)

    if removed_rows > 0:
        print(
            "[WARNING] Removed "
            f"{removed_rows} row(s) with missing required numeric values."
        )

    if sub.empty:
        raise ValueError(
            "The selected experiment subset is empty after missing values "
            "were removed.\n"
            f"arm={arm!r}, round={selected_round}"
        )

    return sub, selected_round


def summarize_data(sub: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate client-level records for every Dirichlet delta.

    B_k and V_k are summarized using the mean because client-level
    directional statistics may be skewed. alpha_k is summarized using the
    arithmetic mean to match the experimental reporting convention.
    """
    summary = (
        sub.groupby("delta", as_index=False)
        .agg(
            mean_B_k=("B_k", "mean"),
            mean_V_k=("V_k", "mean"),
            mean_alpha_k=("alpha_k", "mean"),
            std_alpha_k=("alpha_k", "std"),
            num_clients=("client_id", "nunique")
            if "client_id" in sub.columns
            else ("alpha_k", "size"),
        )
        .sort_values("delta")
        .reset_index(drop=True)
    )

    if summary.empty:
        raise ValueError(
            "No summary statistics could be computed from the selected data."
        )

    return summary


def calculate_axis_limits(
    values: np.ndarray,
    lower_bound: float | None = 0.0,
    upper_bound: float | None = None,
    bottom_margin: float = 0.15,
    top_margin: float = 0.35,
    fallback_pad: float = 0.05,
) -> tuple[float, float]:
    """
    Calculate axis limits with sufficient headroom for the legend.

    The top margin is intentionally larger because the combined legend is
    placed in the upper-right corner.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        raise ValueError("Cannot determine axis limits from empty values.")

    value_min = float(values.min())
    value_max = float(values.max())
    value_range = value_max - value_min

    if value_range > 0:
        lower_pad = value_range * bottom_margin
        upper_pad = value_range * top_margin
    else:
        lower_pad = fallback_pad
        upper_pad = fallback_pad

    y_min = value_min - lower_pad
    y_max = value_max + upper_pad

    if lower_bound is not None:
        y_min = max(lower_bound, y_min)

    if upper_bound is not None:
        y_max = min(upper_bound, y_max)

    # Avoid an invalid range after clipping.
    if y_max <= y_min:
        y_max = y_min + fallback_pad

    return y_min, y_max


def print_summary(
    summary: pd.DataFrame,
    arm: str,
    selected_round: int,
) -> None:
    """Print the exact values used to construct the figure."""
    display = summary.copy()

    numeric_columns = [
        "delta",
        "mean_B_k",
        "mean_V_k",
        "mean_alpha_k",
        "std_alpha_k",
    ]

    for column in numeric_columns:
        if column in display.columns:
            display[column] = display[column].round(6)

    print()
    print("=" * 72)
    print("DATA USED IN THE FIGURE")
    print("=" * 72)
    print(f"Experiment arm : {arm}")
    print(f"Round          : {selected_round}")
    print()
    print(display.to_string(index=False))
    print("=" * 72)
    print()


# ==========================================================================
# 5. Figure generation
# ==========================================================================

def create_figure(
    summary: pd.DataFrame,
    output_dir: Path,
    selected_round: int,
    use_dispersion_symbol: bool = True,
) -> tuple[Path, Path, Path]:

    """
    Create and save the dual-Y-axis mechanism figure.

    Parameters
    ----------
    summary:
        Aggregated statistics by delta.
    output_dir:
        Destination directory.
    selected_round:
        Round used in the figure.
    use_dispersion_symbol:
        If True, display D_k in the figure while still reading V_k from the
        existing Excel column. If False, retain V_k for consistency with the
        current manuscript notation.
    """
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    deltas = summary["delta"].to_numpy(dtype=float)
    B_mean = summary["mean_B_k"].to_numpy(dtype=float)
    V_mean = summary["mean_V_k"].to_numpy(dtype=float)
    alpha_mean = summary["mean_alpha_k"].to_numpy(dtype=float)

    dispersion_symbol = "D" if use_dispersion_symbol else "V"

    fig, ax_left = plt.subplots(
        figsize=(8.4, 6.2),
    )

    ax_right = ax_left.twinx()

    # ----------------------------------------------------------------------
    # Left Y axis: mean semantic mismatch and directional dispersion
    # ----------------------------------------------------------------------
    line_B = ax_left.plot(
        deltas,
        B_mean,
        color=HERO_RED,
        marker="s",
        markersize=9,
        markeredgecolor="black",
        markeredgewidth=0.6,
        linewidth=2.6,
        linestyle="-",
        label=r"Mean $B_k$",
        zorder=4,
    )

    line_V = ax_left.plot(
        deltas,
        V_mean,
        color=TEAL,
        marker="^",
        markersize=9,
        markeredgecolor="black",
        markeredgewidth=0.6,
        linewidth=2.6,
        linestyle="-",
        label=rf"Mean ${dispersion_symbol}_k$",
        zorder=4,
    )

    ax_left.set_xlabel(
        X_LABEL,
        fontsize=LEFT_LABEL_SIZE,
        fontweight="bold",
    )

    if use_dispersion_symbol:
        left_ylabel = (
            r"Spherical measure "
            r"(Mean $B_k$ and $D_k$)"
        )
    else:
        left_ylabel = (
            r"Spherical measure "
            r"(Mean $B_k$ and $V_k$)"
        )

    ax_left.set_ylabel(
        left_ylabel,
        fontsize=LEFT_LABEL_SIZE,
        fontweight="bold",
    )

    ax_left.tick_params(
        axis="both",
        labelsize=LEFT_TICK_SIZE,
    )

    ax_left.set_xticks(deltas)
    ax_left.set_xticklabels(
        [f"{delta:g}" for delta in deltas]
    )

    ax_left.grid(
        visible=True,
        axis="both",
        linestyle="--",
        linewidth=0.6,
        alpha=0.35,
        zorder=0,
    )

    ax_left.spines["top"].set_visible(False)

    left_values = np.concatenate(
        [
            B_mean,
            V_mean,
        ]
    )

    left_ymin, left_ymax = calculate_axis_limits(
        left_values,
        lower_bound=0.0,
        upper_bound=None,
        bottom_margin=0.15,
        top_margin=0.42,
        fallback_pad=0.05,
    )

    ax_left.set_ylim(
        left_ymin,
        left_ymax,
    )

    # ----------------------------------------------------------------------
    # Right Y axis: mean adaptive mixing coefficient
    # ----------------------------------------------------------------------
    line_alpha = ax_right.plot(
        deltas,
        alpha_mean,
        color=VIOLET,
        marker="o",
        markersize=10,
        markeredgecolor="black",
        markeredgewidth=0.6,
        linewidth=2.8,
        linestyle="--",
        label=r"Mean $\alpha_k$",
        zorder=5,
    )

    ax_right.set_ylabel(
        r"Mean mixing coefficient $\alpha_k$",
        fontsize=RIGHT_LABEL_SIZE,
        fontweight="bold",
        color=VIOLET,
    )

    ax_right.tick_params(
        axis="y",
        colors=VIOLET,
        labelsize=RIGHT_TICK_SIZE,
    )

    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_color(VIOLET)
    ax_right.spines["right"].set_linewidth(1.0)

    alpha_ymin, alpha_ymax = calculate_axis_limits(
        alpha_mean,
        lower_bound=0.0,
        upper_bound=1.0,
        bottom_margin=0.2,
        top_margin=0.42,
        fallback_pad=0.02,
    )

    ax_right.set_ylim(
        alpha_ymin,
        alpha_ymax,
    )

    # ----------------------------------------------------------------------
    # Combined legend
    # ----------------------------------------------------------------------
    dispersion_symbol = "D" if use_dispersion_symbol else "V"

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=HERO_RED,
            linewidth=2.6,
            linestyle="-",
            marker="s",
            markersize=9,
            markerfacecolor=HERO_RED,
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=r"Mean $B_k$",
        ),
        Line2D(
            [0],
            [0],
            color=TEAL,
            linewidth=2.6,
            linestyle="-",
            marker="^",
            markersize=9,
            markerfacecolor=TEAL,
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=rf"Mean ${dispersion_symbol}_k$",
        ),
        Line2D(
            [0],
            [0],
            color=VIOLET,
            linewidth=2.8,
            linestyle="--",
            marker="o",
            markersize=10,
            markerfacecolor=VIOLET,
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=r"Mean $\alpha_k$",
        ),
    ]

    legend = ax_left.legend(
        handles=legend_handles,
        loc="upper right",
        frameon=True,
        framealpha=0.90,
        facecolor="white",
        edgecolor="0.70",
        fontsize=12.5,
        borderpad=0.6,
        labelspacing=0.45,
        handlelength=2.8,
        handletextpad=0.8,
    )

    for legend_text in legend.get_texts():
        legend_text.set_fontweight("bold")

    # No title, as required for visual consistency with the figure set.
    fig.tight_layout()

    output_base = output_dir / OUTPUT_NAME

    svg_path = output_base.with_suffix(".svg")
    png_path = output_base.with_suffix(".png")
    csv_path = output_base.with_name(
        f"{output_base.name}_data.csv"
    )

    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
    )

    fig.savefig(
        png_path,
        format="png",
        dpi=300,
        bbox_inches="tight",
    )

    # Also save the exact aggregated data used in the figure.
    output_summary = summary.copy()
    output_summary.insert(
        0,
        "round",
        selected_round,
    )
    output_summary.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig",
    )

    plt.close(fig)

    return svg_path, png_path, csv_path


# ==========================================================================
# 6. Main entry point
# ==========================================================================

def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate the Sphere-Scatter mechanism figure using the "
            "legacy serif and STIX style."
        )
    )

    parser.add_argument(
        "--xlsx",
        type=Path,
        default=DEFAULT_XLSX,
        help=(
            "Input Excel workbook. The default path is resolved relative "
            "to this Python script."
        ),
    )

    parser.add_argument(
        "--out_dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=(
            "Output directory. The default is the figures directory next "
            "to this Python script."
        ),
    )

    parser.add_argument(
        "--arm",
        type=str,
        default="main_sphere",
        help="Experiment arm to plot. Default: main_sphere.",
    )

    parser.add_argument(
        "--round",
        type=int,
        default=None,
        dest="round_id",
        help=(
            "Communication round to plot. If omitted, the latest available "
            "round for the selected arm is used."
        ),
    )

    parser.add_argument(
        "--sheet",
        type=str,
        default="0",
        help=(
            "Excel sheet name or zero-based sheet index. "
            "Default: first sheet."
        ),
    )

    parser.add_argument(
        "--use_legacy_V_symbol",
        action="store_true",
        help=(
            "Display V_k instead of D_k in the figure (legacy notation). "
            "By default, D_k is now used since the paper switched its "
            "dispersion notation from V_k to D_k."
        ),
    )


    return parser.parse_args()


def parse_sheet_argument(sheet_value: str) -> str | int:
    """
    Interpret a numeric --sheet argument as a zero-based index.

    Non-numeric values are treated as explicit Excel sheet names.
    """
    stripped = sheet_value.strip()

    if stripped.isdigit():
        return int(stripped)

    return stripped


def main() -> None:
    """Program entry point."""
    args = parse_arguments()

    sheet_name = parse_sheet_argument(
        args.sheet
    )

    sub, selected_round = load_data(
        xlsx_path=args.xlsx,
        arm=args.arm,
        requested_round=args.round_id,
        sheet_name=sheet_name,
    )

    summary = summarize_data(sub)

    print_summary(
        summary=summary,
        arm=args.arm,
        selected_round=selected_round,
    )

    output_dir = Path(
        args.out_dir
    ).expanduser().resolve()

    svg_path, png_path, csv_path = create_figure(
        summary=summary,
        output_dir=output_dir,
        selected_round=selected_round,
        use_dispersion_symbol=not args.use_legacy_V_symbol,
    )


    print("[SUCCESS] Figure generation completed.")
    print(f"[SUCCESS] SVG : {svg_path}")
    print(f"[SUCCESS] PNG : {png_path}")
    print(f"[SUCCESS] Data: {csv_path}")


if __name__ == "__main__":
    main()

# File contains AI-generated response based on internal company sources
