"""
Visualize fits

Compare RMSE, R2, MAE, chi2_red and chi2_red_sat across all fit types at
a glance. chi2 is only reported by whichever configured weight strategy
has report_chi2=True (unc_weight normally, or std_weight for the
coverage-free experiment) -- for those two plots that strategy is
implied and left out of the x-axis labels. RMSE/R2/MAE are reported by
every fit, so those three plots use the full fit_name (weight strategy
included) as the x-axis category.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from local.config import load_config
from local.utils.fits import WEIGHT_STRATEGIES, expand_fit_names, fit_name_for
from local.utils.general import get_eval_dir, get_plots_dir

# Fixed dataset -> color mapping, validated colorblind-safe for all-pairs
# scatter use (dataviz skill, references/palette.md). Order/colors stay
# fixed across gases so a dataset always gets the same color whether or
# not it's present in a given config.
DATASET_COLORS = {
    "AGAGE": "#2a78d6",
    "NOAA_insitu": "#eb6834",
    "NOAA_flask": "#1baf7a",
    "all datasets combined": "#4a3aa7",
}
REFERENCE_COLOR = "#d03b3b"
SPLIT_MARKERS = {"train": "s", "test": "o"}


def chi2_weight_strategy(config: dict) -> str | None:
    """Get the configured weight strategy that reports chi2, if any."""
    strategies = config.get("weight_strategies", list(WEIGHT_STRATEGIES))
    for name in strategies:
        if WEIGHT_STRATEGIES[name].report_chi2:
            return name
    return None


def load_chi2_rows(
    eval_dir: Path, fit_bases: list[str], weight_strategy: str
) -> pd.DataFrame:
    """Concatenated eval rows for the given weight strategy's variant of each fit."""
    frames = []
    for base in fit_bases:
        path = eval_dir / f"{fit_name_for(base, weight_strategy)}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df["fit_base"] = base
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_eval_rows(eval_dir: Path, fit_names: list[str]) -> pd.DataFrame:
    """Concatenated eval rows for each fit_name's CSV (already has a fit_name col)."""
    frames = []
    for fit_name in fit_names:
        path = eval_dir / f"{fit_name}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def plot_metric(  # noqa: PLR0913
    df: pd.DataFrame,
    metric: str,
    x_column: str,
    x_categories: list[str],
    title: str,
    plots_dir: Path,
    save_name: str,
    y_log: bool = False,
    reference: float | None = None,
    title_fontsize: float | None = None,
    xtick_fontsize: float | None = None,
    ylabel_fontsize: float | None = None,
    ytick_fontsize: float | None = None,
    legend_fontsize: float | None = None,
    legend_marker_size: float = 8,
    marker_size: float = 70,
) -> None:
    """Scatter of `metric` across x_categories (read from x_column).

    One point per (x category, dataset, split): color is the dataset,
    marker is train (square) vs test (circle). If reference is given, a
    red line marks it. Every *_fontsize/marker_size knob defaults to
    matplotlib's usual sizes when left unset, so callers that want a
    larger-text "presentation" version (see the *_presentation_{gas}
    plots) can raise them without affecting the regular summary plots.
    """
    df = df[df[metric].notna()]
    if df.empty:
        print(f"No {metric} values found, skipping plot: {save_name}")
        return

    datasets = [d for d in DATASET_COLORS if d in df["dataset"].unique()]
    offsets = {d: (i - (len(datasets) - 1) / 2) * 0.15 for i, d in enumerate(datasets)}

    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(x_categories)), 5))

    for _, row in df.iterrows():
        if row[x_column] not in x_categories or row["dataset"] not in offsets:
            continue
        x = x_categories.index(row[x_column]) + offsets[row["dataset"]]
        ax.scatter(
            x,
            row[metric],
            color=DATASET_COLORS[row["dataset"]],
            marker=SPLIT_MARKERS[row["split"]],
            s=marker_size,
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )

    if reference is not None:
        ax.axhline(
            reference, color=REFERENCE_COLOR, linestyle="--", linewidth=1.5, zorder=2
        )

    if y_log:
        ax.set_yscale("log")
    ax.set_xticks(range(len(x_categories)))
    ax.set_xticklabels(x_categories, rotation=30, ha="right", fontsize=xtick_fontsize)
    ax.set_ylabel(metric, fontsize=ylabel_fontsize)
    ax.set_title(title, fontsize=title_fontsize)
    ax.grid(True, axis="y", color="#e1e0d9", linewidth=0.8, zorder=0)
    if ytick_fontsize is not None:
        ax.tick_params(axis="y", labelsize=ytick_fontsize)

    color_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=DATASET_COLORS[d],
            markersize=legend_marker_size,
            label=d,
        )
        for d in datasets
    ]
    shape_handles = [
        plt.Line2D(
            [0],
            [0],
            marker=m,
            color="none",
            markerfacecolor="gray",
            markersize=legend_marker_size,
            label=s,
        )
        for s, m in SPLIT_MARKERS.items()
    ]
    color_legend = ax.legend(
        handles=color_handles,
        title="Dataset",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        fontsize=legend_fontsize,
        title_fontsize=legend_fontsize,
    )
    ax.add_artist(color_legend)
    shape_legend = ax.legend(
        handles=shape_handles,
        title="Split",
        loc="lower left",
        bbox_to_anchor=(1.02, 0),
        fontsize=legend_fontsize,
        title_fontsize=legend_fontsize,
    )

    fig.savefig(
        plots_dir / f"{save_name}.png",
        dpi=300,
        bbox_inches="tight",
        bbox_extra_artists=[color_legend, shape_legend],
    )
    plt.close(fig)


def plot_metrics_column(  # noqa: PLR0913
    df: pd.DataFrame,
    x_categories: list[str],
    gas: str,
    plots_dir: Path,
    save_name: str,
    title_fontsize: float = 16,
    xtick_fontsize: float = 12,
    ylabel_fontsize: float | None = None,
    ytick_fontsize: float | None = None,
    legend_fontsize: float | None = None,
    legend_marker_size: float = 8,
    marker_size: float = 70,
) -> None:
    """RMSE, R2, MAE stacked in a single column, one subplot each, sharing
    the fit-name x-axis.

    Fit names are only labeled on the bottom subplot, since all three
    share the same x-axis categories. Title and (bottom) x-axis tick
    label fonts are enlarged for readability by default; every
    *_fontsize/marker_size knob can be raised further for a
    larger-text "presentation" version (see metrics_summary_presentation_
    {gas}) without affecting the regular summary plot. Both legends
    (dataset color, train/test marker) are drawn once for the whole
    figure -- horizontally, on one line at the bottom -- rather than
    once per subplot.
    """
    metrics = [
        ("rmse", "RMSE", None),
        ("r2", "R2", 1.0),
        ("mae", "MAE", None),
    ]

    datasets = [d for d in DATASET_COLORS if d in df["dataset"].unique()]
    offsets = {d: (i - (len(datasets) - 1) / 2) * 0.15 for i, d in enumerate(datasets)}

    width = max(8, 1.8 * len(x_categories))
    fig, axes = plt.subplots(
        len(metrics), 1, figsize=(width, 4.5 * len(metrics)), squeeze=False
    )
    axes = axes[:, 0]

    for ax, (metric, label, reference) in zip(axes, metrics, strict=True):
        sub = df[df[metric].notna()]
        for _, row in sub.iterrows():
            if row["fit_name"] not in x_categories or row["dataset"] not in offsets:
                continue
            x = x_categories.index(row["fit_name"]) + offsets[row["dataset"]]
            ax.scatter(
                x,
                row[metric],
                color=DATASET_COLORS[row["dataset"]],
                marker=SPLIT_MARKERS[row["split"]],
                s=marker_size,
                edgecolor="white",
                linewidth=0.6,
                zorder=3,
            )

        if reference is not None:
            ax.axhline(
                reference,
                color=REFERENCE_COLOR,
                linestyle="--",
                linewidth=1.5,
                zorder=2,
            )

        ax.set_xticks(range(len(x_categories)))
        ax.set_xticklabels([])
        ax.set_ylabel(label, fontsize=ylabel_fontsize)
        ax.set_title(f"{label} across fits ({gas})", fontsize=title_fontsize)
        ax.grid(True, axis="y", color="#e1e0d9", linewidth=0.8, zorder=0)
        if ytick_fontsize is not None:
            ax.tick_params(axis="y", labelsize=ytick_fontsize)

    axes[-1].set_xticklabels(
        x_categories, rotation=30, ha="right", fontsize=xtick_fontsize
    )

    color_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=DATASET_COLORS[d],
            markersize=legend_marker_size,
            label=d,
        )
        for d in datasets
    ]
    shape_handles = [
        plt.Line2D(
            [0],
            [0],
            marker=m,
            color="none",
            markerfacecolor="gray",
            markersize=legend_marker_size,
            label=s,
        )
        for s, m in SPLIT_MARKERS.items()
    ]

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    dataset_legend = fig.legend(
        handles=color_handles,
        title="Dataset",
        loc="lower center",
        bbox_to_anchor=(0.3, 0),
        ncol=len(color_handles),
        fontsize=legend_fontsize,
        title_fontsize=legend_fontsize,
    )
    split_legend = fig.legend(
        handles=shape_handles,
        title="Split",
        loc="lower center",
        bbox_to_anchor=(0.75, 0),
        ncol=len(shape_handles),
        fontsize=legend_fontsize,
        title_fontsize=legend_fontsize,
    )

    fig.savefig(
        plots_dir / f"{save_name}.png",
        dpi=300,
        bbox_inches="tight",
        bbox_extra_artists=[dataset_legend, split_legend],
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    gas = config["gas"]
    eval_dir = get_eval_dir(gas)
    plots_dir = get_plots_dir(gas, "fit")

    # RMSE / R2 / MAE: reported by every fit, so the x-axis is the full
    # fit_name (weight strategy included). ml is excluded, matching the
    # chi2 plots below.
    fit_names = [f for f in expand_fit_names(config) if f != "ml"]
    metric_df = load_eval_rows(eval_dir, fit_names)
    if metric_df.empty:
        print(f"No eval data found for {gas}, run `make fit` first")
    else:
        plot_metric(
            metric_df,
            "rmse",
            "fit_name",
            fit_names,
            f"RMSE across fits ({gas})",
            plots_dir,
            f"rmse_summary_{gas}",
        )
        plot_metric(
            metric_df,
            "r2",
            "fit_name",
            fit_names,
            f"R2 across fits ({gas})",
            plots_dir,
            f"r2_summary_{gas}",
            reference=1.0,
        )
        plot_metric(
            metric_df,
            "mae",
            "fit_name",
            fit_names,
            f"MAE across fits ({gas})",
            plots_dir,
            f"mae_summary_{gas}",
        )
        plot_metrics_column(
            metric_df, fit_names, gas, plots_dir, f"metrics_summary_{gas}"
        )
        std_weight_fit_names = [f for f in fit_names if f.endswith("_std_weight")]
        if std_weight_fit_names:
            plot_metrics_column(
                metric_df,
                std_weight_fit_names,
                gas,
                plots_dir,
                f"metrics_summary_std_weight_{gas}",
            )

        # Presentation versions: "all datasets combined" only (train/test),
        # with larger fonts/markers for slide readability. Not referenced
        # from make_report.py -- generated alongside the regular summary
        # plots for whoever needs them.
        combined_df = metric_df[metric_df["dataset"] == "all datasets combined"]
        if combined_df.empty:
            print(f"No 'all datasets combined' eval data found for {gas}")
        else:
            presentation_kwargs = {
                "title_fontsize": 24,
                "xtick_fontsize": 16,
                "ylabel_fontsize": 18,
                "ytick_fontsize": 14,
                "legend_fontsize": 14,
                "legend_marker_size": 14,
                "marker_size": 200,
            }
            plot_metric(
                combined_df,
                "rmse",
                "fit_name",
                fit_names,
                f"RMSE across fits ({gas}, all datasets combined)",
                plots_dir,
                f"rmse_summary_presentation_{gas}",
                **presentation_kwargs,
            )
            plot_metric(
                combined_df,
                "r2",
                "fit_name",
                fit_names,
                f"R2 across fits ({gas}, all datasets combined)",
                plots_dir,
                f"r2_summary_presentation_{gas}",
                reference=1.0,
                **presentation_kwargs,
            )
            plot_metric(
                combined_df,
                "mae",
                "fit_name",
                fit_names,
                f"MAE across fits ({gas}, all datasets combined)",
                plots_dir,
                f"mae_summary_presentation_{gas}",
                **presentation_kwargs,
            )
            plot_metrics_column(
                combined_df,
                fit_names,
                gas,
                plots_dir,
                f"metrics_summary_presentation_{gas}",
                **presentation_kwargs,
            )
            if std_weight_fit_names:
                plot_metrics_column(
                    combined_df,
                    std_weight_fit_names,
                    gas,
                    plots_dir,
                    f"metrics_summary_presentation_std_weight_{gas}",
                    **presentation_kwargs,
                )

    # chi2_red / chi2_red_sat: only one weight strategy reports these, so
    # it's left out of the x-axis (fit base name only).
    weight_strategy = chi2_weight_strategy(config)
    if weight_strategy is None:
        print(f"No chi2-reporting weight strategy configured for {gas}, skipping")
    else:
        fit_bases = [f for f in config["fits"] if f != "ml"]
        chi2_df = load_chi2_rows(eval_dir, fit_bases, weight_strategy)
        if chi2_df.empty:
            print(f"No chi2 eval data found for {gas}, run `make fit` first")
        else:
            label_suffix = WEIGHT_STRATEGIES[weight_strategy].label_suffix
            plot_metric(
                chi2_df,
                "chi2_red",
                "fit_base",
                fit_bases,
                f"chi2_red across fits ({gas}){label_suffix}",
                plots_dir,
                f"chi2_red_summary_{gas}",
                y_log=True,
                reference=1.0,
            )
            chi2_sat_label_suffix = label_suffix.replace(", no coverage", "")
            plot_metric(
                chi2_df,
                "chi2_red_sat",
                "fit_base",
                fit_bases,
                f"chi2_red_sat across fits ({gas}){chi2_sat_label_suffix}",
                plots_dir,
                f"chi2_red_sat_summary_{gas}",
                y_log=True,
                reference=1.0,
                title_fontsize=24,
                xtick_fontsize=13,
            )

            # Presentation versions: "all datasets combined" only, with
            # larger fonts/markers for slide readability (see the
            # rmse/r2/mae *_presentation_{gas} plots above).
            chi2_combined_df = chi2_df[chi2_df["dataset"] == "all datasets combined"]
            if chi2_combined_df.empty:
                print(f"No 'all datasets combined' chi2 eval data found for {gas}")
            else:
                chi2_presentation_kwargs = {
                    "title_fontsize": 24,
                    "xtick_fontsize": 16,
                    "ylabel_fontsize": 18,
                    "ytick_fontsize": 14,
                    "legend_fontsize": 14,
                    "legend_marker_size": 14,
                    "marker_size": 200,
                }
                plot_metric(
                    chi2_combined_df,
                    "chi2_red",
                    "fit_base",
                    fit_bases,
                    rf"Reduced $\chi^2$ across fits ({gas})",
                    plots_dir,
                    f"chi2_red_summary_presentation_{gas}",
                    y_log=True,
                    reference=1.0,
                    **chi2_presentation_kwargs,
                )
                plot_metric(
                    chi2_combined_df,
                    "chi2_red_sat",
                    "fit_base",
                    fit_bases,
                    rf"Reduced $\chi^2$ across fits ({gas})",
                    plots_dir,
                    f"chi2_red_sat_summary_presentation_{gas}",
                    y_log=True,
                    reference=1.0,
                    **chi2_presentation_kwargs,
                )

    print(f"Plots written to {plots_dir}")
