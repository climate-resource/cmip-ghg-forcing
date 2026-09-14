"""

Generate a LaTeX/PDF report summarizing the pipeline outputs for a gas:

raw-data plots, ground/satellite pairing plots, and fit-result plots.

Runs standalone: it only reads the config and whatever plot/eval files
already exist under results/<gas>/, it does not re-run any other part
of the pipeline. If an expected plot or eval CSV is missing, an empty
placeholder is shown in its place instead of failing.

"""

import argparse
import subprocess
from pathlib import Path

import pandas as pd
import xarray as xr

from local.config import load_config
from local.utils.fits import WEIGHT_STRATEGIES, expand_fit_names, split_fit_name
from local.utils.general import (
    EVAL_DIR,
    PLOTS_DIR,
    REPORT_DIR,
    SAT_DIR,
    get_agage_files,
    get_noaa_flask_files,
    get_noaa_gb_files,
    get_sat_filename_stem,
)

DATASET_LABELS = {
    "AGAGE": "AGAGE",
    "NOAA_insitu": "NOAA in-situ",
    "NOAA_flask": "NOAA flask",
}

# Labels for base fit families. The weight strategy (see local.utils.fits)
# contributes its own label_suffix, e.g. "Linear fit" + " (uncertainty-weighted)"
# for fit_name "linear_unc_weight".
FIT_LABELS = {
    "linear": "Linear fit",
    "linear_lat": "Linear fit with latitude dependence",
    "nonlinear_lat": "Non-linear fit with latitude dependence",
    "linear_seasonal": "Linear fit with seasonal dependence",
    "linear_seasonal_lat": "Linear fit with seasonal and latitude dependence",
    "ml": "Machine learning fit (random forest)",
}


def fit_label(fit_name: str) -> str:
    """Human-readable label for an expanded fit_name, e.g. "linear_unc_weight"."""
    base_name, weight_strategy = split_fit_name(fit_name)
    label = FIT_LABELS.get(base_name, base_name)
    return label + WEIGHT_STRATEGIES[weight_strategy].label_suffix


# For each ground dataset: (file getter, variable names to document). Variable
# names match the args passed to collocate_ground_satellite/
# collocate_flask_ground_satellite in the corresponding pair_selection_*.py.
GROUND_DATASET_VARIABLES = {
    "AGAGE": (get_agage_files, ["mf", "mf_variability"]),
    "NOAA_insitu": (get_noaa_gb_files, ["value", "value_std_dev"]),
    "NOAA_flask": (get_noaa_flask_files, ["value", "value_unc"]),
}

VARIABLE_ROLES = {
    "mf": "Ground value",
    "mf_variability": "Ground uncertainty (sigma_ground)",
    "value": "Ground value",
    "value_std_dev": "Ground uncertainty (sigma_ground)",
    "value_unc": "Ground uncertainty (sigma_ground)",
}


def humanize_long_name(long_name: str) -> str:
    """NOAA long_names are snake_case (e.g. "measured_mole_fraction..."); AGAGE's

    are already prose. Only reformat the snake_case ones.
    """
    if "_" in long_name and " " not in long_name:
        return long_name.replace("_", " ")
    return long_name


def variable_metadata_rows(config: dict) -> list[dict]:
    """One row per variable read from the raw data files and used downstream.

    Reads attrs (units, long_name) from the first available file per
    dataset, since these are stable per data source. Datasets/files that
    aren't available are silently skipped, consistent with figure_block's
    handling of missing plots.
    """
    gas = config["gas"]
    rows = []

    for dataset in config["ground_datasets"]:
        getter, var_names = GROUND_DATASET_VARIABLES[dataset]
        files = getter(gas)
        if not files:
            continue
        obs = xr.open_dataset(files[0])
        for var in var_names:
            if var not in obs:
                continue
            attrs = obs[var].attrs
            rows.append(
                {
                    "dataset": DATASET_LABELS[dataset],
                    "variable": var,
                    "units": attrs.get("units") or "--",
                    "description": humanize_long_name(attrs.get("long_name") or "--"),
                    "role": VARIABLE_ROLES.get(var, "--"),
                }
            )
        obs.close()

    sat_path = SAT_DIR / f"{get_sat_filename_stem(gas)}.nc"
    if sat_path.exists():
        sat = xr.open_dataset(sat_path)
        for var, role in [
            (f"x{gas}", "Satellite value"),
            (f"x{gas}_stderr", "Satellite uncertainty"),
        ]:
            if var not in sat:
                continue
            attrs = sat[var].attrs
            rows.append(
                {
                    "dataset": "OBS4MIPs",
                    "variable": var,
                    "units": attrs.get("units") or "--",
                    "description": humanize_long_name(attrs.get("long_name") or "--"),
                    "role": role,
                }
            )
        sat.close()

    return rows


def variable_table_block(config: dict) -> str:
    """LaTeX table of variable name, units, and metadata for all variables

    used downstream in pairing/fitting (including the uncertainty
    variables), one row per (dataset, variable).
    """
    rows = variable_metadata_rows(config)
    if not rows:
        return "No variable metadata found.\n"

    header = r"Dataset & Variable & Units & Description & Role \\ \hline"
    rows_tex = []
    for r in rows:
        row = [
            escape_latex(r["dataset"]),
            latex_command("texttt", escape_latex(r["variable"])),
            escape_latex(r["units"]),
            escape_latex(r["description"]),
            escape_latex(r["role"]),
        ]
        rows_tex.append(" & ".join(row) + r" \\")

    col_spec = "ll l >{\\raggedright\\arraybackslash}p{5.5cm} >{\\raggedright\\arraybackslash}p{3cm}"  # noqa: E501
    return (
        "\\begingroup\\footnotesize\n"
        f"\\begin{{longtable}}{{{col_spec}}}\n"
        f"{header}\n" + "\n".join(rows_tex) + "\n"
        "\\end{longtable}\n"
        "\\endgroup\n"
    )


# (filename stem template, caption) pairs for the raw-data section, per dataset.
RAW_PLOTS = {
    "AGAGE": [
        ("AGAGE_gb_trends_{gas}", "AGAGE trends"),
        ("AGAGE_gb_locations_{gas}", "AGAGE station locations"),
        ("AGAGE_gb_zonal_trends_{gas}", "AGAGE zonal trends"),
    ],
    "NOAA_insitu": [
        ("NOAA_gb_trends_{gas}", "NOAA in-situ trends"),
        ("NOAA_gb_locations_{gas}", "NOAA in-situ station locations"),
        ("NOAA_gb_zonal_trends_{gas}", "NOAA in-situ zonal trends"),
    ],
    "NOAA_flask": [
        ("NOAA_flask_trends_{gas}", "NOAA flask trends"),
        ("NOAA_flask_stationary_locations_{gas}", "NOAA flask station locations"),
        ("NOAA_flask_trajectories_{gas}", "NOAA flask trajectories"),
        ("NOAA_flasl_zonal_trends_{gas}", "NOAA flask zonal trends"),
    ],
}

# (filename stem template, caption) pairs for the OBS4MIPs satellite raw data.
SATELLITE_RAW_PLOTS = [
    ("OBS4MIPs_zonal_{gas}", "OBS4MIPs zonal-mean trend"),
    ("OBS4MIPs_stderr_{gas}", "OBS4MIPs zonal-mean standard error"),
]


def escape_latex(text: str) -> str:
    """Escape characters LaTeX treats specially in ordinary text."""
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
    }
    for char, escaped in replacements.items():
        text = text.replace(char, escaped)
    return text


def latex_command(name: str, content: str) -> str:
    r"""`\name{content}`, e.g. latex_command("section", "Intro") -> \section{Intro}."""
    return f"\\{name}{{{content}}}"


def figure_block(plots_dir: Path, stem: str, caption: str) -> str:
    """LaTeX for one figure. An empty placeholder if the plot file is missing."""
    path = plots_dir / f"{stem}.png"
    caption_tex = escape_latex(caption)

    if path.exists():
        graphic = latex_command(
            "includegraphics[width=0.8\\textwidth]", str(path.resolve())
        )
        body = f"\\centering\n{graphic}\n"
    else:
        missing_name = escape_latex(f"{stem}.png")
        placeholder_text = "Plot not found: " + latex_command("texttt", missing_name)
        box = latex_command(
            "parbox[c][6cm][c]{0.8\\textwidth}", f"\\centering {placeholder_text}"
        )
        body = f"\\centering\n\\fbox{{{box}}}\n"
        caption_tex += " (missing)"

    caption_cmd = latex_command("caption", caption_tex)
    return f"\\begin{{figure}}[h]\n{body}{caption_cmd}\n\\end{{figure}}\n"


def _read_eval_frames(eval_dir: Path, fits: list[str]) -> pd.DataFrame | None:
    """Concatenated eval CSVs for the given fits, with fit_name humanized."""
    frames = [
        pd.read_csv(eval_dir / f"{f}.csv")
        for f in fits
        if (eval_dir / f"{f}.csv").exists()
    ]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["fit_name"] = df["fit_name"].map(fit_label)
    return df


def eval_table_block(eval_dir: Path, fits: list[str]) -> str:
    """LaTeX table of RMSE/R2/MAE across all fits for this gas.

    Chi2_red/chi2_red_sat are only meaningful (and only computed) for the
    unc_weight fits -- see chi2_table_block for those.
    """
    df = _read_eval_frames(eval_dir, fits)
    if df is None:
        return "No evaluation metrics found.\n"

    header = " & ".join(["Fit", "Dataset", "Split", "RMSE", "R2", "MAE", "N"])
    header += r" \\ \hline"

    rows_tex = []
    for _, r in df.iterrows():
        row = [
            escape_latex(str(r["fit_name"])),
            escape_latex(str(r["dataset"])),
            escape_latex(str(r["split"])),
            f"{r['rmse']:.3e}",
            f"{r['r2']:.4f}",
            f"{r['mae']:.3e}",
            str(int(r["n_points"])),
        ]
        rows_tex.append(" & ".join(row) + r" \\")

    col_spec = ">{\\raggedright\\arraybackslash}p{3.2cm}llrrrr"
    return (
        "\\begingroup\\footnotesize\n"
        f"\\begin{{longtable}}{{{col_spec}}}\n"
        f"{header}\n" + "\n".join(rows_tex) + "\n"
        "\\end{longtable}\n"
        "\\endgroup\n"
    )


def chi2_table_block(eval_dir: Path, fits: list[str]) -> str:
    """LaTeX table of chi2_red and chi2_red_sat, for fits that report them.

    chi2_red measures residuals against sigma_ground alone; chi2_red_sat
    against sigma_ground and sigma_satellite combined in quadrature, since
    the satellite predictor has retrieval uncertainty of its own.
    """
    df = _read_eval_frames(eval_dir, fits)
    if df is None or "chi2_red" not in df.columns:
        return "No chi2_red metrics found.\n"

    df = df[df["chi2_red"].notna()]
    if df.empty:
        return "No chi2_red metrics found.\n"

    header = " & ".join(
        ["Fit", "Dataset", "Split", "N", "Chi2\\_red", "Chi2\\_red\\_sat"]
    )
    header += r" \\ \hline"

    def chi2_cell(value) -> str:
        return "--" if pd.isna(value) else f"{value:.3e}"

    rows_tex = []
    for _, r in df.iterrows():
        row = [
            escape_latex(str(r["fit_name"])),
            escape_latex(str(r["dataset"])),
            escape_latex(str(r["split"])),
            str(int(r["n_points"])),
            chi2_cell(r.get("chi2_red")),
            chi2_cell(r.get("chi2_red_sat")),
        ]
        rows_tex.append(" & ".join(row) + r" \\")

    col_spec = ">{\\raggedright\\arraybackslash}p{3.2cm}llrrr"
    return (
        "\\begingroup\\footnotesize\n"
        f"\\begin{{longtable}}{{{col_spec}}}\n"
        f"{header}\n" + "\n".join(rows_tex) + "\n"
        "\\end{longtable}\n"
        "\\endgroup\n"
    )


def pairing_plots(dataset: str, gas: str):
    """(stem, caption) pairs for the pairing section, for one dataset."""
    label = DATASET_LABELS[dataset]
    return [
        (f"{dataset}_paired_scatter_{gas}", f"{label}: paired ground vs satellite"),
        (f"{dataset}_paired_map_{gas}", f"{label}: paired satellite data (map)"),
    ]


def fit_plots(fit_name: str, dataset_or_all: str, gas: str, label: str):
    """(stem, caption) pairs for the fit section, for one fit/dataset combination."""
    stem = f"fit_{fit_name}_{dataset_or_all}_{gas}"
    blocks = [(stem, f"{fit_label(fit_name)}: {label}")]
    base_name, _ = split_fit_name(fit_name)
    if base_name == "linear" and dataset_or_all == "all":
        blocks.append(
            (f"{stem}_by_lat", f"{fit_label(fit_name)}: {label}, colored by latitude")
        )
    return blocks


def build_report(config: dict, config_path: Path) -> str:  # noqa: PLR0915
    """Full LaTeX source for the report."""
    gas = config["gas"]
    datasets = config["ground_datasets"]
    fits = expand_fit_names(config)

    raw_dir = PLOTS_DIR / gas / "raw"
    pairing_dir = PLOTS_DIR / gas / "pairing"
    fit_dir = PLOTS_DIR / gas / "fit"

    dataset_list_tex = ", ".join(DATASET_LABELS[d] for d in datasets)
    fits_list_tex = ", ".join(fit_label(f) for f in fits)

    parts = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{graphicx}",
        r"\usepackage{hyperref}",
        r"\usepackage{array}",
        r"\usepackage{longtable}",
        # \FloatBarrier, keeps figures within their subsection
        r"\usepackage{placeins}",
        latex_command(
            "title", f"Evaluation of fit performance for {escape_latex(gas)}"
        ),
        r"\author{}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
    ]

    # Introduction
    parts.append(latex_command("section", "Introduction"))
    parts.append(
        "This report summarizes the input data, ground/satellite pairing, and fit "
        f"results for {escape_latex(gas)}, generated from config file "
        f"{latex_command('texttt', escape_latex(str(config_path)))}."
    )
    parts.append(r"\begin{itemize}")
    parts.append(r"\item " + latex_command("textbf", "Gas") + f": {escape_latex(gas)}")
    parts.append(
        r"\item "
        + latex_command("textbf", "Ground-based datasets")
        + f": {escape_latex(dataset_list_tex)}"
    )
    parts.append(
        r"\item "
        + latex_command("textbf", "Satellite data")
        + f": OBS4MIPs C3S Level 3 merged X{escape_latex(gas).upper()} product "
    )
    parts.append(
        r"\item "
        + latex_command("textbf", "Fits performed")
        + f": {escape_latex(fits_list_tex)}"
    )
    parts.append(r"\end{itemize}")

    # Variables used in calculations
    parts.append(latex_command("section", "Variables used in calculations"))
    parts.append(variable_table_block(config))
    parts.append(r"\FloatBarrier")

    # Data exploration
    parts.append(latex_command("section", "Data exploration"))
    for dataset in datasets:
        parts.append(latex_command("subsection", escape_latex(DATASET_LABELS[dataset])))
        for stem_template, caption in RAW_PLOTS[dataset]:
            stem = stem_template.format(gas=gas)
            parts.append(figure_block(raw_dir, stem, caption))
        parts.append(r"\FloatBarrier")

    parts.append(latex_command("subsection", "Satellite (OBS4MIPs)"))
    for stem_template, caption in SATELLITE_RAW_PLOTS:
        stem = stem_template.format(gas=gas)
        parts.append(figure_block(raw_dir, stem, caption))
    parts.append(r"\FloatBarrier")

    # Pairing
    parts.append(latex_command("section", "Pairing"))
    for dataset in datasets:
        parts.append(latex_command("subsection", escape_latex(DATASET_LABELS[dataset])))
        for stem, caption in pairing_plots(dataset, gas):
            parts.append(figure_block(pairing_dir, stem, caption))
        parts.append(r"\FloatBarrier")

    parts.append(latex_command("subsection", "Combined ground vs satellite"))
    parts.append(
        figure_block(
            pairing_dir,
            f"paired_scatter_by_dataset_{gas}",
            "Paired ground vs satellite data, all datasets combined "
            "(color-coded by dataset, opacity by measurement precision)",
        )
    )
    parts.append(
        figure_block(
            pairing_dir,
            f"paired_scatter_by_lat_{gas}",
            "Paired ground vs satellite data, all datasets combined "
            "(colored by latitude, opacity by measurement precision)",
        )
    )
    parts.append(
        figure_block(
            pairing_dir,
            f"paired_scatter_by_lat_multiplot_{gas}",
            "Paired ground vs satellite data by latitude, one panel per "
            "dataset (shared axes and color scale)",
        )
    )
    parts.append(
        figure_block(
            pairing_dir,
            f"paired_timeseries_{gas}",
            "Ground and satellite mixing ratios over time, all datasets combined",
        )
    )
    parts.append(r"\FloatBarrier")

    # Fit results
    parts.append(latex_command("section", "Fit results"))
    parts.append(latex_command("subsection", "Evaluation metrics"))
    parts.append(figure_block(fit_dir, f"rmse_summary_{gas}", "RMSE across fits"))
    parts.append(figure_block(fit_dir, f"r2_summary_{gas}", "R2 across fits"))
    parts.append(figure_block(fit_dir, f"mae_summary_{gas}", "MAE across fits"))
    parts.append(eval_table_block(EVAL_DIR / gas, fits))
    parts.append(r"\FloatBarrier")

    parts.append(latex_command("subsection", "Chi-squared evaluation"))
    parts.append(
        figure_block(
            fit_dir,
            f"chi2_red_summary_{gas}",
            "Chi2_red across fits, by dataset and split",
        )
    )
    parts.append(
        figure_block(
            fit_dir,
            f"chi2_red_sat_summary_{gas}",
            "Chi2_red_sat across fits, by dataset and split",
        )
    )
    parts.append(chi2_table_block(EVAL_DIR / gas, fits))
    parts.append(r"\FloatBarrier")

    for fit_name in fits:
        parts.append(latex_command("subsection", escape_latex(fit_label(fit_name))))
        for dataset in datasets:
            for stem, caption in fit_plots(
                fit_name, dataset, gas, DATASET_LABELS[dataset]
            ):
                parts.append(figure_block(fit_dir, stem, caption))
        for stem, caption in fit_plots(fit_name, "all", gas, "all datasets combined"):
            parts.append(figure_block(fit_dir, stem, caption))
        parts.append(r"\FloatBarrier")

    # Scaling
    parts.append(latex_command("section", "Scaling"))
    scaling_dir = PLOTS_DIR / gas / "scaling"
    for fit_name in fits:
        stem = f"OBS4MIPs_diff_{fit_name}_{gas}"
        caption = f"{fit_label(fit_name)}: scaled minus original (zonal mean)"
        parts.append(figure_block(scaling_dir, stem, caption))
    parts.append(r"\FloatBarrier")

    # Uncertainty comparison: only the std_weight fits get a Monte Carlo
    # propagated x{gas}_scaled_stderr, so only those have these plots.
    mc_fits = [f for f in fits if split_fit_name(f)[1] == "std_weight"]
    if mc_fits:
        parts.append(latex_command("section", "Uncertainty comparison"))
        parts.append(
            "Comparing the satellite's native retrieval uncertainty "
            f"({latex_command('texttt', escape_latex(f'x{gas}_stderr'))}) to the "
            "Monte Carlo-propagated uncertainty of the scaled output "
            f"({latex_command('texttt', escape_latex(f'x{gas}_scaled_stderr'))}), "
            "for fits run with the std-weighted strategy. Also shown: that Monte "
            "Carlo uncertainty rescaled by "
            f"{latex_command('texttt', escape_latex('sqrt(chi2_red_sat)'))} "
            f"({latex_command('texttt', escape_latex(f'x{gas}_scaled_stderr_rchi2'))}), "
            "which inflates it to also account for test-set residual scatter left "
            f"unexplained by {escape_latex('sigma_ground/sigma_satellite')} alone."
        )

        # Fit-independent, so shown once rather than once per fit.
        parts.append(latex_command("subsection", "Global mean trends"))
        parts.append(
            figure_block(
                scaling_dir,
                f"OBS4MIPs_uncertainty_trend_satellite_{gas}",
                "Satellite native uncertainty: global mean over time",
            )
        )
        parts.append(
            figure_block(
                scaling_dir,
                f"paired_uncertainty_trend_ground_{gas}",
                "Ground-based uncertainty (sigma_ground, all datasets "
                "combined): global mean over time",
            )
        )
        parts.append(
            figure_block(
                scaling_dir,
                f"paired_uncertainty_trend_ground_by_dataset_{gas}",
                "Ground-based uncertainty (sigma_ground) by dataset: "
                "global mean over time",
            )
        )
        parts.append(
            figure_block(
                scaling_dir,
                f"paired_value_uncertainty_bands_ground_satellite_{gas}",
                "Ground and satellite values with uncertainty bands, by "
                "dataset, global mean over time",
            )
        )
        parts.append(r"\FloatBarrier")

        for fit_name in mc_fits:
            parts.append(latex_command("subsection", escape_latex(fit_label(fit_name))))
            zonal_stem = f"OBS4MIPs_uncertainty_zonal_{fit_name}_{gas}"
            zonal_caption = (
                f"{fit_label(fit_name)}: scaled minus satellite uncertainty "
                "(zonal mean)"
            )
            parts.append(figure_block(scaling_dir, zonal_stem, zonal_caption))
            trend_stem = f"OBS4MIPs_uncertainty_trend_{fit_name}_{gas}"
            trend_caption = (
                f"{fit_label(fit_name)}: satellite vs scaled uncertainty "
                "(global mean over time)"
            )
            parts.append(figure_block(scaling_dir, trend_stem, trend_caption))
            scaled_trend_stem = f"OBS4MIPs_uncertainty_trend_scaled_{fit_name}_{gas}"
            scaled_trend_caption = (
                f"{fit_label(fit_name)}: scaled uncertainty, global mean over time"
            )
            parts.append(
                figure_block(scaling_dir, scaled_trend_stem, scaled_trend_caption)
            )
            rchi2_trend_stem = f"OBS4MIPs_uncertainty_trend_rchi2_{fit_name}_{gas}"
            rchi2_trend_caption = (
                f"{fit_label(fit_name)}: raw vs chi2_red_sat-calibrated scaled "
                "uncertainty, global mean over time"
            )
            parts.append(
                figure_block(scaling_dir, rchi2_trend_stem, rchi2_trend_caption)
            )
            sat_rchi2_zonal_stem = (
                f"OBS4MIPs_uncertainty_zonal_sat_rchi2_{fit_name}_{gas}"
            )
            sat_rchi2_zonal_caption = (
                f"{fit_label(fit_name)}: chi2_red_sat-calibrated scaled minus "
                "satellite uncertainty (zonal mean)"
            )
            parts.append(
                figure_block(scaling_dir, sat_rchi2_zonal_stem, sat_rchi2_zonal_caption)
            )
            sat_rchi2_trend_stem = (
                f"OBS4MIPs_uncertainty_trend_sat_rchi2_{fit_name}_{gas}"
            )
            sat_rchi2_trend_caption = (
                f"{fit_label(fit_name)}: satellite vs chi2_red_sat-calibrated "
                "scaled uncertainty (global mean over time)"
            )
            parts.append(
                figure_block(scaling_dir, sat_rchi2_trend_stem, sat_rchi2_trend_caption)
            )
            value_bands_stem = (
                f"paired_value_uncertainty_bands_ground_scaled_{fit_name}_{gas}"
            )
            value_bands_caption = (
                f"{fit_label(fit_name)}: ground and scaled satellite values with "
                "uncertainty bands (chi2_red_sat-calibrated), global mean over time"
            )
            parts.append(
                figure_block(scaling_dir, value_bands_stem, value_bands_caption)
            )
        parts.append(r"\FloatBarrier")

    parts.append(r"\end{document}")

    return "\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_config(config_path)
    gas = config["gas"]

    report_dir = REPORT_DIR / gas
    report_dir.mkdir(parents=True, exist_ok=True)

    tex_content = build_report(config, config_path)
    tex_path = report_dir / "report.tex"
    tex_path.write_text(tex_content)

    subprocess.run(["tectonic", tex_path.name], cwd=report_dir, check=True)  # noqa: S603, S607

    print(f"Report written to {report_dir / 'report.pdf'}")
