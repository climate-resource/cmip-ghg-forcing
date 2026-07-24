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

from local.config import load_config
from local.utils.fits import WEIGHT_STRATEGIES, expand_fit_names, split_fit_name
from local.utils.general import EVAL_DIR, PLOTS_DIR, REPORT_DIR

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


def eval_table_block(eval_dir: Path, fits: list[str]) -> str:
    """LaTeX table of eval metrics across all fits for this gas"""
    frames = [
        pd.read_csv(eval_dir / f"{f}.csv")
        for f in fits
        if (eval_dir / f"{f}.csv").exists()
    ]
    if not frames:
        return "No evaluation metrics found.\n"

    df = pd.concat(frames, ignore_index=True)
    df["fit_name"] = df["fit_name"].map(fit_label)
    has_chi2 = "chi2_red" in df.columns

    header_cols = ["Fit", "Dataset", "Split", "RMSE", "R2", "MAE", "N"]
    if has_chi2:
        header_cols.append("Chi2\\_red")
    header = " & ".join(header_cols) + r" \\ \hline"

    def chi2_cell(value) -> str:
        return "--" if pd.isna(value) else f"{value:.3e}"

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
        if has_chi2:
            row.append(chi2_cell(r.get("chi2_red")))
        rows_tex.append(" & ".join(row) + r" \\")

    base_col_spec = ">{\\raggedright\\arraybackslash}p{3.2cm}llrrrr"
    col_spec = base_col_spec + ("r" if has_chi2 else "")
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


def build_report(config: dict, config_path: Path) -> str:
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

    # Input data visualization
    parts.append(latex_command("section", "Input data visualization"))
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

    # Fit results
    parts.append(latex_command("section", "Fit results"))
    parts.append(latex_command("subsection", "Evaluation metrics"))
    parts.append(eval_table_block(EVAL_DIR / gas, fits))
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
