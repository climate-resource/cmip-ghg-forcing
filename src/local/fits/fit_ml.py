"""

Machine learning fit

Fit a random forest regressor predicting ground directly from the
satellite value, latitude, and seasonality (sin/cos encoding of
month), weighted by paired["weight"], using scikit-learn.

Random forest was chosen as a simple, low-maintenance "first" ML
model for this kind of tabular regression: it needs no feature
scaling, handles non-linearities and interactions between satellite,
lat, and seasonality automatically (unlike the other fit_*.py scripts,
which each hand-pick a specific interaction), supports sample_weight
directly, and gives free feature-importance diagnostics. Unlike the
other fits, it does not force a multiplicative
ground = f(lat, season) * satellite structure -- the forest is free to
learn whatever relationship between the features and ground best fits
the (weighted) training data.

Run separately on each paired dataset, and once more on all of them
pooled together. Follows the same train/test split and evaluation
strategy as the other fit_*.py scripts (see
local.processing.utils_fits): fit on a training split, report weighted
RMSE/R2/MAE on both train and a held-out test split, and plot
performance on the test split only.

"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestRegressor

from local.config import load_config
from local.processing.utils import get_eval_dir, get_plots_dir, seasonal_angle
from local.processing.utils_fits import (
    RANDOM_STATE,
    build_eval_rows,
    evaluate,
    print_metrics,
    run_all_datasets,
    save_fit_result,
    split_paired,
)

FIT_NAME = "ml"
PAIRED_DIR = Path("data/paired")

FEATURE_NAMES = ["satellite", "lat", "sin", "cos"]


def build_features(paired: xr.Dataset):
    """Feature matrix: [satellite, lat, sin(angle), cos(angle)]."""
    sat = paired["satellite"].to_numpy()
    lat = paired["lat"].to_numpy()
    angle = seasonal_angle(paired["time"].to_numpy())
    return np.column_stack([sat, lat, np.sin(angle), np.cos(angle)])


def fit_ml(paired: xr.Dataset):
    """Fit a random forest regressor, weighted by paired["weight"].

    max_depth and min_samples_leaf are kept modest given how small some
    of these paired datasets are (NOAA_insitu has only ~170 points),
    to avoid the forest simply memorising the training data.
    """
    x = build_features(paired)
    y = paired["ground"].to_numpy()
    weight = paired["weight"].to_numpy()

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
    )
    model.fit(x, y, sample_weight=weight)
    return model


def predict(model: RandomForestRegressor, paired: xr.Dataset):
    """Predicted ground values from a fitted model."""
    return model.predict(build_features(paired))


def describe(params: tuple) -> str:
    """Human-readable description for the persisted fit result.

    Unlike the other fit_*.py scripts, the forest has no closed-form
    formula to report -- params here is just (model,).
    """
    return "Random forest regressor (satellite, lat, sin(month), cos(month) -> ground)"


def plot_fit(  # noqa: PLR0913
    paired: xr.Dataset,
    model: RandomForestRegressor,
    gas: str,
    title: str,
    save_file_name: str,
    plots_dir: Path,
):
    """Scatter plot of fitted vs observed ground values, with a 1:1 reference line.

    Point opacity is proportional to paired["weight"], so poorly-covered
    points fade out.
    """
    y = paired["ground"].to_numpy()
    alpha = paired["weight"].to_numpy()
    fitted = predict(model, paired)

    plt.scatter(y, fitted, alpha=alpha, label=f"paired data (n={len(y)})")

    lims = [min(y.min(), fitted.min()), max(y.max(), fitted.max())]
    plt.plot(lims, lims, "k--", label="1:1")

    plt.xlabel(f"Observed ground x{gas}")
    plt.ylabel(f"Fitted ground x{gas}")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(plots_dir / f"{save_file_name}.png", dpi=300)
    plt.close()


def fit_and_report(  # noqa: PLR0913
    paired: xr.Dataset, gas: str, name: str, save_file_name: str, plots_dir: Path
):
    """Split, fit, evaluate on train/test, and plot the test set."""
    train, test = split_paired(paired)
    model = fit_ml(train)

    train_metrics = evaluate(train["ground"], predict(model, train), train["weight"])
    test_metrics = evaluate(test["ground"], predict(model, test), test["weight"])
    importances = ", ".join(
        f"{n}={i:.3f}" for n, i in zip(FEATURE_NAMES, model.feature_importances_)
    )

    print(f"{name}: Random Forest fit")
    print(f"  feature importances: {importances}")
    print_metrics("train", train_metrics)
    print_metrics("test", test_metrics)

    plot_fit(
        test,
        model,
        gas,
        f"Random forest fit: {name} ({gas}, test set)",
        save_file_name,
        plots_dir,
    )

    return build_eval_rows(name, train, train_metrics, test, test_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    gas = config["gas"]

    if FIT_NAME not in config["fits"]:
        print(f"{FIT_NAME} not in fits for this config, skipping")
        raise SystemExit(0)

    paired_datasets = {}
    for name in config["ground_datasets"]:
        path = PAIRED_DIR / f"{name}_{gas}_paired.nc"
        if path.exists():
            paired_datasets[name] = xr.open_dataset(path)
        else:
            print(f"No paired data at {path}, skipping {name}")

    if not paired_datasets:
        print(f"No paired data available for {gas}, skipping {FIT_NAME} fit")
        raise SystemExit(0)

    plots_dir = get_plots_dir(gas, "fit")
    run_all_datasets(FIT_NAME, gas, paired_datasets, plots_dir, get_eval_dir(gas), fit_and_report)

    combined = xr.concat(paired_datasets.values(), dim="points")
    save_fit_result(gas, FIT_NAME, fit_ml, predict, describe, combined)
