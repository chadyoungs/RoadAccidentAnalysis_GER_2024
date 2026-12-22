"""Simple linear regression tests for the two upstream hypotheses.

H1: Wet/damp/slippery road accident share is associated with the overall
    municipality accident rate per 100,000 residents.
H2: Twilight accident share is associated with the municipality accident rate.

The upstream notebooks fitted these on a corrupted 1,804-row municipality
table (severity labels were also reversed). We fit them on the rebuilt table
of all municipalities with a usable population, and repeat the fit on the
stable subset (>= 20 accidents) as a sensitivity check.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .config import DEFAULT_MIN_ACCIDENTS, Paths
from .plotting import save_figure

LOGGER = logging.getLogger("road_accident_analysis.regression")

HYPOTHESES: list[tuple[str, str, str]] = [
    ("H1", "wet_rate", "Wet/damp/slippery road share"),
    ("H2", "twilight_rate", "Twilight accident share"),
]


def fit_simple_regression(
    frame: pd.DataFrame,
    feature: str,
    target: str = "accidents_per_100k",
    *,
    test_size: float = 0.3,
    random_state: int = 0,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Fit y = a + b*x on a train/test split and return metrics and predictions."""
    data = frame[[feature, target]].replace([np.inf, -np.inf], np.nan).dropna()
    x = data[feature].to_numpy(dtype=float).reshape(-1, 1)
    y = data[target].to_numpy(dtype=float).reshape(-1, 1)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=random_state)
    model = LinearRegression()
    model.fit(x_train, y_train)

    pred_train = model.predict(x_train)
    pred_test = model.predict(x_test)

    metrics = {
        "n": int(len(data)),
        "slope": float(model.coef_.ravel()[0]),
        "intercept": float(model.intercept_.ravel()[0]),
        "pearson_r": float(data[feature].corr(data[target])),
        "train_r2": float(r2_score(y_train, pred_train)),
        "test_r2": float(r2_score(y_test, pred_test)),
        "train_mse": float(mean_squared_error(y_train, pred_train)),
        "test_mse": float(mean_squared_error(y_test, pred_test)),
        "train_rmse": float(np.sqrt(mean_squared_error(y_train, pred_train))),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred_test))),
    }
    predictions = pd.DataFrame(
        {
            "split": ["train"] * len(x_train) + ["test"] * len(x_test),
            feature: np.concatenate([x_train.ravel(), x_test.ravel()]),
            "actual": np.concatenate([y_train.ravel(), y_test.ravel()]),
            "predicted": np.concatenate([pred_train.ravel(), pred_test.ravel()]),
        }
    )
    return metrics, predictions


def _plot_regression(
    predictions: pd.DataFrame,
    metrics: dict[str, float],
    feature: str,
    title: str,
    out_path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, split, color in [(axes[0], "train", "#2ca02c"), (axes[1], "test", "#7f7f7f")]:
        subset = predictions[predictions["split"] == split]
        ax.scatter(subset[feature], subset["actual"], s=8, alpha=0.35, color=color)
        grid = np.linspace(subset[feature].min(), subset[feature].max(), 100).reshape(-1, 1)
        ax.plot(grid, metrics["intercept"] + metrics["slope"] * grid, color="#d62728", linewidth=2)
        r2_value = metrics[f"{split}_r2"]
        ax.set_title(f"{split.capitalize()} set — R² = {r2_value:.4f}")
        ax.set_xlabel(feature)
        ax.set_ylabel("Accidents per 100,000 residents")
    fig.suptitle(f"{title} (slope = {metrics['slope']:.2f})", y=1.02)
    save_figure(fig, out_path)


def run_regression(paths: Paths, logger: logging.Logger | None = None) -> pd.DataFrame:
    """Run both hypothesis tests on all valid municipalities and stable subset."""
    log = logger or LOGGER
    if not paths.municipality_level_file.exists():
        from .municipality import prepare_tables

        prepare_tables(paths, log)
    municipalities = pd.read_csv(paths.municipality_level_file, low_memory=False)
    municipalities = municipalities[municipalities["has_population"].astype(bool)].copy()

    samples = {
        "all_municipalities": municipalities,
        f"min_{DEFAULT_MIN_ACCIDENTS}_accidents": municipalities[
            municipalities["accident_count"] >= DEFAULT_MIN_ACCIDENTS
        ],
    }

    rows = []
    for hypothesis, feature, description in HYPOTHESES:
        for sample_name, sample in samples.items():
            metrics, predictions = fit_simple_regression(sample, feature)
            rows.append(
                {
                    "hypothesis": hypothesis,
                    "feature": feature,
                    "description": description,
                    "sample": sample_name,
                    **metrics,
                }
            )
            if sample_name == "all_municipalities":
                _plot_regression(
                    predictions,
                    metrics,
                    feature,
                    f"{hypothesis}: {description} vs municipality accident rate",
                    paths.figures_dir / f"regression_{feature}.png",
                )
                predictions.to_csv(paths.tables_dir / f"regression_predictions_{feature}.csv", index=False)
                log.info(
                    "%s (%s): slope=%.3f, train R2=%.4f, test R2=%.4f, n=%d",
                    hypothesis,
                    feature,
                    metrics["slope"],
                    metrics["train_r2"],
                    metrics["test_r2"],
                    metrics["n"],
                )

    results = pd.DataFrame(rows)
    results.to_csv(paths.tables_dir / "regression_results.csv", index=False)
    return results