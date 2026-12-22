"""SARIMA forecasting for monthly NRW accident counts.

The upstream notebook (6.7) read 2022 and 2023 accident files from a local
Windows path. Those files are not part of this repository, so the SARIMA model
cannot be estimated honestly from 2024 alone (12 monthly points is less than
two seasonal cycles). This stage therefore checks availability first:

* if at least 24 consecutive monthly observations are present, fit
  SARIMA(1,0,1)(1,1,1,12) (the specification chosen upstream from ACF/PACF),
  forecast 12 months, and save the forecast + plot;
* otherwise write a clear skip report and exit gracefully.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .config import Paths
from .plotting import save_figure
from .timeseries import MIN_MONTHS_FOR_SEASONALITY, load_nrw_monthly

LOGGER = logging.getLogger("road_accident_analysis.forecast")

ORDER = (1, 0, 1)
SEASONAL_ORDER = (1, 1, 1, 12)
FORECAST_HORIZON = 12


def run_forecast(paths: Paths, logger: logging.Logger | None = None) -> dict:
    """Fit the SARIMA model when enough monthly history exists; else skip."""
    log = logger or LOGGER
    series_result = load_nrw_monthly(paths)
    monthly = series_result.monthly

    if series_result.n_months < MIN_MONTHS_FOR_SEASONALITY:
        reason = (
            f"SARIMA forecast skipped: only {series_result.n_months} monthly observations "
            f"(years: {series_result.available_years}) are available; at least "
            f"{MIN_MONTHS_FOR_SEASONALITY} months are required. Missing accident files for: "
            f"{series_result.missing_expected_years or 'unknown years'}. "
            "Place Unfallorte2022_LinRef.csv and Unfallorte2023_LinRef.csv under data/raw/ "
            "(or data/csv/) and rerun the forecast stage to enable it."
        )
        log.warning(reason)
        skip_path = paths.reports_dir / "forecast_skipped.md"
        skip_path.write_text(f"# Forecast stage skipped\n\n{reason}\n", encoding="utf-8")
        return {"status": "skipped", "reason": reason, "outputs": {"skip_note": skip_path}}

    log.info("Fitting SARIMA%s%s on %d monthly observations", ORDER, SEASONAL_ORDER, series_result.n_months)
    model = SARIMAX(monthly["accidents"], order=ORDER, seasonal_order=SEASONAL_ORDER)
    results = model.fit(disp=False)
    forecast = results.get_forecast(steps=FORECAST_HORIZON)
    mean = forecast.predicted_mean
    ci = forecast.conf_int()

    forecast_frame = pd.DataFrame(
        {
            "date": mean.index,
            "forecast_accidents": mean.to_numpy(),
            "lower_ci": ci.iloc[:, 0].to_numpy(),
            "upper_ci": ci.iloc[:, 1].to_numpy(),
        }
    )
    forecast_frame.to_csv(paths.tables_dir / "nrw_accident_forecast.csv", index=False)
    (paths.reports_dir / "sarima_summary.txt").write_text(str(results.summary()), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(monthly.index, monthly["accidents"], label="Observed", color="#1f77b4")
    ax.plot(mean.index, mean, label="Forecast", color="#d62728")
    ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], color="#d62728", alpha=0.2, label="95% CI")
    ax.set_title("12-month SARIMA accident forecast for NRW")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of accidents")
    ax.legend()
    save_figure(fig, paths.figures_dir / "nrw_accident_forecast.png")

    return {
        "status": "ok",
        "outputs": {
            "forecast_csv": paths.tables_dir / "nrw_accident_forecast.csv",
            "forecast_png": paths.figures_dir / "nrw_accident_forecast.png",
            "model_summary": paths.reports_dir / "sarima_summary.txt",
        },
        "n_months": series_result.n_months,
    }