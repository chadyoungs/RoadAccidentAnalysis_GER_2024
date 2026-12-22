"""Time-series analysis for North Rhine-Westphalia (NRW) accident counts.

The upstream notebooks analysed NRW because it is the largest and most densely
populated federal state. The 2024 file is the only raw accident file shipped
with the repository; the upstream forecasting notebook additionally required
2022 and 2023 files that are not present, which is why several cells never ran.
This module:

* computes 2024 intraday / weekday / monthly cycles (always available);
* runs an ADF test on the monthly series (with an explicit small-sample caveat);
* performs seasonal decomposition and multi-year analysis only when at least
  24 consecutive monthly observations are available, and otherwise records a
  clear skip reason instead of failing.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

from .config import DAY_OF_WEEK_LABELS, Paths, discover_accident_files
from .data import load_clean_accidents
from .plotting import save_figure

LOGGER = logging.getLogger("road_accident_analysis.timeseries")

NRW_STATE_CODE = 5
MIN_MONTHS_FOR_SEASONALITY = 24


@dataclass
class MonthlySeries:
    monthly: pd.DataFrame
    available_years: list[int]
    files_used: list[Path] = field(default_factory=list)
    missing_expected_years: list[int] = field(default_factory=list)

    @property
    def n_months(self) -> int:
        return int(len(self.monthly))


def _year_from_filename(path: Path) -> int | None:
    match = re.search(r"Unfallorte(\d{4})", path.name)
    return int(match.group(1)) if match else None


def _read_year_months(path: Path) -> pd.DataFrame:
    try:
        raw = pd.read_csv(
            path,
            sep=";",
            decimal=",",
            encoding="utf-8-sig",
            usecols=lambda c: c.strip().lstrip("\ufeff") in {"ULAND", "UMONAT", "UJAHR"},
            low_memory=False,
        )
    except ValueError:
        raw = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig", low_memory=False)
        raw = raw[[c for c in ["ULAND", "UMONAT", "UJAHR"] if c in raw.columns]]
    raw.columns = [c.strip().lstrip("\ufeff") for c in raw.columns]
    year = int(raw["UJAHR"].iloc[0]) if "UJAHR" in raw.columns and len(raw) else _year_from_filename(path)
    if year is None:
        raise ValueError(f"Cannot determine year for {path.name}")
    months = raw.loc[pd.to_numeric(raw["ULAND"]) == NRW_STATE_CODE, "UMONAT"]
    counts = pd.to_numeric(months).value_counts().reindex(range(1, 13), fill_value=0).sort_index()
    return pd.DataFrame(
        {"year": year, "month": counts.index.astype(int), "accidents": counts.to_numpy(dtype=int)}
    )


def load_nrw_monthly(
    paths: Paths,
    *,
    expected_years: tuple[int, ...] = (2022, 2023, 2024),
) -> MonthlySeries:
    """Build a continuous monthly NRW accident series from all available files."""
    files = discover_accident_files(paths)
    if not files:
        raise FileNotFoundError("No Unfallorte*_LinRef.csv files found under data/.")

    parts = [_read_year_months(path) for path in files]
    frame = pd.concat(parts, ignore_index=True)
    frame = frame.groupby(["year", "month"], as_index=False)["accidents"].sum()
    frame["date"] = pd.to_datetime(dict(year=frame["year"], month=frame["month"], day=1))
    frame = frame.sort_values("date").set_index("date")[["accidents"]]

    full_index = pd.date_range(frame.index.min(), frame.index.max(), freq="MS")
    monthly = frame.reindex(full_index, fill_value=0)
    monthly.index.name = "date"

    available_years = sorted(int(y) for y in pd.to_datetime(monthly.index).year.unique())
    missing_expected = [y for y in expected_years if y not in available_years and y <= available_years[-1]]
    return MonthlySeries(
        monthly=monthly,
        available_years=available_years,
        files_used=files,
        missing_expected_years=missing_expected,
    )


def adf_test(series: pd.Series) -> dict:
    """Augmented Dickey-Fuller test returning a JSON-friendly dictionary."""
    clean = series.dropna()
    try:
        result = adfuller(clean, autolag="AIC", result_object=True)
        statistic, p_value, lags, n_obs, crit = (
            result.statistic,
            result.pvalue,
            result.lags,
            result.nobs,
            result.critical_values,
        )
    except TypeError:  # statsmodels < 0.15 does not support result_object
        result = adfuller(clean, autolag="AIC")
        statistic, p_value, lags, n_obs, crit = result[0], result[1], result[2], result[3], result[4]
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "lags": int(lags),
        "n_obs": int(n_obs),
        "critical_1pct": float(crit["1%"]),
        "critical_5pct": float(crit["5%"]),
        "critical_10pct": float(crit["10%"]),
        "stationary_at_5pct": bool(p_value < 0.05),
    }


def seasonal_decomposition(series: pd.Series, period: int = 12):
    """Return a decomposition result, or None when fewer than two cycles exist."""
    if len(series.dropna()) < 2 * period:
        return None
    return sm.tsa.seasonal_decompose(series.dropna(), model="additive", period=period)


def run_timeseries(paths: Paths, logger: logging.Logger | None = None) -> dict:
    """Run NRW 2024 cycle analysis plus conditional decomposition/ADF checks."""
    log = logger or LOGGER
    accidents = load_clean_accidents(paths, log)
    nrw = accidents[accidents["state"] == NRW_STATE_CODE].copy()
    outputs: dict[str, Path] = {}
    notes: dict[str, object] = {"nrw_2024_accidents": int(len(nrw))}

    # --- 1. Descriptive cycles (2024) ------------------------------------
    hourly = nrw.groupby("hour_of_accident").size().reindex(range(24), fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    hourly.plot(kind="line", marker="o", ax=ax, color="#4b77a5")
    ax.set_title("Accidents by hour of day in NRW, 2024")
    ax.set_xlabel("Hour of day (0-23)")
    ax.set_ylabel("Number of accidents")
    ax.set_xticks(range(0, 24, 2))
    save_figure(fig, paths.figures_dir / "nrw_accidents_by_hour.png")
    hourly.rename("accidents").to_csv(paths.tables_dir / "nrw_2024_hourly_counts.csv")

    nrw["day_name"] = nrw["day_of_week"].map(DAY_OF_WEEK_LABELS)
    weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday = nrw.groupby("day_name").size().reindex(weekday_order, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    weekday.plot(kind="bar", ax=ax, color="#4b77a5")
    ax.set_title("Accidents by day of week in NRW, 2024")
    ax.set_xlabel("")
    ax.set_ylabel("Number of accidents")
    save_figure(fig, paths.figures_dir / "nrw_accidents_by_weekday.png")
    weekday.rename("accidents").to_csv(paths.tables_dir / "nrw_2024_weekday_counts.csv")

    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    month_counts = nrw.groupby("month_of_accident").size().reindex(range(1, 13), fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    month_counts.plot(kind="line", marker="o", ax=ax, color="#4b77a5")
    ax.set_title("Accidents by month in NRW, 2024")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_labels)
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of accidents")
    save_figure(fig, paths.figures_dir / "nrw_accidents_by_month.png")
    month_counts.rename("accidents").to_csv(paths.tables_dir / "nrw_2024_monthly_counts.csv")

    # --- 2. Monthly series across all available years --------------------
    series_result = load_nrw_monthly(paths)
    monthly = series_result.monthly
    monthly.to_csv(paths.tables_dir / "nrw_monthly_series.csv")
    notes.update(
        {
            "available_years": series_result.available_years,
            "files_used": [p.name for p in series_result.files_used],
            "missing_expected_years": series_result.missing_expected_years,
            "n_months": series_result.n_months,
        }
    )

    fig, ax = plt.subplots(figsize=(12, 4.8))
    monthly["accidents"].plot(kind="line", marker="o", ax=ax, color="#4b77a5")
    ax.set_title("Monthly injury accidents in NRW — available years: %s" % ", ".join(map(str, series_result.available_years)))
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of accidents")
    save_figure(fig, paths.figures_dir / "nrw_monthly_accidents.png")

    # --- 3. ADF test (with small-sample caveat) --------------------------
    adf = adf_test(monthly["accidents"])
    adf["n_months"] = series_result.n_months
    adf["caveat"] = (
        "Only 12 monthly observations: the ADF test has very low power and is shown for completeness."
        if series_result.n_months < MIN_MONTHS_FOR_SEASONALITY
        else "At least 24 monthly observations available."
    )
    pd.DataFrame([adf]).to_csv(paths.tables_dir / "nrw_monthly_adf.csv", index=False)
    notes["adf"] = adf

    # --- 4. Seasonal decomposition (requires >= 2 cycles) ---------------
    decomposition = seasonal_decomposition(monthly["accidents"], period=12)
    if decomposition is None:
        reason = (
            f"Seasonal decomposition skipped: only {series_result.n_months} monthly observations are available "
            f"(needs >= {MIN_MONTHS_FOR_SEASONALITY}). Missing expected accident files for years: "
            f"{series_result.missing_expected_years or 'none'}."
        )
        notes["decomposition_status"] = "skipped"
        notes["decomposition_reason"] = reason
        log.warning(reason)
    else:
        fig = decomposition.plot()
        fig.set_size_inches(14, 8)
        save_figure(fig, paths.figures_dir / "nrw_monthly_decomposition.png")
        notes["decomposition_status"] = "ok"
        log.info("Seasonal decomposition written for %d months.", series_result.n_months)

    notes_path = paths.reports_dir / "timeseries_notes.json"
    notes_path.write_text(json.dumps(notes, indent=2, default=str), encoding="utf-8")
    outputs["timeseries_notes"] = notes_path
    outputs["monthly_series"] = paths.tables_dir / "nrw_monthly_series.csv"
    return {"status": "ok", "outputs": outputs, "notes": notes, "monthly": monthly}