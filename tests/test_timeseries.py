"""Tests for time-series helpers, missing-data skips, and forecasting guard."""

from __future__ import annotations

import numpy as np
import pandas as pd

from road_accident_analysis.config import Paths
from road_accident_analysis.forecast import run_forecast
from road_accident_analysis.timeseries import (
    adf_test,
    load_nrw_monthly,
    seasonal_decomposition,
)

HEADER = "OID_;UIDENTSTLAE;ULAND;UREGBEZ;UKREIS;UGEMEINDE;UJAHR;UMONAT;USTUNDE;UWOCHENTAG;UKATEGORIE;UART;UTYP1;ULICHTVERH;IstStrassenzustand;IstRad;IstPKW;IstFuss;IstKrad;IstGkfz;IstSonstige;LINREFX;LINREFY;XGCSWGS84;YGCSWGS84;PLST\n"


def _write_accident_file(path, year: int, months=range(1, 13), state: int = 5) -> None:
    lines = [HEADER]
    for i, month in enumerate(months):
        lines.append(
            f"{i};ID{i};{state:02d};0;11;000;{year};{month};8;2;3;2;6;0;0;0;1;0;0;0;0;"
            "525162,37;6045497,20;9,389;54,556;1\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8-sig")


def test_load_nrw_monthly_detects_missing_years(tmp_path):
    _write_accident_file(tmp_path / "data" / "csv" / "Unfallorte2024_LinRef.csv", 2024)
    paths = Paths(root=tmp_path)
    paths.ensure_dirs()

    result = load_nrw_monthly(paths)
    assert result.n_months == 12
    assert result.available_years == [2024]
    assert result.missing_expected_years == [2022, 2023]
    assert result.monthly["accidents"].sum() == 12
    assert isinstance(result.monthly.index, pd.DatetimeIndex)


def test_load_nrw_monthly_combines_all_years(tmp_path):
    for year in (2022, 2023, 2024):
        _write_accident_file(tmp_path / "data" / "csv" / f"Unfallorte{year}_LinRef.csv", year)
    paths = Paths(root=tmp_path)
    paths.ensure_dirs()

    result = load_nrw_monthly(paths)
    assert result.n_months == 36
    assert result.available_years == [2022, 2023, 2024]
    assert result.missing_expected_years == []


def test_forecast_skips_gracefully_with_single_year(tmp_path, caplog):
    _write_accident_file(tmp_path / "data" / "csv" / "Unfallorte2024_LinRef.csv", 2024)
    paths = Paths(root=tmp_path)
    paths.ensure_dirs()
    result = run_forecast(paths)
    assert result["status"] == "skipped"
    assert "2022" in result["reason"]
    assert (paths.reports_dir / "forecast_skipped.md").exists()


def test_adf_and_decomposition_minimum_cycles():
    rng = np.random.default_rng(0)
    stationary = pd.Series(rng.normal(size=80))
    result = adf_test(stationary)
    assert result["stationary_at_5pct"] is True
    assert result["p_value"] < 0.05

    short = pd.Series(np.arange(12, dtype=float))
    assert seasonal_decomposition(short) is None
    long = pd.Series(np.tile(np.arange(12, dtype=float), 3) + np.arange(36) * 0.1)
    assert seasonal_decomposition(long) is not None