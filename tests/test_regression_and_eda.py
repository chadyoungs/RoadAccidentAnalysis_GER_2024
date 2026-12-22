"""Tests for the regression helper and EDA helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from road_accident_analysis.eda import _national_summary
from road_accident_analysis.regression import fit_simple_regression


def test_fit_simple_regression_recovers_signal():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, size=500)
    y = 10 + 50 * x + rng.normal(scale=0.5, size=500)
    frame = pd.DataFrame({"feature": x, "accidents_per_100k": y})
    metrics, predictions = fit_simple_regression(frame, "feature", test_size=0.3, random_state=0)
    assert metrics["slope"] == pytest.approx(50, abs=1.5)
    assert metrics["train_r2"] > 0.95
    assert metrics["test_r2"] > 0.95
    assert len(predictions) == 500
    assert set(predictions["split"]) == {"train", "test"}


def test_national_summary_shares_and_counts(accidents):
    tables = _national_summary(accidents)
    assert tables["severity"]["count"].sum() == len(accidents)
    assert tables["severity"]["share"].sum() == pytest.approx(1.0)
    assert set(tables["severity"]["category"]) == {"Fatal", "Severe", "Minor"}
    assert tables["light_condition"]["share"].sum() == pytest.approx(1.0)
    assert tables["vehicle_involvement"]["accidents_with_involvement"].max() <= len(accidents)