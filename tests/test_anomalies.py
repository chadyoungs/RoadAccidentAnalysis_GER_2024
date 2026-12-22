"""Tests for outlier scoring, driver attribution, and context notes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from road_accident_analysis.anomalies import (
    attribute_anomalies,
    compute_scaled_pca,
    detect_anomalies,
)
from road_accident_analysis.config import CLUSTER_FEATURES


def _synthetic_frame(n: int = 140, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    for i in range(n):
        row: dict[str, float | int | str] = {feature: float(rng.normal(0, 1)) for feature in CLUSTER_FEATURES}
        row.update(
            {
                "AGS": f"{i:08d}",
                "state_name": "Testland",
                "municipality_name": f"Town {i}",
                "accident_count": 60,
                "municipality_population": 20_000.0,
            }
        )
        rows.append(row)
    frame = pd.DataFrame(rows)
    # One extreme profile: very high fatality rate, dense, low bicycle share.
    frame.loc[0, "fatal_rate"] = 15.0
    frame.loc[0, "log_accidents_per_km2"] = 12.0
    frame.loc[0, "veh_bicycle_rate"] = -12.0
    frame.loc[0, "accident_count"] = 24
    frame.loc[0, "municipality_population"] = 4_000.0
    frame.loc[0, "AGS"] = "02101101"
    frame.loc[0, "state_name"] = "Hamburg"
    frame.loc[0, "municipality_name"] = "Hamburg-Altstadt"
    # Second row shares the Hamburg sub-unit name with the same population.
    frame.loc[1, "AGS"] = "02101102"
    frame.loc[1, "state_name"] = "Hamburg"
    frame.loc[1, "municipality_name"] = "Hamburg-Altstadt"
    frame.loc[1, "municipality_population"] = 4_000.0
    return frame


def test_detect_anomalies_scores_matches_and_flags_injected_outlier():
    frame = _synthetic_frame()
    x_scaled = (frame[CLUSTER_FEATURES] - frame[CLUSTER_FEATURES].mean()) / frame[CLUSTER_FEATURES].std(ddof=0)
    scores = detect_anomalies(x_scaled.to_numpy(), contamination=0.05, random_state=42, n_neighbors=15)
    assert len(scores) == len(frame)
    assert scores["anomaly_votes"].between(0, 4).all()
    assert scores["anomaly_score"].between(0, 1).all()
    assert scores.loc[0, "anomaly_votes"] >= 2
    assert bool(scores.loc[0, "is_anomaly"])


def test_detect_anomalies_rejects_tiny_input():
    with pytest.raises(ValueError, match="at least 10"):
        detect_anomalies(np.zeros((5, 4)))


def test_attribute_anomalies_produces_driver_tags_and_context_notes():
    frame = _synthetic_frame()
    clusters = np.array([i % 2 for i in range(len(frame))])
    x_scaled, z_pca, _pca = compute_scaled_pca(frame)
    z_frame = pd.DataFrame(x_scaled, columns=CLUSTER_FEATURES)
    attrs, _aligned, deviation = attribute_anomalies(
        frame, z_frame, z_pca, clusters, min_accidents=20
    )
    assert deviation.shape == (len(frame), len(CLUSTER_FEATURES))
    assert len(attrs) == len(frame)
    row = attrs.iloc[0]
    assert row["primary_driver"].endswith("fatality share") or row["primary_driver"].endswith("urban density")
    assert "High high" not in row["reason_summary"]
    assert row["top_driver_1_feature"] in CLUSTER_FEATURES
    assert "small_denominator" in row["context_notes"]
    assert "city_state_subunit" in row["context_notes"]
    assert "shared_name_subunit: 2 sub-units" in row["context_notes"]
    assert "small_population" in row["context_notes"]
    assert row["hypothesis_hint"]
    assert attrs["cluster"].tolist()[:4] == [0, 1, 0, 1]


def test_attribute_anomalies_merges_density_noise_flags():
    frame = _synthetic_frame()
    clusters = np.array([i % 2 for i in range(len(frame))])
    x_scaled, z_pca, _pca = compute_scaled_pca(frame)
    z_frame = pd.DataFrame(x_scaled, columns=CLUSTER_FEATURES)
    noise = pd.DataFrame(
        {"AGS": ["2101101", "02101102"], "dbscan_noise": [True, False], "hdbscan_noise": [True, True]}
    )
    attrs, _aligned, _dev = attribute_anomalies(
        frame, z_frame, z_pca, clusters, density_flags=noise
    )
    assert bool(attrs.loc[0, "dbscan_noise"])
    assert bool(attrs.loc[0, "density_noise_any"])
    assert bool(attrs.loc[1, "hdbscan_noise"])
    assert not bool(attrs.loc[2, "density_noise_any"])