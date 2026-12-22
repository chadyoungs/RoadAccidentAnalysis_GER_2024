"""Tests for clustering selection, evaluation, and automatic labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from road_accident_analysis.clustering import (
    auto_label_cluster,
    evaluate_cluster_counts,
    prepare_cluster_frame,
    select_k,
)


def _evaluation(**overrides) -> pd.DataFrame:
    rows = [
        {"k": 4, "silhouette": 0.16, "calinski_harabasz": 300, "davies_bouldin": 1.80, "min_cluster_size": 200},
        {"k": 7, "silhouette": 0.12, "calinski_harabasz": 250, "davies_bouldin": 1.82, "min_cluster_size": 120},
        {"k": 8, "silhouette": 0.11, "calinski_harabasz": 230, "davies_bouldin": 1.70, "min_cluster_size": 90},
        {"k": 9, "silhouette": 0.10, "calinski_harabasz": 210, "davies_bouldin": 1.75, "min_cluster_size": 20},
    ]
    df = pd.DataFrame(rows)
    for key, value in overrides.items():
        df.loc[df["k"] == 8, key] = value
    return df


def test_select_k_uses_documented_default_when_viable():
    assert select_k(_evaluation(), default_k=8, min_cluster_size=50) == 8


def test_select_k_honours_requested_k():
    assert select_k(_evaluation(), requested_k=7) == 7


def test_select_k_rejects_unavailable_k():
    with pytest.raises(ValueError, match="outside evaluated range"):
        select_k(_evaluation(), requested_k=12)


def test_select_k_falls_back_to_best_davies_bouldin():
    evaluation = _evaluation(min_cluster_size=10)
    # Default k=8 is no longer viable (min size 10 < 50); k=7 has DB 1.82, k=4 has 1.80 (min size 200 valid)
    assert select_k(evaluation, default_k=8, min_cluster_size=50) == 4


def test_evaluate_cluster_counts_metrics_and_sizes():
    x, _ = make_blobs(n_samples=240, centers=4, cluster_std=0.6, random_state=0)
    evaluation = evaluate_cluster_counts(x, k_min=2, k_max=6, random_state=0)
    assert evaluation["k"].tolist() == [2, 3, 4, 5, 6]
    assert {"inertia", "silhouette", "calinski_harabasz", "davies_bouldin", "min_cluster_size"}.issubset(evaluation.columns)
    assert (evaluation["silhouette"] > 0).all()
    assert (evaluation["min_cluster_size"] > 0).all()


def test_auto_label_cluster_is_descriptive_and_deterministic():
    series = pd.Series(
        {
            "log_accidents_per_100k": 0.2,
            "log_accidents_per_km2": 2.4,
            "fatal_rate": -0.5,
            "severe_rate": -0.9,
            "wet_rate": 0.1,
            "beh_stationary_rate": 1.4,
            "veh_other_rate": 1.2,
        }
    )
    label = auto_label_cluster(series)
    assert label == auto_label_cluster(series)
    assert "dense urban" in label
    assert "stationary" in label
    assert not label.startswith("Rural")


def test_auto_label_cluster_marks_rural_prefix():
    series = pd.Series({"log_accidents_per_km2": -1.0, "beh_turn_cross_rate": 1.0})
    label = auto_label_cluster(series)
    assert label.startswith("Rural")


def test_prepare_cluster_frame_filters_small_and_missing():
    features = [
        "log_accidents_per_100k",
        "log_accidents_per_km2",
        "fatal_rate",
        "severe_rate",
        "twilight_rate",
        "darkness_rate",
        "wet_rate",
        "winter_slippery_rate",
        "beh_driving_error_rate",
        "beh_turn_off_rate",
        "beh_turn_cross_rate",
        "beh_road_crossing_rate",
        "beh_stationary_rate",
        "beh_same_direction_rate",
        "beh_other_rate",
        "veh_bicycle_rate",
        "veh_pedestrian_rate",
        "veh_motorcycle_rate",
        "veh_heavy_goods_rate",
        "veh_other_rate",
    ]
    row = {f: 0.1 for f in features}
    table = pd.DataFrame(
        [
            {**row, "accident_count": 50, "has_population": True},
            {**row, "accident_count": 5, "has_population": True},
            {**row, "accident_count": 50, "has_population": False},
            {**row, "accident_count": 50, "has_population": True, "wet_rate": np.nan},
        ]
    )
    filtered = prepare_cluster_frame(table, min_accidents=20)
    assert len(filtered) == 1
    assert filtered.iloc[0]["accident_count"] == 50