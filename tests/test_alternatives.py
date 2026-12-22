"""Tests for alternative clustering metrics and density candidate selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from road_accident_analysis.alternatives import _cluster_metrics, select_density_candidate


def test_cluster_metrics_ignores_noise_and_scores_agreement():
    x, labels = make_blobs(n_samples=120, centers=2, cluster_std=0.4, random_state=0)
    labels = labels.copy()
    labels[:10] = -1
    baseline = np.where(labels == -1, 0, labels)
    metrics = _cluster_metrics(labels, x, baseline_labels=baseline)
    assert metrics["n_clusters"] == 2
    assert metrics["n_noise"] == 10
    assert metrics["noise_share"] == 10 / 120
    assert metrics["min_size"] >= 50
    assert metrics["silhouette"] > 0.5
    assert metrics["ari_vs_kmeans"] == 1.0


def test_cluster_metrics_handles_single_cluster():
    x = np.random.default_rng(0).normal(size=(40, 3))
    metrics = _cluster_metrics(np.zeros(40, dtype=int), x)
    assert metrics["n_clusters"] == 1
    assert np.isnan(metrics["silhouette"])
    assert np.isnan(metrics["davies_bouldin"])


def test_select_density_candidate_prefers_best_viable_score():
    sweep = pd.DataFrame(
        {
            "method": ["DBSCAN", "DBSCAN", "DBSCAN", "HDBSCAN"],
            "n_clusters": [1, 2, 3, 2],
            "min_size": [500, 100, 30, 40],
            "noise_share": [0.01, 0.10, 0.05, 0.06],
            "silhouette": [np.nan, 0.40, 0.30, 0.50],
            "selection_score": [np.nan, 0.35, 0.275, 0.47],
            "viable": [False, True, True, True],
        },
        index=[10, 11, 12, 13],
    )
    assert select_density_candidate(sweep, "DBSCAN") == 11
    assert select_density_candidate(sweep, "HDBSCAN") == 13
    assert select_density_candidate(sweep, "MISSING") is None


def test_select_density_candidate_falls_back_to_lowest_noise_multi_cluster():
    sweep = pd.DataFrame(
        {
            "method": ["DBSCAN", "DBSCAN", "DBSCAN"],
            "n_clusters": [1, 2, 2],
            "min_size": [500, 5, 8],
            "noise_share": [0.01, 0.30, 0.20],
            "silhouette": [np.nan, 0.40, 0.35],
            "selection_score": [np.nan, 0.25, 0.25],
            "viable": [False, False, False],
        },
        index=[1, 2, 3],
    )
    assert select_density_candidate(sweep, "DBSCAN") == 3


def test_select_density_candidate_returns_none_without_multi_cluster():
    sweep = pd.DataFrame(
        {
            "method": ["HDBSCAN"],
            "n_clusters": [1],
            "min_size": [500],
            "noise_share": [0.01],
            "silhouette": [np.nan],
            "selection_score": [np.nan],
            "viable": [False],
        }
    )
    assert select_density_candidate(sweep, "HDBSCAN") is None