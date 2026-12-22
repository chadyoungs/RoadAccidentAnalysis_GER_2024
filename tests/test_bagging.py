"""Tests for bootstrap bagging and consensus clustering helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from road_accident_analysis.bagging import (
    accumulate_coassociation,
    align_labels,
    bootstrap_kmeans_ensemble,
    consensus_k_sweep,
    consensus_point_cohesion,
    mean_pairwise_ari,
    normalized_entropy,
    pac_value,
    select_consensus_k,
    subspace_bagging_coassociation,
)


def test_align_labels_recovers_permutation():
    reference = np.array([0, 0, 1, 1, 2, 2])
    permuted = np.array([2, 2, 0, 0, 1, 1])
    aligned = align_labels(permuted, reference, k=3)
    assert aligned.tolist() == reference.tolist()


def test_normalized_entropy_endpoints():
    probs = np.array([[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0]])
    entropy = normalized_entropy(probs)
    assert entropy[0] == 0.0
    assert np.isclose(entropy[1], 1.0)
    assert np.isclose(entropy[2], np.log(2) / np.log(3))


def test_accumulate_coassociation_counts_same_cluster_pairs():
    counts = np.zeros((3, 3), dtype=float)
    accumulate_coassociation(counts, np.array([0, 0, 1]))
    assert counts[0, 1] == 1.0
    assert counts[0, 2] == 0.0
    assert counts[2, 2] == 1.0
    accumulate_coassociation(counts, np.array([0, 1, 1]))
    assert counts[0, 1] == 1.0  # split in second bag
    assert counts[1, 2] == 1.0  # together in second bag


def test_pac_value_counts_ambiguous_pairs():
    co = np.array(
        [
            [1.0, 0.05, 0.50],
            [0.05, 1.0, 0.95],
            [0.50, 0.95, 1.0],
        ]
    )
    assert np.isclose(pac_value(co), 1 / 3)


def test_mean_pairwise_ari_identical_and_distinct():
    labels = np.tile(np.array([0, 0, 1, 1, 2, 2]), (3, 1))
    assert np.isclose(mean_pairwise_ari(labels), 1.0)
    permuted = np.vstack([labels[0], [0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 2, 2]])
    assert mean_pairwise_ari(permuted) < 1.0


def test_bootstrap_kmeans_ensemble_outputs_soft_membership():
    x, y = make_blobs(n_samples=90, centers=3, cluster_std=0.4, random_state=0)
    table, label_matrix, ari_vs_ref, pairwise_ari = bootstrap_kmeans_ensemble(
        x, y, k=3, iterations=4, random_state=0, n_init=3
    )
    assert len(table) == 90
    assert label_matrix.shape == (4, 90)
    prob_cols = [c for c in table.columns if c.startswith("bag_prob_c")]
    assert len(prob_cols) == 3
    assert np.allclose(table[prob_cols].sum(axis=1), 1.0)
    assert table["bagging_confidence"].between(1 / 3, 1.0).all()
    assert table["bagging_entropy"].between(0.0, 1.0).all()
    assert ari_vs_ref > 0.8
    assert pairwise_ari > 0.8


def test_subspace_bagging_coassociation_matrix_properties():
    x, y = make_blobs(n_samples=90, centers=3, cluster_std=0.4, n_features=4, random_state=0)
    co, ari_vs_ref, pairwise_ari, n_subspace = subspace_bagging_coassociation(
        x, y, k=3, iterations=4, random_state=0, subspace_fraction=0.5, n_init=3
    )
    assert co.shape == (90, 90)
    assert n_subspace == 2
    assert np.allclose(np.diag(co), 1.0)
    assert np.allclose(co, co.T)
    assert co.min() >= 0.0 and co.max() <= 1.0
    assert ari_vs_ref > 0.7
    assert pairwise_ari > 0.7


def test_consensus_point_cohesion_identifies_own_cluster():
    labels = np.array([0, 0, 0, 1, 1])
    co = np.full((5, 5), 0.1)
    np.fill_diagonal(co, 1.0)
    co[np.ix_([0, 1, 2], [0, 1, 2])] = 0.9
    co[np.ix_([3, 4], [3, 4])] = 0.8
    np.fill_diagonal(co, 1.0)
    cohesion, second, margin = consensus_point_cohesion(co, labels)
    assert np.allclose(cohesion[:3], 0.9)
    assert np.allclose(cohesion[3:], 0.8)
    assert np.allclose(second[:3], 0.1)
    assert np.allclose(margin, [0.8, 0.8, 0.8, 0.7, 0.7])


def test_consensus_k_sweep_and_selection():
    labels = np.array([0] * 20 + [1] * 20 + [2] * 20)
    co = np.where(labels[:, None] == labels[None, :], 0.85, 0.05)
    np.fill_diagonal(co, 1.0)
    rng = np.random.default_rng(0)
    z_pca = rng.normal(size=(60, 4)) + np.column_stack([labels, labels, labels, labels])
    sweep, labels_by_k = consensus_k_sweep(co, z_pca, k_min=2, k_max=4, min_cluster_size=5)
    assert sweep["k"].tolist() == [2, 3, 4]
    assert {"consensus_silhouette", "coassociation_gap", "silhouette", "davies_bouldin"}.issubset(sweep.columns)
    assert set(labels_by_k) == {2, 3, 4}
    assert select_consensus_k(sweep, min_cluster_size=5) in {2, 3, 4}


def test_select_consensus_k_uses_consensus_silhouette():
    sweep = pd.DataFrame(
        {
            "k": [2, 3, 4],
            "min_cluster_size": [60, 40, 20],
            "consensus_silhouette": [0.20, 0.35, 0.30],
            "coassociation_gap": [0.10, 0.20, 0.30],
            "silhouette": [0.15, 0.14, 0.13],
        }
    )
    assert select_consensus_k(sweep, min_cluster_size=10) == 3
    assert select_consensus_k(sweep, min_cluster_size=30) == 3