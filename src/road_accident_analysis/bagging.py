"""Bagged k-means and consensus clustering diagnostics.

This module adds two complementary stability analyses on top of the primary
8-cluster k-means segmentation:

1. **Bagged k-means (bootstrap)**: fit k-means on ``B`` bootstrap samples,
   align every bag's labels to the reference k-means labels with the Hungarian
   algorithm, and predict all municipalities with each bag's centroids. The
   result is a soft membership profile per municipality (confidence, margin,
   normalised entropy) and ensemble stability statistics.
2. **Consensus clustering (random-subspace bagging)**: fit k-means on ``B``
   bootstrap samples, each using a random subset of the 20 features, and
   accumulate the co-association matrix ``P(i, j)`` = fraction of bags in
   which municipalities ``i`` and ``j`` share a cluster. Average-linkage
   hierarchical clustering on ``1 - P`` gives the consensus partition. PAC
   (proportion of ambiguous clustering) and co-association gap describe how
   crisp the ensemble is.

The primary k-means partition in :mod:`road_accident_analysis.clustering`
stays unchanged; bagging/consensus results are persisted as a stability layer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from .clustering import auto_label_cluster
from .config import (
    BAGGING_LOW_CONFIDENCE,
    BAGGING_N_INIT,
    CLUSTER_COLORS,
    CLUSTER_FEATURES,
    CLUSTER_MIN_SIZE,
    CONSENSUS_PAC_HIGH,
    CONSENSUS_PAC_LOW,
    DEFAULT_BAGGING_ITERATIONS,
    DEFAULT_K_MAX,
    DEFAULT_MIN_ACCIDENTS,
    DEFAULT_N_CLUSTERS,
    DEFAULT_PCA_COMPONENTS,
    DEFAULT_RANDOM_STATE,
    DEFAULT_SUBSPACE_FRACTION,
    Paths,
)
from .plotting import save_figure

LOGGER = logging.getLogger("road_accident_analysis.bagging")


@dataclass
class BaggingResult:
    summary: pd.DataFrame
    points: pd.DataFrame
    cluster_stability: pd.DataFrame
    consensus_sweep: pd.DataFrame
    consensus_summary: pd.DataFrame
    consensus_crosstab: pd.DataFrame
    anomaly_crosscheck: pd.DataFrame
    sweep_peak_k: int
    outputs: dict[str, Path]


def _normalise_ags(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(8)


def align_labels(labels: np.ndarray, reference: np.ndarray, k: int) -> np.ndarray:
    """Relabel ``labels`` so cluster IDs best match ``reference`` (Hungarian)."""
    labels = np.asarray(labels, dtype=int)
    reference = np.asarray(reference, dtype=int)
    confusion = np.zeros((k, k), dtype=np.int64)
    np.add.at(confusion, (reference, labels), 1)
    row_ind, col_ind = linear_sum_assignment(-confusion)
    mapping = np.full(k, -1, dtype=int)
    mapping[col_ind] = row_ind
    missing_cols = [c for c in range(k) if c not in set(col_ind.tolist())]
    missing_rows = [r for r in range(k) if r not in set(row_ind.tolist())]
    for col, row in zip(missing_cols, missing_rows):
        mapping[col] = row
    return mapping[labels]


def normalized_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Shannon entropy per row divided by ``log(k)`` (0 = certain, 1 = uniform)."""
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be a 2-D array")
    k = probabilities.shape[1]
    if k <= 1:
        return np.zeros(probabilities.shape[0], dtype=float)
    clipped = np.clip(probabilities, 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(clipped > 0, clipped * np.log(clipped), 0.0)
    return -terms.sum(axis=1) / np.log(k)


def accumulate_coassociation(counts: np.ndarray, labels: np.ndarray) -> None:
    """Add one bag's same-cluster pairs into an ``n x n`` count matrix in place."""
    counts_arr = labels if isinstance(labels, np.ndarray) else np.asarray(labels)
    n_clusters = int(counts_arr.max()) + 1 if len(counts_arr) else 0
    for c in range(n_clusters):
        idx = np.flatnonzero(counts_arr == c)
        if idx.size:
            counts[np.ix_(idx, idx)] += 1


def mean_pairwise_ari(
    label_matrix: np.ndarray,
    *,
    max_pairs: int = 200,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> float:
    """Mean adjusted Rand index across pairs of bags (sampled for large B)."""
    labels = np.asarray(label_matrix, dtype=int)
    n_bags = labels.shape[0]
    if n_bags < 2:
        return float("nan")
    total_pairs = n_bags * (n_bags - 1) // 2
    if total_pairs <= max_pairs:
        pairs = [(i, j) for i in range(n_bags) for j in range(i + 1, n_bags)]
    else:
        rng = np.random.default_rng(random_state)
        chosen: set[tuple[int, int]] = set()
        while len(chosen) < max_pairs:
            i, j = sorted(rng.choice(n_bags, size=2, replace=False).tolist())
            chosen.add((int(i), int(j)))
        pairs = sorted(chosen)
    return float(np.mean([adjusted_rand_score(labels[i], labels[j]) for i, j in pairs]))


def bootstrap_kmeans_ensemble(
    embedding: np.ndarray,
    reference_labels: np.ndarray,
    *,
    k: int,
    iterations: int = DEFAULT_BAGGING_ITERATIONS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_init: int = BAGGING_N_INIT,
) -> tuple[pd.DataFrame, np.ndarray, float, float]:
    """Bootstrap k-means on all features (PCA space), aligned to the reference.

    Returns ``(point_table, aligned_label_matrix, mean_ari_vs_reference,
    mean_pairwise_ari)``. Each bag's model predicts all municipalities, so
    every point receives B assignments (including when it is out-of-bag).
    """
    embedding = np.asarray(embedding, dtype=float)
    reference = np.asarray(reference_labels, dtype=int)
    n = embedding.shape[0]
    rng = np.random.default_rng(random_state)

    counts = np.zeros((n, k), dtype=np.float64)
    labels_matrix = np.zeros((iterations, n), dtype=np.int16)
    ari_vs_ref: list[float] = []

    for b in range(iterations):
        idx = rng.integers(0, n, size=n)
        model = KMeans(
            n_clusters=k,
            n_init=n_init,
            random_state=random_state + b,
        ).fit(embedding[idx])
        predicted = model.predict(embedding).astype(int)
        aligned = align_labels(predicted, reference, k)
        labels_matrix[b] = aligned
        counts[np.arange(n), aligned] += 1.0
        ari_vs_ref.append(float(adjusted_rand_score(reference, aligned)))

    probabilities = counts / float(iterations)
    order = np.argsort(-probabilities, axis=1)
    rows = np.arange(n)
    top1 = order[:, 0]
    top2 = order[:, 1] if k > 1 else order[:, 0]
    confidence = probabilities[rows, top1]
    second_confidence = probabilities[rows, top2]
    entropy = normalized_entropy(probabilities)

    point_table = pd.DataFrame(
        {
            "bagging_cluster": top1.astype(int),
            "bagging_confidence": confidence,
            "bagging_second_cluster": top2.astype(int),
            "bagging_second_confidence": second_confidence,
            "bagging_margin": confidence - second_confidence,
            "bagging_entropy": entropy,
        }
    )
    for c in range(k):
        point_table[f"bag_prob_c{c}"] = probabilities[:, c]

    mean_ari = float(np.mean(ari_vs_ref)) if ari_vs_ref else float("nan")
    pairwise_ari = mean_pairwise_ari(labels_matrix, random_state=random_state)
    return point_table, labels_matrix, mean_ari, pairwise_ari


def subspace_bagging_coassociation(
    x_scaled: np.ndarray,
    reference_labels: np.ndarray,
    *,
    k: int,
    iterations: int = DEFAULT_BAGGING_ITERATIONS,
    random_state: int = DEFAULT_RANDOM_STATE,
    subspace_fraction: float = DEFAULT_SUBSPACE_FRACTION,
    n_init: int = BAGGING_N_INIT,
) -> tuple[np.ndarray, float, float, int]:
    """Bootstrap + random-subspace k-means ensemble and its co-association matrix.

    Each bag samples rows with replacement and draws without replacement
    ``round(d * subspace_fraction)`` of the ``d`` features. Returns
    ``(coassociation, mean_ari_vs_reference, mean_pairwise_ari, n_subspace_features)``.
    """
    x_scaled = np.asarray(x_scaled, dtype=float)
    reference = np.asarray(reference_labels, dtype=int)
    n, n_features = x_scaled.shape
    n_subspace = int(max(2, min(n_features, round(n_features * subspace_fraction))))
    rng = np.random.default_rng(random_state + 1000)

    co_counts = np.zeros((n, n), dtype=np.float32)
    labels_matrix = np.zeros((iterations, n), dtype=np.int16)
    ari_vs_ref: list[float] = []

    for b in range(iterations):
        idx = rng.integers(0, n, size=n)
        feature_idx = rng.choice(n_features, size=n_subspace, replace=False)
        sampled = x_scaled[:, feature_idx]
        model = KMeans(
            n_clusters=k,
            n_init=n_init,
            random_state=random_state + b,
        ).fit(sampled[idx])
        predicted = model.predict(sampled).astype(int)
        labels_matrix[b] = predicted
        accumulate_coassociation(co_counts, predicted)
        ari_vs_ref.append(float(adjusted_rand_score(reference, predicted)))

    coassociation = co_counts / float(iterations)
    np.fill_diagonal(coassociation, 1.0)
    mean_ari = float(np.mean(ari_vs_ref)) if ari_vs_ref else float("nan")
    pairwise_ari = mean_pairwise_ari(labels_matrix, random_state=random_state)
    return coassociation.astype(np.float32), mean_ari, pairwise_ari, n_subspace


def pac_value(
    coassociation: np.ndarray,
    *,
    low: float = CONSENSUS_PAC_LOW,
    high: float = CONSENSUS_PAC_HIGH,
) -> float:
    """Proportion of ambiguous clustering: share of off-diagonal pairs in (low, high)."""
    co = np.asarray(coassociation, dtype=float)
    iu = np.triu_indices(co.shape[0], k=1)
    values = co[iu]
    if values.size == 0:
        return float("nan")
    return float(np.mean((values > low) & (values < high)))


def consensus_point_cohesion(
    coassociation: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-point within-cluster co-association, best other cluster and margin."""
    co = np.asarray(coassociation, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n = labels.shape[0]
    unique_labels = np.unique(labels)
    cluster_index = {label: idx for idx, label in enumerate(unique_labels)}
    membership = np.zeros((n, len(unique_labels)), dtype=float)
    for i, label in enumerate(labels):
        membership[i, cluster_index[label]] = 1.0
    counts = membership.sum(axis=0)
    cluster_means = (co @ membership) / np.maximum(counts, 1.0)[None, :]

    own_column = np.array([cluster_index[label] for label in labels], dtype=int)
    own_mean = (cluster_means[np.arange(n), own_column] * counts[own_column] - 1.0) / np.maximum(
        counts[own_column] - 1.0, 1.0
    )
    others = cluster_means.copy()
    others[np.arange(n), own_column] = -np.inf
    second = np.max(others, axis=1) if len(unique_labels) > 1 else np.zeros(n)
    margin = own_mean - second
    return own_mean, second, margin


def consensus_k_sweep(
    coassociation: np.ndarray,
    z_pca: np.ndarray,
    *,
    k_min: int = 2,
    k_max: int = DEFAULT_K_MAX,
    min_cluster_size: int = CLUSTER_MIN_SIZE,
) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """Average-linkage consensus partitions for k in ``k_min..k_max``."""
    co = np.asarray(coassociation, dtype=float)
    n = co.shape[0]
    distance = 1.0 - co
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="average")
    iu = np.triu_indices(n, k=1)
    off_diagonal = co[iu]

    rows: list[dict[str, Any]] = []
    labels_by_k: dict[int, np.ndarray] = {}
    for k in range(k_min, min(k_max, n - 1) + 1):
        labels = fcluster(tree, t=k, criterion="maxclust").astype(int) - 1
        labels_by_k[k] = labels
        n_clusters = int(len(np.unique(labels)))
        sizes = np.bincount(labels, minlength=n_clusters)
        same = labels[iu[0]] == labels[iu[1]]
        within = float(off_diagonal[same].mean()) if same.any() else float("nan")
        between = float(off_diagonal[~same].mean()) if (~same).any() else float("nan")
        if n_clusters >= 2:
            silhouette = float(silhouette_score(z_pca, labels))
            consensus_silhouette = float(silhouette_score(distance, labels, metric="precomputed"))
            davies_bouldin = float(davies_bouldin_score(z_pca, labels))
        else:
            silhouette = float("nan")
            consensus_silhouette = float("nan")
            davies_bouldin = float("nan")
        rows.append(
            {
                "k": k,
                "n_clusters": n_clusters,
                "min_cluster_size": int(sizes.min()),
                "max_cluster_share": float(sizes.max() / n),
                "silhouette": silhouette,
                "consensus_silhouette": consensus_silhouette,
                "davies_bouldin": davies_bouldin,
                "within_coassociation": within,
                "between_coassociation": between,
                "coassociation_gap": within - between,
            }
        )
    return pd.DataFrame(rows), labels_by_k


def select_consensus_k(
    sweep: pd.DataFrame,
    *,
    min_cluster_size: int = CLUSTER_MIN_SIZE,
) -> int:
    """Choose the viable k with the largest consensus silhouette on ``1 - P``.

    The raw co-association gap increases monotonically with k, so it is not
    used for selection; ties are broken by the gap, then by silhouette.
    """
    viable = sweep[sweep["min_cluster_size"] >= min_cluster_size]
    pool = viable if not viable.empty else sweep
    ordered = pool.sort_values(
        ["consensus_silhouette", "coassociation_gap", "silhouette"],
        ascending=[False, False, False],
    )
    return int(ordered.iloc[0]["k"])


def _cluster_stability_table(points: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster, sub in points.groupby("cluster", sort=True):
        rows.append(
            {
                "cluster": int(cluster),
                "n_municipalities": int(len(sub)),
                "mean_confidence": float(sub["bagging_confidence"].mean()),
                "median_confidence": float(sub["bagging_confidence"].median()),
                "share_low_confidence": float((sub["bagging_confidence"] < BAGGING_LOW_CONFIDENCE).mean()),
                "mean_entropy": float(sub["bagging_entropy"].mean()),
                "mean_margin": float(sub["bagging_margin"].mean()),
                "mean_consensus_cohesion": float(sub["consensus_cohesion"].mean()),
                "top_bagging_cluster": int(sub["bagging_cluster"].value_counts().idxmax()),
            }
        )
    return pd.DataFrame(rows)


def _consensus_summary(
    frame: pd.DataFrame,
    z_frame: pd.DataFrame,
    consensus_labels: np.ndarray,
    cohesion: np.ndarray,
    baseline_labels: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    total_accidents = int(frame["accident_count"].sum())
    work = frame.copy()
    work["consensus_cluster"] = consensus_labels
    work["consensus_cohesion"] = cohesion
    profile_z = z_frame.groupby(consensus_labels).mean()
    for cluster in sorted(np.unique(consensus_labels)):
        sub = work[work["consensus_cluster"] == cluster]
        label = auto_label_cluster(profile_z.loc[cluster])
        state_share = sub["state_name"].value_counts(normalize=True).head(3)
        top_states = "; ".join(f"{name} ({share:.0%})" for name, share in state_share.items())
        baseline_majority = int(pd.Series(baseline_labels[consensus_labels == cluster]).value_counts().idxmax())
        baseline_share = float(pd.Series(baseline_labels[consensus_labels == cluster]).value_counts(normalize=True).max())
        rows.append(
            {
                "consensus_cluster": int(cluster),
                "consensus_label": label,
                "n_municipalities": int(len(sub)),
                "accident_count": int(sub["accident_count"].sum()),
                "share_of_clustered_accidents": float(sub["accident_count"].sum() / total_accidents) if total_accidents else 0.0,
                "mean_consensus_cohesion": float(sub["consensus_cohesion"].mean()),
                "top_states": top_states,
                "majority_kmeans_cluster": baseline_majority,
                "majority_kmeans_share": baseline_share,
            }
        )
    return pd.DataFrame(rows)


def _anomaly_crosscheck(
    points: pd.DataFrame,
    paths: Paths,
) -> pd.DataFrame:
    columns = [
        "group",
        "n_municipalities",
        "mean_bagging_confidence",
        "median_bagging_confidence",
        "share_low_bagging_confidence",
        "mean_bagging_entropy",
        "mean_bagging_margin",
        "mean_consensus_cohesion",
        "share_low_consensus_cohesion",
        "mean_consensus_margin",
    ]
    if not paths.anomalies_file.exists():
        return pd.DataFrame(columns=columns)
    anomalies = pd.read_csv(
        paths.anomalies_file,
        usecols=["AGS", "is_anomaly", "is_strong_anomaly"],
        dtype={"AGS": str},
    )
    anomalies["AGS"] = _normalise_ags(anomalies["AGS"])
    merged = points.merge(anomalies, on="AGS", how="left")
    merged["is_anomaly"] = merged["is_anomaly"].fillna(False).astype(bool)
    merged["is_strong_anomaly"] = merged["is_strong_anomaly"].fillna(False).astype(bool)

    groups = {
        "All municipalities": merged,
        "Normal (not anomaly)": merged[~merged["is_anomaly"]],
        "Consensus anomalies (>=2 votes)": merged[merged["is_anomaly"]],
        "Strong anomalies (>=3 votes)": merged[merged["is_strong_anomaly"]],
    }
    rows: list[dict[str, Any]] = []
    for name, sub in groups.items():
        rows.append(
            {
                "group": name,
                "n_municipalities": int(len(sub)),
                "mean_bagging_confidence": float(sub["bagging_confidence"].mean()) if len(sub) else float("nan"),
                "median_bagging_confidence": float(sub["bagging_confidence"].median()) if len(sub) else float("nan"),
                "share_low_bagging_confidence": float((sub["bagging_confidence"] < BAGGING_LOW_CONFIDENCE).mean())
                if len(sub)
                else float("nan"),
                "mean_bagging_entropy": float(sub["bagging_entropy"].mean()) if len(sub) else float("nan"),
                "mean_bagging_margin": float(sub["bagging_margin"].mean()) if len(sub) else float("nan"),
                "mean_consensus_cohesion": float(sub["consensus_cohesion"].mean()) if len(sub) else float("nan"),
                "share_low_consensus_cohesion": float((sub["consensus_cohesion"] < BAGGING_LOW_CONFIDENCE).mean())
                if len(sub)
                else float("nan"),
                "mean_consensus_margin": float(sub["consensus_margin"].mean()) if len(sub) else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _plot_coassociation_heatmap(
    coassociation: np.ndarray,
    baseline_labels: np.ndarray,
    out_path: Path,
) -> None:
    order = np.argsort(baseline_labels, kind="stable")
    ordered = coassociation[np.ix_(order, order)]
    ordered_labels = baseline_labels[order]
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(ordered, cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest", aspect="equal")
    boundaries = np.flatnonzero(np.diff(ordered_labels)) + 0.5
    centers = [0.0]
    for pos in boundaries:
        ax.axhline(pos, color="white", linewidth=0.8, alpha=0.85)
        ax.axvline(pos, color="white", linewidth=0.8, alpha=0.85)
    bounds = list(boundaries) + [len(ordered) - 0.5]
    centers = [(a + b) / 2 for a, b in zip([-0.5] + bounds[:-1], bounds)]
    for idx, (pos, label) in enumerate(zip(centers, np.unique(ordered_labels))):
        ax.text(-0.015, 1 - (pos + 0.5) / len(ordered), f"C{label}", transform=ax.transAxes, ha="right", va="center", fontsize=8.5, fontweight="bold")
        ax.text((pos + 0.5) / len(ordered), 1.015, f"C{label}", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Co-association matrix, ordered by KMeans cluster", pad=22)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("P(same cluster across bags)")
    save_figure(fig, out_path, dpi=110)


def _plot_confidence(
    points: pd.DataFrame,
    cluster_stability: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    conf = points["bagging_confidence"].to_numpy()
    axes[0].hist(conf, bins=np.linspace(0, 1, 31), color="#4b77a5", edgecolor="white")
    axes[0].axvline(BAGGING_LOW_CONFIDENCE, color="#b2182b", linestyle="--", linewidth=1.2, label=f"low-confidence threshold = {BAGGING_LOW_CONFIDENCE}")
    axes[0].set_xlabel("Bagging membership confidence (max cluster share)")
    axes[0].set_ylabel("Municipalities")
    axes[0].set_title("Distribution of bootstrap membership confidence")
    axes[0].legend(fontsize=8)

    labels = [f"C{int(c)}" for c in cluster_stability["cluster"]]
    means = cluster_stability["mean_confidence"].to_numpy()
    bars = axes[1].bar(labels, means, color=CLUSTER_COLORS[: len(labels)], edgecolor="white")
    axes[1].axhline(BAGGING_LOW_CONFIDENCE, color="#b2182b", linestyle="--", linewidth=1.0)
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("KMeans cluster")
    axes[1].set_ylabel("Mean bagging confidence")
    axes[1].set_title("Mean bootstrap confidence by KMeans cluster")
    for bar, value in zip(bars, means):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.2f}", ha="center", fontsize=8)
    save_figure(fig, out_path)


def _plot_consensus_k_evaluation(
    sweep: pd.DataFrame,
    *,
    baseline_k: int,
    sweep_peak_k: int,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    k = sweep["k"].to_numpy()
    panels = [
        ("silhouette", "Silhouette on PCA8 (higher = better)"),
        ("consensus_silhouette", "Silhouette on 1 - P (higher = better)"),
        ("davies_bouldin", "Davies-Bouldin on PCA8 (lower = better)"),
        ("coassociation_gap", "Within - between co-association (higher = crisper)"),
    ]
    for ax, (metric, title) in zip(axes.ravel(), panels):
        ax.plot(k, sweep[metric], marker="o", color="#4b77a5", linewidth=1.6)
        ax.axvline(baseline_k, color="#c9a14a", linestyle="--", linewidth=1.2, label=f"KMeans k={baseline_k}")
        ax.axvline(sweep_peak_k, color="#b2182b", linestyle=":", linewidth=1.3, label=f"sweep peak k={sweep_peak_k}")
        ax.set_xlabel("k")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.set_xticks(k)
        ax.legend(fontsize=8)
    fig.suptitle("Consensus clustering (average linkage on 1 - co-association)", fontsize=12, fontweight="bold")
    save_figure(fig, out_path)


def _plot_pca_comparison(
    z_pca: np.ndarray,
    baseline_labels: np.ndarray,
    consensus_labels: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True, sharey=True)
    panels = [
        (axes[0], baseline_labels, "KMeans primary partition"),
        (axes[1], consensus_labels, "Consensus clustering partition"),
    ]
    for ax, labels, title in panels:
        unique = np.unique(labels)
        for idx, c in enumerate(unique):
            mask = labels == c
            ax.scatter(
                z_pca[mask, 0],
                z_pca[mask, 1],
                s=8,
                alpha=0.7,
                color=CLUSTER_COLORS[idx % len(CLUSTER_COLORS)],
                linewidths=0,
                label=f"C{int(c)}" if title.startswith("KMeans") else f"K{int(c)}",
            )
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(markerscale=2.5, fontsize=7, loc="best", ncol=2)
    save_figure(fig, out_path)


def _plot_consensus_cdf(
    coassociation: np.ndarray,
    pac: float,
    out_path: Path,
) -> None:
    co = np.asarray(coassociation, dtype=float)
    iu = np.triu_indices(co.shape[0], k=1)
    values = np.sort(co[iu])
    cdf = np.arange(1, len(values) + 1) / len(values)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(values, cdf, color="#4b77a5", linewidth=1.6)
    ax.axvspan(CONSENSUS_PAC_LOW, CONSENSUS_PAC_HIGH, color="#c9a14a", alpha=0.25, label="PAC band (0.1, 0.9)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Co-association value P(i, j)")
    ax.set_ylabel("Empirical CDF over pairs")
    ax.set_title(f"Consensus CDF (PAC = {pac:.3f})")
    ax.legend(fontsize=8)
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _md_table(df: pd.DataFrame, columns: list[str], headers: list[str]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in df[columns].itertuples(index=False):
        values = []
        for value in row:
            if isinstance(value, float):
                if np.isnan(value):
                    values.append("")
                elif abs(value) >= 100:
                    values.append(f"{value:,.1f}")
                else:
                    values.append(f"{value:.3f}")
            else:
                values.append(str(value).replace("|", "/"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _write_report(
    path: Path,
    *,
    iterations: int,
    baseline_k: int,
    sweep_peak_k: int,
    n_subspace_features: int,
    explained_variance: float,
    summary: pd.DataFrame,
    cluster_stability: pd.DataFrame,
    consensus_sweep: pd.DataFrame,
    consensus_summary: pd.DataFrame,
    anomaly_crosscheck: pd.DataFrame,
    n_points: int,
) -> None:
    parts: list[str] = []
    parts.append("# Bagging and consensus clustering diagnostics")
    parts.append("")
    parts.append(
        f"Generated by `python -m road_accident_analysis bagging` on the {n_points:,}-municipality clustering frame "
        f"(20 features; PCA{int(min(DEFAULT_PCA_COMPONENTS, 20))} explains {explained_variance:.1%} of variance)."
    )
    parts.append("")
    parts.append("## Method")
    parts.append(
        f"- **Bagged KMeans (bootstrap):** {iterations} bootstrap resamples; KMeans(k={baseline_k}, n_init={BAGGING_N_INIT}) "
        "on PCA8; every bag predicts all municipalities; labels aligned to the reference KMeans solution with the "
        "Hungarian algorithm; per-point confidence = maximum cluster membership share across bags, entropy is "
        f"normalised by log(k), margin = top1 - top2. Low-confidence threshold = {BAGGING_LOW_CONFIDENCE}."
    )
    parts.append(
        f"- **Consensus clustering:** {iterations} bootstrap resamples × random subspaces of {n_subspace_features}/20 "
        "features; KMeans(k=8) per bag; co-association matrix P(i, j) = share of bags where two municipalities "
        "share a cluster; average-linkage hierarchical clustering on 1 - P for k = 2..12."
    )
    parts.append(
        "- **Consensus diagnostics:** PAC = share of off-diagonal pairs with 0.1 < P < 0.9 (lower = crisper); "
        "co-association gap = mean within-cluster P minus mean between-cluster P (higher = better separation)."
    )
    parts.append("")
    parts.append("## Ensemble summary")
    parts.append(
        _md_table(
            summary,
            [
                "method",
                "space",
                "parameters",
                "mean_ari_vs_kmeans",
                "mean_pairwise_ari",
                "silhouette",
                "davies_bouldin",
                "pac",
                "mean_confidence",
                "share_low_confidence",
            ],
            ["Method", "Space", "Parameters", "ARI vs KMeans", "Mean pairwise ARI", "Silhouette", "Davies-Bouldin", "PAC", "Mean confidence/cohesion", "Share low (<0.6)"],
        )
    )
    parts.append("")
    parts.append("## Bootstrap bagging stability by KMeans cluster")
    parts.append(
        _md_table(
            cluster_stability,
            [
                "cluster",
                "n_municipalities",
                "mean_confidence",
                "median_confidence",
                "share_low_confidence",
                "mean_entropy",
                "mean_margin",
                "mean_consensus_cohesion",
                "top_bagging_cluster",
            ],
            ["Cluster", "n", "Mean confidence", "Median confidence", "Share <0.6", "Mean entropy", "Mean margin", "Mean consensus cohesion", "Top bagging cluster"],
        )
    )
    parts.append("")
    parts.append(f"## Consensus k evaluation (sweep peak k = {sweep_peak_k}, comparison partition at k = {baseline_k})")
    parts.append(
        "Diagnostic rule: among viable k (min cluster size >= 50), the sweep peak is the k with the largest "
        "consensus silhouette on the precomputed dissimilarity `1 - P` (ties break by co-association gap). "
        "The raw gap increases with k and is reported for inspection, not used for selection. If the peak sits "
        "at the upper sweep bound, treat it as a boundary diagnostic rather than a clear optimum; the "
        f"k = {baseline_k} consensus partition is still reported for a like-for-like comparison with KMeans."
    )
    parts.append(
        _md_table(
            consensus_sweep,
            [
                "k",
                "n_clusters",
                "min_cluster_size",
                "silhouette",
                "consensus_silhouette",
                "davies_bouldin",
                "within_coassociation",
                "between_coassociation",
                "coassociation_gap",
                "is_sweep_peak",
            ],
            ["k", "Clusters", "Min size", "Silhouette (PCA8)", "Silhouette (1-P)", "Davies-Bouldin", "Within P", "Between P", "P gap", "Sweep peak"],
        )
    )
    parts.append("")
    parts.append(f"## Consensus cluster summary (partition at k = {baseline_k})")
    parts.append(
        _md_table(
            consensus_summary,
            [
                "consensus_cluster",
                "consensus_label",
                "n_municipalities",
                "accident_count",
                "mean_consensus_cohesion",
                "top_states",
                "majority_kmeans_cluster",
                "majority_kmeans_share",
            ],
            ["Cluster", "Auto label", "n", "Accidents", "Mean cohesion", "Top states", "Majority KMeans", "Majority share"],
        )
    )
    parts.append("")
    parts.append("## Cross-check with anomaly flags")
    if anomaly_crosscheck.empty:
        parts.append("Anomaly flags were not available when this report was generated; run the `anomalies` stage first.")
    else:
        parts.append(
            _md_table(
                anomaly_crosscheck,
                [
                    "group",
                    "n_municipalities",
                    "mean_bagging_confidence",
                    "median_bagging_confidence",
                    "share_low_bagging_confidence",
                    "mean_bagging_entropy",
                    "mean_bagging_margin",
                    "mean_consensus_cohesion",
                    "share_low_consensus_cohesion",
                    "mean_consensus_margin",
                ],
                ["Group", "n", "Mean conf.", "Median conf.", "Share conf.<0.6", "Mean entropy", "Mean margin", "Mean consensus cohesion", "Share cohesion<0.6", "Mean consensus margin"],
            )
        )
        anomaly_rows = anomaly_crosscheck.set_index("group")
        if "Consensus anomalies (>=2 votes)" in anomaly_rows.index and "Normal (not anomaly)" in anomaly_rows.index:
            a_row = anomaly_rows.loc["Consensus anomalies (>=2 votes)"]
            n_row = anomaly_rows.loc["Normal (not anomaly)"]
            parts.append("")
            parts.append(
                f"- Mean bagging confidence: anomalies **{a_row['mean_bagging_confidence']:.3f}** vs normal "
                f"**{n_row['mean_bagging_confidence']:.3f}** (diff {a_row['mean_bagging_confidence'] - n_row['mean_bagging_confidence']:+.3f})."
            )
            parts.append(
                f"- Mean consensus cohesion: anomalies **{a_row['mean_consensus_cohesion']:.3f}** vs normal "
                f"**{n_row['mean_consensus_cohesion']:.3f}** (diff {a_row['mean_consensus_cohesion'] - n_row['mean_consensus_cohesion']:+.3f})."
            )
            parts.append(
                "- **Interpretation:** bagging confidence measures membership certainty near cluster boundaries, "
                "not outlyingness. Extreme municipalities can be assigned confidently to one cluster in every bag; "
                "compare this table with `anomaly_votes` and raw feature deviations instead of treating low/high "
                "confidence as an anomaly score. Consensus cohesion uses a different scale (random-subspace "
                "co-association is diluted), so compare groups rather than the absolute 0.6 threshold."
            )
    parts.append("")
    parts.append("## How to read this")
    parts.append(
        "1. **Bagging confidence answers membership certainty**, not whether a point is an outlier. KMeans always "
        "assigns every point to a cluster, so an extreme municipality can still have high confidence if the "
        "bootstrap centroids stay in the same relative configuration; compare it with `anomaly_votes` and "
        "consensus margin."
    )
    parts.append(
        "2. **Co-association heatmap** shows block structure: bright diagonal blocks mean the KMeans partition is "
        "recovered consistently under bootstrap and feature-subspace perturbations; weak blocks identify clusters "
        "whose boundaries depend on the sample or selected features."
    )
    parts.append(
        "3. **Low confidence / low consensus cohesion / high entropy** flags boundary or heterogeneous "
        "municipalities. They are natural candidates for manual inspection together with "
        "`context_notes` from the anomaly stage."
    )
    parts.append(
        "4. **Consensus clustering is a stability aggregation, not a brand-new behavioural taxonomy**; it still "
        "inherits the continuous feature geometry and denominator caveats of the input rates."
    )
    parts.append("")
    parts.append("## Files")
    parts.append("- `data/processed/municipality_bagging.csv` — per-municipality bagging confidence/entropy/margin, soft memberships, consensus labels/cohesion")
    parts.append("- `data/processed/bagging_coassociation.npz` — full co-association matrix, AGS, baseline and consensus labels")
    parts.append("- `outputs/tables/bagging_method_summary.csv` — ensemble-level summary")
    parts.append("- `outputs/tables/bagging_cluster_stability.csv` — per-KMeans-cluster stability")
    parts.append("- `outputs/tables/bagging_consensus_k_evaluation.csv` — consensus k sweep")
    parts.append("- `outputs/tables/bagging_consensus_cluster_summary.csv` — consensus cluster profiles")
    parts.append("- `outputs/tables/bagging_consensus_vs_kmeans.csv` — crosstab of baseline vs consensus partitions")
    parts.append("- `outputs/tables/bagging_anomaly_crosscheck.csv` — confidence comparison for anomaly groups")
    parts.append("- `outputs/figures/bagging_coassociation_heatmap.png`, `bagging_confidence.png`, `bagging_consensus_k_evaluation.png`, `bagging_pca_comparison.png`, `bagging_consensus_cdf.png`")
    parts.append("")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_bagging(
    paths: Paths,
    *,
    iterations: int = DEFAULT_BAGGING_ITERATIONS,
    min_accidents: int = DEFAULT_MIN_ACCIDENTS,
    random_state: int = DEFAULT_RANDOM_STATE,
    subspace_fraction: float = DEFAULT_SUBSPACE_FRACTION,
    logger: logging.Logger | None = None,
) -> BaggingResult:
    """Run bootstrap bagging and consensus clustering diagnostics."""
    log = logger or LOGGER
    if iterations < 2:
        raise ValueError("Bagging requires at least 2 iterations")

    if not paths.clustering_file.exists():
        from .clustering import run_clustering

        log.info("Clustering file not found; running primary clustering first")
        run_clustering(paths, min_accidents=min_accidents, random_state=random_state, logger=log)

    frame = pd.read_csv(paths.clustering_file, dtype={"AGS": str}, low_memory=False)
    frame = frame.reset_index(drop=True)
    frame["AGS"] = _normalise_ags(frame["AGS"])
    missing = [c for c in CLUSTER_FEATURES + ["cluster", "state_name", "municipality_name", "accident_count"] if c not in frame.columns]
    if missing:
        raise KeyError(f"Clustering file lacks columns: {missing}")

    baseline_labels = frame["cluster"].astype(int).to_numpy()
    baseline_k = int(len(np.unique(baseline_labels)))
    n = len(frame)
    log.info(
        "Bagging diagnostics: %d municipalities, k=%d, B=%d iterations, subspace=%.0f%%",
        n,
        baseline_k,
        iterations,
        100 * subspace_fraction,
    )

    x_scaled = StandardScaler().fit_transform(frame[CLUSTER_FEATURES].to_numpy(dtype=float))
    z_frame = pd.DataFrame(x_scaled, columns=CLUSTER_FEATURES)
    pca = PCA(n_components=int(min(DEFAULT_PCA_COMPONENTS, x_scaled.shape[1], n)), random_state=random_state)
    z_pca = pca.fit_transform(x_scaled)
    explained_variance = float(pca.explained_variance_ratio_.sum())

    # 1) Bootstrap bagged KMeans on PCA8.
    bag_points, _bag_label_matrix, bag_ari_base, bag_ari_pairwise = bootstrap_kmeans_ensemble(
        z_pca,
        baseline_labels,
        k=baseline_k,
        iterations=iterations,
        random_state=random_state,
    )

    # 2) Random-subspace bootstrap ensemble + co-association matrix.
    coassociation, subspace_ari_base, subspace_ari_pairwise, n_subspace_features = subspace_bagging_coassociation(
        x_scaled,
        baseline_labels,
        k=baseline_k,
        iterations=iterations,
        random_state=random_state,
        subspace_fraction=subspace_fraction,
    )
    pac = pac_value(coassociation)

    # 3) Consensus clustering on 1 - co-association.
    k_max = max(DEFAULT_K_MAX, baseline_k)
    consensus_sweep, labels_by_k = consensus_k_sweep(
        coassociation,
        z_pca,
        k_min=2,
        k_max=k_max,
        min_cluster_size=CLUSTER_MIN_SIZE,
    )
    sweep_peak_k = select_consensus_k(consensus_sweep, min_cluster_size=CLUSTER_MIN_SIZE)
    consensus_sweep["is_sweep_peak"] = consensus_sweep["k"].astype(int) == sweep_peak_k
    consensus_labels = labels_by_k[baseline_k]
    consensus_peak_labels = labels_by_k[sweep_peak_k]

    cohesion, second_cohesion, consensus_margin = consensus_point_cohesion(coassociation, consensus_labels)

    # Assemble per-municipality table.
    base = frame[
        ["AGS", "state_name", "municipality_name", "cluster", "cluster_label", "accident_count"]
    ].copy()
    points = pd.concat(
        [
            base,
            bag_points,
            pd.DataFrame(
                {
                    "consensus_cluster": consensus_labels.astype(int),
                    "consensus_cluster_sweep_peak": consensus_peak_labels.astype(int),
                    "consensus_cohesion": cohesion,
                    "consensus_second_cohesion": second_cohesion,
                    "consensus_margin": consensus_margin,
                    "pc1": z_pca[:, 0],
                    "pc2": z_pca[:, 1] if z_pca.shape[1] > 1 else 0.0,
                }
            ),
        ],
        axis=1,
    )

    cluster_stability = _cluster_stability_table(points)
    consensus_summary = _consensus_summary(frame, z_frame, consensus_labels, cohesion, baseline_labels)
    consensus_crosstab = pd.crosstab(
        baseline_labels,
        consensus_labels,
        rownames=["kmeans_cluster"],
        colnames=["consensus_cluster"],
    ).reset_index()
    anomaly_crosscheck = _anomaly_crosscheck(points, paths)

    consensus_row = consensus_sweep.loc[consensus_sweep["k"] == baseline_k].iloc[0]
    summary = pd.DataFrame(
        [
            {
                "method": "Bagged KMeans (bootstrap)",
                "space": "PCA8",
                "parameters": f"B={iterations}, k={baseline_k}, n_init={BAGGING_N_INIT}",
                "mean_ari_vs_kmeans": bag_ari_base,
                "mean_pairwise_ari": bag_ari_pairwise,
                "silhouette": float(silhouette_score(z_pca, baseline_labels)),
                "davies_bouldin": float(davies_bouldin_score(z_pca, baseline_labels)),
                "pac": np.nan,
                "mean_confidence": float(points["bagging_confidence"].mean()),
                "share_low_confidence": float((points["bagging_confidence"] < BAGGING_LOW_CONFIDENCE).mean()),
                "notes": "bootstrap rows, PCA8, predictions for all points",
            },
            {
                "method": "Consensus clustering (random-subspace bagging)",
                "space": f"20 features, {n_subspace_features}/20 per bag",
                "parameters": f"B={iterations}, k={baseline_k} comparison; avg linkage on 1-P",
                "mean_ari_vs_kmeans": float(adjusted_rand_score(baseline_labels, consensus_labels)),
                "mean_pairwise_ari": subspace_ari_pairwise,
                "silhouette": float(consensus_row["silhouette"]),
                "davies_bouldin": float(consensus_row["davies_bouldin"]),
                "pac": pac,
                "mean_confidence": float(cohesion.mean()),
                "share_low_confidence": float((cohesion < BAGGING_LOW_CONFIDENCE).mean()),
                "notes": f"sweep peak k={sweep_peak_k}; comparison partition at k={baseline_k}; NMI vs KMeans={normalized_mutual_info_score(baseline_labels, consensus_labels):.3f}",
            },
        ]
    )
    summary["mean_ari_vs_kmeans"] = summary["mean_ari_vs_kmeans"].astype(float)

    # Persist tables and matrix.
    points.to_csv(paths.bagging_file, index=False)
    np.savez_compressed(
        paths.coassociation_file,
        coassociation=coassociation.astype(np.float32),
        AGS=frame["AGS"].to_numpy(dtype="U8"),
        kmeans_cluster=baseline_labels.astype(np.int16),
        consensus_cluster=consensus_labels.astype(np.int16),
        consensus_cluster_sweep_peak=consensus_peak_labels.astype(np.int16),
    )
    table_paths = {
        "bagging_method_summary": paths.tables_dir / "bagging_method_summary.csv",
        "bagging_cluster_stability": paths.tables_dir / "bagging_cluster_stability.csv",
        "bagging_consensus_k_evaluation": paths.tables_dir / "bagging_consensus_k_evaluation.csv",
        "bagging_consensus_cluster_summary": paths.tables_dir / "bagging_consensus_cluster_summary.csv",
        "bagging_consensus_vs_kmeans": paths.tables_dir / "bagging_consensus_vs_kmeans.csv",
        "bagging_anomaly_crosscheck": paths.tables_dir / "bagging_anomaly_crosscheck.csv",
    }
    summary.to_csv(table_paths["bagging_method_summary"], index=False)
    cluster_stability.to_csv(table_paths["bagging_cluster_stability"], index=False)
    consensus_sweep.to_csv(table_paths["bagging_consensus_k_evaluation"], index=False)
    consensus_summary.to_csv(table_paths["bagging_consensus_cluster_summary"], index=False)
    consensus_crosstab.to_csv(table_paths["bagging_consensus_vs_kmeans"], index=False)
    anomaly_crosscheck.to_csv(table_paths["bagging_anomaly_crosscheck"], index=False)

    # Persist figures.
    figure_paths = {
        "bagging_coassociation_heatmap": paths.figures_dir / "bagging_coassociation_heatmap.png",
        "bagging_confidence": paths.figures_dir / "bagging_confidence.png",
        "bagging_consensus_k_evaluation": paths.figures_dir / "bagging_consensus_k_evaluation.png",
        "bagging_pca_comparison": paths.figures_dir / "bagging_pca_comparison.png",
        "bagging_consensus_cdf": paths.figures_dir / "bagging_consensus_cdf.png",
    }
    _plot_coassociation_heatmap(coassociation, baseline_labels, figure_paths["bagging_coassociation_heatmap"])
    _plot_confidence(points, cluster_stability, figure_paths["bagging_confidence"])
    _plot_consensus_k_evaluation(
        consensus_sweep,
        baseline_k=baseline_k,
        sweep_peak_k=sweep_peak_k,
        out_path=figure_paths["bagging_consensus_k_evaluation"],
    )
    _plot_pca_comparison(
        z_pca,
        baseline_labels,
        consensus_labels,
        figure_paths["bagging_pca_comparison"],
    )
    _plot_consensus_cdf(coassociation, pac, figure_paths["bagging_consensus_cdf"])

    report_path = paths.reports_dir / "bagging_report.md"
    _write_report(
        report_path,
        iterations=iterations,
        baseline_k=baseline_k,
        sweep_peak_k=sweep_peak_k,
        n_subspace_features=n_subspace_features,
        explained_variance=explained_variance,
        summary=summary,
        cluster_stability=cluster_stability,
        consensus_sweep=consensus_sweep,
        consensus_summary=consensus_summary,
        anomaly_crosscheck=anomaly_crosscheck,
        n_points=n,
    )

    outputs: dict[str, Path] = {
        "bagging_points": paths.bagging_file,
        "coassociation_matrix": paths.coassociation_file,
        "report": report_path,
        **table_paths,
        **figure_paths,
    }
    log.info(
        "Bagging diagnostics done: bagging mean pairwise ARI=%.3f, confidence=%.3f; "
        "consensus k=%d (sweep peak k=%d), ARI vs KMeans=%.3f, PAC=%.3f; low-confidence share=%.1f%%",
        bag_ari_pairwise,
        float(points["bagging_confidence"].mean()),
        baseline_k,
        sweep_peak_k,
        float(adjusted_rand_score(baseline_labels, consensus_labels)),
        pac,
        100 * float((points["bagging_confidence"] < BAGGING_LOW_CONFIDENCE).mean()),
    )
    return BaggingResult(
        summary=summary,
        points=points,
        cluster_stability=cluster_stability,
        consensus_sweep=consensus_sweep,
        consensus_summary=consensus_summary,
        consensus_crosstab=consensus_crosstab,
        anomaly_crosscheck=anomaly_crosscheck,
        sweep_peak_k=sweep_peak_k,
        outputs=outputs,
    )