"""Municipality clustering with data-driven resolution selection.

Upstream produced four clusters from k-means on 15 raw share features. That is
too coarse for targeted safety planning, and the share features are collinear
(each group sums to one). Here we:

1. use 20 features covering exposure, severity, light, road surface, behaviour
   and vehicle involvement, with log-transformed exposure and one reference
   category dropped per compositional group;
2. restrict clustering to municipalities with at least ``min_accidents``
   accidents so that shares are not dominated by sampling noise from
   one-accident municipalities;
3. reduce collinearity with PCA (8 components) before k-means;
4. evaluate k = 2..12 with silhouette, Calinski-Harabasz and Davies-Bouldin
   scores, and default to k = 8 (the Davies-Bouldin optimum, twice the
   resolution of the upstream solution, with every cluster >= 50 municipalities);
5. give every cluster an automatic descriptive name derived from its
   standardised profile.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import (
    CLUSTER_COLORS,
    CLUSTER_FEATURES,
    CLUSTER_MIN_SIZE,
    DEFAULT_K_MAX,
    DEFAULT_MIN_ACCIDENTS,
    DEFAULT_N_CLUSTERS,
    DEFAULT_PCA_COMPONENTS,
    DEFAULT_RANDOM_STATE,
    FEATURE_TAGS,
    Paths,
)
from .plotting import save_figure

LOGGER = logging.getLogger("road_accident_analysis.clustering")


@dataclass
class ClusterModel:
    clustered: pd.DataFrame
    evaluation: pd.DataFrame
    profiles: pd.DataFrame
    profile_z: pd.DataFrame
    summary: pd.DataFrame
    loadings: pd.DataFrame
    explained_variance_ratio: np.ndarray
    k: int
    min_accidents: int
    n_features: int


def prepare_cluster_frame(municipality_table: pd.DataFrame, min_accidents: int) -> pd.DataFrame:
    """Select municipalities with enough accidents and complete features."""
    required = CLUSTER_FEATURES + ["accident_count", "has_population"]
    missing_cols = [c for c in required if c not in municipality_table.columns]
    if missing_cols:
        raise KeyError(f"Municipality table is missing columns: {missing_cols}")

    mask = (
        (municipality_table["accident_count"] >= min_accidents)
        & municipality_table["has_population"].astype(bool)
        & municipality_table[CLUSTER_FEATURES].notna().all(axis=1)
        & np.isfinite(municipality_table[CLUSTER_FEATURES].to_numpy(dtype=float)).all(axis=1)
    )
    return municipality_table.loc[mask].reset_index(drop=True)


def evaluate_cluster_counts(
    data: np.ndarray,
    *,
    k_min: int = 2,
    k_max: int = DEFAULT_K_MAX,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> pd.DataFrame:
    """Fit k-means for each k and collect internal validation metrics."""
    n = data.shape[0]
    records: list[dict[str, Any]] = []
    silhouette_sample = min(3000, n) if n > 3000 else None
    for k in range(k_min, min(k_max, n - 1) + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(data)
        sizes = np.bincount(labels, minlength=k)
        records.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": float(
                    silhouette_score(data, labels, sample_size=silhouette_sample, random_state=0)
                )
                if silhouette_sample
                else float(silhouette_score(data, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(data, labels)),
                "davies_bouldin": float(davies_bouldin_score(data, labels)),
                "min_cluster_size": int(sizes.min()),
                "max_cluster_share": float(sizes.max() / n),
            }
        )
    return pd.DataFrame(records)


def select_k(
    evaluation: pd.DataFrame,
    *,
    requested_k: int | None = None,
    default_k: int = DEFAULT_N_CLUSTERS,
    min_cluster_size: int = CLUSTER_MIN_SIZE,
) -> int:
    """Choose k: explicit request first, then the documented default, else best DB."""
    available = set(evaluation["k"].astype(int))
    if requested_k is not None:
        if requested_k not in available:
            raise ValueError(f"Requested k={requested_k} is outside evaluated range {sorted(available)}")
        return int(requested_k)
    viable = evaluation[evaluation["min_cluster_size"] >= min_cluster_size]
    if default_k in set(viable["k"].astype(int)):
        return int(default_k)
    if not viable.empty:
        return int(viable.sort_values("davies_bouldin").iloc[0]["k"])
    return int(evaluation.sort_values("davies_bouldin").iloc[0]["k"])


def auto_label_cluster(z_scores: pd.Series, *, top_n: int = 3, threshold: float = 0.45) -> str:
    """Build a deterministic descriptive name from a cluster's z-score profile."""
    positive = z_scores.sort_values(ascending=False)
    chosen = [f for f, v in positive.items() if v >= threshold][:top_n]
    if not chosen:
        chosen = [positive.index[0]]
    tags = [FEATURE_TAGS.get(f, f.replace("_rate", "").replace("_", " ")) for f in chosen]
    prefix = "Rural " if z_scores.get("log_accidents_per_km2", 0.0) <= -0.4 else ""
    return prefix + " / ".join(tags)


def _cluster_summary(
    clustered: pd.DataFrame, k: int
) -> pd.DataFrame:
    rows = []
    total_accidents = int(clustered["accident_count"].sum())
    for c in range(k):
        sub = clustered[clustered["cluster"] == c]
        state_share = sub["state_name"].value_counts(normalize=True).head(3)
        top_states = "; ".join(f"{name} ({share:.0%})" for name, share in state_share.items())
        rows.append(
            {
                "cluster": c,
                "cluster_label": sub["cluster_label"].iloc[0],
                "cluster_color": sub["cluster_color"].iloc[0],
                "n_municipalities": int(len(sub)),
                "accident_count": int(sub["accident_count"].sum()),
                "share_of_clustered_accidents": round(
                    float(sub["accident_count"].sum() / total_accidents) if total_accidents else 0.0, 4
                ),
                "mean_accidents_per_100k": round(float(sub["accidents_per_100k"].mean()), 1),
                "mean_accidents_per_km2": round(float(sub["accidents_per_km2"].mean()), 2),
                "mean_fatal_rate": round(float(sub["fatal_rate"].mean()), 4),
                "mean_severe_rate": round(float(sub["severe_rate"].mean()), 4),
                "top_states": top_states,
            }
        )
    return pd.DataFrame(rows)


def _plot_k_evaluation(evaluation: pd.DataFrame, chosen_k: int, out_path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    metrics = [
        ("inertia", "Inertia (within-cluster SS)", "Elbow"),
        ("silhouette", "Silhouette score (higher is better)", "Silhouette"),
        ("davies_bouldin", "Davies-Bouldin index (lower is better)", "Davies-Bouldin"),
    ]
    for ax, (col, ylabel, title) in zip(axes, metrics):
        ax.plot(evaluation["k"], evaluation[col], marker="o", color="#4b77a5")
        ax.axvline(chosen_k, color="#d62728", linestyle="--", linewidth=1.2, label=f"chosen k={chosen_k}")
        ax.set_xlabel("Number of clusters (k)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(evaluation["k"])
        ax.legend(loc="best")
    fig.suptitle(f"Cluster-count evaluation (selected k = {chosen_k})", y=1.02)
    save_figure(fig, out_path)


def _plot_pca_scatter(clustered: pd.DataFrame, out_path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for c, group in clustered.groupby("cluster"):
        ax.scatter(
            group["pc1"],
            group["pc2"],
            s=14,
            alpha=0.65,
            color=group["cluster_color"].iloc[0],
            label=f"C{c}: {group['cluster_label'].iloc[0]}",
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Municipalities in PCA space, coloured by cluster")
    ax.legend(fontsize=7.5, loc="best", frameon=True)
    save_figure(fig, out_path)


def _plot_profile_heatmap(profile_z: pd.DataFrame, out_path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5.5))
    row_labels = [f"C{idx}" for idx in profile_z.index]
    data = profile_z[[c for c in profile_z.columns if c != "cluster_label"]].copy()
    data.index = row_labels
    sns.heatmap(
        data,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        cbar_kws={"label": "Standardised deviation from national mean (z)"},
        ax=ax,
    )
    ax.set_title("Cluster profiles: standardised feature centroids")
    ax.set_xticklabels([t.get_text().replace("_rate", "").replace("_", " ") for t in ax.get_xticklabels()], rotation=45, ha="right")
    save_figure(fig, out_path)


def _plot_state_composition(composition: pd.DataFrame, labels: dict[int, str], out_path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    bottom = np.zeros(len(composition))
    for c in composition.columns:
        values = composition[c].to_numpy()
        ax.barh(
            composition.index,
            width=values,
            left=bottom,
            color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
            label=f"C{c}: {labels[c]}",
            height=0.75,
        )
        bottom += values
    ax.set_xlabel("Share of clustered municipalities")
    ax.set_title("Cluster composition by federal state")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    save_figure(fig, out_path)


def run_clustering(
    paths: Paths,
    *,
    k: int | None = None,
    min_accidents: int = DEFAULT_MIN_ACCIDENTS,
    n_components: int = DEFAULT_PCA_COMPONENTS,
    k_max: int = DEFAULT_K_MAX,
    random_state: int = DEFAULT_RANDOM_STATE,
    logger: logging.Logger | None = None,
) -> ClusterModel:
    """Run the full clustering stage and persist tables and figures."""
    log = logger or LOGGER
    if not paths.municipality_level_file.exists():
        from .municipality import prepare_tables

        prepare_tables(paths, log)
    municipality_table = pd.read_csv(paths.municipality_level_file, low_memory=False)

    frame = prepare_cluster_frame(municipality_table, min_accidents)
    if len(frame) < 50:
        raise ValueError(
            f"Only {len(frame)} municipalities meet the clustering threshold "
            f"(min_accidents={min_accidents}); lower the threshold."
        )
    accident_coverage = frame["accident_count"].sum() / municipality_table["accident_count"].sum()
    log.info(
        "Clustering frame: %d of %d municipalities (>= %d accidents), covering %.1f%% of all accidents",
        len(frame),
        len(municipality_table),
        min_accidents,
        100 * accident_coverage,
    )

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(frame[CLUSTER_FEATURES].to_numpy(dtype=float))

    n_comp = int(min(n_components, x_scaled.shape[1], x_scaled.shape[0]))
    pca = PCA(n_components=n_comp, random_state=random_state)
    z_pca = pca.fit_transform(x_scaled)

    evaluation = evaluate_cluster_counts(
        z_pca, k_min=2, k_max=k_max, random_state=random_state
    )
    chosen_k = select_k(evaluation, requested_k=k)
    evaluation["is_selected"] = evaluation["k"].astype(int) == chosen_k

    kmeans = KMeans(n_clusters=chosen_k, n_init=50, random_state=random_state)
    labels = kmeans.fit_predict(z_pca)

    clustered = frame.copy()
    clustered["cluster"] = labels.astype(int)
    clustered["pc1"] = z_pca[:, 0]
    clustered["pc2"] = z_pca[:, 1] if z_pca.shape[1] > 1 else 0.0

    # Exact profile in original feature space and its standardized version.
    profile_raw = clustered.groupby("cluster")[CLUSTER_FEATURES].mean()
    overall_mean = clustered[CLUSTER_FEATURES].mean()
    overall_std = clustered[CLUSTER_FEATURES].std(ddof=0).replace(0, np.nan)
    profile_z = (profile_raw - overall_mean) / overall_std
    profile_z = profile_z.fillna(0.0)

    labels_map: dict[int, str] = {}
    for c in range(chosen_k):
        labels_map[c] = auto_label_cluster(profile_z.loc[c])
    # Guarantee unique labels in case two clusters receive the same description.
    seen: dict[str, int] = {}
    for c, name in labels_map.items():
        if name in seen:
            labels_map[c] = f"{name} (type {seen[name] + 2})"
        seen.setdefault(name, 0)
        seen[name] += 1

    clustered["cluster_label"] = clustered["cluster"].map(labels_map)
    clustered["cluster_color"] = clustered["cluster"].map(
        {c: CLUSTER_COLORS[c % len(CLUSTER_COLORS)] for c in range(chosen_k)}
    )

    profile_raw.insert(0, "cluster_label", [labels_map[c] for c in profile_raw.index])
    profile_z.insert(0, "cluster_label", [labels_map[c] for c in profile_z.index])

    summary = _cluster_summary(clustered, chosen_k)
    loadings = pd.DataFrame(
        pca.components_.T,
        index=CLUSTER_FEATURES,
        columns=[f"PC{i + 1}" for i in range(pca.n_components_)],
    )

    composition = (
        clustered.groupby(["state_name", "cluster"]).size().unstack(fill_value=0).reindex(columns=range(chosen_k), fill_value=0)
    )
    composition_share = composition.div(composition.sum(axis=1), axis=0)

    # ---- persist tables --------------------------------------------------
    clusters_out = clustered.drop(columns=["pc1", "pc2"])
    clusters_out.to_csv(paths.clustering_file, index=False)
    evaluation.to_csv(paths.tables_dir / "cluster_k_evaluation.csv", index=False)
    profile_raw.to_csv(paths.tables_dir / "cluster_profiles.csv")
    profile_z.to_csv(paths.tables_dir / "cluster_profile_zscores.csv")
    summary.to_csv(paths.tables_dir / "cluster_summary.csv", index=False)
    loadings.to_csv(paths.tables_dir / "cluster_pca_loadings.csv")
    composition.to_csv(paths.tables_dir / "cluster_state_counts.csv")
    composition_share.to_csv(paths.tables_dir / "cluster_state_composition.csv")

    # ---- persist figures -------------------------------------------------
    _plot_k_evaluation(evaluation, chosen_k, paths.figures_dir / "cluster_k_evaluation.png")
    _plot_pca_scatter(clustered, paths.figures_dir / "cluster_pca_scatter.png")
    _plot_profile_heatmap(profile_z, paths.figures_dir / "cluster_profile_heatmap.png")
    _plot_state_composition(composition_share, labels_map, paths.figures_dir / "state_cluster_composition.png")

    log.info("Selected k=%d; cluster sizes: %s", chosen_k, summary["n_municipalities"].tolist())
    for row in summary.itertuples(index=False):
        log.info("  C%d %-55s n=%4d accidents=%6d", row.cluster, row.cluster_label, row.n_municipalities, row.accident_count)

    return ClusterModel(
        clustered=clustered,
        evaluation=evaluation,
        profiles=profile_raw,
        profile_z=profile_z,
        summary=summary,
        loadings=loadings,
        explained_variance_ratio=pca.explained_variance_ratio_,
        k=chosen_k,
        min_accidents=min_accidents,
        n_features=len(CLUSTER_FEATURES),
    )