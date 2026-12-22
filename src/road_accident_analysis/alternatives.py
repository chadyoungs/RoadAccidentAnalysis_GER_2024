"""Alternative clustering methods and density-based model comparison.

The primary segmentation in :mod:`road_accident_analysis.clustering` is a
k-means solution on eight PCA components. This module stress-tests that choice
against other families:

- Agglomerative (Ward) clustering and Gaussian Mixture Models in the same
  8-dimensional PCA space;
- DBSCAN and HDBSCAN on a parameter grid, in both the 8D PCA space and the
  first two PCA components.

Density-based methods behave poorly in high-dimensional continuous data (the
8D DBSCAN sweep collapses to a single cluster for almost every ``eps``, and 8D
HDBSCAN treats almost all points as noise). In 2D PCA space both methods
recover a dense urban core plus a larger mainstream group and mark roughly
8% of municipalities as density noise. Because a full partition into many
profiles is required for clustering, k-means remains the primary model, while
the density results serve as a robustness check and as a second opinion on
outlying municipalities.

All parameter sweeps are persisted so the comparison is reproducible.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .clustering import auto_label_cluster, prepare_cluster_frame
from .config import (
    CLUSTER_FEATURES,
    DEFAULT_MIN_ACCIDENTS,
    DEFAULT_N_CLUSTERS,
    DEFAULT_PCA_COMPONENTS,
    DEFAULT_RANDOM_STATE,
    DENSITY_MAX_NOISE_SHARE,
    DENSITY_MIN_CLUSTER_SIZE,
    FEATURE_TAGS,
    Paths,
)
from .plotting import PALETTE, save_figure

LOGGER = logging.getLogger("road_accident_analysis.alternatives")


@dataclass
class AlternativeResult:
    comparison: pd.DataFrame
    sweep: pd.DataFrame
    assignments: pd.DataFrame
    cluster_summary: pd.DataFrame
    outputs: dict[str, Path]


def _normalise_ags(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(8)


def _cluster_metrics(
    labels: np.ndarray,
    embedding: np.ndarray,
    baseline_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute internal metrics on non-noise points and agreement with baseline."""
    labels = np.asarray(labels, dtype=int)
    mask = labels != -1
    clustered_labels = np.unique(labels[mask])
    n_clusters = int(len(clustered_labels))
    sizes = np.array([int((labels == c).sum()) for c in clustered_labels], dtype=int)

    record: dict[str, Any] = {
        "n_clusters": n_clusters,
        "n_noise": int((~mask).sum()),
        "noise_share": float((~mask).mean()) if len(labels) else float("nan"),
        "coverage_share": float(mask.mean()) if len(labels) else float("nan"),
        "min_size": int(sizes.min()) if n_clusters else 0,
        "max_size": int(sizes.max()) if n_clusters else 0,
        "silhouette": float("nan"),
        "calinski_harabasz": float("nan"),
        "davies_bouldin": float("nan"),
        "ari_vs_kmeans": float("nan"),
        "nmi_vs_kmeans": float("nan"),
    }
    if n_clusters >= 2 and int(mask.sum()) > n_clusters:
        emb = embedding[mask]
        y = labels[mask]
        record["silhouette"] = float(silhouette_score(emb, y))
        record["calinski_harabasz"] = float(calinski_harabasz_score(emb, y))
        record["davies_bouldin"] = float(davies_bouldin_score(emb, y))
        if baseline_labels is not None:
            base = np.asarray(baseline_labels, dtype=int)[mask]
            if len(np.unique(base)) >= 2:
                record["ari_vs_kmeans"] = float(adjusted_rand_score(base, y))
                record["nmi_vs_kmeans"] = float(normalized_mutual_info_score(base, y))
    return record


def select_density_candidate(sweep: pd.DataFrame, method: str) -> int | None:
    """Pick the best viable density configuration for ``method``.

    A configuration is viable when it finds at least two clusters, keeps every
    cluster at ``>= DENSITY_MIN_CLUSTER_SIZE`` and leaves at most
    ``DENSITY_MAX_NOISE_SHARE`` of municipalities as noise. Among viable
    configurations the highest ``silhouette - 0.5 * noise_share`` wins. If no
    configuration is viable, fall back to the lowest-noise configuration with
    at least two clusters; return ``None`` when no multi-cluster fit exists.
    """
    subset = sweep[sweep["method"] == method]
    if subset.empty:
        return None
    viable = subset[subset["viable"].astype(bool) & subset["selection_score"].notna()]
    if not viable.empty:
        ordered = viable.sort_values(
            ["selection_score", "noise_share", "min_size"],
            ascending=[False, True, False],
        )
        return int(ordered.index[0])
    multi = subset[subset["n_clusters"] >= 2]
    if multi.empty:
        return None
    ordered = multi.assign(_sil=multi["silhouette"].fillna(-1.0)).sort_values(
        ["noise_share", "_sil"], ascending=[True, False]
    )
    return int(ordered.index[0])


def _sweep_density(
    z2: np.ndarray,
    z8: np.ndarray,
    baseline_labels: np.ndarray,
    *,
    log: logging.Logger,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Run the DBSCAN and HDBSCAN parameter grids and return metrics + labels."""
    candidates: list[dict[str, Any]] = []

    def add(method: str, space: str, params: dict[str, Any], labels: np.ndarray, embedding: np.ndarray) -> None:
        metrics = _cluster_metrics(labels, embedding, baseline_labels)
        candidates.append(
            {
                "method": method,
                "space": space,
                **params,
                **metrics,
                "params": (
                    f"eps={params['eps']}, min_samples={params['min_samples']}"
                    if method == "DBSCAN"
                    else f"min_cluster_size={params['min_cluster_size_param']}, min_samples={params['min_samples']}"
                )
                + f" ({space})",
                "labels": labels,
            }
        )

    eps_2d = np.round(np.arange(0.10, 0.61, 0.025), 3)
    eps_8d = np.round(np.arange(1.0, 4.01, 0.25), 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for space, embedding, eps_grid, min_samples_grid in [
            ("pca2", z2, eps_2d, (10, 15, 20, 25)),
            ("pca8", z8, eps_8d, (10, 15, 20)),
        ]:
            for min_samples in min_samples_grid:
                for eps in eps_grid:
                    labels = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(embedding)
                    add(
                        "DBSCAN",
                        space,
                        {"eps": float(eps), "min_samples": int(min_samples), "min_cluster_size_param": np.nan},
                        labels,
                        embedding,
                    )

        # 2D HDBSCAN explores meaningful dense cores; 8D configs document the
        # high-dimensional collapse (mostly all-noise).
        for space, embedding, mcs_grid, ms_grid in [
            ("pca2", z2, (15, 20, 25, 30, 40, 50, 75, 100), (2, 3, 5, 8, 10, 12, 15)),
            ("pca8", z8, (20, 30, 50), (2, 3, 5, 10)),
        ]:
            for mcs in mcs_grid:
                for ms in ms_grid:
                    labels = HDBSCAN(min_cluster_size=int(mcs), min_samples=int(ms)).fit_predict(embedding)
                    add(
                        "HDBSCAN",
                        space,
                        {"eps": np.nan, "min_samples": int(ms), "min_cluster_size_param": int(mcs)},
                        labels,
                        embedding,
                    )

    sweep = pd.DataFrame([{k: v for k, v in c.items() if k != "labels"} for c in candidates])
    sweep["viable"] = (
        (sweep["n_clusters"] >= 2)
        & (sweep["min_size"] >= DENSITY_MIN_CLUSTER_SIZE)
        & (sweep["noise_share"] <= DENSITY_MAX_NOISE_SHARE)
    )
    sweep["selection_score"] = sweep["silhouette"] - 0.5 * sweep["noise_share"]
    for idx, row in sweep.iterrows():
        candidates[idx]["viable"] = bool(row["viable"])
        candidates[idx]["selection_score"] = float(row["selection_score"])
    log.info(
        "Density sweep: %d DBSCAN + %d HDBSCAN configurations; %d viable (min cluster >= %d, noise <= %.0f%%)",
        int((sweep["method"] == "DBSCAN").sum()),
        int((sweep["method"] == "HDBSCAN").sum()),
        int(sweep["viable"].sum()),
        DENSITY_MIN_CLUSTER_SIZE,
        100 * DENSITY_MAX_NOISE_SHARE,
    )
    return sweep, candidates


def _load_inputs(paths: Paths, min_accidents: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load the clustering frame and build PCA spaces plus baseline k-means labels."""
    if not paths.municipality_level_file.exists():
        from .municipality import prepare_tables

        prepare_tables(paths)
    municipality_table = pd.read_csv(paths.municipality_level_file, dtype={"AGS": str}, low_memory=False)
    frame = prepare_cluster_frame(municipality_table, min_accidents)
    frame["AGS"] = _normalise_ags(frame["AGS"])

    if len(frame) < 50:
        raise ValueError(
            f"Only {len(frame)} municipalities meet the clustering threshold "
            f"(min_accidents={min_accidents}); lower the threshold."
        )

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(frame[CLUSTER_FEATURES].to_numpy(dtype=float))
    n_components = int(min(DEFAULT_PCA_COMPONENTS, x_scaled.shape[1], x_scaled.shape[0]))
    pca = PCA(n_components=n_components, random_state=DEFAULT_RANDOM_STATE)
    z_all = pca.fit_transform(x_scaled)

    baseline_labels: np.ndarray | None = None
    if paths.clustering_file.exists():
        existing = pd.read_csv(paths.clustering_file, usecols=["AGS", "cluster"], dtype={"AGS": str})
        existing["AGS"] = _normalise_ags(existing["AGS"])
        mapped = frame["AGS"].map(existing.drop_duplicates("AGS").set_index("AGS")["cluster"])
        if mapped.notna().all():
            baseline_labels = mapped.to_numpy(dtype=int)
    k_baseline = DEFAULT_N_CLUSTERS
    if baseline_labels is not None and len(np.unique(baseline_labels)) >= 2:
        k_baseline = int(len(np.unique(baseline_labels)))
    else:
        k_baseline = int(min(DEFAULT_N_CLUSTERS, max(2, len(frame) // 50)))
        baseline_labels = KMeans(
            n_clusters=k_baseline, n_init=50, random_state=DEFAULT_RANDOM_STATE
        ).fit_predict(z_all)
    return frame, x_scaled, z_all, baseline_labels


def _plot_method_comparison(comparison: pd.DataFrame, out_path: Path) -> None:
    metrics = [
        ("silhouette", "Silhouette (higher is better)"),
        ("noise_share", "Noise share (lower is better)"),
        ("ari_vs_kmeans", "ARI vs. k-means (agreement)"),
        ("min_size", "Smallest cluster (municipalities)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    methods = comparison["method"].tolist()
    x = np.arange(len(methods))
    for ax, (column, title) in zip(axes.ravel(), metrics):
        values = comparison[column].to_numpy(dtype=float)
        plot_values = np.nan_to_num(values, nan=0.0)
        colors = ["#4b77a5" if m == "KMeans" else "#c9a14a" if m in ("Ward", "GMM") else "#b05a5a" for m in methods]
        ax.bar(x, plot_values, color=colors, width=0.65)
        for i, value in enumerate(values):
            label = "n/a" if np.isnan(value) else (f"{value:.1f}" if column == "min_size" else f"{value:.2f}")
            ax.text(i, plot_values[i], label, ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x, methods, rotation=15)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Clustering method comparison (k-means/Ward/GMM on 8D PCA; density methods on 2D PCA)", fontsize=12)
    save_figure(fig, out_path)


def _plot_density_scatter(
    assignments: pd.DataFrame,
    comparison: pd.DataFrame,
    out_path: Path,
) -> None:
    methods = [m for m in ("DBSCAN", "HDBSCAN") if f"{m.lower()}_cluster" in assignments.columns]
    if not methods:
        return
    fig, axes = plt.subplots(1, len(methods), figsize=(7 * len(methods), 5.5), squeeze=False)
    for ax, method in zip(axes[0], methods):
        col = f"{method.lower()}_cluster"
        labels = assignments[col].to_numpy()
        noise = labels == -1
        ax.scatter(assignments["pc1"], assignments["pc2"], c="#d9d9d9", s=7, label=f"Noise (n={noise.sum()})", linewidths=0)
        for i, cluster in enumerate(sorted(set(labels) - {-1})):
            mask = labels == cluster
            ax.scatter(
                assignments.loc[mask, "pc1"],
                assignments.loc[mask, "pc2"],
                s=9,
                color=PALETTE[i % len(PALETTE)],
                alpha=0.85,
                linewidths=0,
                label=f"Cluster {cluster} (n={mask.sum()})",
            )
        row = comparison[comparison["method"] == method]
        param_text = row["params"].iloc[0] if len(row) else method
        ax.set_title(f"{method}: {param_text}")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=7.5, loc="best")
    save_figure(fig, out_path)


def _alternative_cluster_summary(labels_map: dict[str, np.ndarray], frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    feature_matrix = frame[CLUSTER_FEATURES].to_numpy(dtype=float)
    mean = feature_matrix.mean(axis=0)
    std = feature_matrix.std(axis=0, ddof=0)
    std[std == 0] = 1.0
    total_accidents = int(frame["accident_count"].sum())
    for method, labels in labels_map.items():
        labels = np.asarray(labels, dtype=int)
        for cluster in sorted(set(labels)):
            if cluster == -1:
                continue
            mask = labels == cluster
            sub = frame.loc[mask]
            mean_z = pd.Series((feature_matrix[mask].mean(axis=0) - mean) / std, index=CLUSTER_FEATURES)
            top_z = mean_z.sort_values(ascending=False).head(3)
            top_features = "; ".join(f"{FEATURE_TAGS.get(f, f)} ({top_z[f]:+.2f})" for f in top_z.index)
            top_states = "; ".join(
                f"{name} ({share:.0%})" for name, share in sub["state_name"].value_counts(normalize=True).head(2).items()
            )
            rows.append(
                {
                    "method": method,
                    "cluster": int(cluster),
                    "cluster_label": auto_label_cluster(mean_z),
                    "n_municipalities": int(mask.sum()),
                    "accident_count": int(sub["accident_count"].sum()),
                    "share_of_clustered_accidents": float(sub["accident_count"].sum() / total_accidents),
                    "top_states": top_states,
                    "top_z_features": top_features,
                }
            )
    return pd.DataFrame(rows)


def run_alternatives(
    paths: Paths,
    *,
    min_accidents: int = DEFAULT_MIN_ACCIDENTS,
    random_state: int = DEFAULT_RANDOM_STATE,
    logger: logging.Logger | None = None,
) -> AlternativeResult:
    """Compare alternative clustering algorithms and persist all outputs."""
    log = logger or LOGGER
    frame, _x_scaled, z_all, baseline_labels = _load_inputs(paths, min_accidents)
    z2 = z_all[:, :2]
    k_baseline = int(len(np.unique(baseline_labels)))
    log.info("Alternative clustering frame: %d municipalities, k-means baseline k=%d", len(frame), k_baseline)

    sweep, candidates = _sweep_density(z2, z_all, baseline_labels, log=log)

    comparison_rows: list[dict[str, Any]] = []
    method_labels: dict[str, np.ndarray] = {}

    # 1. KMeans baseline (on 8D PCA)
    metrics = _cluster_metrics(baseline_labels, z_all, baseline_labels)
    comparison_rows.append(
        {
            "method": "KMeans",
            "role": "baseline",
            "space": "pca8",
            "params": f"k={k_baseline}, n_init=50",
            **metrics,
            "selection_score": np.nan,
            "notes": "primary model used for cluster profiles",
        }
    )
    method_labels["KMeans"] = baseline_labels

    # 2. Agglomerative Ward (8D PCA)
    ward_labels = AgglomerativeClustering(n_clusters=k_baseline, linkage="ward").fit_predict(z_all)
    metrics = _cluster_metrics(ward_labels, z_all, baseline_labels)
    comparison_rows.append(
        {
            "method": "Ward",
            "role": "partition",
            "space": "pca8",
            "params": f"k={k_baseline}, linkage=ward",
            **metrics,
            "selection_score": np.nan,
            "notes": "hierarchical partition benchmark",
        }
    )
    method_labels["Ward"] = ward_labels

    # 3. Gaussian Mixture (8D PCA)
    for cov_type in ("full", "diag"):
        try:
            gmm = GaussianMixture(
                n_components=k_baseline,
                covariance_type=cov_type,
                random_state=random_state,
                reg_covar=1e-4,
                n_init=3,
            )
            gmm_labels = gmm.fit_predict(z_all)
            break
        except Exception as exc:  # noqa: BLE001 - fallback to diagonal covariance
            log.warning("GaussianMixture covariance=%s failed: %s", cov_type, exc)
            gmm_labels = None
    if gmm_labels is not None:
        metrics = _cluster_metrics(gmm_labels, z_all, baseline_labels)
        comparison_rows.append(
            {
                "method": "GMM",
                "role": "partition",
                "space": "pca8",
                "params": f"k={k_baseline}, covariance={cov_type}",
                **metrics,
                "selection_score": np.nan,
                "notes": "soft-assignment partition benchmark (hard labels)",
            }
        )
        method_labels["GMM"] = gmm_labels

    # 4. DBSCAN selected from grid
    dbscan_labels = np.full(len(frame), -1, dtype=int)
    dbscan_idx = select_density_candidate(sweep, "DBSCAN")
    if dbscan_idx is not None:
        candidate = candidates[dbscan_idx]
        dbscan_labels = candidate["labels"]
        comparison_rows.append(
            {
                "method": "DBSCAN",
                "role": "density",
                "space": candidate["space"],
                "params": candidate["params"],
                "n_clusters": candidate["n_clusters"],
                "n_noise": candidate["n_noise"],
                "noise_share": candidate["noise_share"],
                "coverage_share": candidate["coverage_share"],
                "min_size": candidate["min_size"],
                "max_size": candidate["max_size"],
                "silhouette": candidate["silhouette"],
                "calinski_harabasz": candidate["calinski_harabasz"],
                "davies_bouldin": candidate["davies_bouldin"],
                "ari_vs_kmeans": candidate["ari_vs_kmeans"],
                "nmi_vs_kmeans": candidate["nmi_vs_kmeans"],
                "selection_score": candidate["selection_score"],
                "notes": "best viable grid config (silhouette - 0.5*noise_share)",
            }
        )
        method_labels["DBSCAN"] = dbscan_labels
        log.info(
            "Selected DBSCAN: %s, clusters=%d, noise=%.1f%%, silhouette=%.3f",
            candidate["params"],
            candidate["n_clusters"],
            100 * candidate["noise_share"],
            candidate["silhouette"],
        )
    else:
        log.warning("DBSCAN produced no multi-cluster configuration in the swept grid")

    # 5. HDBSCAN selected from grid
    hdbscan_labels = np.full(len(frame), -1, dtype=int)
    hdbscan_idx = select_density_candidate(sweep, "HDBSCAN")
    if hdbscan_idx is not None:
        candidate = candidates[hdbscan_idx]
        hdbscan_labels = candidate["labels"]
        comparison_rows.append(
            {
                "method": "HDBSCAN",
                "role": "density",
                "space": candidate["space"],
                "params": candidate["params"],
                "n_clusters": candidate["n_clusters"],
                "n_noise": candidate["n_noise"],
                "noise_share": candidate["noise_share"],
                "coverage_share": candidate["coverage_share"],
                "min_size": candidate["min_size"],
                "max_size": candidate["max_size"],
                "silhouette": candidate["silhouette"],
                "calinski_harabasz": candidate["calinski_harabasz"],
                "davies_bouldin": candidate["davies_bouldin"],
                "ari_vs_kmeans": candidate["ari_vs_kmeans"],
                "nmi_vs_kmeans": candidate["nmi_vs_kmeans"],
                "selection_score": candidate["selection_score"],
                "notes": "best viable grid config (silhouette - 0.5*noise_share)",
            }
        )
        method_labels["HDBSCAN"] = hdbscan_labels
        log.info(
            "Selected HDBSCAN: %s, clusters=%d, noise=%.1f%%, silhouette=%.3f",
            candidate["params"],
            candidate["n_clusters"],
            100 * candidate["noise_share"],
            candidate["silhouette"],
        )
    else:
        log.warning("HDBSCAN produced no multi-cluster configuration in the swept grid")

    comparison = pd.DataFrame(comparison_rows)
    comparison = comparison[
        [
            "method",
            "role",
            "space",
            "params",
            "n_clusters",
            "n_noise",
            "noise_share",
            "coverage_share",
            "min_size",
            "max_size",
            "silhouette",
            "calinski_harabasz",
            "davies_bouldin",
            "ari_vs_kmeans",
            "nmi_vs_kmeans",
            "selection_score",
            "notes",
        ]
    ]

    assignments = pd.DataFrame(
        {
            "AGS": frame["AGS"].to_numpy(),
            "state_name": frame["state_name"].to_numpy(),
            "municipality_name": frame["municipality_name"].to_numpy(),
            "pc1": z_all[:, 0],
            "pc2": z2[:, 1],
            "kmeans_cluster": baseline_labels.astype(int),
            "ward_cluster": ward_labels.astype(int),
            "gmm_cluster": method_labels.get("GMM", np.full(len(frame), -1)).astype(int),
            "dbscan_cluster": dbscan_labels.astype(int),
            "dbscan_noise": dbscan_labels == -1,
            "hdbscan_cluster": hdbscan_labels.astype(int),
            "hdbscan_noise": hdbscan_labels == -1,
        }
    )
    cluster_summary = _alternative_cluster_summary(method_labels, frame)

    # ---- persist outputs -------------------------------------------------
    paths.alternatives_clusters_file.parent.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(paths.alternatives_clusters_file, index=False)
    sweep.to_csv(paths.tables_dir / "clustering_method_sweep.csv", index=False)
    comparison.to_csv(paths.tables_dir / "clustering_method_comparison.csv", index=False)
    cluster_summary.to_csv(paths.tables_dir / "alternative_cluster_summary.csv", index=False)

    _plot_method_comparison(comparison, paths.figures_dir / "clustering_method_comparison.png")
    _plot_density_scatter(assignments, comparison, paths.figures_dir / "density_clustering_scatter.png")

    log.info("Clustering method comparison:")
    for row in comparison.itertuples(index=False):
        log.info(
            "  %-8s %-6s clusters=%2d noise=%5.1f%% sil=%-6s ARI=%s",
            row.method,
            row.space,
            row.n_clusters,
            (100 * row.noise_share) if pd.notna(row.noise_share) else float("nan"),
            f"{row.silhouette:.3f}" if pd.notna(row.silhouette) else "n/a",
            f"{row.ari_vs_kmeans:.2f}" if pd.notna(row.ari_vs_kmeans) else "n/a",
        )

    outputs = {
        "comparison": paths.tables_dir / "clustering_method_comparison.csv",
        "sweep": paths.tables_dir / "clustering_method_sweep.csv",
        "cluster_summary": paths.tables_dir / "alternative_cluster_summary.csv",
        "assignments": paths.alternatives_clusters_file,
        "comparison_figure": paths.figures_dir / "clustering_method_comparison.png",
        "density_scatter": paths.figures_dir / "density_clustering_scatter.png",
    }
    return AlternativeResult(
        comparison=comparison,
        sweep=sweep,
        assignments=assignments,
        cluster_summary=cluster_summary,
        outputs=outputs,
    )