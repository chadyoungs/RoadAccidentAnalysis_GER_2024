"""Outlier detection and root-cause diagnostics for municipality profiles.

Six methods are combined into a transparent consensus:

- Isolation Forest (tree-based global isolation);
- Local Outlier Factor (local density deviation);
- Robust Mahalanobis distance (MinCovDet covariance);
- PCA reconstruction error (how poorly the 8-component profile represents a
  municipality);
- DBSCAN / HDBSCAN noise flags from the alternative-clustering stage, when
  available (reported separately, not counted in the four-method vote).

Each method flags its top ``contamination`` share (default 5%). A municipality
is reported as an anomaly when at least two of the four methods flag it, and
as a *strong* anomaly when at least three flag it.

For every anomaly we also produce root-cause diagnostics:

- the largest z-score deviations from the national profile;
- the largest deviations from its own k-means cluster centroid (why it does
  not sit comfortably in its assigned behavioural cluster);
- automatic signature grouping, context notes (small denominators, city-state
  sub-units) and hypothesis prompts, written to a Markdown report.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from .config import (
    ANOMALY_MIN_VOTES,
    ANOMALY_STRONG_VOTES,
    CITY_STATE_CODES,
    CLUSTER_FEATURES,
    DEFAULT_ANOMALY_CONTAMINATION,
    DEFAULT_MIN_ACCIDENTS,
    DEFAULT_PCA_COMPONENTS,
    DEFAULT_RANDOM_STATE,
    FEATURE_TAGS,
    Paths,
)
from .plotting import save_figure

LOGGER = logging.getLogger("road_accident_analysis.anomalies")

METHODS: list[tuple[str, str, str]] = [
    ("if_score", "Isolation Forest", "flag_isolation_forest"),
    ("lof_score", "Local Outlier Factor", "flag_lof"),
    ("mahalanobis_distance", "Robust Mahalanobis", "flag_mahalanobis"),
    ("pca_reconstruction_error", "PCA reconstruction", "flag_pca_reconstruction"),
]

DRIVER_TAGS: dict[str, str] = {
    "log_accidents_per_100k": "accident rate",
    "log_accidents_per_km2": "urban density",
    "fatal_rate": "fatality share",
    "severe_rate": "severe-injury share",
    "twilight_rate": "twilight share",
    "darkness_rate": "darkness share",
    "wet_rate": "wet-road share",
    "winter_slippery_rate": "winter-slippery share",
    "beh_driving_error_rate": "driving-error share",
    "beh_turn_off_rate": "turn-off share",
    "beh_turn_cross_rate": "turn/cross share",
    "beh_road_crossing_rate": "pedestrian-crossing share",
    "beh_stationary_rate": "stationary-vehicle share",
    "beh_same_direction_rate": "same-direction share",
    "beh_other_rate": "other-behaviour share",
    "veh_bicycle_rate": "bicycle involvement",
    "veh_pedestrian_rate": "pedestrian involvement",
    "veh_motorcycle_rate": "motorcycle involvement",
    "veh_heavy_goods_rate": "heavy-goods involvement",
    "veh_other_rate": "other-vehicle involvement",
}


def _driver_tag(feature: str) -> str:
    return DRIVER_TAGS.get(feature, FEATURE_TAGS.get(feature, feature.replace("_rate", "").replace("_", " ")))


HYPOTHESIS_HINTS: dict[str, str] = {
    "log_accidents_per_100k": "Exposure signal: validate population denominator and consider commuter inflow, visitor traffic or road-network length.",
    "log_accidents_per_km2": "Density signal: validate area/population and check whether land use is industrial, commercial or inner-city with high traffic generation.",
    "fatal_rate": "Severity signal: pull accident-level records; check whether a few fatal cases dominate, especially when accident_count is small.",
    "severe_rate": "Severity signal: check the share of severe-injury accidents in raw records; small denominators can produce extreme rates.",
    "twilight_rate": "Light-condition mix: check time-of-day distribution, street lighting and local recording practice.",
    "darkness_rate": "Light-condition mix: check night-time crash times, street lighting and road type.",
    "wet_rate": "Road-surface mix: check weather period, drainage and road surface quality.",
    "winter_slippery_rate": "Winter-road signal: check winter maintenance, gradients/topography and exposure during icy periods.",
    "beh_driving_error": "Behaviour mix: inspect dominant accident types and local intersection/road-layout context.",
    "beh_turn_off_rate": "Behaviour mix: inspect turning/turn-off conflicts and junction layout.",
    "beh_turn_cross_rate": "Behaviour mix: inspect crossing/turning conflicts and junction design.",
    "beh_road_crossing_rate": "Behaviour mix: inspect pedestrian crossings, signal timing and school/retail frontages.",
    "beh_stationary_rate": "Behaviour mix: inspect stationary-vehicle crashes (parking/loading/roadside activity) and street design.",
    "beh_same_direction_rate": "Behaviour mix: inspect lane changes, rear-end and same-direction conflicts; check road hierarchy and congestion.",
    "beh_other_rate": "Behaviour mix: inspect the raw accident-type descriptions for the residual category.",
    "veh_bicycle_rate": "Vehicle-mix signal: compare cycle-network density, cycling commuter share and school routes with the cluster profile.",
    "veh_pedestrian_rate": "Vehicle-mix signal: compare pedestrian activity, retail zones, crossings and pedestrian infrastructure.",
    "veh_motorcycle_rate": "Vehicle-mix signal: compare motorcycle corridors, rural leisure routes and seasonal riding patterns.",
    "veh_heavy_goods_rate": "Vehicle-mix signal: check freight corridors, industrial access roads and heavy-vehicle share.",
    "veh_other_rate": "Vehicle-mix signal: inspect the composition of other road users (e.g. agricultural, e-scooter, unknown).",
}


def _normalise_ags(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(8)


def _flag_top(score: np.ndarray | pd.Series, contamination: float) -> np.ndarray:
    values = np.asarray(score, dtype=float)
    contamination = float(np.clip(contamination, 0.001, 0.5))
    threshold = np.quantile(values, 1.0 - contamination)
    return values >= threshold


def compute_scaled_pca(
    frame: pd.DataFrame,
    *,
    n_components: int = DEFAULT_PCA_COMPONENTS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, PCA]:
    """Return standardized features (z-scores), PCA embedding, and fitted PCA."""
    x_scaled = StandardScaler().fit_transform(frame[CLUSTER_FEATURES].to_numpy(dtype=float))
    n_comp = int(min(n_components, x_scaled.shape[1], x_scaled.shape[0]))
    pca = PCA(n_components=n_comp, random_state=random_state)
    z_pca = pca.fit_transform(x_scaled)
    return x_scaled, z_pca, pca


def _robust_mahalanobis(x_scaled: np.ndarray, random_state: int) -> tuple[np.ndarray, str]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cov = MinCovDet(random_state=random_state, support_fraction=0.75).fit(x_scaled)
            return cov.mahalanobis(x_scaled), "MinCovDet(support_fraction=0.75)"
    except Exception:  # noqa: BLE001 - small/degenerate samples
        return np.sum(x_scaled**2, axis=1), "squared-euclidean fallback"


def detect_anomalies(
    x_scaled: np.ndarray,
    *,
    contamination: float = DEFAULT_ANOMALY_CONTAMINATION,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_neighbors: int = 25,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Score and flag anomalies with four complementary methods.

    Higher scores always mean "more anomalous". Each method flags its top
    ``contamination`` share; ``anomaly_votes`` counts how many of the four
    methods flagged each row.
    """
    log = logger or LOGGER
    n = x_scaled.shape[0]
    if n < 10:
        raise ValueError(f"Need at least 10 municipalities for anomaly detection, got {n}")

    iso = IsolationForest(
        n_estimators=500,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    ).fit(x_scaled)
    if_score = -iso.score_samples(x_scaled)

    neighbors = int(min(n_neighbors, max(2, n - 1)))
    lof = LocalOutlierFactor(n_neighbors=neighbors, contamination="auto", n_jobs=-1).fit(x_scaled)
    lof_score = -lof.negative_outlier_factor_

    mahalanobis_distance, mahalanobis_method = _robust_mahalanobis(x_scaled, random_state)

    n_comp = int(min(DEFAULT_PCA_COMPONENTS, x_scaled.shape[1], n))
    pca = PCA(n_components=n_comp, random_state=random_state)
    z_pca = pca.fit_transform(x_scaled)
    reconstruction = x_scaled - pca.inverse_transform(z_pca)
    pca_reconstruction_error = np.linalg.norm(reconstruction, axis=1)

    scores = pd.DataFrame(
        {
            "if_score": if_score,
            "lof_score": lof_score,
            "mahalanobis_distance": mahalanobis_distance,
            "pca_reconstruction_error": pca_reconstruction_error,
        }
    )
    scores["mahalanobis_method"] = mahalanobis_method
    for score_col, _label, flag_col in METHODS:
        scores[flag_col] = _flag_top(scores[score_col], contamination)

    flag_cols = [flag_col for _score, _label, flag_col in METHODS]
    scores["anomaly_votes"] = scores[flag_cols].sum(axis=1).astype(int)
    rank_pct = scores[[score_col for score_col, _label, _flag in METHODS]].rank(pct=True)
    scores["anomaly_score"] = rank_pct.mean(axis=1)
    scores["is_anomaly"] = scores["anomaly_votes"] >= ANOMALY_MIN_VOTES
    scores["is_strong_anomaly"] = scores["anomaly_votes"] >= ANOMALY_STRONG_VOTES

    log.info(
        "Anomaly scores: %d flagged by >=%d of 4 methods (%.1f%%), %d strong (>=%d votes); LOF k=%d; Mahalanobis=%s",
        int(scores["is_anomaly"].sum()),
        ANOMALY_MIN_VOTES,
        100 * scores["is_anomaly"].mean(),
        int(scores["is_strong_anomaly"].sum()),
        ANOMALY_STRONG_VOTES,
        neighbors,
        mahalanobis_method,
    )
    return scores


def _hypothesis_hint(feature: str) -> str:
    if feature in HYPOTHESIS_HINTS:
        return HYPOTHESIS_HINTS[feature]
    return HYPOTHESIS_HINTS.get(feature.replace("_rate", ""), "Inspect raw accident records and local context for this driver.")


def attribute_anomalies(
    frame: pd.DataFrame,
    z_frame: pd.DataFrame,
    z_pca: np.ndarray,
    clusters: np.ndarray,
    *,
    min_accidents: int = DEFAULT_MIN_ACCIDENTS,
    density_flags: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Attach driver, cluster-fit, signature and context columns to anomalies.

    Returns ``(attributes, z_frame_aligned, deviation_matrix)``. The frame must
    be aligned row-for-row with ``z_frame``, ``z_pca`` and ``clusters``.
    """
    frame = frame.reset_index(drop=True).copy()
    z_frame = z_frame.reset_index(drop=True)
    clusters = np.asarray(clusters, dtype=int)
    n = len(frame)

    centroid_z = z_frame.groupby(clusters).mean()
    centroid_pca = pd.DataFrame(z_pca).groupby(clusters).mean().to_numpy()
    deviation_matrix = z_frame.to_numpy(dtype=float) - centroid_z.loc[clusters].to_numpy(dtype=float)

    # Distance to own cluster centroid in PCA space and its within-cluster rank.
    pca_distances = np.linalg.norm(z_pca - centroid_pca[clusters], axis=1)
    distance_ratio = np.zeros(n, dtype=float)
    distance_percentile = np.zeros(n, dtype=float)
    for c in np.unique(clusters):
        mask = clusters == c
        d = pca_distances[mask]
        median = float(np.median(d)) if len(d) else 0.0
        distance_ratio[mask] = d / median if median > 0 else np.inf
        order = pd.Series(d).rank(pct=True).to_numpy()
        distance_percentile[mask] = order

    name_counts = frame.groupby(["state_name", "municipality_name"]).size()
    records: list[dict[str, Any]] = []
    for i in range(n):
        z_row = z_frame.iloc[i]
        value_row = frame.iloc[i]
        c = int(clusters[i])

        # Global profile drivers: largest |z|.
        order = z_row.abs().sort_values(ascending=False).index
        record: dict[str, Any] = {}
        for rank, feature in enumerate(order[:3], start=1):
            z_value = float(z_row[feature])
            direction = "High" if z_value >= 0 else "Low"
            tag = _driver_tag(feature)
            record[f"top_driver_{rank}_feature"] = feature
            record[f"top_driver_{rank}_tag"] = tag
            record[f"top_driver_{rank}_z"] = z_value
            record[f"top_driver_{rank}_direction"] = direction

        primary_tag = record["top_driver_1_tag"]
        primary_dir = record["top_driver_1_direction"]
        secondary_tag = record["top_driver_2_tag"]
        secondary_dir = record["top_driver_2_direction"]
        record["primary_driver_feature"] = record["top_driver_1_feature"]
        record["primary_driver"] = f"{primary_dir} {primary_tag}"
        record["secondary_driver"] = f"{secondary_dir} {secondary_tag}"
        record["signature"] = f"{primary_dir} {primary_tag} / {secondary_dir} {secondary_tag}"

        # Cluster-fit deviations: largest |z - cluster centroid z|.
        dev_series = pd.Series(deviation_matrix[i], index=CLUSTER_FEATURES)
        dev_order = dev_series.abs().sort_values(ascending=False).index
        dev_parts: list[str] = []
        for rank, feature in enumerate(dev_order[:3], start=1):
            delta = float(dev_series[feature])
            z_value = float(z_row[feature])
            tag = _driver_tag(feature)
            relation = "above" if delta >= 0 else "below"
            record[f"cluster_dev_{rank}_feature"] = feature
            record[f"cluster_dev_{rank}_tag"] = tag
            record[f"cluster_dev_{rank}_z"] = z_value
            record[f"cluster_dev_{rank}_delta"] = delta
            record[f"cluster_dev_{rank}_direction"] = relation
            dev_parts.append(f"{feature} ({relation} cluster mean by {abs(delta):.1f} sd, z={z_value:+.1f})")
        record["cluster_deviation_summary"] = "; ".join(dev_parts)

        # Context notes for root-cause follow-up.
        notes: list[str] = []
        accident_count = int(value_row.get("accident_count", 0))
        population = value_row.get("municipality_population", np.nan)
        small_threshold = 2 * int(min_accidents)
        if accident_count < small_threshold:
            notes.append(
                f"small_denominator: n={accident_count} accidents (<{small_threshold}); one fatal/severe accident can move rates sharply"
            )
        state_name = str(value_row.get("state_name", ""))
        ags = str(value_row.get("AGS", ""))
        if state_name in {"Hamburg", "Berlin"} or ags[:2] in CITY_STATE_CODES:
            notes.append(
                "city_state_subunit: resident population may underestimate daytime/commuter traffic exposure"
            )
        municipality_name = str(value_row.get("municipality_name", ""))
        shared = int(name_counts.get((state_name, municipality_name), 1)) if municipality_name else 1
        if shared > 1:
            notes.append(
                f"shared_name_subunit: {shared} sub-units share this name and reported population/area; verify the exposure denominator"
            )
        if pd.notna(population) and float(population) < 5000:
            notes.append(f"small_population: {int(float(population)):,} residents")
        record["context_notes"] = "; ".join(notes) if notes else "none"
        record["hypothesis_hint"] = _hypothesis_hint(record["primary_driver_feature"])

        record["distance_to_cluster_centroid"] = float(pca_distances[i])
        record["distance_ratio_vs_cluster_median"] = float(distance_ratio[i])
        record["distance_percentile_in_cluster"] = float(distance_percentile[i])
        record["reason_summary"] = (
            f"National profile: {primary_dir} {primary_tag} (z={record['top_driver_1_z']:+.1f}), "
            f"{secondary_dir} {secondary_tag} (z={record['top_driver_2_z']:+.1f}). "
            f"Vs assigned cluster C{c}: mainly {record['cluster_dev_1_feature']} "
            f"({record['cluster_dev_1_direction']} cluster mean by {abs(record['cluster_dev_1_delta']):.1f} sd)."
        )
        records.append(record)

    attrs = pd.DataFrame(records)
    attrs.insert(0, "AGS", frame["AGS"].astype(str).str.zfill(8).to_numpy())
    if "state_name" in frame.columns:
        attrs.insert(1, "state_name", frame["state_name"].to_numpy())
    if "municipality_name" in frame.columns:
        attrs.insert(2, "municipality_name", frame["municipality_name"].to_numpy())
    attrs.insert(3, "cluster", clusters)
    if "cluster_label" in frame.columns:
        attrs.insert(4, "cluster_label", frame["cluster_label"].to_numpy())
    if "accident_count" in frame.columns:
        attrs.insert(5, "accident_count", frame["accident_count"].astype(int).to_numpy())

    if density_flags is not None and not density_flags.empty:
        density_flags = density_flags.copy()
        density_flags["AGS"] = _normalise_ags(density_flags["AGS"])
        density_cols = [c for c in ("dbscan_noise", "hdbscan_noise") if c in density_flags.columns]
        merged = attrs.merge(density_flags[["AGS"] + density_cols].drop_duplicates("AGS"), on="AGS", how="left")
        for col in ("dbscan_noise", "hdbscan_noise"):
            if col not in merged.columns:
                merged[col] = False
            merged[col] = merged[col].fillna(False).astype(bool)
        attrs = merged
    else:
        attrs["dbscan_noise"] = False
        attrs["hdbscan_noise"] = False
    attrs["density_noise_any"] = attrs["dbscan_noise"] | attrs["hdbscan_noise"]

    return attrs, z_frame, deviation_matrix


def _method_summary(anomalies: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    final = anomalies["is_anomaly"].astype(bool)
    for score_col, label, flag_col in METHODS:
        flag = anomalies[flag_col].astype(bool)
        rows.append(
            {
                "method": label,
                "type": "score-based",
                "score_column": score_col,
                "n_flagged": int(flag.sum()),
                "flag_share": float(flag.mean()),
                "spearman_with_consensus": float(
                    anomalies[score_col].corr(anomalies["anomaly_score"], method="spearman")
                ),
                "overlap_with_final_anomalies": int((flag & final).sum()),
                "share_of_final_anomalies": float((flag & final).sum() / max(final.sum(), 1)),
            }
        )
    for col, label in [("dbscan_noise", "DBSCAN noise"), ("hdbscan_noise", "HDBSCAN noise")]:
        if col not in anomalies.columns:
            continue
        flag = anomalies[col].astype(bool)
        rows.append(
            {
                "method": label,
                "type": "density-noise (not in vote)",
                "score_column": col,
                "n_flagged": int(flag.sum()),
                "flag_share": float(flag.mean()),
                "spearman_with_consensus": np.nan,
                "overlap_with_final_anomalies": int((flag & final).sum()),
                "share_of_final_anomalies": float((flag & final).sum() / max(final.sum(), 1)),
            }
        )
    return pd.DataFrame(rows)


def _feature_summary(
    anomalies: pd.DataFrame,
    z_frame: pd.DataFrame,
    deviation_matrix: np.ndarray,
) -> pd.DataFrame:
    final = anomalies["is_anomaly"].astype(bool).to_numpy()
    an_z = z_frame.to_numpy(dtype=float)[final]
    normal_z = z_frame.to_numpy(dtype=float)[~final]
    an_dev = deviation_matrix[final]
    rows = []
    for j, feature in enumerate(CLUSTER_FEATURES):
        rows.append(
            {
                "feature": feature,
                "feature_tag": _driver_tag(feature),
                "mean_z_anomalies": float(an_z[:, j].mean()) if len(an_z) else np.nan,
                "mean_z_non_anomalies": float(normal_z[:, j].mean()) if len(normal_z) else np.nan,
                "mean_abs_cluster_deviation_anomalies": float(np.abs(an_dev[:, j]).mean()) if len(an_dev) else np.nan,
                "share_anomalies_abs_z_ge_2": float((np.abs(an_z[:, j]) >= 2).mean()) if len(an_z) else np.nan,
                "top_driver_count": int(
                    (anomalies.loc[final, "primary_driver_feature"] == feature).sum()
                ),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(
        ["top_driver_count", "mean_abs_cluster_deviation_anomalies"], ascending=[False, False]
    ).reset_index(drop=True)


def _signature_summary(anomalies: pd.DataFrame) -> pd.DataFrame:
    an = anomalies[anomalies["is_anomaly"].astype(bool)].copy()
    if an.empty:
        return pd.DataFrame(
            columns=[
                "primary_driver",
                "n_municipalities",
                "share_of_anomalies",
                "mean_anomaly_score",
                "mean_votes",
                "mean_accident_count",
                "median_population",
                "top_states",
                "example_municipalities",
                "mean_primary_driver_z",
            ]
        )
    rows = []
    for driver, sub in an.groupby("primary_driver"):
        state_share = sub["state_name"].value_counts(normalize=True).head(3)
        top_states = "; ".join(f"{name} ({share:.0%})" for name, share in state_share.items())
        examples = "; ".join(
            f"{row.municipality_name} ({row.state_name}, score {row.anomaly_score:.2f})"
            for row in sub.sort_values("anomaly_score", ascending=False).head(3).itertuples()
        )
        rows.append(
            {
                "primary_driver": driver,
                "n_municipalities": int(len(sub)),
                "share_of_anomalies": float(len(sub) / len(an)),
                "mean_anomaly_score": float(sub["anomaly_score"].mean()),
                "mean_votes": float(sub["anomaly_votes"].mean()),
                "mean_accident_count": float(sub["accident_count"].mean()),
                "median_population": float(sub["municipality_population"].median())
                if "municipality_population" in sub.columns
                else np.nan,
                "top_states": top_states,
                "example_municipalities": examples,
                "mean_primary_driver_z": float(sub["top_driver_1_z"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["n_municipalities", "mean_anomaly_score"], ascending=[False, False])


def _driver_details(
    anomalies: pd.DataFrame,
    frame: pd.DataFrame,
    centroid_z: pd.DataFrame,
    z_frame: pd.DataFrame,
) -> pd.DataFrame:
    an = anomalies[anomalies["is_anomaly"].astype(bool)].reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    for row in an.itertuples(index=False):
        cluster = int(row.cluster)
        for rank in (1, 2, 3):
            feature = getattr(row, f"top_driver_{rank}_feature", None)
            if not isinstance(feature, str):
                continue
            z_value = float(getattr(row, f"top_driver_{rank}_z"))
            cluster_mean = float(centroid_z.loc[cluster, feature])
            raw = frame.loc[frame["AGS"] == row.AGS, feature]
            rows.append(
                {
                    "AGS": row.AGS,
                    "municipality_name": row.municipality_name,
                    "state_name": row.state_name,
                    "cluster": cluster,
                    "is_strong_anomaly": bool(row.is_strong_anomaly),
                    "anomaly_votes": int(row.anomaly_votes),
                    "anomaly_score": float(row.anomaly_score),
                    "driver_type": "national_profile",
                    "rank": rank,
                    "feature": feature,
                    "feature_tag": _driver_tag(feature),
                    "feature_value": float(raw.iloc[0]) if len(raw) else np.nan,
                    "z_score": z_value,
                    "direction": getattr(row, f"top_driver_{rank}_direction"),
                    "cluster_mean_z": cluster_mean,
                    "deviation_from_cluster": z_value - cluster_mean,
                    "contribution_share": np.nan,
                }
            )
            feature_dev = getattr(row, f"cluster_dev_{rank}_feature", None)
            if isinstance(feature_dev, str):
                pass
            # cluster deviations are appended below in a second loop
        for rank in (1, 2, 3):
            feature = getattr(row, f"cluster_dev_{rank}_feature", None)
            if not isinstance(feature, str):
                continue
            z_value = float(getattr(row, f"cluster_dev_{rank}_z"))
            delta = float(getattr(row, f"cluster_dev_{rank}_delta"))
            cluster_mean = float(centroid_z.loc[cluster, feature])
            raw = frame.loc[frame["AGS"] == row.AGS, feature]
            rows.append(
                {
                    "AGS": row.AGS,
                    "municipality_name": row.municipality_name,
                    "state_name": row.state_name,
                    "cluster": cluster,
                    "is_strong_anomaly": bool(row.is_strong_anomaly),
                    "anomaly_votes": int(row.anomaly_votes),
                    "anomaly_score": float(row.anomaly_score),
                    "driver_type": "cluster_deviation",
                    "rank": rank,
                    "feature": feature,
                    "feature_tag": _driver_tag(feature),
                    "feature_value": float(raw.iloc[0]) if len(raw) else np.nan,
                    "z_score": z_value,
                    "direction": getattr(row, f"cluster_dev_{rank}_direction"),
                    "cluster_mean_z": cluster_mean,
                    "deviation_from_cluster": delta,
                    "contribution_share": np.nan,
                }
            )
    details = pd.DataFrame(rows)
    if details.empty:
        return details
    for (ags, driver_type), group in details.groupby(["AGS", "driver_type"]):
        denominator = group["z_score"].abs().sum() if driver_type == "national_profile" else group["deviation_from_cluster"].abs().sum()
        if denominator > 0:
            values = group["z_score"].abs() if driver_type == "national_profile" else group["deviation_from_cluster"].abs()
            details.loc[group.index, "contribution_share"] = values / denominator
    return details


def _state_summary(anomalies: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for state, sub in anomalies.groupby("state_name"):
        an = sub[sub["is_anomaly"].astype(bool)]
        rows.append(
            {
                "state_name": state,
                "n_clustered_municipalities": int(len(sub)),
                "n_anomalies": int(len(an)),
                "anomaly_share": float(len(an) / max(len(sub), 1)),
                "n_strong_anomalies": int(sub["is_strong_anomaly"].astype(bool).sum()),
                "mean_anomaly_score": float(sub["anomaly_score"].mean()),
                "mean_accident_count_anomalies": float(an["accident_count"].mean()) if len(an) else np.nan,
                "top_primary_driver": an["primary_driver"].mode().iloc[0] if len(an) else "",
            }
        )
    return pd.DataFrame(rows).sort_values(["n_anomalies", "anomaly_share"], ascending=False).reset_index(drop=True)


def _plot_anomaly_pca(z_pca: np.ndarray, anomalies: pd.DataFrame, out_path: Path) -> None:
    normal = ~anomalies["is_anomaly"].astype(bool)
    weak = anomalies["is_anomaly"].astype(bool) & ~anomalies["is_strong_anomaly"].astype(bool)
    strong = anomalies["is_strong_anomaly"].astype(bool)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.scatter(z_pca[normal, 0], z_pca[normal, 1], s=8, c="#d9d9d9", linewidths=0, label="Normal")
    ax.scatter(z_pca[weak, 0], z_pca[weak, 1], s=22, c="#e69f00", linewidths=0.3, edgecolors="white", label="Anomaly (2 votes)")
    ax.scatter(z_pca[strong, 0], z_pca[strong, 1], s=32, c="#b2182b", linewidths=0.4, edgecolors="white", label="Strong anomaly (>=3 votes)")
    top = anomalies[anomalies["is_anomaly"].astype(bool)].sort_values("anomaly_score", ascending=False).head(7)
    for idx, row in top.iterrows():
        ax.annotate(
            f"{row.municipality_name}",
            (z_pca[idx, 0], z_pca[idx, 1]),
            fontsize=7,
            xytext=(4, 4),
            textcoords="offset points",
            alpha=0.9,
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA map of municipalities and consensus anomalies")
    ax.legend(fontsize=8, loc="best")
    save_figure(fig, out_path)


def _plot_anomaly_score_distribution(anomalies: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].hist(anomalies["anomaly_score"], bins=35, color="#4b77a5", alpha=0.85, edgecolor="white")
    threshold = float(anomalies.loc[anomalies["is_anomaly"].astype(bool), "anomaly_score"].min())
    axes[0].axvline(threshold, color="#b2182b", linestyle="--", linewidth=1.5, label=f"Min flagged score = {threshold:.3f}")
    axes[0].set_xlabel("Consensus anomaly score (mean percentile rank of 4 methods)")
    axes[0].set_ylabel("Municipalities")
    axes[0].set_title("Consensus anomaly score")
    axes[0].legend(fontsize=8)

    vote_counts = anomalies["anomaly_votes"].value_counts().reindex([0, 1, 2, 3, 4], fill_value=0)
    colors = ["#d9d9d9", "#d9d9d9", "#e69f00", "#b2182b", "#7a0b19"]
    axes[1].bar(vote_counts.index.astype(str), vote_counts.to_numpy(), color=colors)
    for i, value in enumerate(vote_counts.to_numpy()):
        axes[1].text(i, value, str(int(value)), ha="center", va="bottom", fontsize=8)
    axes[1].set_xlabel("Number of methods flagging the municipality")
    axes[1].set_ylabel("Municipalities")
    axes[1].set_title("Anomaly-method vote distribution")
    save_figure(fig, out_path)


def _plot_anomaly_heatmap(
    z_frame: pd.DataFrame,
    anomalies: pd.DataFrame,
    out_path: Path,
    *,
    top_n: int = 25,
) -> None:
    an = anomalies[anomalies["is_anomaly"].astype(bool)].sort_values("anomaly_score", ascending=False).head(top_n)
    if an.empty:
        return
    matrix = z_frame.loc[an.index, CLUSTER_FEATURES].copy()
    name_counts = anomalies["municipality_name"].value_counts()
    labels = []
    for r in an.itertuples():
        label = f"{r.municipality_name} ({r.state_name})"
        if int(name_counts.get(r.municipality_name, 0)) > 1:
            label = f"{r.municipality_name} [{str(r.AGS)[-3:]}] ({r.state_name})"
        labels.append(label)
    matrix.index = labels
    matrix.columns = [FEATURE_TAGS.get(c, c) for c in CLUSTER_FEATURES]
    fig, ax = plt.subplots(figsize=(16, 9))
    sns.heatmap(
        matrix,
        cmap="RdBu_r",
        center=0,
        vmin=-4,
        vmax=4,
        ax=ax,
        cbar_kws={"label": "z-score vs. national profile"},
        linewidths=0.2,
        linecolor="white",
    )
    ax.set_title(f"Top {len(an)} anomalies: feature z-score profiles")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Municipality (state)")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", labelsize=7.5)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    save_figure(fig, out_path)


def _plot_anomaly_state_counts(state_summary: pd.DataFrame, out_path: Path) -> None:
    summary = state_summary.sort_values("n_anomalies", ascending=True)
    y = np.arange(len(summary))
    weak = summary["n_anomalies"].to_numpy() - summary["n_strong_anomalies"].to_numpy()
    strong = summary["n_strong_anomalies"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(y, weak, height=0.7, color="#e69f00", label="Anomaly (2 votes)")
    ax.barh(y, strong, left=weak, height=0.7, color="#b2182b", label="Strong anomaly (>=3 votes)")
    ax.set_yticks(y, summary["state_name"])
    for i, (total, n_state) in enumerate(zip(summary["n_anomalies"], summary["n_clustered_municipalities"])):
        ax.text(total + 0.1, i, f"{int(total)} / {int(n_state)} ({total / max(n_state, 1):.0%})", va="center", fontsize=7.5)
    ax.set_xlabel("Anomalous municipalities (of clustered municipalities in state)")
    ax.set_title("Consensus anomalies by federal state")
    ax.legend(fontsize=8)
    save_figure(fig, out_path)


def _plot_anomaly_map(paths: Paths, anomalies: pd.DataFrame, out_path: Path, log: logging.Logger) -> Path | None:
    try:
        from .geo import load_municipality_polygons

        polygons = load_municipality_polygons(paths)
    except Exception as exc:  # noqa: BLE001 - optional map dependency/data
        log.warning("Anomaly map skipped (cannot load VG250 polygons): %s", exc)
        return None
    an = anomalies[anomalies["is_anomaly"].astype(bool)].copy()
    an["AGS"] = _normalise_ags(an["AGS"])
    plot_gdf = polygons.merge(an[["AGS", "is_strong_anomaly"]], on="AGS", how="inner")
    unmatched_city = an[~an["AGS"].isin(set(plot_gdf["AGS"])) & an["state_name"].isin(["Hamburg", "Berlin"])]
    fig, ax = plt.subplots(figsize=(10, 12))
    polygons.plot(color="#eeeeee", edgecolor="#cccccc", linewidth=0.03, ax=ax)
    weak = plot_gdf[~plot_gdf["is_strong_anomaly"].astype(bool)]
    strong = plot_gdf[plot_gdf["is_strong_anomaly"].astype(bool)]
    if len(weak):
        weak.plot(color="#e69f00", edgecolor="white", linewidth=0.1, ax=ax)
    if len(strong):
        strong.plot(color="#b2182b", edgecolor="white", linewidth=0.1, ax=ax)
    handles = [
        Patch(facecolor="#e69f00", label=f"Anomaly, 2 votes (n={len(weak)})"),
        Patch(facecolor="#b2182b", label=f"Strong anomaly, >=3 votes (n={len(strong)})"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), fontsize=8)
    note = (
        f"\nCity-state sub-units not shown as separate polygons: {len(unmatched_city)}"
        if len(unmatched_city)
        else ""
    )
    ax.set_title(f"Consensus anomaly municipalities, 2024{note}")
    ax.set_axis_off()
    save_figure(fig, out_path)
    return out_path


def _md_table(df: pd.DataFrame, columns: list[str], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in df[columns].itertuples(index=False):
        values = []
        for value in row:
            if isinstance(value, float):
                text = "" if np.isnan(value) else f"{value:.2f}"
            else:
                text = str(value)
            text = text.replace("|", "/").replace("\n", " ")
            values.append(text)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _write_report(
    path: Path,
    anomalies: pd.DataFrame,
    method_summary: pd.DataFrame,
    signature_summary: pd.DataFrame,
    state_summary: pd.DataFrame,
    *,
    contamination: float,
    min_accidents: int,
    geo_available: bool,
) -> Path:
    an = anomalies[anomalies["is_anomaly"].astype(bool)].copy()
    strong = anomalies[anomalies["is_strong_anomaly"].astype(bool)]
    top = an.sort_values("anomaly_score", ascending=False).head(20)[
        [
            "municipality_name",
            "AGS",
            "state_name",
            "cluster",
            "accident_count",
            "anomaly_score",
            "anomaly_votes",
            "primary_driver",
            "cluster_dev_1_feature",
            "context_notes",
        ]
    ]
    top["anomaly_score"] = top["anomaly_score"].round(3)
    parts: list[str] = []
    parts.append("# Anomaly detection and root-cause diagnostics")
    parts.append("")
    parts.append(
        "This report is generated by `python -m road_accident_analysis anomalies`. "
        "It flags municipalities whose accident-environment profile deviates from the rest of the "
        f"{len(anomalies):,}-municipality clustering frame (>= {min_accidents} accidents, usable population)."
    )
    parts.append("")
    parts.append("## Method")
    parts.append(
        f"- **Scoring:** Isolation Forest, Local Outlier Factor (k=25), robust Mahalanobis distance "
        f"(MinCovDet), and 8-component PCA reconstruction error on the 20 standardized clustering features."
    )
    parts.append(
        f"- **Threshold:** each of the four methods flags its top {contamination:.1%} of municipalities. "
        f"A municipality is an **anomaly** with >= {ANOMALY_MIN_VOTES} of 4 votes and a **strong anomaly** "
        f"with >= {ANOMALY_STRONG_VOTES} votes. `anomaly_score` is the mean percentile rank across the four scores."
    )
    parts.append(
        "- **Density noise:** selected DBSCAN/HDBSCAN noise flags (from the `alternatives` stage) are reported "
        "alongside but are not part of the four-method vote."
    )
    parts.append("")
    parts.append("## Counts")
    parts.append(f"- Clustered municipalities analysed: **{len(anomalies):,}**")
    parts.append(f"- Consensus anomalies (>=2 votes): **{len(an):,}** ({len(an) / len(anomalies):.1%})")
    parts.append(f"- Strong anomalies (>=3 votes): **{len(strong):,}** ({len(strong) / len(anomalies):.1%})")
    parts.append(f"- Anomalies overlapping with DBSCAN/HDBSCAN noise: **{int(an['density_noise_any'].sum()):,}**")
    small_n = int(an["context_notes"].str.contains("small_denominator", na=False).sum())
    city_state = int(an["context_notes"].str.contains("city_state_subunit", na=False).sum())
    shared_name = int(an["context_notes"].str.contains("shared_name_subunit", na=False).sum())
    hamburg_berlin = int(an["state_name"].isin(["Hamburg", "Berlin"]).sum())
    hamburg_n = int((an["state_name"] == "Hamburg").sum())
    berlin_n = int((an["state_name"] == "Berlin").sum())
    non_small = an[an["accident_count"] >= 2 * min_accidents]
    non_small_non_city = non_small[~non_small["state_name"].isin(["Hamburg", "Berlin"])]
    parts.append(f"- With `small_denominator` note (n < {2 * min_accidents} accidents): **{small_n:,}** of {len(an):,}")
    parts.append(f"- With `city_state_subunit` note (Hamburg/Berlin): **{city_state:,}** of {len(an):,}")
    parts.append(f"- With `shared_name_subunit` note (repeated name/population): **{shared_name:,}** of {len(an):,}")
    parts.append(
        f"- Without `small_denominator` (n >= {2 * min_accidents}): **{len(non_small):,}** anomalies; "
        f"outside Hamburg/Berlin: **{len(non_small_non_city):,}**"
    )
    parts.append(f"- Located in Hamburg or Berlin: **{hamburg_berlin:,}** of {len(an):,}")
    if not state_summary.empty:
        top_state = state_summary.iloc[0]
        parts.append(
            f"- Highest anomaly concentration: **{top_state['state_name']}** — "
            f"{int(top_state['n_anomalies'])} of {int(top_state['n_clustered_municipalities'])} clustered municipalities "
            f"({top_state['anomaly_share']:.1%})"
        )
    parts.append("")
    parts.append("### Reading these counts")
    parts.append(
        "Two structural denominators explain most of the flagged cases. First, "
        f"{small_n:,} of {len(an):,} anomalies have fewer than {2 * min_accidents} accidents, "
        "so one fatal or severe case moves the rate by several percentage points. Second, "
        f"{city_state:,} anomalies are city-state sub-units ({hamburg_n:,} Hamburg, {berlin_n:,} Berlin); {shared_name:,} carry a shared municipality name "
        "with repeated population/area, so per-capita and per-km² rates can be inflated by the exposure denominator. "
        f"Only {len(non_small_non_city):,} anomalies have >= {2 * min_accidents} accidents outside Hamburg/Berlin."
    )
    parts.append("")
    parts.append("## Method agreement")
    parts.append(
        _md_table(
            method_summary,
            [
                "method",
                "type",
                "n_flagged",
                "flag_share",
                "spearman_with_consensus",
                "overlap_with_final_anomalies",
                "share_of_final_anomalies",
            ],
            ["Method", "Type", "Flagged", "Share", "Spearman", "Overlap", "Coverage of anomalies"],
        )
    )
    parts.append("")
    parts.append("## Top anomaly signature groups")
    parts.append(
        "Signature groups use the single largest national-profile driver (direction + feature tag). "
        "They are a triage aid, not a causal claim."
    )
    parts.append("")
    parts.append(
        _md_table(
            signature_summary.head(12),
            [
                "primary_driver",
                "n_municipalities",
                "share_of_anomalies",
                "mean_accident_count",
                "top_states",
                "example_municipalities",
            ],
            ["Primary driver", "Municipalities", "Share", "Mean accidents", "Top states", "Examples"],
        )
    )
    parts.append("")
    parts.append("## Anomalies by federal state")
    parts.append(
        _md_table(
            state_summary.head(16),
            [
                "state_name",
                "n_clustered_municipalities",
                "n_anomalies",
                "anomaly_share",
                "n_strong_anomalies",
                "top_primary_driver",
            ],
            ["State", "Clustered municipalities", "Anomalies", "Anomaly share", "Strong", "Top primary driver"],
        )
    )
    parts.append("")
    parts.append("## Top 20 anomalies")
    parts.append(
        _md_table(
            top,
            [
                "municipality_name",
                "AGS",
                "state_name",
                "cluster",
                "accident_count",
                "anomaly_score",
                "anomaly_votes",
                "primary_driver",
                "cluster_dev_1_feature",
                "context_notes",
            ],
            ["Municipality", "AGS", "State", "Cluster", "Accidents", "Score", "Votes", "Primary driver", "Main cluster deviation", "Context"],
        )
    )
    parts.append("")
    parts.append("## How to run your own root-cause investigation")
    parts.append(
        "1. Open `outputs/tables/anomaly_driver_details.csv` and filter by `AGS` or `municipality_name`. "
        "It lists the top 3 national-profile drivers and the top 3 deviations from the assigned cluster mean."
    )
    parts.append(
        "2. Pull accident-level rows for the flagged AGS from `data/processed/accidents_2024_clean.csv` and compare "
        "severity, time-of-day/month, road surface, behaviour and vehicle involvement against the cluster profile in "
        "`outputs/tables/cluster_profiles.csv` and the national distribution in `outputs/tables/national_*.csv`."
    )
    parts.append(
        "3. Check `context_notes` first: `small_denominator` flags municipalities near the >=20 accident threshold "
        "where one fatal/severe case creates an extreme rate; `city_state_subunit` flags Hamburg/Berlin districts "
        "where resident population may understate daytime or commuter exposure; `shared_name_subunit` flags sub-units "
        "that share a name and repeated population/area in the source table."
    )
    parts.append(
        "4. Cross-check `dbscan_noise` / `hdbscan_noise` and `anomaly_votes`: a strong anomaly with 3-4 votes "
        "and density noise is a robust structural outlier; a 2-vote anomaly driven by a small denominator is "
        "a statistical instability worth verifying in raw records."
    )
    parts.append(
        f"5. For denominator-stable leads, start from anomalies with >= {2 * min_accidents} accidents outside "
        "Hamburg/Berlin; compare them with anomalies flagged only by a small denominator before spending time on "
        "local explanations."
    )
    parts.append(
        "6. Use `hypothesis_hint` in `data/processed/municipality_anomalies.csv` as a starting list of local "
        "hypotheses (exposure denominator, road surface/maintenance, vehicle mix, junction layout) and test them "
        "with official local statistics or site knowledge."
    )
    parts.append("")
    parts.append("## Files")
    parts.append("- `data/processed/municipality_anomalies.csv` — one row per clustered municipality with all scores, flags, drivers, cluster-fit and context fields")
    parts.append("- `outputs/tables/anomaly_method_summary.csv` — per-method agreement and counts")
    parts.append("- `outputs/tables/anomaly_driver_details.csv` — long table of the top drivers per anomaly")
    parts.append("- `outputs/tables/anomaly_signature_summary.csv` — triage groups by primary driver")
    parts.append("- `outputs/tables/anomaly_feature_summary.csv` — which features separate anomalies from non-anomalies")
    parts.append("- `outputs/tables/anomaly_state_summary.csv` — state-level anomaly counts")
    parts.append("- `outputs/figures/anomaly_*.png` — PCA map, score distribution, driver heatmap, state counts" + (", municipality map" if geo_available else ""))
    parts.append("")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def run_anomalies(
    paths: Paths,
    *,
    contamination: float = DEFAULT_ANOMALY_CONTAMINATION,
    min_accidents: int = DEFAULT_MIN_ACCIDENTS,
    random_state: int = DEFAULT_RANDOM_STATE,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run consensus anomaly detection and root-cause diagnostics."""
    log = logger or LOGGER
    if not paths.clustering_file.exists():
        from .clustering import run_clustering

        run_clustering(
            paths,
            min_accidents=min_accidents,
            random_state=random_state,
            logger=log,
        )

    frame = pd.read_csv(paths.clustering_file, dtype={"AGS": str}, low_memory=False)
    frame = frame.reset_index(drop=True)
    frame["AGS"] = _normalise_ags(frame["AGS"])
    missing = [c for c in CLUSTER_FEATURES if c not in frame.columns]
    if missing:
        raise KeyError(f"Clustering file lacks features: {missing}")

    x_scaled, z_pca, pca = compute_scaled_pca(frame, random_state=random_state)
    z_frame = pd.DataFrame(x_scaled, columns=CLUSTER_FEATURES)
    scores = detect_anomalies(
        x_scaled,
        contamination=contamination,
        random_state=random_state,
        logger=log,
    )

    density_flags = None
    if paths.alternatives_clusters_file.exists():
        density_flags = pd.read_csv(paths.alternatives_clusters_file, dtype={"AGS": str}, low_memory=False)
    else:
        log.warning("Alternative clustering assignments not found; density-noise flags will be False")

    clusters = frame["cluster"].astype(int).to_numpy()
    attrs, z_frame, deviation_matrix = attribute_anomalies(
        frame,
        z_frame,
        z_pca,
        clusters,
        min_accidents=min_accidents,
        density_flags=density_flags,
    )
    attributes_cols = [c for c in attrs.columns if c not in ("AGS", "state_name", "municipality_name", "cluster", "cluster_label", "accident_count")]
    base_cols = [c for c in ("AGS", "state_name", "municipality_name", "cluster", "cluster_label", "accident_count", "municipality_population") if c in frame.columns]
    base = frame[base_cols].copy()
    anomalies = pd.concat(
        [base.reset_index(drop=True), scores.reset_index(drop=True), attrs[attributes_cols].reset_index(drop=True)],
        axis=1,
    )
    # Add raw feature values for the anomalies table? Keep table compact; raw values
    # are available in municipality_clusters.csv and joined into driver details.

    method_summary = _method_summary(anomalies)
    signature_summary = _signature_summary(anomalies)
    feature_summary = _feature_summary(anomalies, z_frame, deviation_matrix)
    centroid_z = z_frame.groupby(clusters).mean()
    driver_details = _driver_details(anomalies, frame, centroid_z, z_frame)
    state_summary = _state_summary(anomalies)

    # ---- persist tables --------------------------------------------------
    paths.anomalies_file.parent.mkdir(parents=True, exist_ok=True)
    anomalies.to_csv(paths.anomalies_file, index=False)
    method_summary.to_csv(paths.tables_dir / "anomaly_method_summary.csv", index=False)
    signature_summary.to_csv(paths.tables_dir / "anomaly_signature_summary.csv", index=False)
    feature_summary.to_csv(paths.tables_dir / "anomaly_feature_summary.csv", index=False)
    driver_details.to_csv(paths.tables_dir / "anomaly_driver_details.csv", index=False)
    state_summary.to_csv(paths.tables_dir / "anomaly_state_summary.csv", index=False)

    # ---- persist figures -------------------------------------------------
    _plot_anomaly_pca(z_pca, anomalies, paths.figures_dir / "anomaly_scores_pca.png")
    _plot_anomaly_score_distribution(anomalies, paths.figures_dir / "anomaly_score_distribution.png")
    _plot_anomaly_heatmap(z_frame, anomalies, paths.figures_dir / "anomaly_feature_heatmap.png")
    _plot_anomaly_state_counts(state_summary, paths.figures_dir / "anomaly_state_counts.png")
    geo_path = _plot_anomaly_map(paths, anomalies, paths.figures_dir / "anomaly_map.png", log)
    report_path = _write_report(
        paths.reports_dir / "anomaly_report.md",
        anomalies,
        method_summary,
        signature_summary,
        state_summary,
        contamination=contamination,
        min_accidents=min_accidents,
        geo_available=bool(geo_path),
    )

    log.info(
        "Anomalies written: %d flagged (strong %d); top signatures: %s",
        int(anomalies["is_anomaly"].sum()),
        int(anomalies["is_strong_anomaly"].sum()),
        signature_summary.head(3)[["primary_driver", "n_municipalities"]].to_dict("records"),
    )
    outputs = {
        "anomalies": paths.anomalies_file,
        "method_summary": paths.tables_dir / "anomaly_method_summary.csv",
        "signature_summary": paths.tables_dir / "anomaly_signature_summary.csv",
        "feature_summary": paths.tables_dir / "anomaly_feature_summary.csv",
        "driver_details": paths.tables_dir / "anomaly_driver_details.csv",
        "state_summary": paths.tables_dir / "anomaly_state_summary.csv",
        "report": report_path,
        "pca_figure": paths.figures_dir / "anomaly_scores_pca.png",
        "score_distribution": paths.figures_dir / "anomaly_score_distribution.png",
        "heatmap": paths.figures_dir / "anomaly_feature_heatmap.png",
        "state_counts": paths.figures_dir / "anomaly_state_counts.png",
    }
    if geo_path is not None:
        outputs["map"] = geo_path
    log.info("PCA components used: %d (explained variance %.1f%%)", pca.n_components_, 100 * pca.explained_variance_ratio_.sum())
    return {
        "anomalies": anomalies,
        "method_summary": method_summary,
        "signature_summary": signature_summary,
        "feature_summary": feature_summary,
        "driver_details": driver_details,
        "state_summary": state_summary,
        "outputs": outputs,
    }