"""Geospatial joins and maps using the BKG VG250 administrative boundaries.

Notes on the 2024 Unfallatlas geography
---------------------------------------
Municipalities are keyed in the accident file by Land + Regierungsbezirk +
Kreis + Gemeinde (8-digit AGS). 9,316 of 9,508 municipalities match a VG250
municipality polygon directly. The remaining 192 are sub-municipal units of
the two city-states (Hamburg: 180, Berlin: 12), because VG250 models Hamburg
and Berlin as single municipality polygons (02000000, 11000000). For district
maps we roll those sub-units up to their parent city-state polygon using the
modal cluster, and flag the aggregation level in the output.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from matplotlib.patches import Patch

from .config import CITY_STATE_CODES, Paths
from .plotting import save_figure

LOGGER = logging.getLogger("road_accident_analysis.geo")


def _normalise_ags(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(8)


def load_municipality_polygons(paths: Paths) -> gpd.GeoDataFrame:
    """Load and dissolve VG250 municipality polygons keyed by 8-digit AGS."""
    gdf = gpd.read_file(paths.geo_package, layer="vg250_gem")
    gdf = gdf[["AGS", "GEN", "geometry"]].copy()
    gdf["AGS"] = _normalise_ags(gdf["AGS"])
    gdf = gdf[gdf["AGS"].str.len() == 8]
    gdf = gdf.dissolve(by="AGS", aggfunc={"GEN": "first"}).reset_index()
    return gdf


def load_state_polygons(paths: Paths) -> gpd.GeoDataFrame:
    """Load the 16 federal state polygons keyed by 2-digit state code."""
    gdf = gpd.read_file(paths.geo_package, layer="vg250_lan")
    gdf = gdf[["AGS", "GEN", "geometry"]].copy()
    raw_ags = gdf["AGS"].astype(str).str.strip()
    # The state layer stores 2-digit codes ("01".."16"); pad or truncate robustly.
    gdf["AGS"] = np.where(raw_ags.str.len() <= 2, raw_ags.str.zfill(2), raw_ags.str.zfill(8).str[:2])
    gdf = gdf[gdf["AGS"].isin([f"{i:02d}" for i in range(1, 17)])]
    gdf = gdf.dissolve(by="AGS", aggfunc={"GEN": "first"}).reset_index()
    return gdf


def _dominant_cluster(sub: pd.DataFrame) -> pd.Series:
    mode_cluster = int(sub["cluster"].mode().iloc[0])
    row = sub[sub["cluster"] == mode_cluster].iloc[0]
    return pd.Series(
        {
            "cluster": mode_cluster,
            "cluster_label": row["cluster_label"],
            "cluster_color": row["cluster_color"],
            "accident_count": int(sub["accident_count"].sum()),
            "accidents_per_100k": float(sub["accidents_per_100k"].mean()),
            "state_name": row["state_name"],
            "municipality_name": row["municipality_name"],
            "n_subunits": int(sub["AGS"].nunique()),
        }
    )


def build_cluster_geodata(clustered: pd.DataFrame, polygons: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    """Attach cluster attributes to VG250 polygons with city-state roll-up."""
    clustered = clustered.copy()
    clustered["AGS"] = _normalise_ags(clustered["AGS"])

    cols = [
        "AGS",
        "cluster",
        "cluster_label",
        "cluster_color",
        "accident_count",
        "accidents_per_100k",
        "state_name",
        "municipality_name",
    ]
    attrs = clustered[cols].copy()
    poly_ags = set(polygons["AGS"])

    direct = attrs[attrs["AGS"].isin(poly_ags)].copy()
    direct["aggregation_level"] = "municipality"

    unmatched = attrs[~attrs["AGS"].isin(poly_ags)].copy()
    fallback_rows = []
    for state_code in CITY_STATE_CODES:
        sub = unmatched[unmatched["AGS"].str[:2] == state_code]
        if sub.empty:
            continue
        row = _dominant_cluster(sub)
        row["AGS"] = f"{state_code}000000"
        row["aggregation_level"] = "city-state (sub-units aggregated, modal cluster)"
        fallback_rows.append(row)
    fallback = pd.DataFrame(fallback_rows)

    combined = pd.concat([direct, fallback], ignore_index=True, sort=False)
    merged = polygons.merge(combined, on="AGS", how="inner", validate="one_to_one")
    merged = merged.rename(columns={"GEN": "polygon_name"})
    merged = gpd.GeoDataFrame(merged, geometry="geometry", crs=polygons.crs)

    stats = {
        "polygons_total": int(len(polygons)),
        "municipalities_clustered": int(len(attrs)),
        "matched_polygons": int(merged["aggregation_level"].eq("municipality").sum()),
        "unmatched_subunits": int(len(unmatched)),
        "city_state_polygons_rolled_up": int(len(fallback)),
        "coverage_of_clustered_municipalities": float(
            (direct["AGS"].nunique() + unmatched["AGS"].nunique()) / max(len(attrs), 1)
        ),
    }
    return merged, stats


def _plot_cluster_map(
    gdf_map: gpd.GeoDataFrame,
    background: gpd.GeoDataFrame | None,
    out_png: Path,
) -> None:
    labels = (
        gdf_map[["cluster", "cluster_label", "cluster_color"]]
        .drop_duplicates()
        .sort_values("cluster")
    )
    fig, ax = plt.subplots(figsize=(10, 12))
    if background is not None:
        background.plot(color="#eeeeee", edgecolor="#cccccc", linewidth=0.03, ax=ax)
    gdf_map.plot(
        color=gdf_map["cluster_color"],
        linewidth=0.05,
        edgecolor="white",
        ax=ax,
    )
    handles = [
        Patch(facecolor=row.cluster_color, label=f"C{int(row.cluster)}: {row.cluster_label}")
        for row in labels.itertuples()
    ]
    ax.legend(
        handles=handles,
        title="Cluster profile (municipalities with >= 20 accidents; grey = below threshold)",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=1,
        fontsize=7.5,
        handlelength=1.8,
        frameon=True,
    )
    ax.set_title("Accident-environment cluster by municipality, Germany 2024")
    ax.set_axis_off()
    save_figure(fig, out_png)


def _write_cluster_map_html(gdf_map: gpd.GeoDataFrame, out_html: Path) -> None:
    web = gdf_map.to_crs(4326).copy()
    # Simplify for a lighter interactive file.
    web["geometry"] = web.geometry.simplify(0.01, preserve_topology=True)
    geojson = json.loads(web.to_json())
    fig = px.choropleth(
        web,
        geojson=geojson,
        locations="AGS",
        featureidkey="properties.AGS",
        color="cluster_label",
        hover_name="polygon_name",
        hover_data=["cluster", "accident_count", "state_name", "aggregation_level"],
        title="Accident-environment clusters by municipality (Germany, 2024)",
    )
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(margin={"r": 10, "t": 50, "l": 10, "b": 10})
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_html, include_plotlyjs="cdn")


def _plot_state_choropleth(
    states_gdf: gpd.GeoDataFrame,
    value_col: str,
    title: str,
    colorbar_label: str,
    out_png: Path,
    out_html: Path,
    *,
    as_percent: bool = True,
) -> None:
    data = states_gdf.copy()
    values = data[value_col] * 100 if as_percent else data[value_col]
    data["_value"] = values

    fig, ax = plt.subplots(figsize=(8, 9))
    data.plot(
        column="_value",
        cmap="OrRd",
        legend=True,
        edgecolor="white",
        linewidth=0.6,
        ax=ax,
        legend_kwds={"label": colorbar_label, "shrink": 0.7},
    )
    for _, row in data.iterrows():
        point = row.geometry.representative_point()
        ax.annotate(
            f"{row['state_name']}\n{row['_value']:.2f}{'%' if as_percent else ''}",
            (point.x, point.y),
            ha="center",
            fontsize=6.5,
        )
    ax.set_title(title)
    ax.set_axis_off()
    save_figure(fig, out_png)

    geojson = json.loads(data.to_crs(4326).to_json())
    fig_html = px.choropleth(
        data.to_crs(4326),
        geojson=geojson,
        locations="state_code",
        featureidkey="properties.state_code",
        color="_value",
        hover_name="state_name",
        color_continuous_scale="OrRd",
        title=title,
        labels={"_value": colorbar_label},
    )
    fig_html.update_geos(fitbounds="locations", visible=False)
    fig_html.update_layout(margin={"r": 10, "t": 50, "l": 10, "b": 10})
    fig_html.write_html(out_html, include_plotlyjs="cdn")


def run_geo(paths: Paths, logger: logging.Logger | None = None) -> dict[str, Path]:
    """Create cluster and state-level maps (static PNG + interactive HTML)."""
    log = logger or LOGGER
    if not paths.clustering_file.exists():
        from .clustering import run_clustering

        run_clustering(paths, logger=log)
    if not paths.state_level_file.exists():
        from .municipality import prepare_tables

        prepare_tables(paths, log)

    clustered = pd.read_csv(paths.clustering_file, dtype={"AGS": str}, low_memory=False)
    state_table = pd.read_csv(paths.state_level_file, low_memory=False)

    outputs: dict[str, Path] = {}

    polygons = load_municipality_polygons(paths)
    gdf_map, stats = build_cluster_geodata(clustered, polygons)
    log.info("Cluster geo coverage: %s", stats)

    map_cols = [
        "AGS",
        "polygon_name",
        "cluster",
        "cluster_label",
        "cluster_color",
        "accident_count",
        "accidents_per_100k",
        "state_name",
        "aggregation_level",
        "geometry",
    ]
    gdf_map[map_cols].to_file(paths.cluster_map_file, driver="GeoJSON")
    outputs["cluster_map_geojson"] = paths.cluster_map_file

    _plot_cluster_map(gdf_map, polygons, paths.figures_dir / "cluster_map.png")
    outputs["cluster_map_png"] = paths.figures_dir / "cluster_map.png"
    _write_cluster_map_html(gdf_map, paths.figures_dir / "cluster_map_interactive.html")
    outputs["cluster_map_html"] = paths.figures_dir / "cluster_map_interactive.html"

    states_gdf = load_state_polygons(paths)
    state_table["state_code"] = state_table["state"].astype(int).astype(str).str.zfill(2)
    states = states_gdf.merge(state_table, left_on="AGS", right_on="state_code", how="left")

    for value_col, title, label, fname in [
        ("fatal_rate", "Fatality share of injury accidents by state, 2024", "Fatal accidents (% of all injury accidents)", "state_fatal_rate_map"),
        ("wet_rate", "Share of accidents on wet/damp/slippery roads by state, 2024", "Wet/damp/slippery road accidents (%)", "state_wet_rate_map"),
        ("accidents_per_100k", "Injury accidents per 100,000 residents by state, 2024", "Accidents per 100,000 residents", "state_accidents_per_100k_map"),
    ]:
        _plot_state_choropleth(
            states,
            value_col,
            title,
            label,
            paths.figures_dir / f"{fname}.png",
            paths.figures_dir / f"{fname}.html",
            as_percent=value_col.endswith("_rate"),
        )
        outputs[fname] = paths.figures_dir / f"{fname}.png"

    log.info("Geo maps written to %s", paths.figures_dir)
    return outputs