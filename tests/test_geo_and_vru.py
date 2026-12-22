"""Tests for the geo join/roll-up logic and VRU tables."""

from __future__ import annotations

import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from road_accident_analysis.geo import _normalise_ags, build_cluster_geodata
from road_accident_analysis.vru import build_vru_tables


def test_normalise_ags_pads_and_strips_decimals():
    series = pd.Series(["101000", "01001000.0", " 05011000 "])
    assert _normalise_ags(series).tolist() == ["00101000", "01001000", "05011000"]


def _clustered_rows():
    return pd.DataFrame(
        [
            {"AGS": "01001000", "cluster": 0, "cluster_label": "A", "cluster_color": "#111111", "accident_count": 30, "accidents_per_100k": 100.0, "state_name": "Schleswig-Holstein", "municipality_name": "Flensburg"},
            {"AGS": "02000001", "cluster": 1, "cluster_label": "B", "cluster_color": "#222222", "accident_count": 20, "accidents_per_100k": 200.0, "state_name": "Hamburg", "municipality_name": "Hamburg A"},
            {"AGS": "02000002", "cluster": 1, "cluster_label": "B", "cluster_color": "#222222", "accident_count": 10, "accidents_per_100k": 150.0, "state_name": "Hamburg", "municipality_name": "Hamburg B"},
            {"AGS": "02000003", "cluster": 2, "cluster_label": "C", "cluster_color": "#333333", "accident_count": 5, "accidents_per_100k": 50.0, "state_name": "Hamburg", "municipality_name": "Hamburg C"},
        ]
    )


def test_build_cluster_geodata_rolls_up_city_state_subunits():
    polygons = gpd.GeoDataFrame(
        {
            "AGS": ["01001000", "02000000"],
            "GEN": ["Flensburg", "Hamburg"],
            "geometry": [box(0, 0, 1, 1), box(2, 0, 3, 1)],
        },
        crs="EPSG:25832",
    )
    merged, stats = build_cluster_geodata(_clustered_rows(), polygons)
    assert len(merged) == 2
    assert stats["unmatched_subunits"] == 3
    assert stats["city_state_polygons_rolled_up"] == 1
    hamburg = merged.set_index("AGS").loc["02000000"]
    assert hamburg["aggregation_level"].startswith("city-state")
    assert hamburg["cluster"] == 1  # modal cluster among the three sub-units
    assert hamburg["accident_count"] == 35  # all sub-unit accidents rolled up
    assert hamburg["n_subunits"] == 3


def test_build_vru_tables(accidents, municipalities):
    from road_accident_analysis.municipality import build_state_table

    states = build_state_table(accidents, municipalities)
    tables = build_vru_tables(accidents, states)
    assert set(tables) == {"severity", "by_light", "by_road", "by_state"}
    severity = tables["severity"].set_index("vru_group")
    assert severity.loc["Pedestrian", "accidents_involved"] == 1
    assert severity.loc["Bicycle", "accidents_involved"] == 2
    assert severity.loc["Motorcycle", "accidents_involved"] == 1
    assert severity["share_of_all_accidents"].sum() > 0
    light = tables["by_light"].set_index("light_condition")
    assert light["accidents"].sum() == len(accidents)
    assert "pedestrian_share" in tables["by_light"].columns
    assert len(tables["by_state"]) == 2