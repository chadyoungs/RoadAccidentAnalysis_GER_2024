"""Shared fixtures for fast, synthetic-data unit tests."""

from __future__ import annotations

import pandas as pd
import pytest

from road_accident_analysis.config import Paths, STATE_NAMES
from road_accident_analysis.data import add_label_columns, build_ags


def _make_accidents() -> pd.DataFrame:
    """Six accidents across two municipalities in two states."""
    records = [
        # state, region, district, municipality, category, collision, behaviour, light, road, veh flags
        (1, 0, 1, 0, 1, 6, 1, 0, 0, 0, 1, 1, 0, 0, 0),
        (1, 0, 1, 0, 2, 3, 6, 0, 1, 1, 1, 0, 0, 0, 0),
        (1, 0, 1, 0, 3, 2, 6, 2, 1, 1, 1, 0, 0, 0, 0),
        (5, 0, 11, 0, 3, 5, 3, 0, 0, 0, 1, 0, 0, 0, 0),
        (5, 0, 11, 0, 2, 5, 3, 1, 0, 0, 1, 0, 1, 0, 0),
        (5, 0, 11, 0, 3, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1),
    ]
    columns = [
        "state",
        "administrative_region",
        "administrative_district",
        "municipality",
        "accident_category",
        "collision_type",
        "accident_behavior_type",
        "light_conditions",
        "road_surface_conditions",
        "accident_with_bicycle",
        "accident_with_passenger_car",
        "accident_with_pedestrian",
        "accident_with_motorcycle",
        "involving_heavy_goods_vehicle",
        "other_vehicle_involved",
    ]
    df = pd.DataFrame(records, columns=columns)
    df["accident_id"] = [f"id{i}" for i in range(len(df))]
    for col in (
        "year_of_accident",
        "month_of_accident",
        "hour_of_accident",
        "day_of_week",
    ):
        df[col] = 2024 if col == "year_of_accident" else 1
    df["AGS"] = build_ags(df)
    df["state_name"] = df["state"].map(STATE_NAMES)
    return add_label_columns(df)


@pytest.fixture
def accidents() -> pd.DataFrame:
    return _make_accidents()


@pytest.fixture
def municipalities() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "state": [1, 5],
            "administrative_region": [0, 0],
            "administrative_district": [1, 11],
            "municipality": [0, 0],
            "AGS": ["01001000", "05011000"],
            "municipality_name": ["Teststadt Nord", "Teststadt West"],
            "municipality_area_km2": [50.0, 100.0],
            "municipality_population": [100_000.0, 200_000.0],
        }
    )


@pytest.fixture
def paths(tmp_path) -> Paths:
    p = Paths(root=tmp_path)
    p.ensure_dirs()
    return p