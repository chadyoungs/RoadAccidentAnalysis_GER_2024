"""Build municipality-level and state-level aggregates with exposure rates.

The upstream notebooks built these tables with a sequence of fragile merges
(one of which silently dropped ~80% of municipalities and mislabelled
severity levels). Here every table is derived in one place directly from the
cleaned accident rows.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import (
    BEHAVIOUR_COLUMNS,
    COLLISION_COLUMNS,
    DEFAULT_MIN_ACCIDENTS,
    LIGHT_COLUMNS,
    ROAD_COLUMNS,
    SEVERITY_COLUMNS,
    STATE_NAMES,
    VEHICLE_COLUMNS,
    Paths,
)
from .data import build_ags, load_clean_accidents, load_municipalities

LOGGER = logging.getLogger("road_accident_analysis.municipality")

MUNICIPALITY_KEYS = ["state", "administrative_region", "administrative_district", "municipality"]

COUNT_COLUMNS: list[str] = [
    *SEVERITY_COLUMNS,
    *LIGHT_COLUMNS,
    *ROAD_COLUMNS,
    *BEHAVIOUR_COLUMNS,
    *[f"veh_{name}" for name in VEHICLE_COLUMNS],
]

SOURCE_VALUES: list[tuple[str, str, int]] = (
    [("accident_category", name, code) for name, code in SEVERITY_COLUMNS.items()]
    + [("light_conditions", name, code) for name, code in LIGHT_COLUMNS.items()]
    + [("road_surface_conditions", name, code) for name, code in ROAD_COLUMNS.items()]
    + [("accident_behavior_type", name, code) for name, code in BEHAVIOUR_COLUMNS.items()]
    + [("collision_type", name, code) for name, code in COLLISION_COLUMNS.items()]
)


def _indicator_frame(accidents: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Return one row per accident with keys, count, and indicator columns."""
    frame = accidents[keys].copy()
    frame["accident_count"] = np.int32(1)
    for column, name, code in SOURCE_VALUES:
        frame[name] = (accidents[column].to_numpy() == code).astype("int32")
    for name, column in VEHICLE_COLUMNS.items():
        frame[f"veh_{name}"] = accidents[column].to_numpy().astype("int32")
    return frame


def _add_shares_and_exposure(table: pd.DataFrame, *, area_col: str, pop_col: str) -> pd.DataFrame:
    out = table.copy()
    counts = out["accident_count"].replace(0, np.nan)
    all_count_cols = COUNT_COLUMNS + [c for c in COLLISION_COLUMNS if c in out.columns]
    for column in all_count_cols:
        if column in out.columns:
            out[f"{column}_rate"] = out[column] / counts
    out["accidents_per_100k"] = out["accident_count"] / out[pop_col].where(out[pop_col] > 0) * 100_000
    out["accidents_per_km2"] = out["accident_count"] / out[area_col].where(out[area_col] > 0)
    out["population_density"] = out[pop_col].where(out[pop_col] > 0) / out[area_col].where(out[area_col] > 0)
    out["log_accidents_per_100k"] = np.log1p(out["accidents_per_100k"])
    out["log_accidents_per_km2"] = np.log1p(out["accidents_per_km2"])
    return out


def build_municipality_table(
    accidents: pd.DataFrame,
    municipalities: pd.DataFrame,
    *,
    min_accidents: int = DEFAULT_MIN_ACCIDENTS,
) -> pd.DataFrame:
    """Aggregate accidents to municipalities and join reference population.

    Returns one row for every municipality that appears in the accident data
    (9,508 in the 2024 Unfallatlas release). ``meets_cluster_threshold`` flags
    municipalities with at least ``min_accidents`` accidents, whose rate
    estimates are stable enough for clustering.
    """
    frame = _indicator_frame(accidents, MUNICIPALITY_KEYS)
    agg = frame.groupby(MUNICIPALITY_KEYS, as_index=False, sort=True).sum()

    ref = municipalities[
        MUNICIPALITY_KEYS
        + ["AGS", "municipality_name", "municipality_area_km2", "municipality_population"]
    ].copy()
    table = agg.merge(ref, on=MUNICIPALITY_KEYS, how="left", validate="one_to_one")

    # Recompute AGS from the accident codes; the reference codes should match.
    table["AGS"] = build_ags(table)
    table["state_name"] = table["state"].map(STATE_NAMES)

    table = _add_shares_and_exposure(
        table,
        area_col="municipality_area_km2",
        pop_col="municipality_population",
    )
    table["meets_cluster_threshold"] = table["accident_count"] >= min_accidents
    table["has_population"] = table["municipality_population"].notna() & (table["municipality_population"] > 0)

    ordered = (
        MUNICIPALITY_KEYS
        + ["AGS", "state_name", "municipality_name", "accident_count"]
        + COUNT_COLUMNS
        + [f"{c}_rate" for c in COUNT_COLUMNS]
        + [
            "municipality_area_km2",
            "municipality_population",
            "population_density",
            "accidents_per_100k",
            "accidents_per_km2",
            "log_accidents_per_100k",
            "log_accidents_per_km2",
            "meets_cluster_threshold",
            "has_population",
        ]
    )
    table = table[ordered].sort_values(MUNICIPALITY_KEYS).reset_index(drop=True)
    return table


def build_state_table(accidents: pd.DataFrame, municipalities: pd.DataFrame) -> pd.DataFrame:
    """Aggregate accidents to the 16 federal states with all category counts."""
    frame = _indicator_frame(accidents, ["state"])
    agg = frame.groupby("state", as_index=False, sort=True).sum()

    ref = (
        municipalities.groupby("state", as_index=False)
        .agg(
            municipality_count=("municipality", "nunique"),
            area_km2=("municipality_area_km2", "sum"),
            population=("municipality_population", "sum"),
        )
    )
    table = agg.merge(ref, on="state", how="left", validate="one_to_one")
    table["state_name"] = table["state"].map(STATE_NAMES)

    table = _add_shares_and_exposure(table, area_col="area_km2", pop_col="population")

    ordered = (
        ["state", "state_name", "accident_count", "municipality_count", "area_km2", "population"]
        + COUNT_COLUMNS
        + [f"{c}_rate" for c in COUNT_COLUMNS]
        + [c for c in COLLISION_COLUMNS]
        + [f"{c}_rate" for c in COLLISION_COLUMNS]
        + [
            "population_density",
            "accidents_per_100k",
            "accidents_per_km2",
            "log_accidents_per_100k",
            "log_accidents_per_km2",
        ]
    )
    table = table[ordered].sort_values("state").reset_index(drop=True)
    return table


def prepare_tables(paths: Paths, logger: logging.Logger | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and persist municipality-level and state-level tables."""
    log = logger or LOGGER
    accidents = load_clean_accidents(paths, log)
    municipalities = load_municipalities(paths)

    municipality_table = build_municipality_table(accidents, municipalities)
    state_table = build_state_table(accidents, municipalities)

    municipality_table.to_csv(paths.municipality_level_file, index=False)
    state_table.to_csv(paths.state_level_file, index=False)

    missing_pop = int((~municipality_table["has_population"]).sum())
    log.info(
        "Municipality table: %d rows (%d with >= %d accidents); %d without usable population",
        len(municipality_table),
        int(municipality_table["meets_cluster_threshold"].sum()),
        DEFAULT_MIN_ACCIDENTS,
        missing_pop,
    )
    log.info("State table: %d rows", len(state_table))
    return municipality_table, state_table