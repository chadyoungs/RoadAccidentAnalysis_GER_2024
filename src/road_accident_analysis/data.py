"""Loading, validating, and cleaning the raw Unfallatlas accident data."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .config import (
    BEHAVIOUR_LABELS,
    COLLISION_LABELS,
    COLUMN_MAPPING,
    LIGHT_LABELS,
    ROAD_CONDITION_LABELS,
    SEVERITY_LABELS,
    STATE_NAMES,
    Paths,
)

LOGGER = logging.getLogger("road_accident_analysis.data")

REQUIRED_COLUMNS = [
    "accident_id",
    "state",
    "administrative_region",
    "administrative_district",
    "municipality",
    "year_of_accident",
    "month_of_accident",
    "hour_of_accident",
    "day_of_week",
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

CODE_COLUMNS = [
    "state",
    "administrative_region",
    "administrative_district",
    "municipality",
    "year_of_accident",
    "month_of_accident",
    "hour_of_accident",
    "day_of_week",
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


def build_ags(df: pd.DataFrame) -> pd.Series:
    """Build the official 8-digit municipality code (AGS) from its components.

    AGS = Land (2 digits) + Regierungsbezirk (1) + Kreis (2) + Gemeinde (3).
    Hamburg and Berlin are reported below municipality level in the Unfallatlas
    (Bezirke/Stadtteile); the resulting codes do not match VG250 polygons
    one-to-one. The geo stage handles that explicitly.
    """
    return (
        df["state"].astype("int64").astype(str).str.zfill(2)
        + df["administrative_region"].astype("int64").astype(str).str.zfill(1)
        + df["administrative_district"].astype("int64").astype(str).str.zfill(2)
        + df["municipality"].astype("int64").astype(str).str.zfill(3)
    )


def add_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable label columns for coded categorical variables."""
    out = df.copy()
    out["state_name"] = out["state"].map(STATE_NAMES)
    out["severity_label"] = out["accident_category"].map(SEVERITY_LABELS)
    out["light_condition_label"] = out["light_conditions"].map(LIGHT_LABELS)
    out["road_condition_label"] = out["road_surface_conditions"].map(ROAD_CONDITION_LABELS)
    out["collision_type_label"] = out["collision_type"].map(COLLISION_LABELS)
    out["accident_behavior_label"] = out["accident_behavior_type"].map(BEHAVIOUR_LABELS)
    return out


def load_accidents(path: str | Path, *, add_labels: bool = True) -> pd.DataFrame:
    """Read one Unfallatlas CSV file and standardise its column names.

    Parameters
    ----------
    path:
        Path to the semicolon-separated Unfallatlas CSV (German decimal comma).
    add_labels:
        Whether to add English label columns and ``state_name`` / ``AGS``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Accident file not found: {path}")

    df = pd.read_csv(
        path,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        dtype={"UIDENTSTLAE": str, "OBJECTID": str},
        low_memory=False,
    )
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]

    # Older Unfallatlas releases use OBJECTID instead of OID_.
    if "OBJECTID" in df.columns and "OID_" not in df.columns:
        df = df.rename(columns={"OBJECTID": "OID_"})

    df = df.rename(columns=COLUMN_MAPPING)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing expected columns after rename: {missing}")

    for column in CODE_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="raise").astype("int64")
    if "accident_id" in df.columns:
        df["accident_id"] = df["accident_id"].astype("string")

    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed:")], errors="ignore")
    df["AGS"] = build_ags(df)

    if add_labels:
        df = add_label_columns(df)
    return df


def validate_accidents(df: pd.DataFrame) -> dict[str, Any]:
    """Run basic integrity checks and return a summary dictionary."""
    info: dict[str, Any] = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "years": sorted(int(y) for y in df["year_of_accident"].unique()),
        "state_count": int(df["state"].nunique()),
        "municipality_ags_count": int(df["AGS"].nunique()),
    }
    if "accident_id" in df.columns:
        info["unique_accident_ids"] = int(df["accident_id"].nunique())
        info["duplicate_accident_ids"] = int(df["accident_id"].duplicated().sum())

    checks = {
        "month_range": df["month_of_accident"].between(1, 12).all(),
        "hour_range": df["hour_of_accident"].between(0, 23).all(),
        "day_of_week_range": df["day_of_week"].between(1, 7).all(),
        "severity_valid": df["accident_category"].isin(SEVERITY_LABELS).all(),
        "light_valid": df["light_conditions"].isin(LIGHT_LABELS).all(),
        "road_valid": df["road_surface_conditions"].isin(ROAD_CONDITION_LABELS).all(),
        "behaviour_valid": df["accident_behavior_type"].isin(BEHAVIOUR_LABELS).all(),
        "collision_valid": df["collision_type"].isin(COLLISION_LABELS).all(),
    }
    invalid = [name for name, ok in checks.items() if not bool(ok)]
    info["failed_checks"] = invalid
    if invalid:
        raise ValueError(f"Accident data failed validation checks: {invalid}")
    return info


def clean_accidents(paths: Paths, logger: logging.Logger | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, and persist the cleaned accident-level dataset."""
    log = logger or LOGGER
    df = load_accidents(paths.raw_accidents)
    info = validate_accidents(df)
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.clean_accidents_file, index=False)
    log.info(
        "Cleaned accidents: %d rows, %d columns, %d municipalities, years=%s -> %s",
        info["rows"],
        info["columns"],
        info["municipality_ags_count"],
        info["years"],
        paths.clean_accidents_file.name,
    )
    return df, info


def load_clean_accidents(paths: Paths, logger: logging.Logger | None = None) -> pd.DataFrame:
    """Load the cleaned accident file, building it first if it is missing."""
    log = logger or LOGGER
    if not paths.clean_accidents_file.exists():
        log.warning("Cleaned accident file missing; running the clean step first.")
        clean_accidents(paths, log)
    return pd.read_csv(paths.clean_accidents_file, low_memory=False)


def load_municipalities(paths: Paths) -> pd.DataFrame:
    """Load the upstream municipality reference table (names, area, population)."""
    ref_path = paths.municipality_reference
    if not ref_path.exists():
        raise FileNotFoundError(f"Municipality reference file not found: {ref_path}")
    ref = pd.read_csv(ref_path)
    ref = ref.rename(
        columns={
            "State": "state",
            "Region": "administrative_region",
            "District": "administrative_district",
            "Municipality": "municipality",
            "MunicipalityName": "municipality_name",
            "MunicipalityArea": "municipality_area_km2",
            "MunicipalityPopulation": "municipality_population",
        }
    )
    keys = ["state", "administrative_region", "administrative_district", "municipality"]
    for key in keys:
        ref[key] = pd.to_numeric(ref[key], errors="raise").astype("int64")
    for col in ("municipality_area_km2", "municipality_population"):
        ref[col] = pd.to_numeric(ref[col], errors="coerce")
    # Defensive de-duplication: the reference table is keyed by the four codes.
    if ref.duplicated(subset=keys).any():
        ref = (
            ref.sort_values(["state", "administrative_district", "municipality"])
            .groupby(keys, as_index=False)
            .first()
        )
    ref["AGS"] = build_ags(ref)
    return ref