"""Project configuration: paths, column mappings, and label catalogues.

All paths are resolved relative to the repository root so the pipeline can be
run from any working directory. The root can be overridden with the
``RAA_PROJECT_ROOT`` environment variable or the CLI ``--root`` option.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Provenance of the upstream project (documented in README.md as well)
# ---------------------------------------------------------------------------
UPSTREAM_REPO_URL = "https://github.com/Farahjaved/Road_Accident_Analysis_Germany_2024"
UPSTREAM_AUTHOR = "Farah Javed (GitHub: @Farahjaved)"
UPSTREAM_REFERENCE_COMMIT = "0e6dad0"
UPSTREAM_REFERENCE_DATE = "2025-11-18"

# ---------------------------------------------------------------------------
# Raw column mapping (German Unfallatlas columns -> English snake_case)
# ---------------------------------------------------------------------------
COLUMN_MAPPING: dict[str, str] = {
    "OID_": "oid",
    "UIDENTSTLAE": "accident_id",
    "ULAND": "state",
    "UREGBEZ": "administrative_region",
    "UKREIS": "administrative_district",
    "UGEMEINDE": "municipality",
    "UJAHR": "year_of_accident",
    "UMONAT": "month_of_accident",
    "USTUNDE": "hour_of_accident",
    "UWOCHENTAG": "day_of_week",
    "UKATEGORIE": "accident_category",
    "UART": "collision_type",
    "UTYP1": "accident_behavior_type",
    "ULICHTVERH": "light_conditions",
    "IstStrassenzustand": "road_surface_conditions",
    "IstRad": "accident_with_bicycle",
    "IstPKW": "accident_with_passenger_car",
    "IstFuss": "accident_with_pedestrian",
    "IstKrad": "accident_with_motorcycle",
    "IstGkfz": "involving_heavy_goods_vehicle",
    "IstSonstige": "other_vehicle_involved",
    "LINREFX": "utm_x",
    "LINREFY": "utm_y",
    "XGCSWGS84": "longitude_wgs84",
    "YGCSWGS84": "latitude_wgs84",
    "PLST": "location_check_level",
}

# ---------------------------------------------------------------------------
# Label catalogues (DESTATIS "Data record description" for the Unfallatlas)
# ---------------------------------------------------------------------------
STATE_NAMES: dict[int, str] = {
    1: "Schleswig-Holstein",
    2: "Hamburg",
    3: "Niedersachsen",
    4: "Bremen",
    5: "Nordrhein-Westfalen",
    6: "Hessen",
    7: "Rheinland-Pfalz",
    8: "Baden-Württemberg",
    9: "Bayern",
    10: "Saarland",
    11: "Berlin",
    12: "Brandenburg",
    13: "Mecklenburg-Vorpommern",
    14: "Sachsen",
    15: "Sachsen-Anhalt",
    16: "Thüringen",
}

# NOTE: The upstream notebook mapped 1 -> "Minor" and 3 -> "Fatal", which is
# reversed. Per the official data description (DSB_Unfallatlas_EN.pdf):
#   1 = accident with persons killed (fatal)
#   2 = accident with seriously injured (severe)
#   3 = accident with slightly injured (minor)
SEVERITY_LABELS: dict[int, str] = {
    1: "Fatal",
    2: "Severe",
    3: "Minor",
}

LIGHT_LABELS: dict[int, str] = {
    0: "Daylight",
    1: "Twilight",
    2: "Darkness",
}

ROAD_CONDITION_LABELS: dict[int, str] = {
    0: "Dry",
    1: "Wet/damp/slippery",
    2: "Slippery (winter)",
}

BEHAVIOUR_LABELS: dict[int, str] = {
    1: "Driving error",
    2: "Turn-off accident",
    3: "Turn/cross collision",
    4: "Pedestrian/road crossing",
    5: "Stationary collision",
    6: "Same-direction collision",
    7: "Other",
}

COLLISION_LABELS: dict[int, str] = {
    0: "Other",
    1: "Collision with starting/stopping vehicle",
    2: "Rear-end collision",
    3: "Side collision (same direction)",
    4: "Head-on collision",
    5: "Turning/crossing collision",
    6: "Vehicle-pedestrian collision",
    7: "Collision with obstacle",
    8: "Ran off road (right)",
    9: "Ran off road (left)",
}

DAY_OF_WEEK_LABELS: dict[int, str] = {
    1: "Sunday",
    2: "Monday",
    3: "Tuesday",
    4: "Wednesday",
    5: "Thursday",
    6: "Friday",
    7: "Saturday",
}

# Vehicle involvement columns: output prefix -> raw column after renaming
VEHICLE_COLUMNS: dict[str, str] = {
    "bicycle": "accident_with_bicycle",
    "pedestrian": "accident_with_pedestrian",
    "motorcycle": "accident_with_motorcycle",
    "heavy_goods": "involving_heavy_goods_vehicle",
    "other": "other_vehicle_involved",
    "car": "accident_with_passenger_car",
}

# Severity / light / road / behaviour categories used for count + share tables
SEVERITY_COLUMNS: dict[str, int] = {"fatal": 1, "severe": 2, "minor": 3}
LIGHT_COLUMNS: dict[str, int] = {"daylight": 0, "twilight": 1, "darkness": 2}
ROAD_COLUMNS: dict[str, int] = {"dry": 0, "wet": 1, "winter_slippery": 2}
BEHAVIOUR_COLUMNS: dict[str, int] = {
    "beh_driving_error": 1,
    "beh_turn_off": 2,
    "beh_turn_cross": 3,
    "beh_road_crossing": 4,
    "beh_stationary": 5,
    "beh_same_direction": 6,
    "beh_other": 7,
}

COLLISION_COLUMNS: dict[str, int] = {
    "coll_other": 0,
    "coll_start_stop": 1,
    "coll_rear_end": 2,
    "coll_side_same_direction": 3,
    "coll_head_on": 4,
    "coll_turning_crossing": 5,
    "coll_vehicle_pedestrian": 6,
    "coll_obstacle": 7,
    "coll_ran_off_right": 8,
    "coll_ran_off_left": 9,
}

# Municipality columns used as clustering input (all are rates or log rates).
CLUSTER_FEATURES: list[str] = [
    "log_accidents_per_100k",
    "log_accidents_per_km2",
    "fatal_rate",
    "severe_rate",
    "twilight_rate",
    "darkness_rate",
    "wet_rate",
    "winter_slippery_rate",
    "beh_driving_error_rate",
    "beh_turn_off_rate",
    "beh_turn_cross_rate",
    "beh_road_crossing_rate",
    "beh_stationary_rate",
    "beh_same_direction_rate",
    "beh_other_rate",
    "veh_bicycle_rate",
    "veh_pedestrian_rate",
    "veh_motorcycle_rate",
    "veh_heavy_goods_rate",
    "veh_other_rate",
]

# Human-readable feature tags used to build automatic cluster names.
FEATURE_TAGS: dict[str, str] = {
    "log_accidents_per_100k": "high accident rate",
    "log_accidents_per_km2": "dense urban",
    "fatal_rate": "high fatality",
    "severe_rate": "high severity",
    "twilight_rate": "twilight crashes",
    "darkness_rate": "darkness crashes",
    "wet_rate": "wet roads",
    "winter_slippery_rate": "winter slippery roads",
    "beh_driving_error_rate": "driving errors",
    "beh_turn_off_rate": "turn-off crashes",
    "beh_turn_cross_rate": "turning/crossing crashes",
    "beh_road_crossing_rate": "pedestrian crossings",
    "beh_stationary_rate": "stationary-vehicle crashes",
    "beh_same_direction_rate": "same-direction crashes",
    "beh_other_rate": "other behaviour",
    "veh_bicycle_rate": "bicycle involvement",
    "veh_pedestrian_rate": "pedestrian involvement",
    "veh_motorcycle_rate": "motorcycle involvement",
    "veh_heavy_goods_rate": "heavy-vehicle involvement",
    "veh_other_rate": "other-vehicle involvement",
}

CLUSTER_COLORS: list[str] = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#393b79",
    "#637939",
]

# Minimum number of accidents for a municipality to be included in clustering.
DEFAULT_MIN_ACCIDENTS = 20
DEFAULT_N_CLUSTERS = 8
DEFAULT_PCA_COMPONENTS = 8
DEFAULT_K_MAX = 12
DEFAULT_RANDOM_STATE = 42
CLUSTER_MIN_SIZE = 50

# Density-based alternative clustering (DBSCAN / HDBSCAN) settings.
DENSITY_MIN_CLUSTER_SIZE = 20
DENSITY_MAX_NOISE_SHARE = 0.25

# Anomaly detection settings.
DEFAULT_ANOMALY_CONTAMINATION = 0.05
ANOMALY_MIN_VOTES = 2
ANOMALY_STRONG_VOTES = 3

# Bagging / consensus clustering settings.
DEFAULT_BAGGING_ITERATIONS = 200
DEFAULT_SUBSPACE_FRACTION = 0.6
BAGGING_N_INIT = 10
BAGGING_LOW_CONFIDENCE = 0.6
CONSENSUS_PAC_LOW = 0.1
CONSENSUS_PAC_HIGH = 0.9

# State codes whose accident data are reported below municipality level.
CITY_STATE_CODES = ("02", "11")


@dataclass(frozen=True)
class Paths:
    """All filesystem locations used by the pipeline."""

    root: Path

    @property
    def raw_accidents(self) -> Path:
        return self.root / "data" / "csv" / "Unfallorte2024_LinRef.csv"

    @property
    def municipality_reference(self) -> Path:
        return self.root / "data" / "raw" / "df_muncipality.csv"

    @property
    def geo_package(self) -> Path:
        return (
            self.root
            / "data"
            / "geo"
            / "vg250_12-31.utm32s.gpkg.ebenen"
            / "vg250_ebenen_1231"
            / "DE_VG250.gpkg"
        )

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def figures_dir(self) -> Path:
        return self.root / "outputs" / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.root / "outputs" / "tables"

    @property
    def reports_dir(self) -> Path:
        return self.root / "outputs" / "reports"

    # Processed artifacts -------------------------------------------------
    @property
    def clean_accidents_file(self) -> Path:
        return self.processed_dir / "accidents_2024_clean.csv"

    @property
    def municipality_level_file(self) -> Path:
        return self.processed_dir / "municipality_level.csv"

    @property
    def state_level_file(self) -> Path:
        return self.processed_dir / "state_level.csv"

    @property
    def clustering_file(self) -> Path:
        return self.processed_dir / "municipality_clusters.csv"

    @property
    def alternatives_clusters_file(self) -> Path:
        return self.processed_dir / "municipality_alternative_clusters.csv"

    @property
    def anomalies_file(self) -> Path:
        return self.processed_dir / "municipality_anomalies.csv"

    @property
    def bagging_file(self) -> Path:
        return self.processed_dir / "municipality_bagging.csv"

    @property
    def coassociation_file(self) -> Path:
        return self.processed_dir / "bagging_coassociation.npz"

    @property
    def cluster_map_file(self) -> Path:
        return self.processed_dir / "cluster_map.geojson"

    def ensure_dirs(self) -> None:
        for directory in (
            self.processed_dir,
            self.figures_dir,
            self.tables_dir,
            self.reports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def find_project_root(explicit: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the repository root from CLI arg, env var, package path, or cwd."""
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_root = os.environ.get("RAA_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    package_dir = Path(__file__).resolve()
    # src/road_accident_analysis/config.py -> repository root is 3 levels up
    candidate = package_dir.parents[2]
    if (candidate / "data").exists():
        return candidate
    cwd = Path.cwd()
    if (cwd / "data").exists():
        return cwd
    return candidate


def get_paths(root: str | os.PathLike[str] | None = None) -> Paths:
    paths = Paths(root=find_project_root(root))
    paths.ensure_dirs()
    return paths


def discover_accident_files(paths: Paths) -> list[Path]:
    """Find all Unfallatlas accident CSVs available in the repository."""
    candidates = sorted(
        set(paths.root.glob("data/csv/Unfallorte*_LinRef.csv"))
        | set(paths.root.glob("data/raw/Unfallorte*_LinRef.csv"))
    )
    return [p for p in candidates if p.is_file()]