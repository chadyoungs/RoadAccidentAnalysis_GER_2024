"""Tests for loading, labels, and aggregation logic."""

from __future__ import annotations

import pandas as pd
import pytest

from road_accident_analysis.config import Paths
from road_accident_analysis.data import build_ags, load_accidents, validate_accidents
from road_accident_analysis.municipality import build_municipality_table, build_state_table


def test_build_ags_zero_pads_components():
    df = pd.DataFrame(
        {"state": [1, 5], "administrative_region": [0, 0], "administrative_district": [59, 11], "municipality": [44, 0]}
    )
    assert build_ags(df).tolist() == ["01059044", "05011000"]


def test_severity_labels_follow_destatis_documentation(accidents):
    mapping = dict(zip(accidents["accident_category"], accidents["severity_label"]))
    assert mapping[1] == "Fatal"
    assert mapping[2] == "Severe"
    assert mapping[3] == "Minor"


def test_load_accidents_parses_german_format(tmp_path):
    csv = tmp_path / "Unfallorte2024_LinRef.csv"
    csv.write_text(
        "OID_;UIDENTSTLAE;ULAND;UREGBEZ;UKREIS;UGEMEINDE;UJAHR;UMONAT;USTUNDE;UWOCHENTAG;"
        "UKATEGORIE;UART;UTYP1;ULICHTVERH;IstStrassenzustand;IstRad;IstPKW;IstFuss;IstKrad;"
        "IstGkfz;IstSonstige;LINREFX;LINREFY;XGCSWGS84;YGCSWGS84;PLST\n"
        "1;0001;01;0;01;000;2024;3;8;2;3;2;6;0;1;0;1;0;0;0;0;525162,37;6045497,20;9,389;54,556;1\n",
        encoding="utf-8-sig",
    )
    df = load_accidents(csv)
    assert len(df) == 1
    assert df.loc[0, "state"] == 1
    assert df.loc[0, "AGS"] == "01001000"
    assert df.loc[0, "utm_x"] == pytest.approx(525162.37)
    assert df.loc[0, "severity_label"] == "Minor"
    assert df.loc[0, "road_condition_label"] == "Wet/damp/slippery"
    assert validate_accidents(df)["failed_checks"] == []


def test_validate_rejects_invalid_codes(accidents):
    broken = accidents.copy()
    broken.loc[0, "accident_category"] = 99
    with pytest.raises(ValueError, match="validation"):
        validate_accidents(broken)


def test_municipality_table_counts_and_rates(accidents, municipalities):
    table = build_municipality_table(accidents, municipalities, min_accidents=3)
    assert len(table) == 2
    row = table.set_index("state").loc[1]
    assert row["accident_count"] == 3
    assert row["fatal"] == 1 and row["severe"] == 1 and row["minor"] == 1
    assert row["fatal_rate"] == pytest.approx(1 / 3)
    assert row["fatal_rate"] + row["severe_rate"] + row["minor_rate"] == pytest.approx(1.0)
    assert row["accidents_per_100k"] == pytest.approx(3 / 100_000 * 100_000)
    assert row["accidents_per_km2"] == pytest.approx(3 / 50)
    assert row["wet"] == 2 and row["dry"] == 1
    assert bool(row["meets_cluster_threshold"]) is True
    # Second municipality only has 3 accidents too; with threshold 4 none qualify.
    none = build_municipality_table(accidents, municipalities, min_accidents=4)
    assert not none["meets_cluster_threshold"].any()


def test_municipality_table_handles_missing_population(accidents, municipalities):
    references = municipalities.copy()
    references.loc[0, "municipality_population"] = float("nan")
    table = build_municipality_table(accidents, references)
    row = table.set_index("state").loc[1]
    assert pd.isna(row["accidents_per_100k"])
    assert bool(row["has_population"]) is False
    assert row["accident_count"] == 3


def test_state_table_totals(accidents, municipalities):
    states = build_state_table(accidents, municipalities).set_index("state")
    assert states.loc[1, "accident_count"] == 3
    assert states.loc[5, "accident_count"] == 3
    assert states["accident_count"].sum() == len(accidents)
    assert states.loc[1, "population"] == pytest.approx(100_000)
    assert states.loc[1, "fatal_rate"] == pytest.approx(1 / 3)
    assert states.loc[5, "beh_turn_cross_rate"] == pytest.approx(2 / 3)
    assert states["beh_driving_error_rate"].sum() > 0
    assert states.loc[1, "state_name"] == "Schleswig-Holstein"