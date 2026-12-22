"""Vulnerable road user (VRU) analysis.

Completes the upstream draft ``VRU_exploring.ipynb``, which stopped at a
syntax error (``raw_data[]``) and never produced results. VRU here covers
pedestrians, cyclists and motorcyclists, as flagged by the three ``Ist*``
columns in the Unfallatlas.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import LIGHT_LABELS, ROAD_CONDITION_LABELS, SEVERITY_COLUMNS, Paths
from .plotting import save_figure

LOGGER = logging.getLogger("road_accident_analysis.vru")

VRU_COLUMNS = {
    "Pedestrian": "accident_with_pedestrian",
    "Bicycle": "accident_with_bicycle",
    "Motorcycle": "accident_with_motorcycle",
}
SEVERITY_ORDER = ["Fatal", "Severe", "Minor"]


def _severity_rates(accidents: pd.DataFrame, flag_col: str) -> pd.Series:
    rates = (
        accidents.groupby("severity_label").size().reindex(SEVERITY_ORDER).fillna(0).astype(int)
        / max(accidents[flag_col].sum(), 1)
    )
    return rates


def build_vru_tables(accidents: pd.DataFrame, state_table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    total = len(accidents)
    tables: dict[str, pd.DataFrame] = {}

    # 1. Severity profile with vs without each VRU group
    rows = []
    for label, col in VRU_COLUMNS.items():
        involved = accidents[accidents[col] == 1]
        not_involved = accidents[accidents[col] == 0]
        involved_rates = _severity_rates(involved, col)
        other_rates = (not_involved["severity_label"].value_counts(normalize=True).reindex(SEVERITY_ORDER).fillna(0))
        rows.append(
            {
                "vru_group": label,
                "accidents_involved": int(len(involved)),
                "share_of_all_accidents": len(involved) / total,
                "fatal_rate_involved": float(involved_rates["Fatal"]),
                "severe_rate_involved": float(involved_rates["Severe"]),
                "minor_rate_involved": float(involved_rates["Minor"]),
                "fatal_rate_not_involved": float(other_rates["Fatal"]),
                "severe_rate_not_involved": float(other_rates["Severe"]),
                "fatality_risk_ratio": float(involved_rates["Fatal"] / other_rates["Fatal"])
                if other_rates["Fatal"] > 0
                else np.nan,
            }
        )
    tables["severity"] = pd.DataFrame(rows)

    # 2. Involvement by light condition
    light_rows = []
    for code, name in LIGHT_LABELS.items():
        sub = accidents[accidents["light_conditions"] == code]
        row = {"light_condition": name, "accidents": int(len(sub))}
        for label, col in VRU_COLUMNS.items():
            row[f"{label.lower()}_share"] = float(sub[col].mean()) if len(sub) else np.nan
        light_rows.append(row)
    tables["by_light"] = pd.DataFrame(light_rows)

    # 3. Involvement by road surface condition
    road_rows = []
    for code, name in ROAD_CONDITION_LABELS.items():
        sub = accidents[accidents["road_surface_conditions"] == code]
        row = {"road_condition": name, "accidents": int(len(sub))}
        for label, col in VRU_COLUMNS.items():
            row[f"{label.lower()}_share"] = float(sub[col].mean()) if len(sub) else np.nan
        road_rows.append(row)
    tables["by_road"] = pd.DataFrame(road_rows)

    # 4. State-level VRU involvement counts and rates per 100k residents
    state_rows = []
    for code, group in accidents.groupby("state"):
        state_name = group["state_name"].iloc[0]
        population = state_table.loc[state_table["state"] == code, "population"]
        pop = float(population.iloc[0]) if len(population) else np.nan
        row = {"state": int(code), "state_name": state_name, "population": pop}
        for label, col in VRU_COLUMNS.items():
            count = int(group[col].sum())
            row[f"{label.lower()}_accidents"] = count
            row[f"{label.lower()}_per_100k"] = count / pop * 100_000 if pop and pop > 0 else np.nan
        state_rows.append(row)
    tables["by_state"] = pd.DataFrame(state_rows).sort_values("state")
    return tables


def _plot_severity_mix(tables: dict[str, pd.DataFrame], out: Path) -> None:
    severity = tables["severity"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    mix = severity.set_index("vru_group")[["fatal_rate_involved", "severe_rate_involved", "minor_rate_involved"]]
    mix.columns = SEVERITY_ORDER
    mix.plot(kind="barh", stacked=True, ax=axes[0], color=["#b2182b", "#ef8a62", "#67a9cf"])
    axes[0].set_title("Severity mix of accidents involving each VRU group")
    axes[0].set_xlabel("Share of accidents")
    axes[0].set_ylabel("")
    axes[0].legend(title="Severity", loc="lower right", fontsize=8)

    sns.barplot(data=severity, x="vru_group", y="fatal_rate_involved", color="#b2182b", ax=axes[1], label="Involved")
    axes[1].plot(
        range(len(severity)),
        severity["fatal_rate_not_involved"],
        "ko",
        label="Not involved",
    )
    axes[1].set_title("Fatality share: involved vs. not involved")
    axes[1].set_ylabel("Share of fatal accidents")
    axes[1].set_xlabel("")
    axes[1].legend()
    save_figure(fig, out)


def _plot_share_by_condition(table: pd.DataFrame, condition_col: str, title: str, out: Path) -> None:
    value_cols = [c for c in table.columns if c.endswith("_share")]
    melted = table.melt(id_vars=[condition_col, "accidents"], value_vars=value_cols, var_name="vru", value_name="share")
    melted["vru"] = melted["vru"].str.replace("_share", "", regex=False).str.capitalize()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=melted, x=condition_col, y="share", hue="vru", ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=7, padding=2, labels=[f"{v * 100:.1f}%" for v in container.datavalues])
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Share of accidents involving VRU group")
    ax.legend(title="VRU group", fontsize=8)
    save_figure(fig, out)


def run_vru(
    accidents: pd.DataFrame,
    state_table: pd.DataFrame,
    paths: Paths,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    """Run VRU analysis, saving tables and figures."""
    log = logger or LOGGER
    tables = build_vru_tables(accidents, state_table)
    outputs: dict[str, Path] = {}
    for name, frame in tables.items():
        path = paths.tables_dir / f"vru_{name}.csv"
        frame.to_csv(path, index=False)
        outputs[f"vru_{name}"] = path

    _plot_severity_mix(tables, paths.figures_dir / "vru_severity_mix.png")
    _plot_share_by_condition(
        tables["by_light"], "light_condition", "VRU involvement share by light condition", paths.figures_dir / "vru_involvement_by_light.png"
    )
    _plot_share_by_condition(
        tables["by_road"], "road_condition", "VRU involvement share by road surface condition", paths.figures_dir / "vru_involvement_by_road.png"
    )

    state_plot = tables["by_state"].melt(
        id_vars=["state_name"],
        value_vars=["pedestrian_per_100k", "bicycle_per_100k", "motorcycle_per_100k"],
        var_name="vru",
        value_name="per_100k",
    )
    state_plot["vru"] = state_plot["vru"].str.replace("_per_100k", "", regex=False).str.capitalize()
    fig, ax = plt.subplots(figsize=(11, 6.5))
    sns.barplot(data=state_plot, y="state_name", x="per_100k", hue="vru", ax=ax)
    ax.set_title("VRU-involved accidents per 100,000 residents by state, 2024")
    ax.set_xlabel("Accidents per 100,000 residents")
    ax.set_ylabel("")
    ax.legend(title="VRU group", fontsize=8)
    save_figure(fig, paths.figures_dir / "vru_by_state.png")

    log.info("VRU analysis written: %s", tables["severity"].round(4).to_dict(orient="records"))
    return outputs