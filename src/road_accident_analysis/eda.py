"""Exploratory data analysis: national, state-level and categorical visuals."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

from .config import (
    BEHAVIOUR_COLUMNS,
    BEHAVIOUR_LABELS,
    COLLISION_COLUMNS,
    COLLISION_LABELS,
    LIGHT_COLUMNS,
    LIGHT_LABELS,
    ROAD_COLUMNS,
    ROAD_CONDITION_LABELS,
    SEVERITY_COLUMNS,
    SEVERITY_LABELS,
    Paths,
)
from .plotting import save_figure

LOGGER = logging.getLogger("road_accident_analysis.eda")

SEVERITY_ORDER = ["Fatal", "Severe", "Minor"]
SEVERITY_COLORS = {"Fatal": "#b2182b", "Severe": "#ef8a62", "Minor": "#67a9cf"}


def _state_correlation_columns(state: pd.DataFrame) -> list[str]:
    candidates = [
        "fatal_rate",
        "severe_rate",
        "darkness_rate",
        "twilight_rate",
        "daylight_rate",
        "dry_rate",
        "wet_rate",
        "winter_slippery_rate",
        "veh_car_rate",
        "veh_bicycle_rate",
        "veh_pedestrian_rate",
        "veh_motorcycle_rate",
        "veh_heavy_goods_rate",
        "veh_other_rate",
        "beh_driving_error_rate",
        "beh_turn_cross_rate",
        "beh_same_direction_rate",
        "accidents_per_100k",
    ]
    return [c for c in candidates if c in state.columns]


def _national_summary(accidents: pd.DataFrame) -> dict[str, pd.DataFrame]:
    total = len(accidents)
    tables: dict[str, pd.DataFrame] = {}

    severity = accidents["severity_label"].value_counts().reindex(SEVERITY_ORDER).fillna(0).astype(int)
    tables["severity"] = pd.DataFrame({"category": severity.index, "count": severity.values})
    tables["severity"]["share"] = tables["severity"]["count"] / total

    for name, column, labels in [
        ("light_condition", "light_conditions", LIGHT_LABELS),
        ("road_condition", "road_surface_conditions", ROAD_CONDITION_LABELS),
        ("accident_behaviour", "accident_behavior_type", BEHAVIOUR_LABELS),
        ("collision_type", "collision_type", COLLISION_LABELS),
    ]:
        grouped = accidents[column].value_counts().sort_index()
        frame = pd.DataFrame({"code": grouped.index, "count": grouped.values})
        frame["category"] = frame["code"].map(labels)
        frame["share"] = frame["count"] / total
        tables[name] = frame[["code", "category", "count", "share"]]

    vehicles = []
    for name, col in [
        ("Car", "accident_with_passenger_car"),
        ("Bicycle", "accident_with_bicycle"),
        ("Pedestrian", "accident_with_pedestrian"),
        ("Motorcycle", "accident_with_motorcycle"),
        ("Heavy goods vehicle", "involving_heavy_goods_vehicle"),
        ("Other vehicle", "other_vehicle_involved"),
    ]:
        count = int(accidents[col].sum())
        vehicles.append({"vehicle": name, "accidents_with_involvement": count, "share": count / total})
    tables["vehicle_involvement"] = pd.DataFrame(vehicles).sort_values("share", ascending=False)
    return tables


def _plot_national_distributions(accidents: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    configs = [
        (axes[0, 0], "light_condition_label", "Light conditions", ["Daylight", "Twilight", "Darkness"]),
        (axes[0, 1], "road_condition_label", "Road surface conditions", ["Dry", "Wet/damp/slippery", "Slippery (winter)"]),
        (axes[1, 0], "severity_label", "Accident severity", SEVERITY_ORDER),
        (axes[1, 1], "accident_behavior_label", "Accident behaviour", list(BEHAVIOUR_LABELS.values())),
    ]
    for ax, col, title, order in configs:
        counts = accidents[col].value_counts().reindex([x for x in order if x in accidents[col].unique()])
        shares = counts / counts.sum()
        sns.barplot(x=shares.values, y=shares.index, ax=ax, color="#4b77a5")
        for i, value in enumerate(shares.values):
            ax.text(value + 0.005, i, f"{value:.1%}", va="center", fontsize=9)
        ax.set_xlim(0, max(shares.max() * 1.25, 0.1))
        ax.set_title(title)
        ax.set_xlabel("Share of accidents")
        ax.set_ylabel("")
    fig.suptitle("National accident distributions, Germany 2024 (n = %s)" % f"{len(accidents):,}", y=1.01)
    save_figure(fig, out)


def _plot_severity_by_condition(
    accidents: pd.DataFrame, condition_col: str, condition_order: list[str], title: str, out: Path
) -> pd.DataFrame:
    crosstab = pd.crosstab(accidents[condition_col], accidents["severity_label"], normalize="index")
    crosstab = crosstab.reindex(index=condition_order, columns=SEVERITY_ORDER).fillna(0.0)
    counts = accidents.groupby(condition_col).size().reindex(condition_order).fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bottom = np.zeros(len(crosstab))
    for severity in SEVERITY_ORDER:
        values = crosstab[severity].to_numpy()
        ax.bar(crosstab.index, values, bottom=bottom, label=severity, color=SEVERITY_COLORS[severity])
        for i, (v, b) in enumerate(zip(values, bottom)):
            if v >= 0.03:
                ax.text(i, b + v / 2, f"{v:.1%}", ha="center", va="center", fontsize=9, color="white")
        bottom += values
    ax.set_ylabel("Share of accidents in condition")
    ax.set_title(title)
    ax.legend(title="Severity", loc="upper right")
    for i, cond in enumerate(crosstab.index):
        ax.text(i, 1.02, f"n={counts.iloc[i]:,}", ha="center", fontsize=8, color="#333333")
    ax.set_ylim(0, 1.08)
    save_figure(fig, out)
    result = crosstab.copy()
    result["accident_count"] = counts
    return result


def _plot_top_states(state: pd.DataFrame, out_png: Path, out_html: Path) -> pd.DataFrame:
    ranking = (
        state[["state", "state_name", "accident_count", "population", "accidents_per_100k"]]
        .sort_values("accidents_per_100k", ascending=False)
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=ranking, x="accidents_per_100k", y="state_name", color="#4b77a5", ax=ax)
    for i, value in enumerate(ranking["accidents_per_100k"]):
        ax.text(value + 4, i, f"{value:.0f}", va="center", fontsize=8)
    ax.set_title("Injury accidents per 100,000 residents by federal state, 2024")
    ax.set_xlabel("Accidents per 100,000 residents")
    ax.set_ylabel("")
    ax.set_xlim(0, ranking["accidents_per_100k"].max() * 1.15)
    save_figure(fig, out_png)

    fig_html = px.bar(
        ranking,
        x="accidents_per_100k",
        y="state_name",
        orientation="h",
        title="Accident rate per 100,000 residents by federal state (2024)",
        color="accidents_per_100k",
        color_continuous_scale="Blues",
        hover_data=["accident_count", "population"],
    )
    fig_html.update_yaxes(autorange="reversed")
    fig_html.write_html(out_html, include_plotlyjs="cdn")
    return ranking


def _plot_correlations(state: pd.DataFrame, tables_dir: Path, figures_dir: Path) -> pd.DataFrame:
    columns = _state_correlation_columns(state)
    corr = state[columns].corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7}, ax=ax)
    ax.set_title("Correlation matrix of state-level accident-environment shares (16 states)")
    save_figure(fig, figures_dir / "correlation_heatmap.png")

    target = "accidents_per_100k"
    summary = (
        corr[target]
        .drop(target)
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .rename("pearson_r")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    summary["abs_r"] = summary["pearson_r"].abs()
    summary["direction"] = np.where(summary["pearson_r"] >= 0, "positive", "negative")
    summary.to_csv(tables_dir / "state_correlations_with_accident_rate.csv", index=False)

    # Scatter + regression line for the strongest correlations.
    for rank, row in summary.head(5).iterrows():
        feature = row["feature"]
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.regplot(
            data=state,
            x=feature,
            y=target,
            scatter_kws={"s": 70, "alpha": 0.8},
            line_kws={"color": "#d62728"},
            ci=None,
            ax=ax,
        )
        for _, srow in state.iterrows():
            ax.annotate(
                srow["state_name"],
                (srow[feature] + (state[feature].max() - state[feature].min()) * 0.01, srow[target]),
                fontsize=7,
                alpha=0.75,
            )
        ax.set_title(f"State accident rate vs {feature.replace('_', ' ')} (r = {row['pearson_r']:.2f})")
        ax.set_xlabel(feature)
        ax.set_ylabel("Accidents per 100,000 residents")
        save_figure(fig, figures_dir / f"state_scatter_{feature.removeprefix('veh_')}.png")
    return summary


def _plot_pairplot(state: pd.DataFrame, out: Path) -> None:
    cols = ["population", "accident_count", "accidents_per_100k"]
    g = sns.pairplot(state[cols], height=2.8, diag_kind="kde", plot_kws={"s": 45, "alpha": 0.8})
    g.fig.suptitle("State-level exposure vs accident volume vs per-capita rate", y=1.02)
    g.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(g.fig)


def _plot_condition_boxplot(state: pd.DataFrame, counts: list[str], names: list[str], title: str, out: Path) -> None:
    melted = pd.DataFrame(
        {
            name: state[count].to_numpy() / state["population"].to_numpy() * 100_000
            for count, name in zip(counts, names)
        }
    ).melt(var_name="condition", value_name="accidents_per_100k")
    order = sorted(melted["condition"].unique())
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.boxplot(data=melted, x="condition", y="accidents_per_100k", order=order, ax=ax, color="#9bb7d4")
    sns.stripplot(data=melted, x="condition", y="accidents_per_100k", order=order, ax=ax, color="#333333", size=4, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("Accidents per 100,000 residents (state level)")
    save_figure(fig, out)


def _plot_share_by_state(state: pd.DataFrame, count_cols: list[str], labels: dict[str, str], title: str, out: Path) -> None:
    shares = state.set_index("state_name")[[c for c in count_cols if c in state.columns]].copy()
    shares = shares.div(shares.sum(axis=1), axis=0)
    shares = shares.rename(columns=labels)
    shares = shares.loc[shares.sum(axis=1).sort_values().index]
    ax = shares.plot(kind="barh", stacked=True, figsize=(11, 8), colormap="tab20", width=0.8)
    ax.set_xlabel("Share of accidents in state")
    ax.set_ylabel("")
    ax.set_title(title)
    ax.legend(title="", loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    save_figure(ax.figure, out)


def _plot_collision_top3(state: pd.DataFrame, out: Path, out_table: Path) -> pd.DataFrame:
    collision_cols = [c for c in COLLISION_COLUMNS if c in state.columns]
    label_by_col = {col: COLLISION_LABELS[code] for col, code in COLLISION_COLUMNS.items()}
    shares = state.set_index("state_name")[collision_cols]
    shares = shares.div(shares.sum(axis=1), axis=0)

    records = []
    for state_name, row in shares.iterrows():
        for col in row.sort_values(ascending=False).head(3).index:
            records.append(
                {
                    "state_name": state_name,
                    "collision_type": label_by_col.get(col, col),
                    "share_in_state": float(row[col]),
                }
            )
    top3 = pd.DataFrame(records)
    top3.to_csv(out_table, index=False)

    pivot = top3.pivot_table(index="state_name", columns="collision_type", values="share_in_state", fill_value=0.0)
    pivot["_total"] = pivot.sum(axis=1)
    pivot = pivot.sort_values("_total").drop(columns="_total")
    fig, ax = plt.subplots(figsize=(11, 7))
    bottom = np.zeros(len(pivot))
    for col in pivot.columns:
        ax.barh(pivot.index, width=pivot[col].to_numpy(), left=bottom, label=col, height=0.75)
        bottom += pivot[col].to_numpy()
    ax.set_xlabel("Combined share of top 3 collision types")
    ax.set_title("Top 3 collision types in each federal state (2024)")
    ax.legend(title="Collision type", loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7)
    save_figure(fig, out)
    return top3


def run_eda(
    accidents: pd.DataFrame,
    state_table: pd.DataFrame,
    paths: Paths,
    logger: logging.Logger | None = None,
) -> dict[str, Path]:
    """Run the exploratory analysis stage and write figures/tables."""
    log = logger or LOGGER
    outputs: dict[str, Path] = {}

    # 1. National descriptive tables + distribution chart
    tables = _national_summary(accidents)
    for name, frame in tables.items():
        path = paths.tables_dir / f"national_{name}.csv"
        frame.to_csv(path, index=False)
        outputs[f"national_{name}"] = path
    _plot_national_distributions(accidents, paths.figures_dir / "national_distributions.png")
    outputs["national_distributions"] = paths.figures_dir / "national_distributions.png"

    # 2. Severity by light and road condition
    severity_light = _plot_severity_by_condition(
        accidents,
        "light_condition_label",
        ["Daylight", "Twilight", "Darkness"],
        "Severity mix by light condition",
        paths.figures_dir / "severity_by_light_condition.png",
    )
    severity_light.to_csv(paths.tables_dir / "severity_by_light_condition.csv")
    severity_road = _plot_severity_by_condition(
        accidents,
        "road_condition_label",
        ["Dry", "Wet/damp/slippery", "Slippery (winter)"],
        "Severity mix by road surface condition",
        paths.figures_dir / "severity_by_road_condition.png",
    )
    severity_road.to_csv(paths.tables_dir / "severity_by_road_condition.csv")

    # 3. State rankings
    ranking = _plot_top_states(
        state_table,
        paths.figures_dir / "top_accident_states.png",
        paths.figures_dir / "top_accident_states.html",
    )
    ranking.to_csv(paths.tables_dir / "state_accident_ranking.csv", index=False)
    outputs["top_accident_states"] = paths.figures_dir / "top_accident_states.png"

    # 4. Correlations + scatter plots
    corr_summary = _plot_correlations(state_table, paths.tables_dir, paths.figures_dir)
    log.info("Strongest state-level correlation with accident rate: %s", corr_summary.iloc[0].to_dict())

    # 5. Pairplot
    _plot_pairplot(state_table, paths.figures_dir / "pairplot.png")

    # 6. Boxplots of per-condition state rates
    _plot_condition_boxplot(
        state_table,
        ["dry", "wet", "winter_slippery"],
        ["Dry", "Wet/damp/slippery", "Slippery (winter)"],
        "State accident rates by road surface condition",
        paths.figures_dir / "road_condition_accident_rate_boxplot.png",
    )
    _plot_condition_boxplot(
        state_table,
        ["daylight", "twilight", "darkness"],
        ["Daylight", "Twilight", "Darkness"],
        "State accident rates by light condition",
        paths.figures_dir / "light_condition_accident_rate_boxplot.png",
    )

    # 7. Composition of behaviours and collision types by state
    behaviour_labels = {name: BEHAVIOUR_LABELS[code] for name, code in BEHAVIOUR_COLUMNS.items()}
    _plot_share_by_state(
        state_table,
        list(BEHAVIOUR_COLUMNS),
        behaviour_labels,
        "Accident behaviour mix by federal state (2024)",
        paths.figures_dir / "accident_behaviours_by_state.png",
    )
    _plot_collision_top3(
        state_table,
        paths.figures_dir / "top_collision_types_by_state.png",
        paths.tables_dir / "state_top3_collision_types.csv",
    )

    log.info("EDA completed: figures in %s, tables in %s", paths.figures_dir, paths.tables_dir)
    return outputs