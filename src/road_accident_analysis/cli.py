"""Command-line interface for the refactored analysis pipeline.

Examples
--------
    python -m road_accident_analysis all
    python -m road_accident_analysis cluster --k 8
    python -m road_accident_analysis eda
    python -m road_accident_analysis timeseries
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import Callable

from .config import (
    DEFAULT_ANOMALY_CONTAMINATION,
    DEFAULT_BAGGING_ITERATIONS,
    DEFAULT_K_MAX,
    DEFAULT_MIN_ACCIDENTS,
    DEFAULT_N_CLUSTERS,
    DEFAULT_PCA_COMPONENTS,
    DEFAULT_RANDOM_STATE,
    get_paths,
)
from .reporting import PipelineReport, setup_logging

LOGGER = logging.getLogger("road_accident_analysis.cli")

STAGE_ORDER = [
    "clean",
    "prepare",
    "eda",
    "regression",
    "cluster",
    "alternatives",
    "anomalies",
    "bagging",
    "geo",
    "timeseries",
    "forecast",
    "vru",
]


def _stage_clean(paths, logger, **kwargs) -> dict:
    from .data import clean_accidents

    _, info = clean_accidents(paths, logger)
    return {
        "outputs": [paths.clean_accidents_file],
        "message": f"{info['rows']:,} rows, {info['municipality_ags_count']:,} municipalities",
    }


def _stage_prepare(paths, logger, **kwargs) -> dict:
    from .municipality import prepare_tables

    municipalities, states = prepare_tables(paths, logger)
    return {
        "outputs": [paths.municipality_level_file, paths.state_level_file],
        "message": f"{len(municipalities):,} municipalities, {len(states)} states",
    }


def _load_state_table(paths, logger):
    from .municipality import prepare_tables

    if not paths.state_level_file.exists() or not paths.municipality_level_file.exists():
        prepare_tables(paths, logger)
    import pandas as pd

    return pd.read_csv(paths.municipality_level_file, low_memory=False), pd.read_csv(paths.state_level_file, low_memory=False)


def _stage_eda(paths, logger, **kwargs) -> dict:
    from .data import load_clean_accidents
    from .eda import run_eda

    accidents = load_clean_accidents(paths, logger)
    _, states = _load_state_table(paths, logger)
    outputs = run_eda(accidents, states, paths, logger)
    return {"outputs": list(outputs.values()), "message": f"{len(outputs)} outputs"}


def _stage_regression(paths, logger, **kwargs) -> dict:
    from .regression import run_regression

    results = run_regression(paths, logger)
    return {
        "outputs": [paths.tables_dir / "regression_results.csv", paths.figures_dir / "regression_wet_rate.png"],
        "message": f"{len(results)} model fits",
    }


def _stage_cluster(paths, logger, *, k=None, min_accidents=DEFAULT_MIN_ACCIDENTS, n_components=DEFAULT_PCA_COMPONENTS, k_max=DEFAULT_K_MAX, random_state=DEFAULT_RANDOM_STATE, **kwargs) -> dict:
    from .clustering import run_clustering

    model = run_clustering(
        paths,
        k=k,
        min_accidents=min_accidents,
        n_components=n_components,
        k_max=k_max,
        random_state=random_state,
        logger=logger,
    )
    return {
        "outputs": [
            paths.clustering_file,
            paths.figures_dir / "cluster_k_evaluation.png",
            paths.figures_dir / "cluster_profile_heatmap.png",
            paths.figures_dir / "cluster_pca_scatter.png",
            paths.figures_dir / "state_cluster_composition.png",
        ],
        "message": f"k={model.k}, {len(model.clustered):,} municipalities, {model.n_features} features",
    }


def _stage_alternatives(paths, logger, *, min_accidents=DEFAULT_MIN_ACCIDENTS, random_state=DEFAULT_RANDOM_STATE, **kwargs) -> dict:
    from .alternatives import run_alternatives

    result = run_alternatives(
        paths,
        min_accidents=min_accidents,
        random_state=random_state,
        logger=logger,
    )
    comparison = result.comparison
    density = comparison[comparison["role"] == "density"]
    density_note = ", ".join(
        f"{row.method} noise {100 * row.noise_share:.1f}%" for row in density.itertuples(index=False)
    )
    return {
        "outputs": list(result.outputs.values()),
        "message": f"{len(comparison)} methods compared" + (f" ({density_note})" if density_note else ""),
    }


def _stage_anomalies(
    paths,
    logger,
    *,
    contamination=DEFAULT_ANOMALY_CONTAMINATION,
    min_accidents=DEFAULT_MIN_ACCIDENTS,
    random_state=DEFAULT_RANDOM_STATE,
    **kwargs,
) -> dict:
    from .anomalies import run_anomalies

    result = run_anomalies(
        paths,
        contamination=contamination,
        min_accidents=min_accidents,
        random_state=random_state,
        logger=logger,
    )
    anomalies = result["anomalies"]
    return {
        "outputs": list(result["outputs"].values()),
        "message": (
            f"{int(anomalies['is_anomaly'].sum())} anomalies "
            f"({int(anomalies['is_strong_anomaly'].sum())} strong) from "
            f"{len(anomalies):,} municipalities"
        ),
    }


def _stage_bagging(
    paths,
    logger,
    *,
    iterations=DEFAULT_BAGGING_ITERATIONS,
    min_accidents=DEFAULT_MIN_ACCIDENTS,
    random_state=DEFAULT_RANDOM_STATE,
    **kwargs,
) -> dict:
    from .bagging import run_bagging

    result = run_bagging(
        paths,
        iterations=iterations,
        min_accidents=min_accidents,
        random_state=random_state,
        logger=logger,
    )
    confidence = float(result.points["bagging_confidence"].mean())
    consensus_ari = float(
        result.summary.loc[
            result.summary["method"].str.startswith("Consensus"), "mean_ari_vs_kmeans"
        ].iloc[0]
    )
    return {
        "outputs": list(result.outputs.values()),
        "message": (
            f"bagging mean confidence={confidence:.2f}, consensus sweep peak k={result.sweep_peak_k} "
            f"(ARI vs KMeans={consensus_ari:.2f})"
        ),
    }


def _stage_geo(paths, logger, **kwargs) -> dict:
    from .geo import run_geo

    outputs = run_geo(paths, logger)
    return {"outputs": list(outputs.values()), "message": f"{len(outputs)} map outputs"}


def _stage_timeseries(paths, logger, **kwargs) -> dict:
    from .timeseries import run_timeseries

    result = run_timeseries(paths, logger)
    if result.get("notes", {}).get("decomposition_status") == "skipped":
        return {
            "status": "ok",
            "outputs": list(result["outputs"].values()),
            "message": "2024 cycle analysis done; decomposition skipped (12 months only)",
        }
    return {
        "status": "ok",
        "outputs": list(result["outputs"].values()),
        "message": f"monthly series {result['notes'].get('n_months')} months",
    }


def _stage_forecast(paths, logger, **kwargs) -> dict:
    from .forecast import run_forecast

    result = run_forecast(paths, logger)
    if result["status"] == "skipped":
        return {"status": "skipped", "reason": result["reason"]}
    return {"status": "ok", "outputs": list(result["outputs"].values()), "message": "12-month SARIMA forecast"}


def _stage_vru(paths, logger, **kwargs) -> dict:
    from .data import load_clean_accidents
    from .vru import run_vru

    accidents = load_clean_accidents(paths, logger)
    _, states = _load_state_table(paths, logger)
    outputs = run_vru(accidents, states, paths, logger)
    return {"outputs": list(outputs.values()), "message": f"{len(outputs)} VRU tables"}


STAGES: dict[str, Callable[..., dict]] = {
    "clean": _stage_clean,
    "prepare": _stage_prepare,
    "eda": _stage_eda,
    "regression": _stage_regression,
    "cluster": _stage_cluster,
    "alternatives": _stage_alternatives,
    "anomalies": _stage_anomalies,
    "bagging": _stage_bagging,
    "geo": _stage_geo,
    "timeseries": _stage_timeseries,
    "forecast": _stage_forecast,
    "vru": _stage_vru,
}


def _add_cluster_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--k", type=int, default=None, help=f"Number of clusters (default: {DEFAULT_N_CLUSTERS}, documented choice)")
    parser.add_argument("--min-accidents", type=int, default=DEFAULT_MIN_ACCIDENTS, help="Minimum accidents for a municipality to enter clustering")
    parser.add_argument("--n-components", type=int, default=DEFAULT_PCA_COMPONENTS, help="Number of PCA components before k-means")
    parser.add_argument("--k-max", type=int, default=DEFAULT_K_MAX, help="Largest k evaluated")
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument(
        "--contamination",
        type=float,
        default=DEFAULT_ANOMALY_CONTAMINATION,
        help="Share of municipalities flagged by each anomaly method (default: 0.05)",
    )


def _add_bagging_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--bagging-iterations",
        type=int,
        default=DEFAULT_BAGGING_ITERATIONS,
        help=f"Bootstrap bags for bagging/consensus diagnostics (default: {DEFAULT_BAGGING_ITERATIONS})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raa",
        description="Reproducible analysis of Germany's 2024 Unfallatlas road accident data.",
    )
    parser.add_argument("--root", default=None, help="Repository root (defaults to auto-detected root)")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = parser.add_subparsers(dest="command", required=True)

    for stage in STAGE_ORDER:
        sp = sub.add_parser(stage, help=f"Run the {stage} stage")
        if stage in ("cluster", "alternatives", "anomalies"):
            _add_cluster_options(sp)
        if stage == "bagging":
            _add_bagging_options(sp)

    all_parser = sub.add_parser("all", help="Run all stages and write a pipeline report")
    _add_cluster_options(all_parser)
    _add_bagging_options(all_parser)
    all_parser.add_argument("--strict", action="store_true", help="Stop at the first failed stage")
    return parser


def _execute(report: PipelineReport, stage: str, paths, logger, strict: bool = False, **kwargs) -> bool:
    start = time.perf_counter()
    try:
        result = STAGES[stage](paths, logger, **kwargs) or {}
        duration = time.perf_counter() - start
        if result.get("status") == "skipped":
            report.record_skipped(stage, duration, result.get("reason", "skipped"))
            logger.warning("[%s] skipped: %s", stage, result.get("reason", "skipped"))
        else:
            report.record_ok(stage, duration, result.get("message", ""), result.get("outputs", []))
            logger.info("[%s] done in %.1fs %s", stage, duration, result.get("message", ""))
        return True
    except Exception as exc:  # noqa: BLE001 - reported and optionally re-raised
        duration = time.perf_counter() - start
        report.record_failed(stage, duration, f"{type(exc).__name__}: {exc}")
        logger.exception("[%s] FAILED after %.1fs", stage, duration)
        if strict:
            raise
        return False


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logger = setup_logging(args.log_level)
    paths = get_paths(args.root)
    logger.info("Project root: %s", paths.root)

    kwargs = {}
    for attr in ("k", "min_accidents", "n_components", "k_max", "random_state", "contamination", "bagging_iterations"):
        if hasattr(args, attr):
            kwargs[attr] = getattr(args, attr)
    if "bagging_iterations" in kwargs:
        kwargs["iterations"] = kwargs.pop("bagging_iterations")

    if args.command != "all":
        report = PipelineReport(paths.root)
        ok = _execute(report, args.command, paths, logger, strict=True, **kwargs)
        return 0 if ok else 1

    report = PipelineReport(paths.root)
    for stage in STAGE_ORDER:
        _execute(report, stage, paths, logger, strict=args.strict, **kwargs)
    json_path, md_path = report.write(paths.reports_dir)
    logger.info("Pipeline report written to %s and %s", json_path, md_path)
    for s in report.stages:
        logger.info("  %-12s %-8s %6.1fs  %s", s.stage, s.status, s.duration_seconds, s.message)
    return 1 if report.failed else 0