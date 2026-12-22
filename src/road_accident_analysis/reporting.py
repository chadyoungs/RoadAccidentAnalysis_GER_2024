"""Logging and stage-report utilities.

The pipeline never fails silently on missing optional data: each stage records
whether it ran, was skipped (with a reason), or failed. The report is written to
``outputs/reports/pipeline_report.{json,md}``.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def setup_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("road_accident_analysis")
    logger.setLevel(level.upper())
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.propagate = False
    return logger


@dataclass
class StageResult:
    stage: str
    status: str  # "ok", "skipped", "failed"
    duration_seconds: float
    message: str = ""
    outputs: list[str] = field(default_factory=list)


class PipelineReport:
    """Collects stage outcomes across a pipeline run."""

    def __init__(self, paths_root: Path):
        self.paths_root = Path(paths_root)
        self.stages: list[StageResult] = []

    def _clean_paths(self, outputs: list[str | Path] | None) -> list[str]:
        if not outputs:
            return []
        cleaned = []
        for item in outputs:
            p = Path(item)
            try:
                cleaned.append(str(p.resolve().relative_to(self.paths_root.resolve())))
            except ValueError:
                cleaned.append(str(p))
        return cleaned

    def record_ok(self, stage: str, duration: float, message: str = "", outputs: list[str | Path] | None = None) -> None:
        self.stages.append(StageResult(stage, "ok", round(duration, 2), message, self._clean_paths(outputs)))

    def record_skipped(self, stage: str, duration: float, reason: str) -> None:
        self.stages.append(StageResult(stage, "skipped", round(duration, 2), reason, []))

    def record_failed(self, stage: str, duration: float, error: str) -> None:
        self.stages.append(StageResult(stage, "failed", round(duration, 2), error, []))

    @property
    def failed(self) -> list[StageResult]:
        return [s for s in self.stages if s.status == "failed"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "stages": [asdict(s) for s in self.stages],
        }

    def write(self, reports_dir: Path) -> tuple[Path, Path]:
        reports_dir.mkdir(parents=True, exist_ok=True)
        json_path = reports_dir / "pipeline_report.json"
        json_path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

        md_path = reports_dir / "pipeline_report.md"
        lines = ["# Pipeline run report", "", "| Stage | Status | Seconds | Message |", "|---|---:|---:|---|"]
        for s in self.stages:
            msg = s.message.replace("|", "/").replace("\n", " ")
            lines.append(f"| {s.stage} | {s.status} | {s.duration_seconds:.1f} | {msg} |")
        if self.failed:
            lines += ["", "## Failures", ""] + [f"- **{s.stage}**: {s.message}" for s in self.failed]
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return json_path, md_path