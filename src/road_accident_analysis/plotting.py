"""Shared matplotlib/seaborn configuration and figure helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering

import matplotlib.pyplot as plt
import seaborn as sns

PALETTE = ["#4b77a5", "#c9a14a", "#6baa75", "#7d5a83", "#b05a5a", "#5aa6b0", "#8a6d3b", "#9e9e9e"]


def apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette=PALETTE)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "axes.titleweight": "bold",
            "figure.autolayout": False,
        }
    )


def save_figure(fig: plt.Figure, path: str | Path, *, dpi: int = 200) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path