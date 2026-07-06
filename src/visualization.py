"""
visualization.py
------------------
Shared plotting style/config so every figure in the project looks
consistent and "publication quality" without repeating boilerplate.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

from src import config

SENTIMENT_PALETTE = {
    "Extreme Fear": "#7B241C",
    "Fear": "#E74C3C",
    "Neutral": "#95A5A6",
    "Greed": "#58D68D",
    "Extreme Greed": "#1E8449",
}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.75)
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "axes.titleweight": "bold",
        "axes.titlesize": 15,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
    })


def savefig(fig, name: str) -> None:
    path = config.FIGURES_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {path}")
