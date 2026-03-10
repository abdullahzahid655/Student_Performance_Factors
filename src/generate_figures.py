"""generate_figures.py
─────────────────────────────────────────────────────────────
Reproducible figure generator for the Student Score Prediction project.

Produces a small set of PNG images inside `figures/` used by the README
and the LaTeX report. Designed to be safe (non-destructive) and repeatable.
"""

from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import DATA_PATH, TARGET_COL, PLOT_DPI, PLOT_STYLE


OUT_DIR = Path("visualizations")
OUT_DIR.mkdir(exist_ok=True)


def set_style():
    sns.set_style(PLOT_STYLE)
    plt.rcParams["figure.dpi"] = PLOT_DPI


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input CSV not found at {p.resolve()}")
    return pd.read_csv(p)


def target_distribution(df: pd.DataFrame):
    scores = df[TARGET_COL].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(scores, bins=30, color="#4c72b0", edgecolor="white")
    axes[0].axvline(scores.mean(), color="red", linestyle="--", label=f"Mean {scores.mean():.1f}")
    axes[0].axvline(scores.median(), color="orange", linestyle="--", label=f"Median {scores.median():.1f}")
    axes[0].set_title("Exam Score — Histogram")
    axes[0].legend()

    axes[1].boxplot(scores, vert=True, patch_artist=True, boxprops=dict(facecolor="#a6cee3"))
    axes[1].set_title("Exam Score — Box Plot")
    axes[1].set_xticks([])

    fig.tight_layout()
    path = OUT_DIR / "target_distribution.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def correlation_heatmap(df: pd.DataFrame):
    num_df = df.select_dtypes(include=["number"]).dropna(axis=1, how="all")
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", annot=True, fmt=".2f", ax=ax, vmin=-1, vmax=1)
    ax.set_title("Pearson Correlation (lower triangle shown)")
    fig.tight_layout()
    path = OUT_DIR / "correlation_heatmap.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def scatter_features(df: pd.DataFrame):
    num_df = df.select_dtypes(include=["number"]).drop(columns=[TARGET_COL], errors="ignore")
    features = list(num_df.columns)
    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols)) or 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()
    for i, feat in enumerate(features):
        sub = df[[feat, TARGET_COL]].dropna()
        axes[i].scatter(sub[feat], sub[TARGET_COL], s=10, alpha=0.5, color="#2b8cbe")
        axes[i].set_title(feat)
        axes[i].set_xlabel(feat)
        axes[i].set_ylabel(TARGET_COL)
    # remove empty axes
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    fig.tight_layout()
    path = OUT_DIR / "scatter_features.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def categorical_boxplots(df: pd.DataFrame):
    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if not cat_cols:
        print("No categorical columns found — skipping categorical_boxplots")
        return
    n_cols = 2
    n_rows = int(np.ceil(len(cat_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4 * n_rows))
    axes = axes.flatten()
    for i, col in enumerate(cat_cols):
        sns.boxplot(data=df, x=col, y=TARGET_COL, ax=axes[i], palette="Set3")
        axes[i].set_title(col)
        axes[i].tick_params(axis="x", rotation=20)
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
    fig.tight_layout()
    path = OUT_DIR / "categorical_boxplots.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main():
    set_style()
    df = load_data()
    target_distribution(df)
    correlation_heatmap(df)
    scatter_features(df)
    categorical_boxplots(df)


if __name__ == "__main__":
    main()
