"""
eda.py
─────────────────────────────────────────────────────────────
Exploratory Data Analysis (EDA) module.

All functions accept a raw DataFrame and produce console
output or matplotlib figures.  Nothing here mutates the data.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import norm
from config import TARGET_COL, PLOT_DPI


# ── 3.1 High-Level Overview ───────────────────────────────────────────────────

def print_overview(df: pd.DataFrame) -> None:
    """Print dataset shape, memory usage, and dtype distribution."""
    print("=" * 60)
    print("  DATASET OVERVIEW")
    print("=" * 60)
    print(f"\n  Shape         : {df.shape}")
    print(f"  Memory Usage  : {df.memory_usage(deep=True).sum() / 1024:.1f} KB")
    print(f"  Dtypes        : {df.dtypes.value_counts().to_dict()}")
    print("\n" + "=" * 60)
    print("  FIRST 5 ROWS (Head)")
    print("=" * 60)
    print(df.head().to_string())


# ── 3.2 Data Types & Missing Value Audit ─────────────────────────────────────

def print_dtype_audit(df: pd.DataFrame) -> None:
    """Tabulate dtype, null count, null %, unique count, and sample values."""
    print("\n  DTYPE + NULL AUDIT")
    print("-" * 50)
    audit = pd.DataFrame({
        "dtype":       df.dtypes,
        "null_count":  df.isnull().sum(),
        "null_pct":    (df.isnull().sum() / len(df) * 100).round(2),
        "unique_vals": df.nunique(),
        "sample_vals": [df[c].dropna().unique()[:3].tolist() for c in df.columns],
    })
    print(audit.to_string())


# ── 3.3 Descriptive Statistics ────────────────────────────────────────────────

def print_descriptive_stats(df: pd.DataFrame) -> None:
    """Print .describe() for all numeric columns."""
    print("\n  DESCRIPTIVE STATISTICS (Numerical)")
    print("-" * 60)
    print(df.describe().round(2).to_string())


# ── 3.4 Target Variable Distribution ─────────────────────────────────────────

def plot_target_distribution(df: pd.DataFrame) -> None:
    """
    Histogram + box plot for the target variable.

    Prints skewness and kurtosis with an accurate interpretation note:
    OLS normality assumptions apply to residuals, not the raw target.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"🎯 Target Variable: {TARGET_COL} Distribution",
        fontsize=14, fontweight="bold",
    )

    scores = df[TARGET_COL]

    # Histogram + mean / median lines
    axes[0].hist(scores, bins=30, color="steelblue", edgecolor="white", alpha=0.85)
    axes[0].axvline(
        scores.mean(), color="red", linestyle="--", lw=2,
        label=f"Mean: {scores.mean():.1f}",
    )
    axes[0].axvline(
        scores.median(), color="orange", linestyle="--", lw=2,
        label=f"Median: {scores.median():.1f}",
    )
    axes[0].set_xlabel("Exam Score")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Histogram + Central Tendency")
    axes[0].legend()

    # Box plot — IQR outlier detection
    axes[1].boxplot(
        scores.dropna(), vert=True, patch_artist=True,
        boxprops=dict(facecolor="lightsteelblue", color="steelblue"),
        medianprops=dict(color="red", linewidth=2),
    )
    axes[1].set_title("Box Plot — Outlier Detection (IQR Method)")
    axes[1].set_ylabel("Exam Score")
    axes[1].set_xticks([])

    plt.tight_layout()
    plt.show()

    skewness = scores.skew()
    kurtosis = scores.kurt()

    skew_label = (
        "(right-skewed)" if skewness > 0.5
        else "(left-skewed)" if skewness < -0.5
        else "(approx normal)"
    )
    tail_label = "(heavy tails)" if kurtosis > 1 else "(normal tails)"

    print(f"\n  Skewness : {skewness:.3f}  {skew_label}")
    print(f"  Kurtosis : {kurtosis:.3f}  {tail_label}")
    print(
        "\n  → NOTE: OLS normality assumptions apply to residuals, not the raw target."
        "\n  → If skewness > 1, consider log-transforming the target and re-checking residuals."
    )


# ── 3.5 Correlation Heatmap ───────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """
    Lower-triangle Pearson correlation heatmap and ranked feature-target
    correlation table.
    """
    num_df      = df.select_dtypes(include="number")
    corr_matrix = num_df.corr()

    fig, ax = plt.subplots(figsize=(12, 9))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True, fmt=".2f",
        cmap="coolwarm",
        center=0, vmin=-1, vmax=1,
        linewidths=0.5, linecolor="white",
        square=True, ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Pearson Correlation Heatmap (Lower Triangle)", fontsize=14, pad=15)
    plt.tight_layout()
    plt.show()

    target_corr = (
        corr_matrix[TARGET_COL]
        .drop(TARGET_COL)
        .sort_values(key=abs, ascending=False)
    )
    print(f"\n  Feature Correlation with {TARGET_COL} (|r| ranked):")
    print("-" * 40)
    for feat, corr in target_corr.items():
        bar  = "█" * int(abs(corr) * 20)
        sign = "+" if corr >= 0 else "-"
        print(f"  {feat:<22} {sign}{abs(corr):.3f}  {bar}")


# ── 3.6 Scatter Plots — Feature vs Target ────────────────────────────────────

def plot_scatter_features(df: pd.DataFrame) -> None:
    """Scatter plot + OLS trend line for each numerical feature vs target."""
    num_df       = df.select_dtypes(include="number")
    num_features = [c for c in num_df.columns if c != TARGET_COL]
    n_cols       = 3
    n_rows       = int(np.ceil(len(num_features) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4.5 * n_rows))
    fig.suptitle(
        f"Feature vs {TARGET_COL} — Scatter + OLS Trend Line",
        fontsize=14, fontweight="bold", y=1.01,
    )
    axes = axes.flatten()

    for i, feat in enumerate(num_features):
        subset = df[[feat, TARGET_COL]].dropna()
        axes[i].scatter(subset[feat], subset[TARGET_COL], alpha=0.25, s=8, color="steelblue")
        z      = np.polyfit(subset[feat], subset[TARGET_COL], 1)
        p      = np.poly1d(z)
        x_line = np.linspace(subset[feat].min(), subset[feat].max(), 200)
        r      = subset[feat].corr(subset[TARGET_COL])
        axes[i].plot(x_line, p(x_line), color="red", lw=2, label=f"r = {r:.2f}")
        axes[i].set_xlabel(feat, fontsize=10)
        axes[i].set_ylabel(TARGET_COL, fontsize=10)
        axes[i].legend(fontsize=9)
        axes[i].set_title(feat)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()


# ── 3.7 Categorical Feature Analysis ─────────────────────────────────────────

def plot_categorical_features(df: pd.DataFrame) -> None:
    """Box plot of target distribution per category level for every categorical feature."""
    cat_features = df.select_dtypes("object").columns.tolist()
    n_cols       = 2
    n_rows       = int(np.ceil(len(cat_features) / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    fig.suptitle(
        f"Categorical Features vs {TARGET_COL} Distribution",
        fontsize=14, fontweight="bold",
    )
    axes   = axes.flatten()
    palette = sns.color_palette("Set2")

    for i, feat in enumerate(cat_features):
        order = (
            df.groupby(feat)[TARGET_COL]
            .median()
            .sort_values(ascending=False)
            .index.tolist()
        )
        sns.boxplot(
            data=df, x=feat, y=TARGET_COL,
            ax=axes[i], order=order, palette=palette,
        )
        axes[i].set_title(feat)
        axes[i].set_xlabel("")
        axes[i].tick_params(axis="x", rotation=15)

    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.show()


# ── Public runner ─────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame) -> None:
    """Execute the full EDA pipeline in sequence."""
    print_overview(df)
    print_dtype_audit(df)
    print_descriptive_stats(df)
    plot_target_distribution(df)
    plot_correlation_heatmap(df)
    plot_scatter_features(df)
    plot_categorical_features(df)
