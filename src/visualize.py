"""
visualize.py
─────────────────────────────────────────────────────────────
Post-training visualisation module.

Provides:
  - plot_diagnostic_dashboard()  — 6-panel residual analysis (Step 8)
  - plot_feature_experiments()   — R² vs RMSE bar chart (Step 10)
  - plot_model_comparison()      — Final R² ranking chart (Step 11)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import norm
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


# ── Step 8: Diagnostic Dashboard ─────────────────────────────────────────────

def plot_diagnostic_dashboard(
    y_test:       pd.Series,
    y_test_pred:  np.ndarray,
    y_train:      pd.Series,
    y_train_pred: np.ndarray,
    X_train_scaled: np.ndarray,
    X_test_scaled:  np.ndarray,
    coef_df:     pd.DataFrame,
    metrics_test: dict,
) -> None:
    """
    Six-panel diagnostic dashboard:
      1. Actual vs Predicted
      2. Residuals vs Predicted  (homoscedasticity check)
      3. Residual Distribution   (normality check)
      4. Learning Curve          (bias-variance trade-off)
      5. Top 10 Feature Coefficients
      6. Q-Q Plot of residuals
    """
    residuals = y_test - y_test_pred

    fig = plt.figure(figsize=(18, 12))
    fig.suptitle(
        "Linear Regression — Diagnostic Dashboard",
        fontsize=16, fontweight="bold", y=1.01,
    )
    gs = gridspec.GridSpec(2, 3, hspace=0.4, wspace=0.35)

    # 1 ── Actual vs Predicted ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(y_test, y_test_pred, alpha=0.4, s=15, color="steelblue", label="Test Predictions")
    lims = [
        min(y_test.min(), y_test_pred.min()),
        max(y_test.max(), y_test_pred.max()),
    ]
    ax1.plot(lims, lims, "r--", lw=2, label="Perfect Prediction (y=x)")
    ax1.set_xlabel("Actual Exam Score")
    ax1.set_ylabel("Predicted Exam Score")
    ax1.set_title(f"Actual vs Predicted\n(R² = {metrics_test['R²']:.3f})")
    ax1.legend(fontsize=8)

    # 2 ── Residuals vs Predicted ─────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(y_test_pred, residuals, alpha=0.4, s=15, color="darkorange")
    ax2.axhline(0, color="red", linestyle="--", lw=2)
    ax2.axhline(+residuals.std(), color="gray", linestyle=":", lw=1, label=f"+1σ = {residuals.std():.2f}")
    ax2.axhline(-residuals.std(), color="gray", linestyle=":", lw=1, label="-1σ")
    ax2.set_xlabel("Predicted Exam Score")
    ax2.set_ylabel("Residual (ε = y − ŷ)")
    ax2.set_title("Residuals vs Predicted\n(Homoscedasticity Check)")
    ax2.legend(fontsize=8)

    # 3 ── Residual Distribution ───────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist(residuals, bins=35, color="mediumseagreen", edgecolor="white", alpha=0.85, density=True)
    x_range = np.linspace(residuals.min(), residuals.max(), 200)
    ax3.plot(
        x_range, norm.pdf(x_range, residuals.mean(), residuals.std()),
        "r-", lw=2.5, label="Fitted Normal",
    )
    ax3.axvline(0, color="black", linestyle="--", lw=1)
    ax3.set_xlabel("Residual Value")
    ax3.set_ylabel("Density")
    ax3.set_title("Residual Distribution\n(Normality Check)")
    ax3.legend(fontsize=8)

    # 4 ── Learning Curve ──────────────────────────────────────────────────────
    ax4    = fig.add_subplot(gs[1, 0])
    sizes  = np.linspace(0.1, 1.0, 10)
    tr_r2s, te_r2s = [], []
    rng = np.random.default_rng(42)
    for size in sizes:
        n   = max(10, int(size * len(X_train_scaled)))
        idx = rng.choice(len(X_train_scaled), n, replace=False)
        m   = LinearRegression().fit(X_train_scaled[idx], y_train.values[idx])
        tr_r2s.append(r2_score(y_train.values[idx], m.predict(X_train_scaled[idx])))
        te_r2s.append(r2_score(y_test, m.predict(X_test_scaled)))

    ax4.plot(sizes * len(y_train), tr_r2s, "o-", color="steelblue", label="Train R²")
    ax4.plot(sizes * len(y_train), te_r2s, "s-", color="darkorange", label="Test R²")
    ax4.set_xlabel("Training Set Size")
    ax4.set_ylabel("R²")
    ax4.set_title("Learning Curve\n(Bias-Variance Trade-off)")
    ax4.legend(fontsize=8)

    # 5 ── Feature Coefficients ────────────────────────────────────────────────
    ax5     = fig.add_subplot(gs[1, 1])
    top_coef = coef_df.head(10)
    colors  = ["steelblue" if c > 0 else "tomato" for c in top_coef["Coefficient"]]
    ax5.barh(top_coef["Feature"], top_coef["Coefficient"], color=colors, edgecolor="white")
    ax5.axvline(0, color="black", lw=0.8)
    ax5.set_xlabel("Coefficient Value (Standardised)")
    ax5.set_title("Top 10 Feature Coefficients\n(Blue=Positive, Red=Negative)")
    ax5.invert_yaxis()

    # 6 ── Q-Q Plot ────────────────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    (osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist="norm")
    ax6.scatter(osm, osr, alpha=0.5, s=10, color="purple")
    ax6.plot(osm, slope * np.array(osm) + intercept, "r-", lw=2)
    ax6.set_xlabel("Theoretical Quantiles")
    ax6.set_ylabel("Sample Quantiles")
    ax6.set_title(f"Q-Q Plot\n(Normality of Residuals, r={r:.3f})")

    plt.tight_layout()
    plt.show()


# ── Step 10: Feature Experiment Bar Chart ────────────────────────────────────

def plot_feature_experiments(exp_results: dict) -> None:
    """Dual-axis bar chart comparing R² and RMSE across feature subsets."""
    fig, ax = plt.subplots(figsize=(12, 6))
    names     = list(exp_results.keys())
    r2_vals   = [exp_results[n]["R²"]   for n in names]
    rmse_vals = [exp_results[n]["RMSE"] for n in names]

    x     = np.arange(len(names))
    width = 0.35

    bars1 = ax.bar(x - width / 2, r2_vals, width, label="R²", color="steelblue", alpha=0.85)
    ax2   = ax.twinx()
    bars2 = ax2.bar(x + width / 2, rmse_vals, width, label="RMSE", color="darkorange", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right", fontsize=10)
    ax.set_ylabel("R²", color="steelblue")
    ax2.set_ylabel("RMSE", color="darkorange")
    ax.set_ylim(0, 1.1)
    ax.set_title("Feature Experiment Comparison: R² vs RMSE", fontsize=13, fontweight="bold")

    for bar, val in zip(bars1, r2_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + 0.01,
            f"{val:.3f}", ha="center", va="bottom",
            fontsize=9, color="steelblue", fontweight="bold",
        )
    for bar, val in zip(bars2, rmse_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, val + 0.05,
            f"{val:.2f}", ha="center", va="bottom",
            fontsize=9, color="darkorange", fontweight="bold",
        )

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.tight_layout()
    plt.show()


# ── Step 11: Final Model Comparison ──────────────────────────────────────────

def plot_model_comparison(summary_df: pd.DataFrame) -> None:
    """
    Horizontal bar chart ranking all non-ablation models by R².
    Excludes feature ablation experiments (kept in the summary table
    but separated from the main model comparison chart).
    """
    # Filter to main models only (ablation experiments are in Notes column)
    plot_df = summary_df[~summary_df["Notes"].str.contains("ablation")].copy()

    fig, ax = plt.subplots(figsize=(14, 6))
    colors  = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(plot_df)))
    bars    = ax.barh(plot_df["Model"], plot_df["R²"], color=colors[::-1], edgecolor="white", height=0.6)

    ax.axvline(0.70, color="orange", linestyle="--", lw=1.5, label="Good threshold (0.70)")
    ax.axvline(0.90, color="green",  linestyle="--", lw=1.5, label="Excellent threshold (0.90)")

    for bar, val in zip(bars, plot_df["R²"]):
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", ha="left", fontsize=9, fontweight="bold",
        )

    ax.set_xlabel("R² Score (Test Set)", fontsize=12)
    ax.set_title("🏆 Model Performance Comparison — R² on Test Set", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.legend(loc="lower right")
    ax.invert_yaxis()

    plt.tight_layout()
    plt.show()
