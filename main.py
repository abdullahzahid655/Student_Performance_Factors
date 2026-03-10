"""
main.py
─────────────────────────────────────────────────────────────
Student Score Prediction — ML Pipeline Entry Point

Orchestrates the full pipeline in sequence:

  Step 1  — Import & configure
  Step 2  — Data ingestion
  Step 3  — Exploratory Data Analysis (EDA)
  Step 4  — Data cleaning & preprocessing
  Step 5  — Train / test split + feature scaling
  Step 6  — OLS Linear Regression training
  Step 7  — Model evaluation & cross-validation
  Step 8  — Diagnostic visualisation
  Step 9  — Polynomial Regression (single + all features)
  Step 10 — Feature subset experiments
  Step 11 — Final model comparison summary

Run
---
    python main.py

Dependencies
------------
    numpy, pandas, matplotlib, seaborn, scikit-learn, scipy
    Place StudentPerformanceFactors.csv in data/ folder.
"""

import sys
import warnings
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from config import RANDOM_SEED, PLOT_DPI, PLOT_STYLE, PLOT_PALETTE
from data_loader import load_dataset
from eda import run_eda
from preprocessing import clean_and_encode, split_and_scale
from train import (
    train_linear_regression,
    train_polynomial_1d,
    train_polynomial_full,
    run_feature_experiments,
)
from evaluate import evaluate_model, cross_validate
from visualize import (
    plot_diagnostic_dashboard,
    plot_feature_experiments,
    plot_model_comparison,
)

# ── Global settings ───────────────────────────────────────────────────────────
warnings.filterwarnings("ignore")
np.random.seed(RANDOM_SEED)
sns.set_theme(style=PLOT_STYLE, palette=PLOT_PALETTE, font_scale=1.1)
plt.rcParams["figure.dpi"]         = PLOT_DPI
plt.rcParams["axes.titleweight"]   = "bold"


def build_summary_table(
    metrics_test:      dict,
    poly_results_full: dict,
    exp_results:       dict,
) -> pd.DataFrame:
    """
    Aggregate all model results into a single ranked summary DataFrame.

    Parameters
    ----------
    metrics_test      : dict — OLS linear regression test metrics.
    poly_results_full : dict — {degree: metrics} from polynomial regression.
    exp_results       : dict — {experiment_name: metrics} from feature ablations.

    Returns
    -------
    pd.DataFrame sorted by R² descending.
    """
    rows = []

    rows.append({
        "Model":    "OLS Linear Regression (Full)",
        "Features": "All",
        "MAE":      metrics_test["MAE"],
        "RMSE":     metrics_test["RMSE"],
        "R²":       metrics_test["R²"],
        "Notes":    "Baseline model",
    })

    for deg, m in poly_results_full.items():
        rows.append({
            "Model":    f"Ridge Poly Regression (deg={deg})",
            "Features": f"All → {m['n_feats']} poly",
            "MAE":      m["MAE"],
            "RMSE":     m["RMSE"],
            "R²":       m["R²"],
            "Notes":    "L2 regularised",
        })

    for name, m in exp_results.items():
        rows.append({
            "Model":    f"OLS Linear ({name})",
            "Features": f"{m['n_feats']} features",
            "MAE":      m["MAE"],
            "RMSE":     m["RMSE"],
            "R²":       m["R²"],
            "Notes":    "Feature ablation",
        })

    summary_df = pd.DataFrame(rows).sort_values("R²", ascending=False)
    summary_df[["MAE", "RMSE", "R²"]] = summary_df[["MAE", "RMSE", "R²"]].round(4)
    return summary_df


def main() -> None:
    # ── Step 1: Libraries already imported above ──────────────────────────────
    print("✅ All libraries imported successfully!")
    print(f"   NumPy: {np.__version__} | Pandas: {pd.__version__}")

    # ── Step 2: Data Ingestion ────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 2 — Data Ingestion")
    print("─" * 60)
    df = load_dataset()

    # ── Step 3: EDA ───────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 3 — Exploratory Data Analysis")
    print("─" * 60)
    run_eda(df)

    # ── Step 4: Preprocessing ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 4 — Data Cleaning & Encoding")
    print("─" * 60)
    df_clean = clean_and_encode(df)

    # ── Step 5: Train / Test Split + Scaling ──────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 5 — Train / Test Split & Feature Scaling")
    print("─" * 60)
    (
        X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled,
        scaler, features,
    ) = split_and_scale(df_clean)

    # ── Step 6: Linear Regression ─────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 6 — OLS Linear Regression Training")
    print("─" * 60)
    lin_reg, coef_df = train_linear_regression(X_train_scaled, y_train, features)

    # ── Step 7: Evaluation ────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 7 — Model Evaluation & Cross-Validation")
    print("─" * 60)
    metrics_train, metrics_test, y_train_pred, y_test_pred = evaluate_model(
        lin_reg, X_train_scaled, X_test_scaled,
        y_train, y_test, len(features),
    )
    cross_validate(X_train, y_train)

    # ── Step 8: Diagnostic Visualisation ──────────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 8 — Diagnostic Dashboard")
    print("─" * 60)
    plot_diagnostic_dashboard(
        y_test, y_test_pred,
        y_train, y_train_pred,
        X_train_scaled, X_test_scaled,
        coef_df, metrics_test,
    )

    # ── Step 9: Polynomial Regression ─────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 9 — Polynomial Regression")
    print("─" * 60)
    train_polynomial_1d(X_train, X_test, y_train, y_test)

    poly_results_full = train_polynomial_full(X_train, X_test, y_train, y_test)

    # ── Step 10: Feature Experiments ──────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 10 — Feature Subset Experiments")
    print("─" * 60)
    exp_results = run_feature_experiments(X_train, X_test, y_train, y_test, features)
    plot_feature_experiments(exp_results)

    # ── Step 11: Final Summary ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  STEP 11 — Final Model Comparison")
    print("─" * 60)
    summary_df = build_summary_table(metrics_test, poly_results_full, exp_results)

    print("\n" + "═" * 85)
    print("  🏆 COMPLETE MODEL BENCHMARK — RANKED BY R²")
    print("═" * 85)
    print(summary_df.to_string(index=False))
    print("═" * 85)

    best = summary_df.iloc[0]
    print(f"\n  🥇 Best Model  : {best['Model']}")
    print(f"     R²           : {best['R²']}")
    print(f"     RMSE         : {best['RMSE']} exam score points")
    print(f"     MAE          : {best['MAE']} exam score points")

    plot_model_comparison(summary_df)

    print("\n  ✅ Pipeline complete! All steps executed successfully.")


if __name__ == "__main__":
    main()
