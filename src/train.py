"""
train.py
─────────────────────────────────────────────────────────────
Model training module.

Covers:
  - OLS Linear Regression (Step 6)
  - Polynomial Regression — single feature & full features (Step 9)
  - Feature subset experiments (Step 10)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import (
    RANDOM_SEED, POLY_DEGREES,
    RIDGE_ALPHA_1D, RIDGE_ALPHA_ALL,
    FEATURE_EXPERIMENTS,
)


# ── Step 6: OLS Linear Regression ────────────────────────────────────────────

def train_linear_regression(
    X_train_scaled: np.ndarray,
    y_train: pd.Series,
    features: list,
) -> tuple[LinearRegression, pd.DataFrame]:
    """
    Fit OLS Linear Regression on scaled training data.

    Returns the fitted model and a DataFrame of feature coefficients
    sorted by absolute magnitude.
    """
    model = LinearRegression(fit_intercept=True, n_jobs=-1)
    model.fit(X_train_scaled, y_train)

    print("\n✅ Linear Regression trained!")
    print(f"   Intercept (β₀) : {model.intercept_:.4f}")
    print(f"   Coefficients   : {len(model.coef_)} features")

    coef_df = (
        pd.DataFrame({"Feature": features, "Coefficient": model.coef_})
        .sort_values("Coefficient", key=abs, ascending=False)
    )

    print("\n  Top 10 Feature Coefficients (|β| ranked):")
    print("-" * 50)
    for _, row in coef_df.head(10).iterrows():
        sign = "▲" if row["Coefficient"] > 0 else "▼"
        bar  = "█" * int(abs(row["Coefficient"] * 3))
        print(f"  {sign} {row['Feature']:<25} {row['Coefficient']:+.4f}  {bar[:30]}")

    return model, coef_df


# ── Step 9.1: Single-Feature Polynomial Regression (visualisation) ───────────

def train_polynomial_1d(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature: str = "Hours_Studied",
    degrees: list = None,
) -> dict:
    """
    Fit polynomial models (degrees 1–4) on a single feature and plot
    fitted curves to illustrate bias-variance trade-off.

    Returns a dict of {degree: {"R²": float, "RMSE": float}}.
    """
    if degrees is None:
        degrees = [1, 2, 3, 4]

    X_1d_train = X_train[[feature]].values
    X_1d_test  = X_test[[feature]].values
    results    = {}

    fig, axes = plt.subplots(1, len(degrees), figsize=(18, 5))
    fig.suptitle(
        f"Polynomial Regression — {feature} vs Exam Score",
        fontsize=14, fontweight="bold",
    )
    x_plot = np.linspace(X_1d_train.min(), X_1d_train.max(), 300).reshape(-1, 1)

    for i, deg in enumerate(degrees):
        pipe = Pipeline([
            ("poly",   PolynomialFeatures(degree=deg, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model",  Ridge(alpha=RIDGE_ALPHA_1D)),
        ])
        pipe.fit(X_1d_train, y_train)
        y_pred = pipe.predict(X_1d_test)
        r2     = r2_score(y_test, y_pred)
        rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
        results[deg] = {"R²": r2, "RMSE": rmse}

        axes[i].scatter(X_1d_train, y_train, alpha=0.2, s=8, color="steelblue", label="Train")
        axes[i].plot(x_plot, pipe.predict(x_plot), color="red", lw=2.5)
        axes[i].set_title(f"Degree {deg}\nR²={r2:.3f} | RMSE={rmse:.2f}")
        axes[i].set_xlabel(feature)
        axes[i].set_ylabel("Exam Score")

    plt.tight_layout()
    plt.show()
    print("  → As degree increases, the curve fits training data better but may overfit.")
    return results


# ── Step 9.2: Full-Feature Polynomial Regression ──────────────────────────────

def train_polynomial_full(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    degrees: list = None,
) -> dict:
    """
    Fit Ridge + Polynomial pipelines at multiple degrees using all features.

    Returns a dict of {degree: {"MAE", "RMSE", "R²", "n_feats"}}.
    """
    if degrees is None:
        degrees = POLY_DEGREES

    results = {}

    for deg in degrees:
        pipe = Pipeline([
            ("poly",   PolynomialFeatures(degree=deg, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model",  Ridge(alpha=RIDGE_ALPHA_ALL)),
        ])
        pipe.fit(X_train, y_train)
        y_pred  = pipe.predict(X_test)
        n_feats = pipe.named_steps["poly"].get_feature_names_out(X_train.columns).shape[0]

        results[deg] = {
            "MAE":    mean_absolute_error(y_test, y_pred),
            "RMSE":   np.sqrt(mean_squared_error(y_test, y_pred)),
            "R²":     r2_score(y_test, y_pred),
            "n_feats": n_feats,
        }

    print("\n  POLYNOMIAL REGRESSION — ALL FEATURES COMPARISON")
    print("═" * 65)
    print(f"  {'Degree':<10} {'n_features':<12} {'MAE':<10} {'RMSE':<10} {'R²':<10}")
    print("-" * 65)
    for deg, m in results.items():
        marker = " ← Baseline" if deg == 1 else ""
        print(
            f"  {deg:<10} {m['n_feats']:<12} {m['MAE']:<10.3f} "
            f"{m['RMSE']:<10.3f} {m['R²']:<10.4f}{marker}"
        )
    print("═" * 65)
    print("\n  ⚠️  Note: Degree-3 creates hundreds of interaction features.")
    print("     Always use Ridge/Lasso regularisation with poly features!")

    return results


# ── Step 10: Feature Subset Experiments ──────────────────────────────────────

def run_feature_experiments(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    all_features: list,
) -> dict:
    """
    Train a separate OLS pipeline for each feature subset defined in config,
    measuring the incremental contribution of each feature group.

    Returns a dict of {experiment_name: {"MAE", "RMSE", "R²", "n_feats"}}.
    """
    # Replace None placeholder with the full feature list
    experiments = {
        name: (feats if feats is not None else all_features)
        for name, feats in FEATURE_EXPERIMENTS.items()
    }

    results = {}

    print("  FEATURE EXPERIMENT RESULTS")
    print("═" * 75)
    print(f"  {'Experiment':<30} {'n_feats':<10} {'MAE':<9} {'RMSE':<9} {'R²'}")
    print("-" * 75)

    for name, feats in experiments.items():
        avail = [f for f in feats if f in X_train.columns]
        pipe  = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LinearRegression()),
        ])
        pipe.fit(X_train[avail], y_train)
        pred = pipe.predict(X_test[avail])

        mae  = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2   = r2_score(y_test, pred)

        results[name] = {"MAE": mae, "RMSE": rmse, "R²": r2, "n_feats": len(avail)}
        print(f"  {name:<30} {len(avail):<10} {mae:<9.3f} {rmse:<9.3f} {r2:.4f}")

    print("═" * 75)
    return results
