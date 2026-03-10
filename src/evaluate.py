"""
evaluate.py
─────────────────────────────────────────────────────────────
Model evaluation module.

Provides:
  - compute_metrics()   — MAE, MSE, RMSE, R², Adjusted R²
  - evaluate_model()    — full train/test comparison + overfitting diagnosis
  - cross_validate()    — k-fold CV using a leak-free Pipeline
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from config import CV_FOLDS


# ── Metric Calculation ────────────────────────────────────────────────────────

def compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    n: int,
    p: int,
    label: str = "",
) -> dict:
    """
    Compute regression evaluation metrics.

    Parameters
    ----------
    y_true : array-like  — Ground truth target values.
    y_pred : array-like  — Model predictions.
    n      : int         — Number of samples used (train or test).
    p      : int         — Number of features (for Adjusted R²).
    label  : str         — Row identifier ("Train" or "Test").

    Returns
    -------
    dict with keys: Label, MAE, MSE, RMSE, R², Adj. R²
    """
    mae    = mean_absolute_error(y_true, y_pred)
    mse    = mean_squared_error(y_true, y_pred)
    rmse   = np.sqrt(mse)
    r2     = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    return {
        "Label":   label,
        "MAE":     mae,
        "MSE":     mse,
        "RMSE":    rmse,
        "R²":      r2,
        "Adj. R²": adj_r2,
    }


# ── Train / Test Evaluation ───────────────────────────────────────────────────

def evaluate_model(
    model,
    X_train_scaled: np.ndarray,
    X_test_scaled:  np.ndarray,
    y_train: pd.Series,
    y_test:  pd.Series,
    n_features: int,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """
    Generate predictions, compute metrics on both splits, print results,
    and run an overfitting diagnosis based on the R² gap.

    Returns
    -------
    tuple
        (metrics_train, metrics_test, y_train_pred, y_test_pred)
    """
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred  = model.predict(X_test_scaled)

    n_train = X_train_scaled.shape[0]
    n_test  = X_test_scaled.shape[0]

    metrics_train = compute_metrics(y_train, y_train_pred, n_train, n_features, "Train")
    metrics_test  = compute_metrics(y_test,  y_test_pred,  n_test,  n_features, "Test")

    metrics_df = (
        pd.DataFrame([metrics_train, metrics_test])
        .set_index("Label")
    )

    print("\n" + "═" * 55)
    print("  LINEAR REGRESSION — EVALUATION RESULTS")
    print("═" * 55)
    print(metrics_df.round(4).to_string())
    print("═" * 55)

    # Overfitting diagnosis
    r2_gap = metrics_train["R²"] - metrics_test["R²"]
    print(f"\n  R² Gap (Train - Test) : {r2_gap:.4f}")
    if r2_gap < 0.05:
        print("  → ✅ Low gap: Model generalises well (no overfitting detected)")
    elif r2_gap < 0.15:
        print("  → ⚠️  Moderate gap: Slight overfitting — consider regularisation (Ridge/Lasso)")
    else:
        print("  → ❌ High gap: Significant overfitting — reduce model complexity")

    return metrics_train, metrics_test, y_train_pred, y_test_pred


# ── Cross-Validation (leak-free) ─────────────────────────────────────────────

def cross_validate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: int = CV_FOLDS,
) -> np.ndarray:
    """
    Run k-fold cross-validation with a scaler + model Pipeline so the
    StandardScaler re-fits independently on each training fold —
    preventing data leakage from the validation fold into scaling statistics.

    Parameters
    ----------
    X_train : pd.DataFrame  — Unscaled training features.
    y_train : pd.Series     — Training target values.
    cv      : int           — Number of folds (default from config).

    Returns
    -------
    np.ndarray  — Array of per-fold R² scores.
    """
    cv_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LinearRegression(n_jobs=-1)),
    ])
    cv_scores = cross_val_score(cv_pipeline, X_train, y_train, cv=cv, scoring="r2")

    print(f"\n  {cv}-Fold CV R² Scores  : {cv_scores.round(4)}")
    print(f"  CV Mean R²           : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return cv_scores
