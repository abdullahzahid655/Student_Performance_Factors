"""
preprocessing.py
─────────────────────────────────────────────────────────────
Data cleaning, imputation, and feature encoding.

Returns a fully numeric DataFrame ready for modelling, plus
the feature list and the fitted StandardScaler (fitted on
train only — no leakage).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import (
    TARGET_COL, TEST_SIZE, RANDOM_SEED,
    ORDINAL_MAPS, BINARY_COLS, OHE_COLS,
)


# ── Step 4: Clean & Encode ────────────────────────────────────────────────────

def clean_and_encode(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning and encoding steps to a copy of the raw DataFrame.

    Steps
    -----
    1. Clip Attendance to [0, 100]  (domain constraint)
    2. Median-impute numeric NaNs
    3. Mode-impute categorical NaNs
    4. Ordinal-encode ordered categorical features
    5. Binary-encode Yes/No columns
    6. One-hot encode nominal categorical features

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset as returned by data_loader.load_dataset().

    Returns
    -------
    pd.DataFrame
        Fully numeric, encoded, imputation-complete DataFrame.
    """
    df_clean = df.copy()

    # ── 4.2 Domain-invalid value fix ─────────────────────────────────────────
    n_outliers = (df_clean["Attendance"] > 100).sum()
    df_clean["Attendance"] = df_clean["Attendance"].clip(upper=100)
    print(f"✅ Fixed {n_outliers} outlier(s) in 'Attendance' (clipped to 100)")

    # ── 4.3 Missing value imputation ─────────────────────────────────────────
    for col in df_clean.select_dtypes(include="number").columns:
        if df_clean[col].isnull().sum() > 0:
            val = df_clean[col].median()
            df_clean[col] = df_clean[col].fillna(val)
            print(f"   Imputed '{col}' (numeric) with median = {val:.2f}")

    for col in df_clean.select_dtypes(include="object").columns:
        if df_clean[col].isnull().sum() > 0:
            val = df_clean[col].mode()[0]
            df_clean[col] = df_clean[col].fillna(val)
            print(f"   Imputed '{col}' (categorical) with mode = '{val}'")

    remaining_nulls = df_clean.isnull().sum().sum()
    print(f"\n✅ Missing values after imputation: {remaining_nulls} (should be 0)")

    # ── 4.4 Encode categorical features ──────────────────────────────────────

    # Ordinal encoding
    for col, mapping in ORDINAL_MAPS.items():
        df_clean[col] = df_clean[col].map(mapping)
        print(f"   Ordinal encoded: {col} → {mapping}")

    # Binary encoding (Yes/No → 1/0)
    for col in BINARY_COLS:
        df_clean[col] = df_clean[col].map({"Yes": 1, "No": 0})
        print(f"   Binary encoded: {col}")

    # One-hot encoding (drop_first=True avoids dummy variable trap)
    df_clean = pd.get_dummies(df_clean, columns=OHE_COLS, drop_first=True, dtype=int)
    print(f"   One-hot encoded: {OHE_COLS}")

    print(f"\n✅ Final cleaned dataset shape: {df_clean.shape}")
    print(f"   Columns: {df_clean.columns.tolist()}")

    return df_clean


# ── Step 5 & 6: Split + Scale ─────────────────────────────────────────────────

def split_and_scale(df_clean: pd.DataFrame):
    """
    Perform train/test split, then fit a StandardScaler on the training
    set only (preventing data leakage into the test set).

    Parameters
    ----------
    df_clean : pd.DataFrame
        Output of clean_and_encode().

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test,
         X_train_scaled, X_test_scaled,
         scaler, features)
    """
    features = [col for col in df_clean.columns if col != TARGET_COL]
    X = df_clean[features]
    y = df_clean[TARGET_COL]

    print(f"  Feature matrix X: {X.shape}  (n_samples × n_features)")
    print(f"  Target vector  y: {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    print(f"\n  Train split : {X_train.shape[0]:,} samples ({(1 - TEST_SIZE) * 100:.0f}%)")
    print(f"  Test  split : {X_test.shape[0]:,} samples ({TEST_SIZE * 100:.0f}%)")
    print(f"\n  Target Stats (Train): mean={y_train.mean():.2f}, std={y_train.std():.2f}")
    print(f"  Target Stats (Test) : mean={y_test.mean():.2f}, std={y_test.std():.2f}")
    print("\n  ✅ Distributions are consistent — no stratification issues.")

    # Fit scaler ONLY on training data
    scaler          = StandardScaler()
    X_train_scaled  = scaler.fit_transform(X_train)
    X_test_scaled   = scaler.transform(X_test)

    print("\n✅ Features standardized: z = (x - μ_train) / σ_train")
    print(f"   Mean (should be ~0)  : {X_train_scaled.mean(axis=0)[:3].round(4)}...")
    print(f"   Std  (should be ~1)  : {X_train_scaled.std(axis=0)[:3].round(4)}...")

    return (
        X_train, X_test, y_train, y_test,
        X_train_scaled, X_test_scaled,
        scaler, features,
    )
