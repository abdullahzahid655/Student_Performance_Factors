"""
config.py
─────────────────────────────────────────────────────────────
Central configuration for the Student Score Prediction pipeline.
All constants, paths, and encoding maps live here so nothing
is hard-coded across the rest of the codebase.
"""

import numpy as np

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED: int = 42
np.random.seed(RANDOM_SEED)

# ── Data ──────────────────────────────────────────────────────────────────────
DATA_PATH: str  = "data/StudentPerformanceFactors.csv"
TARGET_COL: str = "Exam_Score"

# ── Train / Test Split ────────────────────────────────────────────────────────
TEST_SIZE: float = 0.20     # 80 / 20 split

# ── Encoding Maps ─────────────────────────────────────────────────────────────
# Ordinal features — categories have a meaningful order (Low < Medium < High)
ORDINAL_MAPS: dict = {
    "Parental_Involvement": {"Low": 0, "Medium": 1, "High": 2},
    "Access_to_Resources":  {"Low": 0, "Medium": 1, "High": 2},
    "Motivation_Level":     {"Low": 0, "Medium": 1, "High": 2},
    "Peer_Influence":       {"Negative": 0, "Neutral": 1, "Positive": 2},
    "Family_Income":        {"Low": 0, "Medium": 1, "High": 2},
    "Teacher_Quality":      {"Low": 0, "Medium": 1, "High": 2},
    "Distance_from_Home":   {"Near": 0, "Moderate": 1, "Far": 2},
}

# Binary features — Yes / No → 1 / 0
BINARY_COLS: list = [
    "Extracurricular_Activities",
    "Internet_Access",
    "Learning_Disabilities",
]

# Nominal features — no natural ordering → one-hot encoded (drop_first=True)
OHE_COLS: list = [
    "School_Type",
    "Parental_Education_Level",
    "Gender",
]

# ── Model Hyperparameters ──────────────────────────────────────────────────────
CV_FOLDS:        int   = 5
POLY_DEGREES:    list  = [1, 2, 3]
RIDGE_ALPHA_1D:  float = 0.1    # single-feature polynomial demo
RIDGE_ALPHA_ALL: float = 1.0    # full-feature polynomial

# ── Feature Experiment Subsets ────────────────────────────────────────────────
FEATURE_EXPERIMENTS: dict = {
    "Baseline (Hours only)": ["Hours_Studied"],
    "Academic only": [
        "Hours_Studied", "Attendance", "Previous_Scores", "Tutoring_Sessions",
    ],
    "Academic + Lifestyle": [
        "Hours_Studied", "Attendance", "Previous_Scores", "Tutoring_Sessions",
        "Sleep_Hours", "Physical_Activity", "Motivation_Level",
    ],
    "Full Feature Set": None,   # None → filled dynamically with all features
}

# ── Plot Style ─────────────────────────────────────────────────────────────────
PLOT_DPI:    int = 120
PLOT_STYLE:  str = "whitegrid"
PLOT_PALETTE: str = "muted"
