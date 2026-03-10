"""
data_loader.py
─────────────────────────────────────────────────────────────
Responsible for reading the raw CSV dataset from disk and
returning a validated DataFrame.  All other modules receive
their data through this single entry point.
"""

import pandas as pd
from config import DATA_PATH


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    """
    Load the Student Performance Factors CSV into a DataFrame.

    Parameters
    ----------
    path : str
        File path to the CSV.  Defaults to DATA_PATH in config.

    Returns
    -------
    pd.DataFrame
        Raw, unmodified dataset.

    Raises
    ------
    FileNotFoundError
        If the CSV is not found at the given path.
    """
    df = pd.read_csv(path)

    num_cols = df.select_dtypes("number").columns.tolist()
    cat_cols = df.select_dtypes("object").columns.tolist()

    print(f"✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"   Numerical features  : {num_cols}")
    print(f"   Categorical features: {cat_cols}")

    return df
