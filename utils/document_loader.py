"""
utils/document_loader.py
────────────────────────
Responsible for reading the raw heart disease CSV from disk,
cleaning '?' / missing values, enforcing correct dtypes,
and returning a tidy DataFrame ready for preprocessing.

WHY THIS FILE EXISTS:
    Keeping I/O logic separate from training logic means we can
    swap datasets (Cleveland → Kaggle 918-row version) by only
    changing this file.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA_PATH, REQUIRED_COLS, TARGET_COL, NUMERIC_COLS

logger = logging.getLogger(__name__)


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """
    Load the heart disease CSV, fix '?' missing values, drop
    unrequired columns, enforce dtypes, and binarise the target.

    Args:
        path: Path to the CSV file. Defaults to config.DATA_PATH.

    Returns:
        A cleaned pandas DataFrame containing only REQUIRED_COLS.

    Raises:
        FileNotFoundError: If the CSV does not exist at *path*.
        ValueError: If required columns are absent after loading.
        pd.errors.ParserError: If the file is malformed CSV.

    Example:
        >>> from utils.document_loader import load_data
        >>> df = load_data()
        >>> df.shape[1]
        12
    """
    path = Path(path)

    # ── 1. Read raw file ───────────────────────────────────────────────────────
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")

    try:
        df = pd.read_csv(path, na_values=["?", "NA", "N/A", ""])
        logger.info("Loaded raw CSV: %s  shape=%s", path, df.shape)
    except pd.errors.ParserError as exc:
        logger.error("CSV parse error: %s", exc)
        raise

    # ── 2. Lowercase & strip column names ─────────────────────────────────────
    df.columns = df.columns.str.strip().str.lower()

    # ── 2.5 Rename columns to match expected names ────────────────────────────
    df = df.rename(columns={"thalch": "thalach", "num": "target"})

    # ── 3. Check required columns exist ──────────────────────────────────────
    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    # ── 4. Keep only required columns ────────────────────────────────────────
    df = df[REQUIRED_COLS].copy()

    # ── 5. Binarise target  (Cleveland 'num' can be 0-4; we need 0/1) ────────
    if df[TARGET_COL].nunique() > 2:
        logger.info(
            "Target has >2 unique values (%s); binarising to 0/1.",
            df[TARGET_COL].unique(),
        )
        df[TARGET_COL] = (df[TARGET_COL] > 0).astype(int)

    # ── 6. Impute NaN: median for numerics, mode for categoricals ─────────────
    nan_counts = df.isna().sum()
    if nan_counts.any():
        logger.warning("NaN counts before imputation:\n%s", nan_counts[nan_counts > 0])

    for col in df.columns:
        if df[col].isna().any():
            if col in NUMERIC_COLS:
                fill_val = df[col].median()
                df[col] = df[col].fillna(fill_val)
                logger.info("Imputed %s with median=%.2f", col, fill_val)
            else:
                fill_val = df[col].mode()[0]
                df[col] = df[col].fillna(fill_val)
                logger.info("Imputed %s with mode=%s", col, fill_val)

    # ── 7. Enforce correct dtypes ─────────────────────────────────────────────
    # String → integer maps for columns that may contain text values
    STRING_MAPS = {
        "fbs":     {"true": 1, "false": 0, "yes": 1, "no": 0},
        "exang":   {"true": 1, "false": 0, "yes": 1, "no": 0},
        "restecg": {"normal": 0, "st-t wave abnormality": 1, "lv hypertrophy": 2,
                    "left ventricular hypertrophy": 2},
        "slope":   {"upsloping": 0, "flat": 1, "downsloping": 2},
        "sex":     {"male": 1, "female": 0},
        "cp":      {"typical angina": 0, "atypical angina": 1,
                    "non-anginal pain": 2, "asymptomatic": 3},
    }

    for col, mapping in STRING_MAPS.items():
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x, m=mapping: m.get(str(x).strip().lower(), x)
                if isinstance(x, str) else x
            )

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median()).astype(float)

    categorical_cols = [c for c in df.columns if c not in NUMERIC_COLS]
    for col in categorical_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].isna().any():
            fill = df[col].median()
            fill = 0 if pd.isna(fill) else fill
            df[col] = df[col].fillna(fill)
        df[col] = df[col].astype(int)

    logger.info(
        "Cleaned DataFrame: shape=%s | disease=%d | no_disease=%d",
        df.shape,
        (df[TARGET_COL] == 1).sum(),
        (df[TARGET_COL] == 0).sum(),
    )

    return df


def get_class_distribution(df: pd.DataFrame) -> dict[str, int]:
    """
    Return class counts for the target column.

    Args:
        df: Cleaned DataFrame from load_data().

    Returns:
        Dict with keys 'Heart Disease' and 'No Disease'.

    Example:
        >>> dist = get_class_distribution(df)
        >>> 'Heart Disease' in dist
        True
    """
    counts = df[TARGET_COL].value_counts().to_dict()
    return {
        "Heart Disease": int(counts.get(1, 0)),
        "No Disease":    int(counts.get(0, 0)),
    }