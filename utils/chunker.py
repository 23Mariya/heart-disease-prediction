"""
utils/chunker.py
────────────────
Preprocessing and feature-engineering pipeline.

Named "chunker" to match the project file structure, but in this
ML context it performs data splitting, scaling, and SMOTE balancing
— the "chunking" of data into train/test ready for a model.

WHY THIS FILE EXISTS:
    Centralising all preprocessing here means:
    - train_model.py and app.py use identical transforms
    - We avoid train/test leakage (fit scaler on train only)
    - Easy to unit-test independently of model code
"""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

from config import (
    FEATURE_COLS, TARGET_COL, NUMERIC_COLS,
    RANDOM_SEED, TEST_SIZE,
)

logger = logging.getLogger(__name__)


def preprocess(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
    fit_scaler: bool = True,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler
]:
    """
    Split the cleaned DataFrame into stratified train/test arrays,
    scale numeric features, and (optionally) apply SMOTE to the
    training set to address class imbalance.

    Args:
        df:          Cleaned DataFrame from document_loader.load_data().
        scaler:      Pre-fitted StandardScaler to reuse (pass None to fit a new one).
        fit_scaler:  If True, fit a new scaler on X_train. If False, use *scaler*.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, fitted_scaler).
        All arrays are numpy float32 / int arrays.

    Raises:
        ValueError: If FEATURE_COLS are absent from df.
        RuntimeError: If SMOTE fails (e.g., too few samples per class).

    Example:
        >>> X_tr, X_te, y_tr, y_te, sc = preprocess(df)
        >>> X_tr.shape[1] == len(FEATURE_COLS)
        True
    """
    # ── 1. Validate expected columns are present ───────────────────────────────
    missing = set(FEATURE_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing feature columns: {missing}")

    X: pd.DataFrame = df[FEATURE_COLS].copy()
    y: pd.Series    = df[TARGET_COL].copy()

    logger.info(
        "Preprocessing: X=%s | class balance: %s",
        X.shape,
        y.value_counts().to_dict(),
    )

    # ── 2. Stratified train/test split ────────────────────────────────────────
    # Stratify ensures both splits have the same class ratio as the full set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,          # preserve class distribution
    )
    logger.info(
        "Train size=%d | Test size=%d",
        len(X_train), len(X_test),
    )

    # ── 3. Scale numeric columns ───────────────────────────────────────────────
    # Fit ONLY on training data to prevent data leakage into the test set
    numeric_idx = [FEATURE_COLS.index(c) for c in NUMERIC_COLS if c in FEATURE_COLS]

    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        X_train_arr = X_train.values.astype(np.float32)
        X_train_arr[:, numeric_idx] = scaler.fit_transform(
            X_train_arr[:, numeric_idx]
        )
        logger.info("Fitted new StandardScaler on training numerics.")
    else:
        X_train_arr = X_train.values.astype(np.float32)
        X_train_arr[:, numeric_idx] = scaler.transform(
            X_train_arr[:, numeric_idx]
        )
        logger.info("Reused existing StandardScaler.")

    X_test_arr = X_test.values.astype(np.float32)
    X_test_arr[:, numeric_idx] = scaler.transform(
        X_test_arr[:, numeric_idx]
    )

    # ── 4. SMOTE on training set only ─────────────────────────────────────────
    # Synthetic Minority Over-sampling: helps when one class is underrepresented
    y_train_arr = y_train.values
    try:
        sm = SMOTE(random_state=RANDOM_SEED)
        X_train_arr, y_train_arr = sm.fit_resample(X_train_arr, y_train_arr)
        logger.info(
            "SMOTE applied: new training size=%d | class balance=%s",
            len(y_train_arr),
            dict(zip(*np.unique(y_train_arr, return_counts=True))),
        )
    except RuntimeError as exc:
        # SMOTE can fail when classes have very few samples; fall back gracefully
        logger.warning("SMOTE failed (%s); using original imbalanced data.", exc)

    y_test_arr = y_test.values

    return X_train_arr, X_test_arr, y_train_arr, y_test_arr, scaler


def scale_single_patient(
    patient_dict: dict[str, float],
    scaler: StandardScaler,
) -> np.ndarray:
    """
    Convert a single patient's feature dict into a scaled 2-D numpy
    array suitable for model.predict_proba().

    Args:
        patient_dict: Dict mapping feature name → raw numeric value.
                      Keys must match FEATURE_COLS exactly.
        scaler:       Fitted StandardScaler from training.

    Returns:
        numpy array of shape (1, n_features) with numerics scaled.

    Example:
        >>> arr = scale_single_patient({"age": 55, ...}, scaler)
        >>> arr.shape
        (1, 11)
    """
    # Build row in the same column order used during training
    row = np.array(
        [float(patient_dict[c]) for c in FEATURE_COLS],
        dtype=np.float32,
    ).reshape(1, -1)

    # Scale numeric columns using the ALREADY fitted scaler
    numeric_idx = [FEATURE_COLS.index(c) for c in NUMERIC_COLS if c in FEATURE_COLS]
    row[:, numeric_idx] = scaler.transform(row[:, numeric_idx])

    return row