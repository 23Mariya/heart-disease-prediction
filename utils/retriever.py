"""
utils/retriever.py
──────────────────
Loads saved model artifacts (model, scaler, feature names, metrics)
from disk so that app.py can run inference without retraining.

WHY THIS FILE EXISTS:
    Decouples inference from training.  app.py only calls
    load_artifacts() — it never imports sklearn training code.
"""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

from config import (
    MODEL_FILE, SCALER_FILE, FEATURE_NAMES_FILE, METRICS_FILE,
)

logger = logging.getLogger(__name__)


def load_artifacts() -> tuple[Any, StandardScaler, list[str], dict[str, Any]]:
    """
    Load all saved training artifacts from MODEL_DIR.

    Returns:
        Tuple of (model, scaler, feature_names, metrics).

    Raises:
        FileNotFoundError: If any artifact file is missing (run train_model.py first).
        RuntimeError: If joblib.load fails due to incompatible pickle format.

    Example:
        >>> model, scaler, features, metrics = load_artifacts()
        >>> metrics['roc_auc'] > 0.0
        True
    """
    # ── Verify all artifact files exist before attempting to load ──────────────
    for fpath in [MODEL_FILE, SCALER_FILE, FEATURE_NAMES_FILE, METRICS_FILE]:
        if not Path(fpath).exists():
            raise FileNotFoundError(
                f"Artifact not found: {fpath}\n"
                f"Please run:  python train_model.py"
            )

    # ── Load model ─────────────────────────────────────────────────────────────
    try:
        model = joblib.load(MODEL_FILE)
        logger.info("Loaded model from %s", MODEL_FILE)
    except (RuntimeError, Exception) as exc:   # noqa: BLE001
        raise RuntimeError(f"Failed to load model: {exc}") from exc

    # ── Load scaler ────────────────────────────────────────────────────────────
    try:
        scaler: StandardScaler = joblib.load(SCALER_FILE)
        logger.info("Loaded scaler from %s", SCALER_FILE)
    except (RuntimeError, Exception) as exc:   # noqa: BLE001
        raise RuntimeError(f"Failed to load scaler: {exc}") from exc

    # ── Load feature names ────────────────────────────────────────────────────
    try:
        feature_names: list[str] = joblib.load(FEATURE_NAMES_FILE)
        logger.info("Loaded feature names: %s", feature_names)
    except (RuntimeError, Exception) as exc:   # noqa: BLE001
        raise RuntimeError(f"Failed to load feature names: {exc}") from exc

    # ── Load metrics ──────────────────────────────────────────────────────────
    try:
        with open(METRICS_FILE, encoding="utf-8") as fh:
            metrics: dict[str, Any] = json.load(fh)
        logger.info(
            "Loaded metrics — best model: %s | AUC: %.4f",
            metrics.get("best_model"), metrics.get("roc_auc"),
        )
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Failed to load metrics JSON: {exc}") from exc

    return model, scaler, feature_names, metrics


def artifacts_exist() -> bool:
    """
    Return True if all required model artifacts are present on disk.

    Returns:
        bool — True if ready for inference; False if training is needed.

    Example:
        >>> if not artifacts_exist():
        ...     print("Run train_model.py first")
    """
    return all(
        Path(f).exists()
        for f in [MODEL_FILE, SCALER_FILE, FEATURE_NAMES_FILE, METRICS_FILE]
    )