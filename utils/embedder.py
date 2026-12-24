"""
utils/embedder.py
─────────────────
Model training, cross-validated evaluation, hyperparameter tuning,
calibration, and SHAP global explainability.

Named "embedder" to match the project file structure; in this ML
context it "embeds" patient data into a risk score.

WHY THIS FILE EXISTS:
    Isolates all sklearn / XGBoost logic so train_model.py stays lean,
    and app.py never needs to know how models were trained.
"""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    brier_score_loss, confusion_matrix,
    classification_report,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import (
    CV_FOLDS, RANDOM_SEED, MODEL_FILE,
    SCALER_FILE, FEATURE_NAMES_FILE, METRICS_FILE,
    FEATURE_COLS, XGB_PARAM_GRID,
)

logger = logging.getLogger(__name__)


# ── Candidate models ──────────────────────────────────────────────────────────
def _build_candidate_models() -> dict[str, Any]:
    """
    Return a dict of sklearn-compatible classifiers to benchmark.

    Returns:
        Dict[model_name → unfitted estimator]

    Example:
        >>> models = _build_candidate_models()
        >>> 'XGBoost' in models
        True
    """
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED, solver="lbfgs"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, random_state=RANDOM_SEED,
            use_label_encoder=False, eval_metric="logloss",
            verbosity=0,
        ),
        "SVM": SVC(probability=True, kernel="rbf", random_state=RANDOM_SEED),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=500,
            random_state=RANDOM_SEED, early_stopping=True,
        ),
    }


def train_and_evaluate(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple[Any, dict[str, Any]]:
    """
    Benchmark all candidate models with 10-fold cross-validation,
    tune the best one with GridSearchCV, calibrate probabilities,
    save all artifacts, and return the final model + metrics.

    Args:
        X_train: Scaled training features (n_samples, n_features).
        X_test:  Scaled test features.
        y_train: Training labels (0/1).
        y_test:  Test labels (0/1).

    Returns:
        Tuple of (calibrated_best_model, metrics_dict).

    Raises:
        RuntimeError: If all models fail to converge.

    Example:
        >>> model, metrics = train_and_evaluate(X_tr, X_te, y_tr, y_te)
        >>> metrics['roc_auc'] > 0.7
        True
    """
    candidates = _build_candidate_models()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    cv_results: dict[str, float] = {}

    # ── 1. Cross-validate every candidate ────────────────────────────────────
    for name, model in candidates.items():
        try:
            scores = cross_val_score(
                model, X_train, y_train, cv=cv,
                scoring="roc_auc", n_jobs=-1,
            )
            mean_auc = scores.mean()
            cv_results[name] = mean_auc
            logger.info(
                "CV ROC-AUC  %-22s  %.4f ± %.4f",
                name, mean_auc, scores.std(),
            )
        except Exception as exc:   # noqa: BLE001
            logger.warning("Model %s failed CV: %s", name, exc)

    if not cv_results:
        raise RuntimeError("All candidate models failed cross-validation.")

    best_name = max(cv_results, key=cv_results.__getitem__)
    logger.info("Best CV model: %s (AUC=%.4f)", best_name, cv_results[best_name])

    # ── 2. Tune best model if it is XGBoost ───────────────────────────────────
    best_base = candidates[best_name]
    if best_name == "XGBoost":
        logger.info("Running GridSearchCV for XGBoost …")
        grid = GridSearchCV(
            best_base, XGB_PARAM_GRID,
            cv=cv, scoring="roc_auc", n_jobs=-1, verbose=0,
        )
        try:
            grid.fit(X_train, y_train)
            best_base = grid.best_estimator_
            logger.info("Best XGB params: %s", grid.best_params_)
        except Exception as exc:   # noqa: BLE001
            logger.warning("GridSearch failed: %s — using default params.", exc)

    # ── 3. Calibrate probabilities (Platt scaling) ────────────────────────────
    # CalibratedClassifierCV wraps any estimator to produce reliable probabilities
    calibrated = CalibratedClassifierCV(best_base, method="sigmoid", cv=5)
    calibrated.fit(X_train, y_train)
    logger.info("Probability calibration done (Platt scaling, cv=5).")

    # ── 4. Evaluate on held-out test set ──────────────────────────────────────
    y_pred  = calibrated.predict(X_test)
    y_proba = calibrated.predict_proba(X_test)[:, 1]

    metrics: dict[str, Any] = {
        "best_model":   best_name,
        "cv_roc_auc":   {k: round(v, 4) for k, v in cv_results.items()},
        "roc_auc":      round(float(roc_auc_score(y_test, y_proba)), 4),
        "accuracy":     round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_score":     round(float(f1_score(y_test, y_pred)), 4),
        "brier_score":  round(float(brier_score_loss(y_test, y_proba)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred),
    }
    logger.info(
        "Test metrics — AUC=%.4f | Acc=%.4f | F1=%.4f | Brier=%.4f",
        metrics["roc_auc"], metrics["accuracy"],
        metrics["f1_score"], metrics["brier_score"],
    )

    # ── 5. Save artifacts ─────────────────────────────────────────────────────
    _save_artifacts(calibrated, metrics)

    return calibrated, metrics


def _save_artifacts(model: Any, metrics: dict[str, Any]) -> None:
    """
    Persist model, feature names, and metrics to disk.

    Args:
        model:   The trained calibrated classifier.
        metrics: Evaluation metrics dict.

    Example:
        >>> _save_artifacts(model, metrics)  # files written to MODEL_DIR
    """
    joblib.dump(model, MODEL_FILE)
    logger.info("Model saved → %s", MODEL_FILE)

    joblib.dump(FEATURE_COLS, FEATURE_NAMES_FILE)
    logger.info("Feature names saved → %s", FEATURE_NAMES_FILE)

    with open(METRICS_FILE, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Metrics saved → %s", METRICS_FILE)


def compute_global_shap(
    model: Any,
    X_train: np.ndarray,
    max_samples: int = 100,
) -> shap.Explanation | None:
    """
    Compute SHAP values for a global feature-importance summary.
    Uses TreeExplainer for tree models; falls back to KernelExplainer.

    Args:
        model:       Trained classifier (or CalibratedClassifierCV wrapper).
        X_train:     Training data to use as background for SHAP.
        max_samples: Subsample background for speed.

    Returns:
        shap.Explanation object, or None if SHAP computation fails.

    Example:
        >>> shap_exp = compute_global_shap(model, X_train)
        >>> shap_exp is not None
        True
    """
    # Unwrap calibration wrapper to access the underlying estimator
    base = _unwrap_estimator(model)

    # Subsample background data for speed on large datasets
    bg = X_train[:max_samples]

    try:
        if isinstance(base, (XGBClassifier, RandomForestClassifier)):
            explainer = shap.TreeExplainer(base)
        else:
            explainer = shap.KernelExplainer(
                lambda x: base.predict_proba(x)[:, 1], bg
            )

        shap_values = explainer(bg)
        logger.info("SHAP global explanation computed.")
        return shap_values

    except Exception as exc:   # noqa: BLE001
        logger.warning("SHAP global failed: %s", exc)
        return None


def compute_patient_shap(
    model: Any,
    patient_arr: np.ndarray,
    X_train: np.ndarray,
) -> shap.Explanation | None:
    """
    Compute SHAP waterfall values for a single patient row.

    Args:
        model:       Trained classifier.
        patient_arr: Shape (1, n_features) — scaled patient features.
        X_train:     Training data for SHAP background.

    Returns:
        shap.Explanation for the patient, or None on failure.

    Example:
        >>> exp = compute_patient_shap(model, patient_arr, X_train)
    """
    base = _unwrap_estimator(model)
    bg   = X_train[:50]   # Small background for speed

    try:
        if isinstance(base, (XGBClassifier, RandomForestClassifier)):
            explainer   = shap.TreeExplainer(base)
            shap_values = explainer(patient_arr)
        else:
            explainer   = shap.KernelExplainer(
                lambda x: base.predict_proba(x)[:, 1], bg
            )
            shap_values = explainer(patient_arr)

        logger.info("Patient SHAP computed.")
        return shap_values

    except Exception as exc:   # noqa: BLE001
        logger.warning("Patient SHAP failed: %s", exc)
        return None


def _unwrap_estimator(model: Any) -> Any:
    """
    Dig through CalibratedClassifierCV wrappers to return the raw estimator.

    Args:
        model: Possibly wrapped sklearn estimator.

    Returns:
        The innermost (base) estimator.

    Example:
        >>> base = _unwrap_estimator(calibrated_model)
    """
    # CalibratedClassifierCV stores calibrated_classifiers after fitting
    if hasattr(model, "calibrated_classifiers_"):
        inner = model.calibrated_classifiers_[0].estimator
        if hasattr(inner, "calibrated_classifiers_"):
            return _unwrap_estimator(inner)
        return inner
    return model