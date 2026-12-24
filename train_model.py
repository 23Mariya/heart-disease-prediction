"""
train_model.py
──────────────
Run this ONCE before launching the Streamlit app:

    python train_model.py

It will:
  1. Load and clean the heart disease dataset
  2. Preprocess (scale + SMOTE)
  3. Benchmark 6 classifiers with 10-fold CV
  4. Tune the best model with GridSearchCV
  5. Calibrate probabilities
  6. Save artifacts to models/
  7. Save the scaler to models/scaler.pkl
  8. Print a training report

After this script completes successfully you will see:
    models/best_model.pkl
    models/scaler.pkl
    models/feature_names.pkl
    models/metrics.json
"""

import json
import logging
import sys
import time

import joblib
import numpy as np

from config import (
    check_keys, DATA_PATH, SCALER_FILE, FEATURE_NAMES_FILE,
    METRICS_FILE, MODEL_FILE, RANDOM_SEED,
)
from utils.document_loader import load_data, get_class_distribution
from utils.chunker import preprocess
from utils.embedder import train_and_evaluate, compute_global_shap

logger = logging.getLogger(__name__)


def main() -> None:
    """
    Full training pipeline: load → preprocess → train → evaluate → save.

    Exits with code 1 on any unrecoverable error so CI/CD pipelines
    can detect failures.
    """
    print("\n" + "═" * 60)
    print("  Heart Disease Prediction — Model Training")
    print("═" * 60 + "\n")

    # ── Step 0: Validate configuration ────────────────────────────────────────
    try:
        check_keys()
        print("✅  Config check passed.")
    except EnvironmentError as exc:
        print(f"❌  Config error: {exc}")
        sys.exit(1)

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    try:
        df = load_data(DATA_PATH)
        dist = get_class_distribution(df)
        print(f"✅  Dataset loaded: {df.shape[0]} rows × {df.shape[1]} cols")
        print(f"    Class distribution: {dist}")
    except FileNotFoundError as exc:
        print(f"❌  {exc}")
        sys.exit(1)
    except Exception as exc:   # noqa: BLE001
        print(f"❌  Unexpected error loading data: {exc}")
        logger.exception("Data loading failed.")
        sys.exit(1)

    # ── Step 2: Preprocess ────────────────────────────────────────────────────
    try:
        X_train, X_test, y_train, y_test, scaler = preprocess(df)
        print(
            f"✅  Preprocessing done: "
            f"X_train={X_train.shape} | X_test={X_test.shape}"
        )
    except Exception as exc:   # noqa: BLE001
        print(f"❌  Preprocessing failed: {exc}")
        logger.exception("Preprocessing failed.")
        sys.exit(1)

    # ── Step 3: Save scaler (app.py needs this separately) ────────────────────
    try:
        joblib.dump(scaler, SCALER_FILE)
        print(f"✅  Scaler saved → {SCALER_FILE}")
    except OSError as exc:
        print(f"❌  Could not save scaler: {exc}")
        sys.exit(1)

    # ── Step 4: Train and evaluate ────────────────────────────────────────────
    t0 = time.time()
    try:
        model, metrics = train_and_evaluate(X_train, X_test, y_train, y_test)
        elapsed = time.time() - t0
        print(f"\n✅  Training complete in {elapsed:.1f}s")
        print(f"    Best model    : {metrics['best_model']}")
        print(f"    Test ROC-AUC  : {metrics['roc_auc']:.4f}")
        print(f"    Test Accuracy : {metrics['accuracy']:.4f}")
        print(f"    F1 Score      : {metrics['f1_score']:.4f}")
        print(f"    Brier Score   : {metrics['brier_score']:.4f}")
        print()
        print("    CV ROC-AUC by model:")
        for name, auc in metrics["cv_roc_auc"].items():
            marker = "◀ best" if name == metrics["best_model"] else ""
            print(f"      {name:<25} {auc:.4f}  {marker}")
    except RuntimeError as exc:
        print(f"❌  Training failed: {exc}")
        sys.exit(1)
    except Exception as exc:   # noqa: BLE001
        print(f"❌  Unexpected training error: {exc}")
        logger.exception("Training failed.")
        sys.exit(1)

    # ── Step 5: SHAP global summary ───────────────────────────────────────────
    try:
        shap_exp = compute_global_shap(model, X_train)
        if shap_exp is not None:
            print("\n✅  SHAP global explanation computed.")
        else:
            print("\n⚠️   SHAP global explanation skipped (see logs).")
    except Exception as exc:   # noqa: BLE001
        print(f"⚠️   SHAP error (non-fatal): {exc}")

    # ── Step 6: Final summary ─────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  Artifacts saved:")
    for fpath in [MODEL_FILE, SCALER_FILE, FEATURE_NAMES_FILE, METRICS_FILE]:
        print(f"    {fpath}")
    print("─" * 60)
    print("\n🚀  Training complete! Now run:  streamlit run app.py\n")


if __name__ == "__main__":
    main()