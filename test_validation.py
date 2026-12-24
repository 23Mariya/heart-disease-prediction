"""
test_validation.py
──────────────────
5 unit tests covering: imports, config, chunking/preprocessing,
embedder model training, and end-to-end prediction.

Run with:
    python test_validation.py

All 5 tests should print PASS.
"""

import sys
import traceback
import numpy as np

PASS_COUNT = 0
FAIL_COUNT = 0


def _run(name: str, fn) -> None:
    """Execute a single test and report result."""
    global PASS_COUNT, FAIL_COUNT
    try:
        fn()
        print(f"  ✅  PASS  {name}")
        PASS_COUNT += 1
    except Exception as exc:   # noqa: BLE001
        print(f"  ❌  FAIL  {name}")
        print(f"           {type(exc).__name__}: {exc}")
        traceback.print_exc()
        FAIL_COUNT += 1


# ─────────────────────────────────────────────────────────────────────────────
#  TEST 1 — Imports
# ─────────────────────────────────────────────────────────────────────────────
def test_imports() -> None:
    """All project modules and key third-party packages should import cleanly."""
    import pandas           # noqa: F401
    import numpy            # noqa: F401
    import sklearn          # noqa: F401
    import xgboost          # noqa: F401
    import shap             # noqa: F401
    import streamlit        # noqa: F401
    import plotly           # noqa: F401
    import joblib           # noqa: F401

    import config           # noqa: F401
    from utils.document_loader import load_data        # noqa: F401
    from utils.chunker import preprocess               # noqa: F401
    from utils.embedder import train_and_evaluate      # noqa: F401
    from utils.retriever import artifacts_exist        # noqa: F401
    from utils.validator import validate_patient_input # noqa: F401


# ─────────────────────────────────────────────────────────────────────────────
#  TEST 2 — Config check_keys
# ─────────────────────────────────────────────────────────────────────────────
def test_config() -> None:
    """check_keys() must return True with valid configuration."""
    from config import check_keys, FEATURE_COLS, TARGET_COL, RANDOM_SEED

    result = check_keys()
    assert result is True, "check_keys() must return True"
    assert len(FEATURE_COLS) == 11, f"Expected 11 feature cols, got {len(FEATURE_COLS)}"
    assert TARGET_COL == "target", "TARGET_COL must be 'target'"
    assert RANDOM_SEED >= 0, "RANDOM_SEED must be non-negative"


# ─────────────────────────────────────────────────────────────────────────────
#  TEST 3 — Chunking / Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def test_chunking() -> None:
    """
    Preprocessing must:
    - Return 5-tuple (X_tr, X_te, y_tr, y_te, scaler)
    - X_train have 11 columns
    - Arrays be non-empty
    """
    from utils.document_loader import load_data
    from utils.chunker import preprocess
    from config import DATA_PATH, FEATURE_COLS

    df = load_data(DATA_PATH)
    assert df.shape[0] > 0, "DataFrame must be non-empty"

    X_tr, X_te, y_tr, y_te, scaler = preprocess(df)

    assert X_tr.shape[1] == len(FEATURE_COLS), (
        f"Expected {len(FEATURE_COLS)} features, got {X_tr.shape[1]}"
    )
    assert len(X_tr) > 0, "X_train must be non-empty"
    assert len(X_te) > 0, "X_test must be non-empty"
    assert set(np.unique(y_tr)).issubset({0, 1}), "y_train must contain only 0/1"
    assert scaler is not None, "Scaler must not be None"


# ─────────────────────────────────────────────────────────────────────────────
#  TEST 4 — Embedding (Model Training)
# ─────────────────────────────────────────────────────────────────────────────
def test_embedding() -> None:
    """
    train_and_evaluate must:
    - Return (model, metrics_dict)
    - metrics['roc_auc'] must be >= 0.5 (better than random)
    - Artifacts must be written to disk
    """
    from utils.document_loader import load_data
    from utils.chunker import preprocess
    from utils.embedder import train_and_evaluate
    from utils.retriever import artifacts_exist
    from config import DATA_PATH

    df = load_data(DATA_PATH)
    X_tr, X_te, y_tr, y_te, scaler = preprocess(df)

    model, metrics = train_and_evaluate(X_tr, X_te, y_tr, y_te)

    assert model is not None, "Model must not be None"
    assert "roc_auc" in metrics, "metrics must contain 'roc_auc'"
    assert metrics["roc_auc"] >= 0.5, (
        f"ROC-AUC {metrics['roc_auc']:.4f} < 0.5 — worse than random"
    )
    assert "best_model" in metrics, "metrics must contain 'best_model'"
    assert artifacts_exist(), "All artifact files must exist after training"


# ─────────────────────────────────────────────────────────────────────────────
#  TEST 5 — End-to-End Prediction
# ─────────────────────────────────────────────────────────────────────────────
def test_end_to_end() -> None:
    """
    Full pipeline:
    - Load artifacts
    - Validate a sample patient
    - Scale and predict
    - Probability must be in [0, 1]
    - Validation must pass for a valid patient and fail for an invalid one
    """
    from utils.retriever import load_artifacts
    from utils.chunker import scale_single_patient
    from utils.validator import validate_patient_input

    model, scaler, feature_names, metrics = load_artifacts()

    # Valid patient
    valid_patient = {
        "age": 55.0, "sex": 1.0, "cp": 0.0, "trestbps": 140.0,
        "chol": 230.0, "fbs": 0.0, "restecg": 1.0, "thalach": 150.0,
        "exang": 0.0, "oldpeak": 2.5, "slope": 1.0,
    }

    v_result = validate_patient_input(valid_patient)
    assert v_result.valid, f"Valid patient failed validation: {v_result.errors}"

    patient_arr = scale_single_patient(valid_patient, scaler)
    prob = float(model.predict_proba(patient_arr)[0][1])
    assert 0.0 <= prob <= 1.0, f"Probability out of range: {prob}"

    # Invalid patient (age out of range)
    invalid_patient = {**valid_patient, "age": 999.0}
    inv_result = validate_patient_input(invalid_patient)
    assert not inv_result.valid, "Invalid patient should fail validation"
    assert len(inv_result.errors) > 0, "Should have at least one error message"


# ─────────────────────────────────────────────────────────────────────────────
#  RUNNER
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "═" * 55)
    print("  Heart Disease Prediction — Test Suite")
    print("═" * 55 + "\n")

    _run("1. Imports",              test_imports)
    _run("2. Config check_keys()",  test_config)
    _run("3. Chunking/Preprocess",  test_chunking)
    _run("4. Embedding/Training",   test_embedding)
    _run("5. End-to-End Predict",   test_end_to_end)

    print()
    print(f"  Results: {PASS_COUNT} PASS  |  {FAIL_COUNT} FAIL")
    print("═" * 55 + "\n")

    # Exit code 1 if any test failed (useful for CI)
    sys.exit(0 if FAIL_COUNT == 0 else 1)