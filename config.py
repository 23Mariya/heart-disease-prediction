"""
config.py
─────────
Central configuration for the Heart Disease Prediction project.
All constants are loaded from the .env file (or OS environment).
Never hardcode paths or hyper-parameters elsewhere — import from here.

Usage:
    from config import DATA_PATH, MODEL_DIR, RANDOM_SEED
    from config import check_keys
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# ── Load .env file if it exists ───────────────────────────────────────────────
load_dotenv(dotenv_path=Path(".env"), override=False)

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_DIR: Path = Path(os.getenv("LOG_DIR", "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
# DATA_PATH: Path = Path(os.getenv("DATA_PATH", "data/heart.csv"))
# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_PATH: Path = Path(os.getenv("DATA_PATH", str(BASE_DIR / "data" / "heart.csv")))
MODEL_DIR: Path = Path(os.getenv("MODEL_DIR", "models"))
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Artifact filenames inside MODEL_DIR
MODEL_FILE: Path = MODEL_DIR / "best_model.pkl"
SCALER_FILE: Path = MODEL_DIR / "scaler.pkl"
FEATURE_NAMES_FILE: Path = MODEL_DIR / "feature_names.pkl"
METRICS_FILE: Path = MODEL_DIR / "metrics.json"

# ── Data constants ─────────────────────────────────────────────────────────────
# Only these columns are used (mentor-specified subset, no 'ca' or 'thal')
REQUIRED_COLS: list[str] = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "target",
]

TARGET_COL: str = "target"

# Features fed to the model (REQUIRED_COLS minus target)
FEATURE_COLS: list[str] = [c for c in REQUIRED_COLS if c != TARGET_COL]

# ── Numeric vs. categorical split ─────────────────────────────────────────────
NUMERIC_COLS: list[str] = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_COLS: list[str] = ["sex", "cp", "fbs", "restecg", "exang", "slope"]

# ── Training hyper-parameters ─────────────────────────────────────────────────
RANDOM_SEED: int = int(os.getenv("RANDOM_SEED", 42))
TEST_SIZE: float = float(os.getenv("TEST_SIZE", 0.2))
CV_FOLDS: int = int(os.getenv("CV_FOLDS", 10))

# ── XGBoost grid (kept small for college hardware) ───────────────────────────
XGB_PARAM_GRID: dict = {
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [100, 200],
    "subsample": [0.8, 1.0],
}

# ── UI display labels (maps raw feature name → human-readable label) ──────────
FEATURE_LABELS: dict[str, str] = {
    "age":     "Age (years)",
    "sex":     "Sex",
    "cp":      "Chest Pain Type",
    "trestbps":"Resting Blood Pressure (mm Hg)",
    "chol":    "Serum Cholesterol (mg/dl)",
    "fbs":     "Fasting Blood Sugar > 120 mg/dl",
    "restecg": "Resting ECG Results",
    "thalach": "Max Heart Rate Achieved (bpm)",
    "exang":   "Exercise-Induced Angina",
    "oldpeak": "ST Depression (Oldpeak)",
    "slope":   "Slope of Peak ST Segment",
}

# ── Categorical encoding maps (raw integer → human label) ────────────────────
SEX_MAP: dict[int, str]     = {0: "Female", 1: "Male"}
CP_MAP: dict[int, str]      = {
    0: "Typical Angina", 1: "Atypical Angina",
    2: "Non-Anginal Pain", 3: "Asymptomatic",
}
FBS_MAP: dict[int, str]     = {0: "No (≤120 mg/dl)", 1: "Yes (>120 mg/dl)"}
RESTECG_MAP: dict[int, str] = {
    0: "Normal",
    1: "ST-T Wave Abnormality",
    2: "Left Ventricular Hypertrophy",
}
EXANG_MAP: dict[int, str]   = {0: "No", 1: "Yes"}
SLOPE_MAP: dict[int, str]   = {0: "Upsloping", 1: "Flat", 2: "Downsloping"}

# ── Risk thresholds (probability → label) ────────────────────────────────────
RISK_LOW_THRESHOLD: float    = 0.35
RISK_HIGH_THRESHOLD: float   = 0.65


def check_keys() -> bool:
    """
    Verify that all required project paths and configuration values are
    properly set before the application starts.

    Returns:
        True if everything is valid; raises EnvironmentError otherwise.

    Example:
        >>> from config import check_keys
        >>> check_keys()
        True
    """
    issues: list[str] = []

    # DATA_PATH parent directory must exist (file itself created later)
    if not DATA_PATH.parent.exists():
        issues.append(f"DATA_PATH parent directory not found: {DATA_PATH.parent}")

    # MODEL_DIR must be writable
    if not MODEL_DIR.exists():
        try:
            MODEL_DIR.mkdir(parents=True)
        except OSError as exc:
            issues.append(f"Cannot create MODEL_DIR: {exc}")

    # Seed must be a non-negative integer
    if RANDOM_SEED < 0:
        issues.append(f"RANDOM_SEED must be >= 0, got {RANDOM_SEED}")

    # TEST_SIZE must be between 0 and 1
    if not (0.0 < TEST_SIZE < 1.0):
        issues.append(f"TEST_SIZE must be in (0, 1), got {TEST_SIZE}")

    # CV_FOLDS must be at least 2
    if CV_FOLDS < 2:
        issues.append(f"CV_FOLDS must be >= 2, got {CV_FOLDS}")

    if issues:
        msg = "Configuration errors:\n" + "\n".join(f"  • {i}" for i in issues)
        logger.error(msg)
        raise EnvironmentError(msg)

    logger.info("check_keys() passed — all configuration values are valid.")
    return True


# ── Run quick sanity-check when executed directly ─────────────────────────────
if __name__ == "__main__":
    result = check_keys()
    print(f"check_keys() → {result}")