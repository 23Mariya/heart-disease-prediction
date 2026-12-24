"""
utils/validator.py
──────────────────
Validates raw user inputs from the Streamlit form before they are
passed to the model.  Returns structured error messages that the UI
can display with st.error().

WHY THIS FILE EXISTS:
    Keeps validation logic testable and separate from UI code.
    Without this, invalid inputs silently produce nonsense predictions.
"""

import logging
from dataclasses import dataclass, field

from config import FEATURE_COLS

logger = logging.getLogger(__name__)


# ── Valid ranges for each clinical feature ─────────────────────────────────────
FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "age":     (1,   120),
    "sex":     (0,   1),
    "cp":      (0,   3),
    "trestbps":(50,  250),   # resting blood pressure mm Hg
    "chol":    (100, 600),   # serum cholesterol mg/dl
    "fbs":     (0,   1),
    "restecg": (0,   2),
    "thalach": (50,  250),   # max heart rate bpm
    "exang":   (0,   1),
    "oldpeak": (0.0, 10.0),  # ST depression
    "slope":   (0,   2),
}


@dataclass
class ValidationResult:
    """
    Holds the outcome of validating patient input.

    Attributes:
        valid:  True if all checks passed.
        errors: List of human-readable error strings.
    """
    valid:  bool        = True
    errors: list[str]   = field(default_factory=list)

    def add_error(self, msg: str) -> None:
        """Append an error and mark result as invalid."""
        self.valid = False
        self.errors.append(msg)


def validate_patient_input(patient_dict: dict[str, float]) -> ValidationResult:
    """
    Validate a patient feature dictionary against clinical ranges.

    Args:
        patient_dict: Dict mapping feature name → numeric value.
                      Keys must be a subset of FEATURE_COLS.

    Returns:
        ValidationResult with .valid and .errors populated.

    Example:
        >>> result = validate_patient_input({"age": 55, "sex": 1, ...})
        >>> result.valid
        True
    """
    result = ValidationResult()

    # ── 1. All required features must be present ───────────────────────────────
    for col in FEATURE_COLS:
        if col not in patient_dict:
            result.add_error(f"Missing required field: '{col}'")

    if not result.valid:
        # No point range-checking if fields are missing
        return result

    # ── 2. Each value must be within the clinically acceptable range ───────────
    for col, value in patient_dict.items():
        if col not in FEATURE_RANGES:
            continue   # Skip unknown keys silently

        lo, hi = FEATURE_RANGES[col]
        try:
            val = float(value)
        except (TypeError, ValueError):
            result.add_error(f"'{col}' must be numeric (got {value!r})")
            continue

        if not (lo <= val <= hi):
            result.add_error(
                f"'{col}' value {val} is out of range [{lo}, {hi}]."
            )

    # ── 3. Domain-specific cross-field checks ─────────────────────────────────
    age     = float(patient_dict.get("age", 0))
    thalach = float(patient_dict.get("thalach", 0))

    # Max heart rate typically bounded by 220 - age (± 20 bpm allowance)
    expected_max_hr = 220 - age
    if thalach > expected_max_hr + 20:
        result.add_error(
            f"Max heart rate ({thalach:.0f} bpm) is unusually high "
            f"for age {age:.0f} (expected ≤ {expected_max_hr + 20:.0f})."
        )

    if result.valid:
        logger.info("Patient input validation PASSED.")
    else:
        logger.warning("Patient input validation FAILED: %s", result.errors)

    return result