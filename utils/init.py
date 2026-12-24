"""
utils/__init__.py
─────────────────
Convenience re-exports so callers can do:
    from utils import load_data, preprocess, train_and_evaluate

All heavy imports are lazy — the package itself is cheap to import.
"""

from utils.document_loader import load_data          # noqa: F401
from utils.chunker import preprocess                 # noqa: F401
from utils.embedder import train_and_evaluate        # noqa: F401
from utils.retriever import load_artifacts           # noqa: F401
from utils.validator import validate_patient_input   # noqa: F401

__all__ = [
    "load_data",
    "preprocess",
    "train_and_evaluate",
    "load_artifacts",
    "validate_patient_input",
]