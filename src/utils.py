"""Shared utilities for paths, I/O, and risk classification."""

import os
from pathlib import Path

import joblib

# Project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw_data.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed_data.csv"

MODELS_DIR = PROJECT_ROOT / "models"
TRAINED_MODEL_PATH = MODELS_DIR / "trained_model.pkl"
ENCODERS_PATH = MODELS_DIR / "encoders.pkl"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.pkl"
NEIGHBOURHOODS_PATH = MODELS_DIR / "neighbourhoods.pkl"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
REPORTS_DIR = OUTPUTS_DIR / "reports"


def ensure_dirs():
    """Create required project directories if they do not exist."""
    for path in [DATA_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def get_risk_level(probability: float) -> str:
    """
    Map no-show probability to risk category.

    Low: 0-30%, Medium: 30-70%, High: 70-100%
    """
    if probability < 0.30:
        return "Low"
    if probability < 0.70:
        return "Medium"
    return "High"


def save_artifact(obj, path: Path):
    """Save a Python object with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_artifact(path: Path):
    """Load a joblib artifact."""
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found: {path}")
    return joblib.load(path)
