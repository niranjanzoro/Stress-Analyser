"""
tests/test_evaluation_consistency.py
--------------------------------------
Phase S5 tests: verify that evaluation metrics are consistent across
metadata.json files, evaluation_structured.json, and the API /api/metadata
endpoint.  No hardcoded accuracy strings are permitted in the HTML frontend.
"""

import json
import sys
from pathlib import Path

import pytest

from src.config import MODELS_DIR

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
FRONTEND_PATH = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
STRUCTURED_JSON = REPORTS_DIR / "evaluation_structured.json"


def _load_meta(target: str) -> dict:
    return json.loads((MODELS_DIR / target / "metadata.json").read_text(encoding="utf-8"))


def _load_structured() -> dict:
    return json.loads(STRUCTURED_JSON.read_text(encoding="utf-8"))


@pytest.mark.parametrize("target", ["stress", "burnout"])
def test_structured_json_matches_metadata(target):
    """evaluation_structured.json values must match metadata.json exactly."""
    meta = _load_meta(target)
    structured = _load_structured()
    s = structured[target]

    assert s["version"] == meta["version"]
    assert s["model_name"] == meta["model_name"]
    assert s["acceptance_status"] == meta["acceptance_status"]
    assert s["sklearn_version"] == meta["sklearn_version"]
    # Metrics
    assert abs(s["cv_f1_mean"] - meta["metrics"]["cv_f1_mean"]) < 1e-10
    assert abs(s["cv_f1_std"] - meta["metrics"]["cv_f1_std"]) < 1e-10
    assert abs(s["holdout_accuracy"] - meta["metrics"]["holdout_accuracy"]) < 1e-6
    assert abs(s["holdout_macro_f1"] - meta["metrics"]["holdout_macro_f1"]) < 1e-6
    for cls in meta["metrics"]["per_class_recall"]:
        assert abs(
            s["per_class_recall"][cls] - meta["metrics"]["per_class_recall"][cls]
        ) < 1e-6


@pytest.mark.parametrize("target", ["stress", "burnout"])
def test_stress_burnout_metadata_has_required_keys(target):
    """metadata.json must have all keys required by the structured evaluation."""
    meta = _load_meta(target)
    for key in ("version", "model_name", "acceptance_status", "sklearn_version", "metrics"):
        assert key in meta, f"Missing key '{key}' in {target}/metadata.json"
    for metric_key in ("cv_f1_mean", "cv_f1_std", "holdout_accuracy", "holdout_macro_f1"):
        assert metric_key in meta["metrics"], f"Missing metric '{metric_key}'"


def test_structured_json_exists():
    """reports/evaluation_structured.json must exist and be valid JSON."""
    assert STRUCTURED_JSON.is_file(), "evaluation_structured.json is missing"
    data = _load_structured()
    assert "stress" in data
    assert "burnout" in data


def test_frontend_has_no_hardcoded_accuracy_values():
    """
    The HTML frontend must not contain hardcoded model accuracy or F1 numbers.
    All metrics must be loaded dynamically from the API.
    Patterns checked: 4-decimal floats like 0.8455, 0.9026, 0.3240.
    """
    if not FRONTEND_PATH.is_file():
        pytest.skip("frontend/index.html not found")
    source = FRONTEND_PATH.read_text(encoding="utf-8")

    # These are the specific metric values from the saved models
    forbidden_literals = [
        "0.8455",  # stress holdout accuracy
        "0.8459",  # stress holdout macro-F1
        "0.9026",  # stress CV F1 mean
        "0.2778",  # burnout holdout accuracy
        "0.2794",  # burnout holdout macro-F1
        "0.3240",  # burnout CV F1 mean
    ]
    for literal in forbidden_literals:
        assert literal not in source, (
            f"Hardcoded metric literal '{literal}' found in frontend/index.html. "
            f"Metrics must be loaded from the API, not embedded in source."
        )


def test_acceptance_status_is_metadata_driven_in_frontend():
    """Frontend must not hardcode acceptance status strings."""
    if not FRONTEND_PATH.is_file():
        pytest.skip("frontend/index.html not found")
    source = FRONTEND_PATH.read_text(encoding="utf-8")
    # These exact status strings should not be hardcoded as JS string literals
    for forbidden in ('"ACCEPTED WITH LIMITATIONS"', '"EXPLORATORY"'):
        assert forbidden not in source, (
            f"Hardcoded acceptance status {forbidden!r} found in frontend source. "
            f"Use the API metadata endpoint instead."
        )
