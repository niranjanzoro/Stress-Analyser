"""
tests/test_acceptance_and_reliability.py
----------------------------------------
Phase 4 tests for acceptance gate logic, SHA-256 / feature-order metadata
validation (refusal to serve mismatched artifacts), OOD rejection, and
honest exploratory reporting for burnout.
"""

import json
import shutil
import sys
from pathlib import Path

import pytest

from src.acceptance import evaluate_acceptance, validate_model_metadata
from src.config import MODELS_DIR, STRESS_FEATURES, STRESS_META_PATH, STRESS_PIPELINE_PATH
from src.loader import ModelNotReadyError, load_model_artifacts
from src.predictor import InputValidationError, PredictorService


def test_acceptance_gate_accepted():
    res = evaluate_acceptance(
        holdout_macro_f1=0.88,
        dummy_holdout_macro_f1=0.20,
        cv_f1_mean=0.89,
        cv_f1_std=0.02,
        dummy_cv_f1_mean=0.20,
        per_class_recall={"Low": 0.85, "Medium": 0.88, "High": 0.90},
        n_total=1000,
        leakage_clean=True,
        has_documented_limitations=False,
    )
    assert res["status"] == "ACCEPTED"
    assert res["is_exploratory"] is False


def test_acceptance_gate_accepted_with_limitations():
    res = evaluate_acceptance(
        holdout_macro_f1=0.8459,
        dummy_holdout_macro_f1=0.1678,
        cv_f1_mean=0.9003,
        cv_f1_std=0.0239,
        dummy_cv_f1_mean=0.1691,
        per_class_recall={"Low": 0.8108, "Medium": 0.8472, "High": 0.8784},
        n_total=1100,
        leakage_clean=True,
        has_documented_limitations=True,
        limitation_notes=["Benchmark provenance unknown."],
    )
    assert res["status"] == "ACCEPTED WITH LIMITATIONS"
    assert res["is_exploratory"] is False


def test_acceptance_gate_exploratory_on_small_sample_and_low_recall():
    res = evaluate_acceptance(
        holdout_macro_f1=0.2794,
        dummy_holdout_macro_f1=0.2051,
        cv_f1_mean=0.3667,
        cv_f1_std=0.0735,
        dummy_cv_f1_mean=0.2093,
        per_class_recall={"Low": 0.25, "Moderate": 0.25, "High": 0.3333},
        n_total=90,
        leakage_clean=True,
    )
    assert res["status"] == "EXPLORATORY"
    assert res["is_exploratory"] is True


def test_acceptance_gate_rejected_on_leakage_or_weak_large_sample():
    res = evaluate_acceptance(
        holdout_macro_f1=0.25,
        dummy_holdout_macro_f1=0.20,
        cv_f1_mean=0.25,
        cv_f1_std=0.03,
        dummy_cv_f1_mean=0.20,
        per_class_recall={"Low": 0.80, "Medium": 0.10, "High": 0.20},
        n_total=500,
        leakage_clean=True,
    )
    assert res["status"] == "REJECTED"
    assert res["is_exploratory"] is True


def _copy_active_model(tmp_path, target):
    target_dir = tmp_path / target
    target_dir.mkdir()
    for name in ("ACTIVE.json", "pipeline.joblib", "metadata.json", "thresholds.joblib", "feature_names.joblib"):
        shutil.copy2(MODELS_DIR / target / name, target_dir / name)
    return target_dir


def test_metadata_sha256_mismatch_refuses_to_serve(tmp_path):
    meta = json.loads(STRESS_META_PATH.read_text(encoding="utf-8"))
    meta["artifact_sha256"] = "0" * 64

    ok, reason = validate_model_metadata(STRESS_PIPELINE_PATH, meta, STRESS_FEATURES)
    assert not ok
    assert "SHA-256 mismatch" in reason

    target_dir = _copy_active_model(tmp_path, "stress")
    (target_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ModelNotReadyError, match="SHA-256 mismatch"):
        load_model_artifacts("stress", tmp_path)


def test_metadata_feature_order_mismatch_refuses_to_serve():
    meta = json.loads(STRESS_META_PATH.read_text(encoding="utf-8"))
    meta["feature_order"] = list(reversed(STRESS_FEATURES))
    ok, reason = validate_model_metadata(STRESS_PIPELINE_PATH, meta, STRESS_FEATURES)
    assert not ok
    assert "feature_order" in reason


def test_predictor_service_loads_valid_models_and_flags_burnout_exploratory():
    svc = PredictorService()
    health = svc.health_status()
    assert health["models_ready"]["stress"] is True
    assert health["models_ready"]["burnout"] is True

    burnout_res = svc.predict_burnout({
        "age": 21, "sleep_hours": 6.0, "study_hours": 9.0, "screen_time_hrs": 7.0,
        "attendance_pct": 80, "physical_activity_days": 2, "caffeine_per_day": 3,
        "academic_workload": 4, "exam_pressure": 4, "social_support": 3,
        "year_of_study": 3, "field_of_study": "Engineering / Technology", "gender": "Female",
    })
    assert burnout_res["is_exploratory"] is True
    assert burnout_res["acceptance_status"] == "EXPLORATORY"
    assert len(burnout_res["acceptance_reasons"]) >= 1
    assert "certainty" in burnout_res["probability_note"].lower()


def test_predictor_rejects_ood_inputs():
    svc = PredictorService()
    with pytest.raises(InputValidationError):
        svc.predict_stress({k: 999 for k in STRESS_FEATURES})
