"""
tests/test_model_loader.py
--------------------------
Tests for the single fail-closed model artifact loader.
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import pytest
import sklearn

from src.config import BURNOUT_CLASSES, BURNOUT_FEATURES, STRESS_CLASSES, STRESS_FEATURES
from src.loader import ModelNotReadyError, load_model_artifacts
from src.predictor import PredictorService


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _build_model_dir(
    tmp_path: Path,
    target: str,
    pipeline: Any,
    *,
    meta_overrides: Dict[str, Any] = None,
    pointer_overrides: Dict[str, Any] = None,
) -> Dict[str, str]:
    classes = STRESS_CLASSES if target == "stress" else BURNOUT_CLASSES
    features = STRESS_FEATURES if target == "stress" else BURNOUT_FEATURES
    target_dir = tmp_path / target
    target_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = target_dir / "pipeline.joblib"
    thresholds_path = target_dir / "thresholds.joblib"
    feature_names_path = target_dir / "feature_names.joblib"
    metadata_path = target_dir / "metadata.json"
    pointer_path = target_dir / "ACTIVE.json"

    joblib.dump(pipeline, artifact_path)
    joblib.dump({feature: {"p25": 0, "p75": 1} for feature in features}, thresholds_path)
    joblib.dump(list(features), feature_names_path)

    meta = {
        "version": "1.0.0",
        "classes": list(classes),
        "feature_order": list(features),
        "sklearn_version": str(sklearn.__version__),
        "artifact_sha256": _sha256(artifact_path),
        "acceptance_status": "TEST",
    }
    meta.update(meta_overrides or {})
    _write_json(metadata_path, meta)

    pointer = {
        "schema_version": 1,
        "target": target,
        "version": "1.0.0",
        "artifact_path": "pipeline.joblib",
        "metadata_path": "metadata.json",
        "artifact_sha256": _sha256(artifact_path),
        "promoted_at_utc": "2026-11-30T00:00:00Z",
        "previous_version": None,
    }
    pointer.update(pointer_overrides or {})
    _write_json(pointer_path, pointer)

    return {
        "thresholds": _sha256(thresholds_path),
        "feature_names": _sha256(feature_names_path),
    }


def test_valid_loader_returns_all_artifacts(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(tmp_path, "stress", stress_pipeline_fitted[0])
    loaded = load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)

    assert loaded["pipeline"] is stress_pipeline_fitted[0] or loaded["pipeline"] is not None
    assert loaded["meta"]["version"] == "1.0.0"
    assert loaded["feature_names"] == STRESS_FEATURES
    assert set(loaded["thresholds"]) == set(STRESS_FEATURES)


def test_valid_loader_burnout(tmp_path, burnout_pipeline_fitted):
    companion_hashes = _build_model_dir(tmp_path, "burnout", burnout_pipeline_fitted[0])
    loaded = load_model_artifacts("burnout", tmp_path, companion_sha256=companion_hashes)

    assert loaded["meta"]["classes"] == BURNOUT_CLASSES
    assert loaded["meta"]["feature_order"] == BURNOUT_FEATURES
    assert loaded["feature_names"] == BURNOUT_FEATURES


def test_missing_pointer_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(tmp_path, "stress", stress_pipeline_fitted[0])
    (tmp_path / "stress" / "ACTIVE.json").unlink()

    with pytest.raises(ModelNotReadyError, match="ACTIVE.json"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_invalid_pointer_json_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(tmp_path, "stress", stress_pipeline_fitted[0])
    (tmp_path / "stress" / "ACTIVE.json").write_text("{", encoding="utf-8")

    with pytest.raises(ModelNotReadyError, match="not valid JSON"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


@pytest.mark.parametrize(
    "overrides, expected",
    [
        ({"schema_version": 2}, "schema_version"),
        ({"target": "burnout"}, "target"),
        ({"version": None}, "version"),
        ({"artifact_sha256": "0"}, "artifact_sha256"),
        ({"promoted_at_utc": "not-a-time"}, "promoted_at_utc"),
        ({"previous_version": ""}, "previous_version"),
    ],
)
def test_invalid_pointer_values_fail_closed(tmp_path, stress_pipeline_fitted, overrides, expected):
    companion_hashes = _build_model_dir(tmp_path, "stress", stress_pipeline_fitted[0], pointer_overrides=overrides)

    with pytest.raises(ModelNotReadyError, match=expected):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_pointer_missing_and_extra_keys_fail_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(tmp_path, "stress", stress_pipeline_fitted[0])
    pointer_path = tmp_path / "stress" / "ACTIVE.json"

    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer.pop("version")
    _write_json(pointer_path, pointer)
    with pytest.raises(ModelNotReadyError, match="missing required keys"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)

    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    pointer["version"] = "1.0.0"
    pointer["unexpected"] = True
    _write_json(pointer_path, pointer)
    with pytest.raises(ModelNotReadyError, match="unknown keys"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


@pytest.mark.parametrize("bad_path_kind", ["relative", "absolute"])
def test_unsafe_artifact_path_fails_closed(tmp_path, stress_pipeline_fitted, bad_path_kind):
    bad_path = "../outside.joblib" if bad_path_kind == "relative" else str(tmp_path / "outside.joblib")
    companion_hashes = _build_model_dir(
        tmp_path,
        "stress",
        stress_pipeline_fitted[0],
        pointer_overrides={"artifact_path": bad_path},
    )

    with pytest.raises(ModelNotReadyError, match="safe relative path"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_missing_artifact_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(tmp_path, "stress", stress_pipeline_fitted[0])
    (tmp_path / "stress" / "pipeline.joblib").unlink()

    with pytest.raises(ModelNotReadyError, match="missing or is not a regular file"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_artifact_checksum_mismatch_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(tmp_path, "stress", stress_pipeline_fitted[0])
    artifact_path = tmp_path / "stress" / "pipeline.joblib"
    with artifact_path.open("ab") as fh:
        fh.write(b"tampered")

    with pytest.raises(ModelNotReadyError, match="Artifact SHA-256 mismatch"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_metadata_checksum_mismatch_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(
        tmp_path,
        "stress",
        stress_pipeline_fitted[0],
        meta_overrides={"artifact_sha256": "0" * 64},
    )

    with pytest.raises(ModelNotReadyError, match="between pointer and metadata"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_metadata_version_mismatch_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(
        tmp_path,
        "stress",
        stress_pipeline_fitted[0],
        meta_overrides={"version": "9.9.9"},
    )

    with pytest.raises(ModelNotReadyError, match="version does not match"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_sklearn_version_mismatch_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(
        tmp_path,
        "stress",
        stress_pipeline_fitted[0],
        meta_overrides={"sklearn_version": "0.0.0"},
    )

    with pytest.raises(ModelNotReadyError, match="scikit-learn version mismatch"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_companion_checksum_mismatch_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(tmp_path, "stress", stress_pipeline_fitted[0])
    companion_hashes["thresholds"] = "0" * 64

    with pytest.raises(ModelNotReadyError, match="SHA-256 mismatch for thresholds.joblib"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_metadata_feature_order_mismatch_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(
        tmp_path,
        "stress",
        stress_pipeline_fitted[0],
        meta_overrides={"feature_order": list(reversed(STRESS_FEATURES))},
    )

    with pytest.raises(ModelNotReadyError, match="feature_order"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_metadata_class_mapping_mismatch_fails_closed(tmp_path, stress_pipeline_fitted):
    companion_hashes = _build_model_dir(
        tmp_path,
        "stress",
        stress_pipeline_fitted[0],
        meta_overrides={"classes": list(reversed(STRESS_CLASSES))},
    )

    with pytest.raises(ModelNotReadyError, match="class mapping"):
        load_model_artifacts("stress", tmp_path, companion_sha256=companion_hashes)


def test_failed_loader_produces_no_fallback_prediction(tmp_path):
    service = PredictorService(tmp_path)

    assert service.health_status() == {
        "status": "degraded",
        "models_ready": {"stress": False, "burnout": False},
    }
    assert service.models["stress"]["pipeline"] is None
    assert service.models["burnout"]["pipeline"] is None
    with pytest.raises(ModelNotReadyError):
        service.predict_stress({})
    with pytest.raises(ModelNotReadyError):
        service.predict_burnout({})
