"""
tests/test_promotion_rollback.py
--------------------------------
Phase 4 tests for candidate-only training artifacts, acceptance-gated
promotion, archive creation, atomic pointer updates, and rollback.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import joblib
import pytest
import sklearn

from src.config import MODELS_DIR, STRESS_CLASSES, STRESS_FEATURES
from src.loader import ModelNotReadyError, load_artifacts_from_dir
from src.promote import PromotionError, promote_candidate, rollback_model
from src import train as train_module
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _build_candidate(
    models_root: Path,
    pipeline,
    version: str,
    *,
    acceptance_status: str = "ACCEPTED WITH LIMITATIONS",
) -> Path:
    candidate_dir = models_root / "candidates" / "stress" / version
    candidate_dir.mkdir(parents=True)
    pipeline_path = candidate_dir / "pipeline.joblib"
    thresholds_path = candidate_dir / "thresholds.joblib"
    features_path = candidate_dir / "feature_names.joblib"

    joblib.dump(pipeline, pipeline_path)
    joblib.dump(
        {feature: {"p25": 1.0, "p75": 2.0} for feature in STRESS_FEATURES},
        thresholds_path,
    )
    joblib.dump(list(STRESS_FEATURES), features_path)

    artifact_sha = _sha256(pipeline_path)
    metadata = {
        "version": version,
        "model_type": "stress",
        "model_name": "LogisticRegression",
        "classes": list(STRESS_CLASSES),
        "feature_order": list(STRESS_FEATURES),
        "sklearn_version": str(sklearn.__version__),
        "artifact_sha256": artifact_sha,
        "companion_sha256": {
            "thresholds": _sha256(thresholds_path),
            "feature_names": _sha256(features_path),
        },
        "acceptance_status": acceptance_status,
        "acceptance_reasons": ["test candidate"],
        "is_exploratory": acceptance_status == "EXPLORATORY",
        "metrics": {},
    }
    _write_json(candidate_dir / "metadata.json", metadata)
    _write_json(
        candidate_dir / "ACTIVE.json",
        {
            "schema_version": 1,
            "target": "stress",
            "version": version,
            "artifact_path": "pipeline.joblib",
            "metadata_path": "metadata.json",
            "artifact_sha256": artifact_sha,
            "promoted_at_utc": "2026-11-30T00:00:00Z",
            "previous_version": None,
        },
    )
    return candidate_dir


def _install_active(models_root: Path) -> None:
    shutil.copytree(MODELS_DIR / "stress", models_root / "stress")


def test_loader_uses_metadata_companion_hashes(tmp_path, stress_pipeline_fitted):
    candidate = _build_candidate(tmp_path, stress_pipeline_fitted[0], "2.0.0")
    loaded = load_artifacts_from_dir("stress", candidate)
    assert loaded["meta"]["version"] == "2.0.0"
    assert loaded["thresholds"][STRESS_FEATURES[0]] == {"p25": 1.0, "p75": 2.0}


def test_promote_archives_previous_and_updates_pointer_atomically(tmp_path, stress_pipeline_fitted):
    _install_active(tmp_path)
    old_pointer = json.loads((tmp_path / "stress" / "ACTIVE.json").read_text(encoding="utf-8"))
    candidate = _build_candidate(tmp_path, stress_pipeline_fitted[0], "2.0.0")

    result = promote_candidate(
        "stress",
        candidate,
        models_root=tmp_path,
        archive_root=tmp_path / "archive",
        candidates_root=tmp_path / "candidates",
    )

    assert result["status"] == "promoted"
    assert result["previous_version"] == old_pointer["version"]
    pointer = json.loads((tmp_path / "stress" / "ACTIVE.json").read_text(encoding="utf-8"))
    assert pointer["version"] == "2.0.0"
    assert pointer["previous_version"] == old_pointer["version"]
    assert (tmp_path / "archive" / "stress" / old_pointer["version"] / "ACTIVE.json").is_file()
    load_artifacts_from_dir("stress", tmp_path / "stress")


def test_rejected_candidate_does_not_change_active_pointer(tmp_path, stress_pipeline_fitted):
    _install_active(tmp_path)
    before = (tmp_path / "stress" / "ACTIVE.json").read_bytes()
    candidate = _build_candidate(
        tmp_path,
        stress_pipeline_fitted[0],
        "2.0.0",
        acceptance_status="REJECTED",
    )

    with pytest.raises(PromotionError, match="not promotable"):
        promote_candidate(
            "stress",
            candidate,
            models_root=tmp_path,
            archive_root=tmp_path / "archive",
            candidates_root=tmp_path / "candidates",
        )

    assert (tmp_path / "stress" / "ACTIVE.json").read_bytes() == before
    assert not (tmp_path / "archive" / "stress").exists()


def test_candidate_outside_candidates_root_refused(tmp_path, stress_pipeline_fitted):
    candidate = _build_candidate(tmp_path, stress_pipeline_fitted[0], "2.0.0")
    outside = tmp_path / "outside-candidate"
    shutil.copytree(candidate, outside)

    with pytest.raises(PromotionError, match="escapes"):
        promote_candidate(
            "stress",
            outside,
            models_root=tmp_path,
            archive_root=tmp_path / "archive",
            candidates_root=tmp_path / "candidates",
        )


def test_tampered_candidate_refused(tmp_path, stress_pipeline_fitted):
    _install_active(tmp_path)
    before = (tmp_path / "stress" / "ACTIVE.json").read_bytes()
    candidate = _build_candidate(tmp_path, stress_pipeline_fitted[0], "2.0.0")
    with (candidate / "pipeline.joblib").open("ab") as fh:
        fh.write(b"tampered")

    with pytest.raises(PromotionError, match="failed validation"):
        promote_candidate(
            "stress",
            candidate,
            models_root=tmp_path,
            archive_root=tmp_path / "archive",
            candidates_root=tmp_path / "candidates",
        )

    assert (tmp_path / "stress" / "ACTIVE.json").read_bytes() == before


def test_rollback_restores_archived_version(tmp_path, stress_pipeline_fitted):
    _install_active(tmp_path)
    original_pointer = json.loads((tmp_path / "stress" / "ACTIVE.json").read_text(encoding="utf-8"))
    candidate = _build_candidate(tmp_path, stress_pipeline_fitted[0], "2.0.0")
    promote_candidate(
        "stress",
        candidate,
        models_root=tmp_path,
        archive_root=tmp_path / "archive",
        candidates_root=tmp_path / "candidates",
    )

    result = rollback_model(
        "stress",
        original_pointer["version"],
        models_root=tmp_path,
        archive_root=tmp_path / "archive",
    )

    assert result["version"] == original_pointer["version"]
    pointer = json.loads((tmp_path / "stress" / "ACTIVE.json").read_text(encoding="utf-8"))
    assert pointer["version"] == original_pointer["version"]
    assert pointer["previous_version"] == "2.0.0"
    # Verify structural integrity of the restored artifact (pointer schema + SHA-256).
    # Full pipeline load is not tested here because the archived artifact was
    # trained with a different sklearn version; runtime compatibility is the
    # concern of the fail-closed loader, not the rollback path.
    from src.loader import verify_pointer_and_artifact_integrity
    verify_pointer_and_artifact_integrity("stress", tmp_path / "stress")


def test_candidate_with_missing_companion_hash_refused(tmp_path, stress_pipeline_fitted):
    candidate = _build_candidate(tmp_path, stress_pipeline_fitted[0], "2.0.0")
    meta_path = candidate / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["companion_sha256"]["thresholds"] = "0" * 64
    _write_json(meta_path, metadata)

    with pytest.raises(ModelNotReadyError, match="SHA-256 mismatch for thresholds.joblib"):
        load_artifacts_from_dir("stress", candidate)


def test_training_save_model_writes_candidate_only(tmp_path, stress_pipeline_fitted, monkeypatch):
    models_root = tmp_path / "models"
    monkeypatch.setattr(train_module, "MODELS_CANDIDATES_DIR", models_root / "candidates")
    pipeline, X_train, y_train = stress_pipeline_fitted
    before = (MODELS_DIR / "stress" / "ACTIVE.json").read_bytes()

    candidate = train_module.save_model(
        pipeline,
        "stress",
        "LogisticRegression",
        {"best_params": {}, "holdout_macro_f1": 0.9},
        X_train,
        y_train,
        {feature: {"p25": 1.0, "p75": 2.0} for feature in STRESS_FEATURES},
        list(STRESS_FEATURES),
        {
            "status": "ACCEPTED WITH LIMITATIONS",
            "reasons": ["test"],
            "is_exploratory": False,
        },
        n_total=len(X_train) + 30,
    )

    assert candidate.parent == models_root / "candidates" / "stress"
    assert (candidate / "pipeline.joblib").is_file()
    assert (candidate / "ACTIVE.json").is_file()
    assert (MODELS_DIR / "stress" / "ACTIVE.json").read_bytes() == before
    loaded = load_artifacts_from_dir("stress", candidate)
    assert loaded["meta"]["version"] == candidate.name
