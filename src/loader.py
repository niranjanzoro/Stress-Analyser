"""
loader.py
---------
Fail-closed model artifact loader.

This module is the SINGLE entry point for loading trained model artifacts.
It is used by src/predictor.py and all tests that need model state.

Validation checks (in order):
  1. ACTIVE.json exists and is valid JSON with no duplicate keys.
  2. schema_version == 1.
  3. All required pointer keys are present and no unknown keys are present.
  4. Pointer fields have the documented types and formats.
  5. target matches the directory the pointer lives in.
  6. artifact_path and metadata_path resolve inside models/<target>/, with no
     absolute paths, ".." segments, or symlinks escaping that directory.
  7. Both referenced files exist and are regular files.
  8. Metadata JSON is valid, has required keys, and its fields are consistent
     with the pointer and configured classes/feature order.
  9. SHA-256 of the artifact equals the pointer hash and metadata hash.
 10. Installed scikit-learn version exactly equals metadata["sklearn_version"].
  11. Companion thresholds.joblib and feature_names.joblib exist and match
      their trusted SHA-256 values (metadata, explicit override, or config)
      before deserialization.
  12. Loaded pipeline and companions have the expected types and label mapping.

Any check failure raises ModelNotReadyError. No prediction is returned and no
filesystem path, stack trace, or raw exception text is exposed to callers.
"""

import hashlib
import json
import logging
import os
import re
import warnings
from datetime import datetime, timedelta
from numbers import Real
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Mapping, Optional

import joblib
import sklearn
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from .config import (
    BURNOUT_CLASSES,
    BURNOUT_FEATURES,
    COMPANION_SHA256,
    STRESS_CLASSES,
    STRESS_FEATURES,
)

logger = logging.getLogger(__name__)

SUPPORTED_SCHEMA_VERSION = 1
SUPPORTED_TARGETS = ("stress", "burnout")

REQUIRED_POINTER_KEYS = {
    "schema_version",
    "target",
    "version",
    "artifact_path",
    "metadata_path",
    "artifact_sha256",
    "promoted_at_utc",
    "previous_version",
}

REQUIRED_METADATA_KEYS = {
    "version",
    "classes",
    "feature_order",
    "sklearn_version",
    "artifact_sha256",
    "acceptance_status",
}

EXPECTED_CLASSES = {
    "stress": list(STRESS_CLASSES),
    "burnout": list(BURNOUT_CLASSES),
}

EXPECTED_FEATURES = {
    "stress": list(STRESS_FEATURES),
    "burnout": list(BURNOUT_FEATURES),
}

COMPANION_NAMES = ("thresholds", "feature_names")

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ModelNotReadyError(RuntimeError):
    """Raised when a model artifact cannot be loaded safely."""


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _valid_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _no_duplicate_keys(pairs: List[Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _read_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys)
    except (OSError, UnicodeError, ValueError):
        raise ModelNotReadyError(f"{label} is not valid JSON.") from None
    if not isinstance(data, dict):
        raise ModelNotReadyError(f"{label} must be a JSON object.")
    return data


def _resolve_safe(base_dir: Path, rel: Any, label: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ModelNotReadyError(f"{label} must be a non-empty relative path.")
    windows_path = PureWindowsPath(rel)
    if os.path.isabs(rel) or windows_path.drive or windows_path.root or ".." in Path(rel).parts:
        raise ModelNotReadyError(f"{label} must be a safe relative path inside the model directory.")
    candidate = (base_dir / rel).resolve()
    base_resolved = base_dir.resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError:
        raise ModelNotReadyError(f"{label} escapes the model directory.") from None
    return candidate


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise ModelNotReadyError(f"{label} is missing or is not a regular file.")


def _require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ModelNotReadyError(f"{label} must be a non-empty string.")
    return value


def _validate_timestamp(value: Any) -> None:
    value = _require_string(value, "promoted_at_utc")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ModelNotReadyError("promoted_at_utc must be an ISO-8601 UTC timestamp.") from None
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ModelNotReadyError("promoted_at_utc must be an ISO-8601 UTC timestamp.")


def _validate_pointer(pointer: Dict[str, Any], target: str) -> None:
    schema_version = pointer.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != SUPPORTED_SCHEMA_VERSION:
        raise ModelNotReadyError(f"Unsupported ACTIVE.json schema_version; expected {SUPPORTED_SCHEMA_VERSION}.")

    missing = REQUIRED_POINTER_KEYS - pointer.keys()
    if missing:
        raise ModelNotReadyError(f"ACTIVE.json missing required keys: {sorted(missing)}.")
    extra = set(pointer.keys()) - REQUIRED_POINTER_KEYS
    if extra:
        raise ModelNotReadyError(f"ACTIVE.json has unknown keys: {sorted(extra)}.")

    if pointer["target"] != target:
        raise ModelNotReadyError("ACTIVE.json target does not match the model directory.")
    _require_string(pointer["version"], "version")
    if not _valid_sha256(pointer["artifact_sha256"]):
        raise ModelNotReadyError("ACTIVE.json artifact_sha256 must be 64 lowercase hex characters.")
    _validate_timestamp(pointer["promoted_at_utc"])

    previous_version = pointer["previous_version"]
    if previous_version is not None:
        _require_string(previous_version, "previous_version")


def _validate_metadata(meta: Dict[str, Any], pointer: Dict[str, Any], target: str) -> None:
    missing = REQUIRED_METADATA_KEYS - meta.keys()
    if missing:
        raise ModelNotReadyError(f"Metadata missing required keys: {sorted(missing)}.")

    _require_string(meta["version"], "metadata version")
    if meta["version"] != pointer["version"]:
        raise ModelNotReadyError("ACTIVE.json version does not match metadata version.")

    if not isinstance(meta["classes"], list) or not all(isinstance(c, str) and c for c in meta["classes"]):
        raise ModelNotReadyError("Metadata classes must be a non-empty list of strings.")
    if meta["classes"] != EXPECTED_CLASSES[target]:
        raise ModelNotReadyError("Metadata class mapping does not match the configured label order.")

    feature_order = meta["feature_order"]
    if not isinstance(feature_order, list) or not all(isinstance(f, str) and f for f in feature_order):
        raise ModelNotReadyError("Metadata feature_order must be a non-empty list of strings.")
    if feature_order != EXPECTED_FEATURES[target]:
        raise ModelNotReadyError("Metadata feature_order does not match the configured feature order.")

    _require_string(meta["sklearn_version"], "metadata sklearn_version")
    _require_string(meta["acceptance_status"], "metadata acceptance_status")
    if not _valid_sha256(meta["artifact_sha256"]):
        raise ModelNotReadyError("Metadata artifact_sha256 must be 64 lowercase hex characters.")
    if meta["artifact_sha256"] != pointer["artifact_sha256"]:
        raise ModelNotReadyError("Artifact SHA-256 mismatch between pointer and metadata.")

    if "companion_sha256" in meta:
        _validate_companion_hashes(meta["companion_sha256"])


def _validate_pipeline(pipeline: Any, target: str) -> None:
    if not isinstance(pipeline, Pipeline):
        raise ModelNotReadyError("Pipeline artifact has an unexpected type.")
    if not callable(getattr(pipeline, "predict", None)) or not callable(getattr(pipeline, "predict_proba", None)):
        raise ModelNotReadyError("Pipeline artifact does not expose predict and predict_proba.")
    classes = getattr(pipeline, "classes_", None)
    if classes is None or {str(c) for c in classes} != set(EXPECTED_CLASSES[target]):
        raise ModelNotReadyError("Pipeline label mapping does not match the configured classes.")


def _validate_companion_hashes(companion_sha256: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    if companion_sha256 is None:
        raise ModelNotReadyError("Companion artifact checksums are required.")
    missing = set(COMPANION_NAMES) - set(companion_sha256.keys())
    if missing:
        raise ModelNotReadyError(f"Missing companion checksums: {sorted(missing)}.")
    for name in COMPANION_NAMES:
        if not _valid_sha256(companion_sha256[name]):
            raise ModelNotReadyError(f"Companion checksum for {name} must be 64 lowercase hex characters.")
    return companion_sha256


def _load_companions(
    target_dir: Path,
    companion_sha256: Mapping[str, str],
) -> Dict[str, Any]:
    loaded: Dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        for name in COMPANION_NAMES:
            path = _resolve_safe(target_dir, f"{name}.joblib", f"{name} path")
            _require_file(path, f"{name}.joblib")
            actual_sha = _compute_sha256(path)
            if actual_sha != companion_sha256[name]:
                raise ModelNotReadyError(f"SHA-256 mismatch for {name}.joblib.")
            try:
                loaded[name] = joblib.load(path)
            except Exception:
                raise ModelNotReadyError(f"Failed to load {name}.joblib.") from None

    thresholds = loaded["thresholds"]
    if not isinstance(thresholds, dict) or not thresholds:
        raise ModelNotReadyError("thresholds.joblib must contain a non-empty mapping.")
    for feature, bounds in thresholds.items():
        if not isinstance(feature, str) or not isinstance(bounds, dict):
            raise ModelNotReadyError("thresholds.joblib has an invalid structure.")
        if not {"p25", "p75"}.issubset(bounds.keys()):
            raise ModelNotReadyError("thresholds.joblib entries require p25 and p75 values.")
        for edge in ("p25", "p75"):
            value = bounds[edge]
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ModelNotReadyError("thresholds.joblib percentile values must be numeric.")

    feature_names = loaded["feature_names"]
    if not isinstance(feature_names, list) or not feature_names:
        raise ModelNotReadyError("feature_names.joblib must contain a non-empty list.")
    if not all(isinstance(name, str) and name for name in feature_names):
        raise ModelNotReadyError("feature_names.joblib must contain only non-empty strings.")


    return {"thresholds": thresholds, "feature_names": feature_names}


def verify_pointer_and_artifact_integrity(target: str, target_dir: Path) -> Dict[str, Any]:
    """
    Validate the pointer schema and confirm the artifact SHA-256 matches the
    pointer, WITHOUT loading the pipeline or enforcing the sklearn version.

    Used by the promotion path to safely archive the currently active model
    regardless of which scikit-learn version trained it.  Any structural
    failure raises ModelNotReadyError.

    Returns the validated pointer dict.
    """
    if target not in SUPPORTED_TARGETS:
        raise ModelNotReadyError("Unknown model target.")

    target_dir = Path(target_dir).resolve()
    pointer_path = target_dir / "ACTIVE.json"
    _require_file(pointer_path, "ACTIVE.json")
    pointer = _read_json_object(pointer_path, "ACTIVE.json")
    _validate_pointer(pointer, target)

    artifact_path = _resolve_safe(target_dir, pointer["artifact_path"], "artifact_path")
    _require_file(artifact_path, "pipeline artifact")

    actual_sha = _compute_sha256(artifact_path)
    if actual_sha != pointer["artifact_sha256"]:
        raise ModelNotReadyError("Artifact SHA-256 mismatch: active artifact is corrupted.")

    return pointer


def load_artifacts_from_dir(
    target: str,
    target_dir: Path,
    *,
    expected_classes: Optional[List[str]] = None,
    expected_features: Optional[List[str]] = None,
    companion_sha256: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Load and fully validate artifacts from an explicit model directory."""
    if target not in SUPPORTED_TARGETS:
        raise ModelNotReadyError("Unknown model target.")

    classes = EXPECTED_CLASSES[target] if expected_classes is None else list(expected_classes)
    features = EXPECTED_FEATURES[target] if expected_features is None else list(expected_features)
    if classes != EXPECTED_CLASSES[target] or features != EXPECTED_FEATURES[target]:
        raise ModelNotReadyError("Expected classes or features do not match the configured schema.")

    target_dir = Path(target_dir).resolve()
    pointer_path = _resolve_safe(target_dir, "ACTIVE.json", "ACTIVE.json path")
    _require_file(pointer_path, "ACTIVE.json")
    pointer = _read_json_object(pointer_path, "ACTIVE.json")
    _validate_pointer(pointer, target)

    artifact_path = _resolve_safe(target_dir, pointer["artifact_path"], "artifact_path")
    metadata_path = _resolve_safe(target_dir, pointer["metadata_path"], "metadata_path")
    _require_file(artifact_path, "pipeline artifact")
    _require_file(metadata_path, "metadata")

    meta = _read_json_object(metadata_path, "Metadata")
    _validate_metadata(meta, pointer, target)

    if companion_sha256 is not None:
        checksums = _validate_companion_hashes(companion_sha256)
    elif "companion_sha256" in meta:
        checksums = _validate_companion_hashes(meta["companion_sha256"])
    else:
        checksums = _validate_companion_hashes(COMPANION_SHA256[target])

    actual_sha = _compute_sha256(artifact_path)
    if actual_sha != pointer["artifact_sha256"]:
        raise ModelNotReadyError("Artifact SHA-256 mismatch.")

    meta_sklearn = meta["sklearn_version"]
    installed_sklearn = str(sklearn.__version__)
    if meta_sklearn != installed_sklearn:
        raise ModelNotReadyError(
            f"scikit-learn version mismatch: artifact requires {meta_sklearn}, "
            f"runtime has {installed_sklearn}."
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            pipeline = joblib.load(artifact_path)
        except Exception:
            raise ModelNotReadyError("Failed to load pipeline artifact.") from None
    _validate_pipeline(pipeline, target)

    companions = _load_companions(target_dir, checksums)
    logger.info("Loaded %s model v%s with scikit-learn %s", target, meta["version"], installed_sklearn)

    return {
        "pipeline": pipeline,
        "meta": meta,
        "thresholds": companions["thresholds"],
        "feature_names": companions["feature_names"],
    }


def load_model_artifacts(
    target: str,
    models_dir: Path,
    *,
    expected_classes: Optional[List[str]] = None,
    expected_features: Optional[List[str]] = None,
    companion_sha256: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """
    Load verified artifacts for *target* ('stress' or 'burnout') from *models_dir*.

    Returns a dict with keys ``pipeline``, ``meta``, ``thresholds`` and
    ``feature_names``. Raises ModelNotReadyError on any validation failure.

    ``expected_classes``, ``expected_features`` and ``companion_sha256`` default
    to the project configuration for the target; tests may supply equivalent
    values for temporary model directories.
    """
    if target not in SUPPORTED_TARGETS:
        raise ModelNotReadyError("Unknown model target.")

    models_root = Path(models_dir).resolve()
    target_dir = (models_root / target).resolve()
    try:
        target_dir.relative_to(models_root)
    except ValueError:
        raise ModelNotReadyError("Model directory escapes MODELS_DIR.") from None

    return load_artifacts_from_dir(
        target,
        target_dir,
        expected_classes=expected_classes,
        expected_features=expected_features,
        companion_sha256=companion_sha256,
    )
