"""
acceptance.py
-------------
Model acceptance gate, artifact SHA-256 verification, and metadata integrity
checks implementing reports/ACCEPTANCE_CRITERIA.md.
"""

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MIN_MACRO_F1_MARGIN = 0.10
MIN_CLASS_RECALL = 0.50
MIN_SAMPLE_SIZE = 200
MAX_RELATIVE_CV_STD = 0.15


def compute_sha256(file_path: Path) -> str:
    """Return lowercase hex SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def evaluate_acceptance(
    *,
    holdout_macro_f1: float,
    dummy_holdout_macro_f1: float,
    cv_f1_mean: float,
    cv_f1_std: float,
    dummy_cv_f1_mean: float,
    per_class_recall: Dict[str, float],
    n_total: int,
    leakage_clean: bool = True,
    has_documented_limitations: bool = False,
    limitation_notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a model against the locked Phase 4 acceptance criteria.

    Returns a dict with:
      - status: 'ACCEPTED' | 'ACCEPTED WITH LIMITATIONS' | 'EXPLORATORY' | 'REJECTED'
      - is_exploratory: bool
      - reasons: list of human-readable gate outcomes
    """
    reasons: List[str] = []
    hard_fail = False
    soft_limitations: List[str] = list(limitation_notes or [])

    if not leakage_clean:
        hard_fail = True
        reasons.append("Failed leakage audit (target-derived or overlapping features).")

    margin = holdout_macro_f1 - dummy_holdout_macro_f1
    if margin < MIN_MACRO_F1_MARGIN:
        hard_fail = True
        reasons.append(
            f"Holdout macro-F1 ({holdout_macro_f1:.4f}) does not beat DummyClassifier "
            f"({dummy_holdout_macro_f1:.4f}) by >= {MIN_MACRO_F1_MARGIN:.2f} (margin={margin:+.4f})."
        )

    cv_lower = cv_f1_mean - cv_f1_std
    if cv_lower <= dummy_cv_f1_mean:
        hard_fail = True
        reasons.append(
            f"CV lower bound (mean - std = {cv_lower:.4f}) does not exceed Dummy CV mean ({dummy_cv_f1_mean:.4f})."
        )

    low_recall_classes = [
        f"{cls}={rec:.4f}" for cls, rec in per_class_recall.items() if rec < MIN_CLASS_RECALL
    ]
    if low_recall_classes:
        hard_fail = True
        reasons.append(
            f"Per-class holdout recall below {MIN_CLASS_RECALL:.2f}: {', '.join(low_recall_classes)}."
        )

    if n_total < MIN_SAMPLE_SIZE:
        soft_limitations.append(
            f"Small sample size (n={n_total} < {MIN_SAMPLE_SIZE}); metrics have high sampling uncertainty."
        )

    if cv_f1_mean > 0 and (cv_f1_std / cv_f1_mean) > MAX_RELATIVE_CV_STD:
        soft_limitations.append(
            f"High CV variance (std/mean = {cv_f1_std / cv_f1_mean:.1%} > {MAX_RELATIVE_CV_STD:.0%})."
        )

    if hard_fail:
        status = "EXPLORATORY" if n_total < MIN_SAMPLE_SIZE else "REJECTED"
        return {
            "status": status,
            "is_exploratory": True,
            "reasons": reasons + soft_limitations,
        }

    if n_total < MIN_SAMPLE_SIZE or (cv_f1_mean > 0 and (cv_f1_std / cv_f1_mean) > MAX_RELATIVE_CV_STD):
        return {
            "status": "EXPLORATORY",
            "is_exploratory": True,
            "reasons": soft_limitations,
        }

    if has_documented_limitations or soft_limitations:
        return {
            "status": "ACCEPTED WITH LIMITATIONS",
            "is_exploratory": False,
            "reasons": soft_limitations,
        }

    return {
        "status": "ACCEPTED",
        "is_exploratory": False,
        "reasons": ["Meets all quantitative and leakage acceptance criteria."],
    }


def validate_model_metadata(
    pipeline_path: Path,
    meta: Dict[str, Any],
    expected_features: List[str],
) -> Tuple[bool, str]:
    """
    Validate a model artifact against its saved metadata.json.

    Checks:
    1. metadata.json is non-empty and contains 'artifact_sha256' and 'feature_order'.
    2. SHA-256 of pipeline_path matches meta['artifact_sha256'].
    3. meta['feature_order'] matches expected_features in exact order.
    """
    if not meta:
        return False, "Missing or empty metadata.json."

    expected_hash = str(meta.get("artifact_sha256", "")).strip().lower()
    if not expected_hash:
        return False, "metadata.json missing 'artifact_sha256'."

    actual_hash = compute_sha256(pipeline_path)
    if actual_hash != expected_hash:
        return False, (
            f"Artifact SHA-256 mismatch for {pipeline_path.name}: "
            f"expected {expected_hash[:12]}..., got {actual_hash[:12]}..."
        )

    meta_features = meta.get("feature_order")
    if meta_features != list(expected_features):
        return False, "metadata.json 'feature_order' does not match configured feature order."

    return True, "ok"
