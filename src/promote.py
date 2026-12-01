"""
promote.py
----------
Explicit, acceptance-gated candidate promotion and archive rollback.

Candidates are produced by src/train.py under models/candidates/<target>/.
Promotion validates the complete candidate through the same fail-closed loader
used at serving time, archives the current active version, and writes the new
ACTIVE.json last via os.replace.
"""

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from .config import MODELS_ARCHIVE_DIR, MODELS_CANDIDATES_DIR, MODELS_DIR, ensure_directories
from .loader import ModelNotReadyError, load_artifacts_from_dir, verify_pointer_and_artifact_integrity

MODEL_FILES = ("pipeline.joblib", "metadata.json", "thresholds.joblib", "feature_names.joblib")
ALLOWED_ACCEPTANCE = {"ACCEPTED", "ACCEPTED WITH LIMITATIONS", "EXPLORATORY"}
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_TARGETS = ("stress", "burnout")


class PromotionError(RuntimeError):
    """Raised when a candidate cannot be promoted safely."""


def _safe_version(version: Any) -> str:
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version):
        raise PromotionError("Version must be a safe filesystem token.")
    if version in {".", ".."}:
        raise PromotionError("Version must be a safe filesystem token.")
    return version


def _inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        raise PromotionError("Path escapes its allowed model directory.") from None
    return resolved


def _read_pointer(target_dir: Path) -> Dict[str, Any]:
    path = target_dir / "ACTIVE.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        raise PromotionError("Active model pointer is missing or invalid.") from None
    if not isinstance(data, dict):
        raise PromotionError("Active model pointer must be a JSON object.")
    return data


def _write_pointer(path: Path, pointer: Dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(pointer, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _archive_current(target: str, models_root: Path, archive_root: Path) -> Optional[Dict[str, Any]]:
    target_dir = models_root / target
    pointer_path = target_dir / "ACTIVE.json"
    if not pointer_path.is_file():
        return None

    # Validate pointer schema and artifact SHA-256 without loading the pipeline.
    # The active model may have been trained on a different sklearn version;
    # archiving only requires structural integrity, not runtime compatibility.
    try:
        verify_pointer_and_artifact_integrity(target, target_dir)
    except ModelNotReadyError as exc:
        raise PromotionError(f"Cannot archive active model: {exc}") from None
    pointer = _read_pointer(target_dir)
    version = _safe_version(pointer.get("version"))

    archive_dir = archive_root / target / version
    if archive_dir.exists():
        raise PromotionError(f"Archive already exists for version {version}.")

    archive_dir.mkdir(parents=True, exist_ok=False)
    artifact_path = _inside(target_dir / pointer["artifact_path"], target_dir)
    metadata_path = _inside(target_dir / pointer["metadata_path"], target_dir)
    shutil.copy2(artifact_path, archive_dir / "pipeline.joblib")
    shutil.copy2(metadata_path, archive_dir / "metadata.json")
    for name in ("thresholds.joblib", "feature_names.joblib"):
        shutil.copy2(target_dir / name, archive_dir / name)
    shutil.copy2(pointer_path, archive_dir / "ACTIVE.json")
    return pointer


def _stage_file(source: Path, destination: Path, version: str) -> Path:
    tmp = destination.with_name(f".{destination.name}.{version}.{os.getpid()}.tmp")
    shutil.copy2(source, tmp)
    return tmp


def _restore_archive(target: str, previous: Dict[str, Any], models_root: Path, archive_root: Path) -> None:
    target_dir = models_root / target
    archive_dir = archive_root / target / _safe_version(previous["version"])
    for name in MODEL_FILES:
        if (archive_dir / name).is_file():
            shutil.copy2(archive_dir / name, target_dir / name)
    pointer = _read_pointer(archive_dir)
    _write_pointer(target_dir / "ACTIVE.json", pointer)


def _promote_from_dir(
    target: str,
    source_dir: Path,
    *,
    source_root: Path,
    models_root: Path,
    archive_root: Path,
    full_load_validation: bool = True,
) -> Dict[str, Any]:
    if target not in _TARGETS:
        raise PromotionError("Unknown model target.")
    source_dir = _inside(source_dir, source_root)
    if not source_dir.is_dir():
        raise PromotionError("Candidate directory does not exist.")

    if full_load_validation:
        # New candidates: full validation including sklearn version and pipeline load.
        try:
            loaded = load_artifacts_from_dir(target, source_dir)
        except ModelNotReadyError as exc:
            raise PromotionError(f"Candidate failed validation: {exc}") from None
        meta = loaded["meta"]
    else:
        # Rollback: pointer schema + SHA-256 only; no pipeline load or sklearn check.
        # The archived version was previously accepted; structural integrity is sufficient.
        try:
            pointer_verified = verify_pointer_and_artifact_integrity(target, source_dir)
        except ModelNotReadyError as exc:
            raise PromotionError(f"Archived candidate failed integrity check: {exc}") from None
        meta_path = source_dir / pointer_verified["metadata_path"]
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise PromotionError("Archived candidate metadata is unreadable.") from None

    version = _safe_version(meta.get("version"))
    acceptance = meta.get("acceptance_status")
    if acceptance not in ALLOWED_ACCEPTANCE:
        raise PromotionError(f"Candidate acceptance status is not promotable: {acceptance!r}.")

    for name in MODEL_FILES:
        if not (source_dir / name).is_file():
            raise PromotionError(f"Candidate is missing {name}.")

    target_dir = models_root / target
    target_dir.mkdir(parents=True, exist_ok=True)
    active_pointer_path = target_dir / "ACTIVE.json"
    previous = None
    if active_pointer_path.is_file():
        existing = _read_pointer(target_dir)
        if existing.get("version") == version:
            raise PromotionError(f"Version {version} is already active.")
        previous = _archive_current(target, models_root, archive_root)

    staged = []
    try:
        for name in MODEL_FILES:
            destination = target_dir / name
            staged.append((_stage_file(source_dir / name, destination, version), destination))
        for tmp, destination in staged:
            os.replace(tmp, destination)

        pointer = {
            "schema_version": 1,
            "target": target,
            "version": version,
            "artifact_path": "pipeline.joblib",
            "metadata_path": "metadata.json",
            "artifact_sha256": meta["artifact_sha256"],
            "promoted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "previous_version": previous["version"] if previous else None,
        }
        _write_pointer(active_pointer_path, pointer)
        # Verify structural integrity of what we just wrote (pointer + SHA-256, no pipeline load).
        verify_pointer_and_artifact_integrity(target, target_dir)
    except Exception:
        for tmp, _ in staged:
            if tmp.exists():
                tmp.unlink()
        if previous is not None:
            _restore_archive(target, previous, models_root, archive_root)
        raise

    return {
        "status": "promoted",
        "target": target,
        "version": version,
        "previous_version": previous["version"] if previous else None,
        "acceptance_status": acceptance,
    }


def promote_candidate(
    target: str,
    candidate_dir: Path,
    *,
    models_root: Path = MODELS_DIR,
    archive_root: Path = MODELS_ARCHIVE_DIR,
    candidates_root: Path = MODELS_CANDIDATES_DIR,
) -> Dict[str, Any]:
    """Promote a validated candidate from models/candidates/<target>/."""
    ensure_directories()
    return _promote_from_dir(
        target,
        Path(candidate_dir),
        source_root=Path(candidates_root) / target,
        models_root=Path(models_root),
        archive_root=Path(archive_root),
    )


def rollback_model(
    target: str,
    version: str,
    *,
    models_root: Path = MODELS_DIR,
    archive_root: Path = MODELS_ARCHIVE_DIR,
) -> Dict[str, Any]:
    """
    Re-promote a previously archived version.

    Rollback uses pointer + SHA-256 integrity checks only (no pipeline load
    or sklearn version enforcement), because the archived artifact may have
    been trained on a different sklearn version.  The restored model's
    runtime compatibility is confirmed the next time it is actually used for
    prediction via the standard fail-closed loader.
    """
    version = _safe_version(version)
    ensure_directories()
    archive_dir = Path(archive_root) / target / version
    return _promote_from_dir(
        target,
        archive_dir,
        source_root=Path(archive_root) / target,
        models_root=Path(models_root),
        archive_root=Path(archive_root),
        full_load_validation=False,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Promote or roll back model artifacts.")
    sub = parser.add_subparsers(dest="command", required=True)

    promote_p = sub.add_parser("promote", help="Promote a candidate model")
    promote_p.add_argument("--target", choices=_TARGETS, required=True)
    promote_p.add_argument("--candidate", required=True, type=Path)

    rollback_p = sub.add_parser("rollback", help="Roll back to an archived version")
    rollback_p.add_argument("--target", choices=_TARGETS, required=True)
    rollback_p.add_argument("--version", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "promote":
            result = promote_candidate(args.target, args.candidate)
        else:
            result = rollback_model(args.target, args.version)
    except (PromotionError, ModelNotReadyError) as exc:
        print(f"[promote] Refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
