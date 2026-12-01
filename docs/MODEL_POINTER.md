# Model Pointer — ACTIVE.json Schema

> **schema_version 1** — documented here and enforced by `src/loader.py`.

## Purpose

`models/<target>/ACTIVE.json` is the single pointer that tells the loader which
artifact version is currently in service for each prediction target (`stress`,
`burnout`). The loader resolves all file paths from this pointer and fails
closed (raises `ModelNotReadyError`) on any validation error.

## Schema

```json
{
  "schema_version": 1,
  "target": "stress",
  "version": "1.0.0",
  "artifact_path": "pipeline.joblib",
  "metadata_path": "metadata.json",
  "artifact_sha256": "<64 lowercase hex chars>",
  "promoted_at_utc": "2026-11-30T05:00:00Z",
  "previous_version": null
}
```

| Field              | Type        | Constraints |
|--------------------|-------------|-------------|
| `schema_version`   | int         | Must equal `1` |
| `target`           | string      | `"stress"` or `"burnout"`; must match the directory name |
| `version`          | string      | Must equal `metadata.json["version"]` |
| `artifact_path`    | string      | Relative path **inside** `models/<target>/`; no `..`, no absolute, no symlink escaping |
| `metadata_path`    | string      | Same constraints as `artifact_path` |
| `artifact_sha256`  | string      | Exactly 64 lowercase hex chars; must match SHA-256 of `artifact_path` file AND `metadata.json["artifact_sha256"]` |
| `promoted_at_utc`  | string      | ISO-8601 UTC timestamp |
| `previous_version` | string\|null | Version string of previous artifact kept in `models/archive/<target>/`, or `null` |

## Resolution Rules (enforced in order)

1. `ACTIVE.json` exists and is valid JSON.
2. `schema_version == 1`.
3. Required keys present: all 8 fields above.
4. No unknown extra top-level keys.
5. `target` matches the directory the pointer lives in.
6. `artifact_path` and `metadata_path` resolve **inside** `models/<target>/` — no `..`, no absolute paths, no symlinks that escape the directory.
7. Both referenced files exist on disk.
8. Metadata JSON is valid and has at minimum: `version`, `classes`, `feature_order`, `sklearn_version`, `artifact_sha256`, `acceptance_status`.
9. `version` in pointer == `version` in metadata.
10. SHA-256 of the artifact file == `artifact_sha256` in pointer == `artifact_sha256` in metadata.
11. Installed `sklearn` version == `metadata["sklearn_version"]` (hard failure, no silent mismatch).
12. `thresholds.joblib` and `feature_names.joblib` match trusted checksums from `metadata["companion_sha256"]` when present; current baseline metadata falls back to the trusted checksums in `src/config.py` before deserialization.
13. Loaded pipeline classes and metadata class/feature order match the configured schemas.

Any check failure → `ModelNotReadyError`; no prediction is returned; no stack trace is exposed to callers.

## Promotion

New models are trained to `models/candidates/<target>/<timestamp>/` by `src/train.py`.
After passing acceptance gates, promote explicitly:

```powershell
python -m src.promote promote --target stress --candidate models/candidates/stress/<timestamp>
```

`src/promote.py`:

1. Verifies the candidate through the same fail-closed loader used at serving time.
2. Refuses `REJECTED` or unknown acceptance statuses.
3. Archives the current active version to `models/archive/<target>/<version>/`.
4. Copies candidate artifacts with atomic per-file replacement and writes the new `ACTIVE.json` last via `os.replace`.
5. Re-loads the active model after promotion; on failure it restores the archived pointer/files.

## Rollback

```powershell
python -m src.rollback stress <version>
# or
scripts/rollback_model.ps1 -Target stress -Version <version>
```

Rollback re-promotes an archived version using the same `src/promote.py` path.

## Tracking Changes

Whenever a new schema version is introduced, bump `schema_version`, add a row
to the table below, and update `src/loader.py` accordingly.

| schema_version | Date       | Change |
|----------------|------------|--------|
| 1              | 2026-11-30 | Initial schema |
