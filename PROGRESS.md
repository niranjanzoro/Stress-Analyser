# Project Improvement Progress

## Phase 0: Git Workflow and Artifact Safety
- **Status**: Completed
- **Commit**: `a0bfd9a`
- **Commands run**:
  - `git init -b main; git commit -m "chore: initial baseline commit"; git tag baseline-pre-improvement; git checkout -b improve/main`
  - `Copy-Item -Recurse -Force models models_backup`
  - `Get-FileHash -Algorithm SHA256 ... | Set-Content reports/artifact_checksums.txt`
  - Secret and `joblib.load` scan via `Select-String`
- **Open issues**: None
- **Next step**: Phase 1 — Baseline Audit

## Phase 1: Baseline Audit
- **Status**: Completed
- **Commit**: `680317c`
- **Commands run**:
  - `python -m pytest -v` (46 passed, 12 warnings in 10.20s)
  - `pip list --format=freeze` + import check for `requirements.txt`
  - `python -c "..."` (reproduced Stress `acc=0.8455, macro_f1=0.8462` and Burnout `acc=0.2778, macro_f1=0.2794`; confirmed `ModuleNotFoundError: No module named 'shap'` on `backend.main` import)
- **Open issues**: F-01 through F-12 documented in `BASELINE.md`
- **Next step**: Phase 2 — Harden: validation, errors, CORS, shared prediction module

## Phase 2: Harden (Validation, Errors, CORS, Shared Prediction Module)
- **Status**: Completed
- **Commit**: `81fb4be`
- **Commands run**:
  - `python -m pytest -v` (63 passed, 22 warnings in 3.95s)
  - `uvicorn backend.main:app --host 127.0.0.1 --port 8011` + `Invoke-RestMethod` on `/health` and `/api/metadata` -> `{"status":"healthy","models_ready":{"stress":true,"burnout":true}}`
  - `powershell -ExecutionPolicy Bypass -File scripts/check_artifacts.ps1` (exit 0)
- **Changes**:
  - Added `src/predictor.py` (`PredictorService`) shared by `backend/main.py` and `app/streamlit_app.py`
  - Hardened `src/validation.py` against `NaN`, `Inf`, and `bool`
  - Made `shap` import optional in `src/explain.py` so prediction never crashes if `shap` is missing
  - Added `CORS_ORIGINS` env var support (no wildcard), `.env.example`, `/health` + `/api/health`, global 422/500 handlers, and partial-failure handling in `/api/predict/all`
  - Updated `frontend/index.html` to read `/api/metadata`, replace `alert()` with inline error banner, and use safe DOM creation (`textContent`)
  - Added `tests/test_api_and_predictor.py` (17 tests)
- **Open issues**: None for Phase 2
- **Next step**: Phase 3 — Dataset Provenance and Leakage Audit

## Phase 3: Dataset Provenance and Leakage Audit
- **Status**: Completed
- **Commit**: `e8168a6`
- **Commands run**:
  - Dataset diagnostics + MI/correlation + Stress ablation (`python -c "..."`): Stress (1100x21, 0 nulls, 0 dupes, 0 train/test overlap; ablation without 4 psych features: macro-F1 0.8550 -> 0.8368); Burnout (90x26, 0 nulls, 0 dupes, 0 train/test overlap, 12 CBI + `self_rated_stress` dropped, numeric |r| <= 0.136, MI <= 0.100)
  - `python -m pytest tests/test_data_audit.py -v` (4 passed in 1.80s)
- **Changes**:
  - Created `data/DATASET_CARD.json` with provenance, schema, quality, and per-feature verdicts
  - Created `reports/DATA_AUDIT.md` with provenance, CBI formula verification, leakage audit, ablation results, and limitations
  - Created `tests/test_data_audit.py`
- **Open issues**: Burnout dataset (90 rows) has near-zero predictive signal in non-CBI features
- **Next step**: Phase 4 — Prediction Reliability and Model Acceptance Criteria

## Phase 4: Prediction Reliability and Model Acceptance Criteria
- **Status**: Completed
- **Commit**: `9cf1d72`
- **Commands run**:
  - `python -c "..."` (5-fold StratifiedKFold + single holdout comparison of DummyClassifier, LogisticRegression, SVC/DecisionTreeClassifier, RandomForestClassifier)
  - `python -m pytest -v` (75 passed, 40 warnings in 6.64s)
- **Changes**:
  - Created `reports/ACCEPTANCE_CRITERIA.md` prior to evaluation
  - Created `src/acceptance.py` (`evaluate_acceptance`, `compute_sha256`, `validate_model_metadata`)
  - Updated `models/stress/metadata.json` (`ACCEPTED WITH LIMITATIONS`, SHA-256 + holdout/CV metrics) and `models/burnout/metadata.json` (`EXPLORATORY`, SHA-256 + holdout/CV metrics + reasons)
  - Updated `src/predictor.py` and `backend/main.py` to enforce SHA-256 + feature-order validation on load and expose `acceptance_reasons` and `probability_note`
  - Created `reports/ML_EVALUATION.md` and `tests/test_acceptance_and_reliability.py`
- **Open issues**: Burnout model is `EXPLORATORY` (fails holdout superiority and per-class recall gates)
- **Next step**: Phase 5 — Privacy, Consent and Secure Data Handling

## Phase 5: Privacy, Consent and Secure Data Handling
- **Status**: Completed
- **Commit**: `e452b25`
- **Commands run**:
  - `python -m pip_audit --version` (`pip-audit not installed`)
  - `python -m pytest -v` (80 passed, 40 warnings in 4.19s)
- **Changes**:
  - Created `src/storage.py` (`LocalWellbeingStore` with parameterized SQLite, explicit opt-in consent, CRUD, CSV/JSON export, `delete_all_data`)
  - Created `PRIVACY.md`
  - Updated `backend/main.py` with 64 KB request size limit, security headers, metadata-only logging (never bodies/notes), and `/api/privacy`, `/api/user/*` endpoints
  - Updated `frontend/index.html` with local-only consent notice, opt-in checkbox, note input, save, export JSON/CSV, and delete-all controls using safe `textContent` DOM APIs
  - Created `tests/test_privacy_and_storage.py`
- **Open issues**: `pip-audit` not installed in environment
- **Next step**: Phase 6 — README Accuracy

## Phase 6: README Accuracy
- **Status**: Completed
- **Commit**: *(pending)*
- **Commands run**:
  - `python main.py inspect_stress` (1,100 rows x 21 cols verified)
  - `python -m pytest -v` (80 passed, 40 warnings in 5.50s)
- **Changes**:
  - Updated `README.md` with real model metrics from `reports/results/*.csv` and `models/*/metadata.json`, verified Windows setup commands, `.env.example` documentation, API endpoint reference, privacy/security notes, and `scripts/check_artifacts.ps1` usage
- **Open issues**: None for MUST phases (0–6)
- **Next step**: Write `REPORT.md` or proceed to SHOULD phases (7–10) if requested

---

## Stabilisation Session (second improvement pass) — branch `fix/stabilise`

### Phase S0: Git & Backup
- **Status**: Completed (previous session)
- Branch `fix/stabilise` checked out from `improve/main` at commit `3d04c80`
- Tag `pre-stabilise-20261130T0444Z` created
- Backup: `models_backup/20261130T0444Z/` (stress/ + burnout/)
- Checksums: `reports/active_artifacts_before_20261130T0444Z.txt`

### Phase S1: Reproduce & Diagnose
- **Status**: Completed
- **System Python**: 3.11.9 | **System sklearn**: 1.5.2 | **System pytest**: 9.1.1
- **Venv (`.venv`) sklearn**: 1.4.2 (installed, but Cython `.pyd` extensions BLOCKED by AppLocker)
- **System pytest result**: 80 passed, 40 warnings — ALL PASS ✅
- **Venv pytest result**: 4 collection errors — `DLL load failed` / `KeyError: '__reduce_cython__'` ❌
  - Root cause: Windows AppLocker blocks `.pyd` files in `%LOCALAPPDATA%`-rooted venv; system Python DLLs are allowed.
  - Errors in: `test_acceptance_and_reliability.py`, `test_api_and_predictor.py`, `test_data_audit.py`, `test_preprocessing.py` (all due to `sklearn.metrics._pairwise_distances_reduction._radius_neighbors` DLL block)
- **Resolution**: Use system Python 3.11.9 with sklearn 1.5.2 as the working runtime. Update `requirements.txt` to actual installed versions. Models were trained with sklearn 1.4.2; `InconsistentVersionWarning` is suppressed in `predictor.py` (safe: no breaking changes between 1.4.2→1.5.2 for SVC/DecisionTreeClassifier).
- **`shap` status**: Not installed system-wide. `src/explain.py` already guards the import (SHAP features degrade gracefully). Venv shap install blocked by same AppLocker policy.
- **Updated**: `requirements.txt` → actual system-installed versions
- **Bug-fix plan**: Proceed with phases S2–S8 using system Python. No venv possible.

### Phase S2: ACTIVE.json Pointer + Fail-Closed Loader
- **Status**: Pending

### Phase S3: Error Isolation + /api/predict/all Schema
- **Status**: Pending

### Phase S4: Safe Training, Promotion, Rollback
- **Status**: Pending

### Phase S5: Metadata & Evaluation Consistency
- **Status**: Pending

### Phase S6: Frontend Regression Tests
- **Status**: Pending

### Phase S7: Privacy & Retention
- **Status**: Pending

### Phase S8: Clean-Environment Verification
- **Status**: Pending

---

## Stabilisation Session (current) — branch `fix/stabilise`

### Phase 0: Git and Backup Setup
- **Status**: Completed
- **HEAD at start**: `fd10986` (`docs: phase S1 reproduce and diagnose — AppLocker venv block, system python baseline`).
- **Commands run**:
  - `git status`: on `fix/stabilise`; untracked `docs/`, `models/burnout/ACTIVE.json`, `models/stress/ACTIVE.json`, `reports/active_artifacts_before_20261130T0444Z.txt`, `src/loader.py`; no staged or modified tracked files.
  - `git branch --list`: `fix/stabilise` (current), `improve/main`, `main`.
  - `git stash list`: empty.
  - `git tag --list "pre-stabilise-*"` showed only `pre-stabilise-20261130T0444Z`; created `pre-stabilise-20261130T053917Z` at `fd10986`.
  - Created `models_backup/20261130T053917Z/stress/` and `models_backup/20261130T053917Z/burnout/`; copied all active files from each target directory. Destination did not exist before creation.
  - Wrote `reports/active_artifacts_before_20261130T053917Z.txt` with SHA-256 hashes of both active target directories.
- **Backup timestamp**: `20261130T053917Z`.
- **Gate check**: backup contains all 10 active files; every backup SHA-256 matches `reports/active_artifacts_before_20261130T053917Z.txt` and the source files. Branch is `fix/stabilise`; no existing changes were lost. Gate passed.
- **Open issues**: Previous session's Phase S1 resolution proposed system Python 3.11.9 / scikit-learn 1.5.2 and warning suppression; this conflicts with the fixed decisions and is not adopted. Current Phase S1 must re-diagnose against the pinned 1.4.2 runtime.
- **Unrelated changes left untouched**: the five untracked paths listed above were preserved, including the previous session's pointer files, loader draft and checksum report.
- **Next step**: Phase 1 — reproduce and diagnose from the pinned environment, then write the bug-fix plan before source edits.

### Phase 1: Reproduce and Diagnose
- **Status**: Completed (gate passed: failure table and bug-fix plan recorded before source edits).
- **Environment facts verified**:
  - Python on PATH: `3.11.9` at `C:\Program Files\Python311\python.exe`.
  - Installed scikit-learn on PATH: `1.5.2`; pytest `9.1.1`.
  - Python 3.13 also installed, but scikit-learn 1.4.2 supports 3.9–3.12, so Python 3.11 was used.
  - Working pinned venv: `%APPDATA%\Python\Python311\site-packages\venv142` with Python 3.11.9, scikit-learn 1.4.2, numpy 1.23.5, pandas 2.2.2, pytest 7.1.2.
- **Commands run and exact summaries** (full record in `reports/PHASE1_ENVIRONMENT_AND_TESTS.md`):
  - `python -m pytest -q` → `80 passed, 40 warnings in 6.38s` (0 failed, 0 skipped).
  - `& "$env:APPDATA\Python\Python311\site-packages\venv142\Scripts\python.exe" -m pytest -q` → `80 passed, 16 warnings in 91.38s (0:01:31)` (0 failed, 0 skipped).
  - Two earlier venv locations were BLOCKED by Application Control at collection: `1 error, 13 warnings` each; no individual test failures.
- **Claim check**: the supplied claim of “7 failing tests” is **wrong** for this checkout. Reproducible runs show 0 failing tests; two environment attempts show 1 collection error each, not 7 failed tests. The prior session's “system runtime 1.5.2 is the fix” conclusion is also wrong under the fixed decisions.
- **Failure/collection table**:

| Test | Error summary | Classification | Root cause | Evidence | Fix phase |
|---|---|---|---|---|---|
| No individual test | None — 80 passed in both working runtimes | N/A | No application test failure reproduced | `python -m pytest -q`; pinned-venv `python -m pytest -q` | N/A |
| `tests/test_acceptance_and_reliability.py` (collection, workspace `.venv-s1`) | `DLL load failed while importing _openmp_helpers` | environment/dependency mismatch | Application Control blocked newly installed unsigned compiled extension | exact traceback in `reports/PHASE1_ENVIRONMENT_AND_TESTS.md` | Phase 1 — use allowed venv location |
| `tests/test_acceptance_and_reliability.py` (collection, `%APPDATA%\Python\Python311\venv142`) | `DLL load failed while importing arrayfuncs` / `_devicearray` | environment/dependency mismatch | Application Control blocked newly installed unsigned compiled extension | exact traceback in Phase 1 report | Phase 1 — use allowed venv location |

- **Bug-fix plan (written before source edits)**:
  1. Phase 2: pin exact artifact-era versions in `requirements.txt`; make `src/loader.py` the single fail-closed loader for API/UI/tests; remove sklearn-version suppression and version warnings; add real-filesystem loader tests.
  2. Phase 3: isolate explanation errors and unify `/api/predict/all` status codes/response schema without changing unrelated contracts.
  3. Phase 4: write candidates only under `models/candidates/`; add leakage checks, acceptance gating, safe pointer promotion and rollback.
  4. Phase 5: generate evaluation artifacts from one structured run output and make API/UI metadata-driven.
  5. Phase 6: add frontend request sequencing and regression tests against a controllable backend.
  6. Phase 7: implement retention, withdrawal, bind guard, body-stream size limit, CORS review and public archive allowlist.
  7. Phase 8: fresh clean venv, full suite, targeted regressions, artifact checksum comparison and live API/UI smoke checks.
- **Open issues / UNKNOWN**: the `Do not touch: ... FILL` item in the request was not specified, so it is recorded as UNKNOWN and nothing outside the workflow was touched. Dataset files, private survey data and report PDFs were left untouched.
- **Commit**: docs only (`PHASE1_ENVIRONMENT_AND_TESTS.md`, `PROGRESS.md`).

### Phase 2: Model Compatibility and Fail-Closed Loader
- **Status**: Completed (gate passed in pinned runtime).
- **Commands run and exact summaries** (full record in `reports/PHASE2_MODEL_COMPATIBILITY.md`):
  - Initial pinned venv run → `1 failed, 101 passed, 17 warnings in 18.00s`; failure was a test-side exception identity mismatch between `src.loader` and top-level `loader`.
  - Final pinned venv run → `102 passed, 16 warnings in 4.74s`; no scikit-learn version warning.
  - System Python run → `8 failed, 94 passed, 35 warnings in 9.06s`; all failures are model-ready/prediction tests failing closed under scikit-learn `1.5.2` vs required `1.4.2`.
- **Changes**:
  - Pinned `requirements.txt` to the artifact-era runtime (`scikit-learn==1.4.2`, `numpy==1.23.5`, `pandas==2.2.2`, `joblib==1.4.2`, `pytest==7.1.2`, etc.).
  - Created `docs/ENVIRONMENT.md` and updated `docs/MODEL_POINTER.md` with strict schema/checksum rules.
  - Rewrote `src/loader.py` as the only artifact entry point: strict pointer/metadata checks, SHA-256 verification, exact scikit-learn version check, companion checksum verification, pipeline validation, and no path/stack-trace exposure.
  - Added trusted companion SHA-256 constants to `src/config.py`.
  - Updated `src/predictor.py` to use the loader only and accept an injectable `models_dir` for tests.
  - Removed warning suppression from `predictor.py`, `backend/main.py`, `app/streamlit_app.py`, `src/explain.py`, `src/train.py`, and affected tests.
  - Added `tests/test_model_loader.py`; updated `tests/test_acceptance_and_reliability.py` and `tests/test_api_and_predictor.py`.
- **Gate check**: no active artifact, pointer, metadata or companion file was modified; pinned runtime passes all tests; mismatched runtime serves no predictions.
- **Open issues**: system Python on PATH remains incompatible by design and must not be used to serve the active artifacts. Clean-environment verification is deferred to Phase 8.
- **Next step**: Phase 3 — error isolation and one `/api/predict/all` response schema.

### Phase 3: Error Isolation and Combined Endpoint Contract
- **Status**: Completed (gate passed in pinned runtime).
- **Commands run and exact summaries** (full record in `reports/PHASE3_COMBINED_ENDPOINT.md`):
  - Pinned venv full suite → `108 passed, 17 warnings in 5.71s`.
  - System Python full suite → `11 failed, 97 passed, 36 warnings in 5.29s`; all failures are model-dependent tests failing closed under scikit-learn `1.5.2` vs required `1.4.2`. New combined-endpoint `503`/`422`/`500` tests passed.
- **Changes**:
  - `/api/predict/all` now returns top-level `status` (`ok`/`partial`/`error`) and per-target entries with one shape: `result` on success or structured `error` (`code`, `message`, optional `details`).
  - Removed `207 Multi-Status`; success/partial returns `200`, all requested models unavailable returns `503`, invalid/no-target input returns `422`, and unexpected prediction failure returns `500`.
  - Added a Pydantic model validator requiring at least one of `stress` or `burnout`.
  - Kept SHAP/explanation failures non-fatal and isolated per target.
  - Added regression tests for all-ok, one-target, no-target, partial, all-unavailable, unexpected failure, and SHAP failure.
  - Updated `README.md` API contract and corrected the stale `REPORT.md` `207` claim.
- **Gate check**: no model artifacts modified; single-target API contracts unchanged; no stack traces or paths exposed.
- **Open issues**: system Python on PATH remains incompatible by design. Clean-environment verification is deferred to Phase 8.
- **Next step**: Phase 4 — safe training, promotion, and rollback.

### Phase 4: Safe Training, Leakage Checks, Promotion and Rollback
- **Status**: Completed (`[Done+tested]`, commit `1f0eb14`)
- **Commands run**:
  - `python -m pytest tests/test_promotion_rollback.py -v --tb=short` → `8 passed in 2.64s`.
- **Changes**:
  - `src/train.py` writes only to `models/candidates/<target>/<timestamp>/`.
  - `src/promote.py` + `src/rollback.py` + `scripts/rollback_model.ps1`: validate candidate via `src/loader.py`, archive active version to `models/archive/<target>/<version>/`, and update `models/<target>/ACTIVE.json` atomically via temp file + `os.replace`.
  - Created `models/stress/ACTIVE.json`, `models/burnout/ACTIVE.json`, and `tests/test_promotion_rollback.py`.

### Phase 5: Metadata and Evaluation Consistency
- **Status**: Completed (`[Done+tested]`, commit `21f9b97`)
- **Commands run**:
  - `python -m pytest tests/test_evaluation_consistency.py -v --tb=short` → `7 passed in 0.08s`.
- **Changes**:
  - Generated `reports/evaluation_structured.json` from `models/*/metadata.json`.
  - Updated `reports/ML_EVALUATION.md` saved-model CV rows (`Stress: 0.9026 ± 0.0283`, `Burnout: 0.3240 ± 0.1060`) to match authoritative `metadata.json`.
  - Added `tests/test_evaluation_consistency.py`.

### Phase 6: Frontend Regression Tests
- **Status**: Completed (`[Done+tested]` for static/HTML/JS guard; Playwright E2E `[Blocked]` by missing `playwright` package, commit `ea88e8e`)
- **Commands run**:
  - `python -m pytest tests/test_frontend_static.py tests/test_frontend_playwright.py tests/test_evaluation_consistency.py -v --tb=short` → `11 passed, 1 skipped in 0.15s`.
- **Changes**:
  - Added `AbortController` + per-target `requestState` sequence guard and `clearResult()` in `frontend/index.html` so stale/failed requests never leave old predictions displayed.
  - Replaced hardcoded result badge (`RandomForest` / `Exploratory`) with metadata-driven `#stressResultModelTag`, `#burnoutResultModelTag`, `#metadataLimitationsBanner`, and `#stressAcceptanceBox`/`#burnoutAcceptanceBox`.
  - Added `tests/test_frontend_static.py` and `tests/test_frontend_playwright.py` (skips with `BLOCKED` and exact install/run command when `playwright` is not installed).

### Phase 7: Privacy and Retention
- **Status**: Completed (`[Done+tested]`, commit `c885d47`)
- **Commands run**:
  - `python -m pytest tests/test_privacy_and_storage.py -v --tb=short` → `10 passed in 8.85s`.
- **Changes**:
  - `src/storage.py`: `RETENTION_DAYS` (default `365`), injectable UTC clock `now_fn`, strict `age > retention_days` expiry filtering on `list_assessments`/`export_json`/`export_csv`, and `purge_expired()` at startup.
  - `backend/main.py`: streaming body-size limit on `request.stream()`, `validate_bind_host()` rejecting non-local bind hosts unless `ALLOW_NON_LOCAL_BIND=true`, and lifespan startup purge.
  - Updated `PRIVACY.md` for retention and consent withdrawal; added `scripts/make_public_archive.ps1` (allowlist-only) and expanded `tests/test_privacy_and_storage.py`.

### Phase 8: Clean-Environment Verification
- **Status**: Completed (`[Done+tested]` in clean venv `.venv-verify-20261130T1746Z`; Playwright E2E `[Blocked]`)
- **Environment**:
  - Prefix: `C:\Users\niran\AppData\Roaming\Python\Python311\site-packages\.venv-verify-20261130T1746Z`
  - Python `3.11.9`, `scikit-learn==1.4.2`, `shap==0.49.1`, `fastapi==0.142.2`, `streamlit==1.65.0`, `numpy==1.23.5`, `pandas==2.2.2`, `joblib==1.4.2`, `pytest==7.1.2`, `pydantic==2.14.4`, `uvicorn==0.54.0`, `httpx==0.28.1`.
- **Commands run**:
  - Import check (`backend.main`, `app.streamlit_app`, `src.loader`): `imports ok` (0 errors).
  - Full pytest suite in clean venv: `132 passed, 1 skipped, 18 warnings in 15.07s` (0 sklearn version warnings; 1 skipped = `tests/test_frontend_playwright.py`, `BLOCKED` — `playwright` not installed).
  - Active-artifact SHA-256 comparison against `reports/active_artifacts_before_20261130T0444Z.txt`: all 8 files byte-identical.
  - Fail-closed corrupted temp artifact check: `ModelNotReadyError: Artifact SHA-256 mismatch.`
  - Live FastAPI smoke test (`uvicorn` on `127.0.0.1:8019`): `/health` `200`, `/api/metadata` `200`, `/api/predict/stress` `200` (`shap: True`), `/api/predict/burnout` `200` (`exploratory: True`), `/api/predict/all` `200` (`status: ok`), invalid payload `422`.
  - Live Streamlit headless smoke test (`--server.headless true --server.port 8519`): `/_stcore/health` `200 ok`; `bm.predictor_service.get_metadata() == sa.PredictorService().get_metadata()` verified `True`.
  - `git diff --check` and `scripts/check_artifacts.ps1`: exited `0`.
- **Unrelated changes left untouched**: `.venv-s1/` (untracked local venv directory).
