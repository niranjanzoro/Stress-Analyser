# Project Audit & Improvement Report (`REPORT.md`)

**Repository:** `d:\Project\student-stress-burnout-predictor`  
**Branch:** `fix/stabilise` (baseline tag: `baseline-pre-improvement` at `c8392d8`; pre-stabilise tags: `pre-stabilise-20261130T0444Z`, `pre-stabilise-20261130T053917Z`)  
**Scope Completed:** Stabilisation Phases 0–8 (`[Done+tested]` in clean pinned venv `.venv-verify-20261130T1746Z`, except Playwright browser E2E marked `[Blocked]` due to missing `playwright` package).

---

## 1. Executive Summary
- Stabilised the existing **Student Stress & Burnout Predictor** in place without rewriting it.
- Matched runtime to the saved `scikit-learn==1.4.2` artifacts using Python `3.11.9` and pinned `requirements.txt` (`scikit-learn==1.4.2`, `numpy==1.23.5`, `pandas==2.2.2`, `shap==0.49.1`, `fastapi==0.142.2`, `streamlit==1.65.0`).
- Implemented `src/loader.py` as the single fail-closed artifact loader using `models/<target>/ACTIVE.json` (`docs/MODEL_POINTER.md`), enforcing relative path bounds, metadata schema, SHA-256 digests (`pipeline.joblib` + companions), and exact `sklearn` version match.
- Unified `/api/predict/all` (`200` ok/partial, `503` all unavailable, `422` invalid/no-target, `500` unexpected) with non-fatal optional SHAP error isolation.
- Isolated `src/train.py` outputs to `models/candidates/<target>/<timestamp>/`, added atomic promotion (`src/promote.py`) and rollback (`src/rollback.py`, `scripts/rollback_model.ps1`), and aligned `reports/ML_EVALUATION.md` with `reports/evaluation_structured.json` and `models/*/metadata.json`.
- Hardened `frontend/index.html` with an `AbortController` + sequence request guard, metadata-driven status/limitations, and inert `textContent` rendering.
- Implemented `RETENTION_DAYS` (default `365`, strict `age > retention_days`), consent withdrawal keeping existing history until explicit deletion, streaming body-size enforcement, non-local bind rejection (`ALLOW_NON_LOCAL_BIND=true` required), and allowlist public archiving (`scripts/make_public_archive.ps1`).
- Clean-venv full test suite: **132 passed, 1 skipped (Playwright `BLOCKED`), 0 failed** (`python -m pytest -q`).

---

## 2. Original Problems & Bugs Fixed
| Problem | Root Cause | Fix & Status |
|---|---|---|
| `backend.main` crashed on import when `shap` was missing | Unconditional `import shap` in `src/explain.py` | `[Done+tested]` Optional `try/except` import; predictions & recommendations succeed with `shap_available: false` |
| Duplicate model loading in FastAPI and Streamlit | Separate `joblib.load` code paths | `[Done+tested]` Unified in `src/predictor.py::PredictorService` |
| Wildcard CORS (`allow_origins=["*"]`) | Hardcoded wildcard in `backend/main.py` | `[Done+tested]` Parsed from `CORS_ORIGINS` env var; `*` stripped |
| Hardcoded `"Random Forest 93.6%"` badge in UI | Static HTML badge in `frontend/index.html` | `[Done+tested]` Dynamically fetched from `/api/metadata` |
| `innerHTML +=` XSS risk & `alert()` dialogs | Unsafe DOM string concatenation | `[Done+tested]` Replaced with `textContent`, `replaceChildren()`, and `#apiErrorBanner` |
| `/api/predict/all` failed entirely if one model failed | Single shared `try` block | `[Done+tested]` Independent per-target execution; `200` with `status: partial` on partial failure |
| `NaN`, `Inf`, and `bool` accepted as numbers | `isinstance(True, (int, float))` is `True` in Python | `[Done+tested]` Hardened `_parse_finite_number()` in `src/validation.py` |

---

## 3. Dataset Audit & Leakage Findings
- **Stress (`data/raw/StressLevelDataset.csv`, 1,100 rows × 21 cols):** 0 nulls, 0 duplicates, 0 train/test overlap (`880 / 220`). All 20 features are available at screening time; ablation without the 4 psychological features (`anxiety_level`, `self_esteem`, `mental_health_history`, `depression`) changed SVC holdout macro-F1 from `0.8550` to `0.8368` (`-0.0182`), showing no single-proxy leak. Provenance/demographics beyond Kaggle (`rxnach`, Apache 2.0) are `UNKNOWN`. `[Done+tested]`
- **Burnout (`data/raw/burnout_survey.csv`, 90 rows × 26 cols, gitignored):** 0 nulls, 0 duplicates, 0 train/test overlap (`72 / 18`). `derive_burnout_label()` matches `survey/scoring_guide.md` (`<50 Low`, `50–74 Moderate`, `>=75 High`). All 12 CBI items (`q15_tired`..`q26_frustrated`) and `self_rated_stress` are dropped before `X` is built. The 13 remaining features have near-zero signal (`|r| <= 0.136`, `MI <= 0.100`). `[Done+tested]`

---

## 4. Model Acceptance Status & Metrics
- **Stress (`SVC`, `C=10, linear`):** **`ACCEPTED WITH LIMITATIONS`** (`models/stress/metadata.json`) — beats `DummyClassifier(most_frequent)` holdout macro-F1 (`0.1678`) by `+0.6781`, `CV mean - std = 0.8764 > 0.1691`, per-class recalls `0.8108 / 0.8472 / 0.8784` (all `>= 0.50`), mean multiclass Brier `0.0693`. Limitation: Kaggle provenance/demographics `UNKNOWN`. `[Done+tested]`
- **Burnout (`DecisionTreeClassifier`, `max_depth=3`):** **`EXPLORATORY`** (`models/burnout/metadata.json`) — holdout macro-F1 `0.2794` vs Dummy `0.2051` (`+0.0743 < 0.10`), per-class recalls `0.2500 / 0.2500 / 0.3333` (all `< 0.50`), `n=90 < 200`, CV `0.3240 ± 0.1060`. `[Done+tested]`
- **Artifact integrity:** `PredictorService.load_models()` validates `pipeline.joblib` SHA-256 and `feature_order` against `metadata.json` and refuses to serve on mismatch. `[Done+tested]`

---

## 5. Privacy, Security & Git Checks
- **Consent & local storage (`src/storage.py`, `PRIVACY.md`):** Opt-in consent required before saving (`403` otherwise); parameterized SQL only; `GET /api/user/data`, `PATCH /api/user/data/{id}`, `DELETE /api/user/data/{id}`, `DELETE /api/user/data`, `GET /api/user/export?format=json|csv`, `PUT /api/user/retention`. `[Done+tested]`
- **Security & logging (`backend/main.py`):** 64 KB request limit (`413`), security headers (`nosniff`, `DENY`, `no-referrer`, `no-store`), metadata-only logging (notes/answers never logged), zero trackers in `frontend/index.html`. `[Done+tested]`
- **Git & artifacts:** Backups in `models_backup/` (gitignored), baseline checksums in `reports/artifact_checksums.txt`, pre-commit gate `scripts/check_artifacts.ps1` passing. `[Done+tested]`

---

## 6. Tests Executed (Clean Verification Venv `.venv-verify-20261130T1746Z`)
- `& "$venv\Scripts\python.exe" -m pytest -q` → **132 passed, 1 skipped, 18 warnings in 15.07s** (0 failed; skipped = `tests/test_frontend_playwright.py`, `[Blocked]` because `playwright` is not installed).
- Import checks (`backend.main`, `app.streamlit_app`, `src.loader`) → exited `0` (`imports ok`).
- Active-artifact SHA-256 comparison vs `reports/active_artifacts_before_20261130T0444Z.txt` → all 8 files identical (`[Done+tested]`).
- Live FastAPI smoke test (`127.0.0.1:8019`) → `/health` `200`, `/api/metadata` `200`, `/api/predict/stress` `200` (`shap: True`), `/api/predict/burnout` `200` (`exploratory: True`), `/api/predict/all` `200` (`status: ok`), invalid payload `422` (`[Done+tested]`).
- Live Streamlit headless smoke test (`127.0.0.1:8519`) → `/_stcore/health` `200 ok`; `backend.main.predictor_service.get_metadata() == app.streamlit_app.PredictorService().get_metadata()` verified `True` (`[Done+tested]`).
- `git diff --check` & `powershell -ExecutionPolicy Bypass -File scripts/check_artifacts.ps1` → exited `0` (`[Done+tested]`).

---

## 7. Deferred & Remaining Items
- **Playwright browser E2E (`tests/test_frontend_playwright.py`):** `[Blocked]` — `playwright` is not installed in the verification venv. Run `pip install playwright && playwright install chromium && python -m pytest tests/test_frontend_playwright.py`.
- **`pip-audit` dependency scan:** `[Blocked]` — `pip-audit` is not installed in the environment.
- **System Python on PATH (`3.11.9` / `scikit-learn 1.5.2`):** Intentionally fails closed on active `1.4.2` artifacts; always run from the pinned `1.4.2` venv.
- **Unrequested feature phases (What-If tool, WCAG audit, planner, longitudinal trends, portfolio deck):** `[Proposed]` / Deferred.

---

## 8. Acceptance Checklist (Evidence-Backed)
- Core functionality preserved: **[Done+tested]** (`tests/test_models.py`, `tests/test_preprocessing.py`, `tests/test_recommendations.py`, `tests/test_validation.py`)
- Dataset provenance documented with unknowns listed: **[Done+tested]** (`data/DATASET_CARD.json`, `reports/DATA_AUDIT.md`)
- Leakage audit complete per feature: **[Done+tested]** (`reports/DATA_AUDIT.md`, `tests/test_data_audit.py`)
- Acceptance criteria written before evaluation and applied: **[Done+tested]** (`reports/ACCEPTANCE_CRITERIA.md`, `reports/ML_EVALUATION.md`, `tests/test_acceptance_and_reliability.py`)
- Burnout status communicated honestly: **[Done+tested]** (`models/burnout/metadata.json`, `src/predictor.py`, `README.md`)
- Model names, labels, metrics consistent across metadata, API, UI, docs: **[Done+tested]** (`backend/main.py`, `frontend/index.html`, `README.md`)
- Validation, error handling, CORS, SHA-256 verification work: **[Done+tested]** (`tests/test_api_and_predictor.py`, `tests/test_acceptance_and_reliability.py`)
- Consent, export, deletion, no-logging, XSS-safe rendering, 413 limit work: **[Done+tested]** (`tests/test_privacy_and_storage.py`)
- Artifact checks pass: **[Done+tested]** (`scripts/check_artifacts.ps1`)
- Final full test suite executed: **[Done+tested]** (`python -m pytest -v` → 80 passed)
