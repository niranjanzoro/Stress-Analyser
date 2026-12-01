# Baseline & Artifact Safety Audit

## Phase 0: Git Workflow & Artifact Safety

- **Git setup**: Repository initialized on `main` at commit `c8392d8` (`chore: initial baseline commit`), tagged `baseline-pre-improvement`, branched to `improve/main`.
- **Model backups**: `models/` copied to `models_backup/` (excluded from git via `.gitignore`).
- **Artifact checksums**: SHA-256 checksums for all files in `models/` and `data/raw/` recorded in `reports/artifact_checksums.txt`.
- **`.gitignore` audit**: Updated to exclude `.env`, `.env.*` (except `.env.example`), `*.db`, `*.sqlite`, `*.sqlite3`, `models_backup/`, `exports/`, `logs/`, `*.log` in addition to existing exclusions (`__pycache__/`, `.venv/`, `data/raw/burnout_survey*.csv`, `data/raw/*survey*.csv`).
- **Secret scan**: Scanned all `.py`, `.html`, `.md`, `.json`, `.txt`, `.yml`, `.yaml` files for `API_KEY`, `SECRET`, `TOKEN`, `password`, and `.env` files. Zero secrets or `.env` files found.
- **Model loading safety**: `joblib.load` is only called on hardcoded path constants from `src/config.py` (`STRESS_*_PATH`, `BURNOUT_*_PATH`), never on user-supplied paths. Note: `joblib`/`pickle` files execute arbitrary code on deserialization and must only be loaded from trusted local project artifacts.
- **Student records check**: `data/raw/burnout_survey.csv` (90 rows, gitignored) contains no names, emails, timestamps, or direct PII. `data/raw/StressLevelDataset.csv` (1,100 rows) is a numeric benchmark dataset with no PII.
- **Large files**: Tracked files > 100 KB are 31 PNG figures in `reports/figures/` (largest: `stress_correlation_heatmap.png` at 674.8 KB).
- **Pre-commit check**: Added `scripts/check_artifacts.ps1` to block staged secrets, `.env` files, database files, excluded paths, and files > 5 MB.

---

## Phase 1: Baseline Audit

### 1. Environment & Dependencies
- **Python**: `3.11.9` (`C:\Program Files\Python311\python.exe`)
- **OS**: Windows (PowerShell 5.1)
- **Node.js**: `v24.21.0`
- **Installed vs `requirements.txt`**:
  - Installed: `pandas==3.0.6`, `numpy==2.4.6`, `matplotlib==3.11.2`, `scikit-learn==1.5.2`, `streamlit==1.67.0`, `joblib==1.6.0`, `pytest==9.1.1`, `fastapi==0.142.4`, `uvicorn==0.54.0`, `pydantic==2.13.5`, `httpx==0.28.1`.
  - Missing in active environment: `shap` (`shap==0.49.1` in `requirements.txt`), `seaborn` (`seaborn==0.13.2` in `requirements.txt`).
  - Version mismatch: `models/*/metadata.json` trained on `scikit-learn==1.4.2`; runtime is `1.5.2` (`InconsistentVersionWarning` on `joblib.load`).
  - Note: `pytest.exe` is blocked by Windows Application Control policy; `python -m pytest` runs cleanly.

### 2. Architecture & Entry Points
- **CLI**: `main.py` (`inspect_stress`, `eda`, `train`, `evaluate`, `explain`, `test`, `serve`)
- **FastAPI backend**: `backend/main.py` (`/api/health`, `/api/metadata`, `/api/predict/stress`, `/api/predict/burnout`, `/api/predict/all`)
- **Streamlit UI**: `app/streamlit_app.py`
- **HTML/Tailwind frontend**: `frontend/index.html` (calls `http://127.0.0.1:8000/api`)
- **Core ML modules**: `src/config.py`, `src/data_loader.py`, `src/preprocessing.py`, `src/train.py`, `src/evaluate.py`, `src/explain.py`, `src/validation.py`, `src/recommendations.py`, `src/eda.py`, `src/inspect_stress.py`

### 3. Baseline Test & Reproduction Results
- `python -m pytest -v`: **46 passed, 12 warnings** in 10.20s.
- **Stress model** (`models/stress/pipeline.joblib`, `SVC`, `n_train=880`, `n_test=220`):
  - Reported (`reports/results/stress_model_comparison.csv`): held-out accuracy `0.8455`, macro-F1 `0.8462`; CV macro-F1 `0.9026 ± 0.0283`, CV accuracy `0.9023`.
  - Reproduced (`s_pipe.predict(X_te_s)`): held-out accuracy `0.8455`, macro-F1 `0.8462` (exact match).
- **Burnout model** (`models/burnout/pipeline.joblib`, `DecisionTreeClassifier`, `n_train=72`, `n_test=18`):
  - Reported (`reports/results/burnout_model_comparison.csv`): held-out accuracy `0.2778`, macro-F1 `0.2794`; CV macro-F1 `0.3240 ± 0.1060`, CV accuracy `0.3655`. (`DummyClassifier_stratified` held-out macro-F1 `0.5694`; `DummyClassifier_most_frequent` CV macro-F1 `0.2093`).
  - Reproduced (`b_pipe.predict(X_te_b)`): held-out accuracy `0.2778`, macro-F1 `0.2794` (exact match).

### 4. Baseline Audit Findings

| ID | Severity | Evidence | Proposed Fix | Phase |
|---|---|---|---|---|
| F-01 | Critical | `backend/main.py:48`, `app/streamlit_app.py:40`, `src/explain.py:37`: `import shap` at module top level fails with `ModuleNotFoundError: No module named 'shap'` when `shap` is not installed, preventing API and Streamlit startup. | Make `shap` import lazy/optional in `src/explain.py` so prediction works even if `shap` is unavailable; keep SHAP failure non-fatal. | Phase 2 |
| F-02 | Critical | `src/evaluate.py:30`: `import seaborn as sns` at top level fails with `ModuleNotFoundError` in environments without `seaborn`. | Make `seaborn` optional or use `matplotlib` fallback when `seaborn` is absent. | Phase 2 / 4 |
| F-03 | High | `frontend/index.html:115`: Hardcodes `"Random Forest 93.6%"`, which contradicts `models/stress/metadata.json` (`SVC`, CV macro-F1 `90.3%`, held-out `84.6%`). | Fetch `/api/metadata` dynamically in `frontend/index.html` and display saved model name, metrics, and exploratory status. | Phase 2 |
| F-04 | High | `backend/main.py:57-63`: Wildcard CORS `allow_origins=["*"]` with `allow_credentials=True`. | Read allowed CORS origins from environment variable `CORS_ORIGINS` (default localhost origins, no `*`), add `.env.example`. | Phase 2 |
| F-05 | High | `backend/main.py:325-332`: `/api/predict/all` calls `predict_stress` and `predict_burnout` without per-model error isolation; one model failure aborts the whole combined response. | Return explicit per-target status/result or error object in `/api/predict/all`. | Phase 2 |
| F-06 | High | `backend/main.py` & `app/streamlit_app.py`: Duplicate model loading, DataFrame construction, prediction, SHAP, and recommendation logic. | Extract shared prediction module `src/predictor.py` used by both FastAPI and Streamlit. | Phase 2 |
| F-07 | High | `src/explain.py:105-115` & `backend/main.py:217`: `build_shap_explainer` is called with 1-row `X_df` as background for `KernelExplainer` (used for `SVC`), producing trivial/zeroed baselines; also `src/explain.py:108-112` has dead `if False` code. | Fix `src/explain.py` background sampling / caching and verify SHAP class indexing & feature order. | Phase 2 / 4 |
| F-08 | Medium | `backend/main.py:173`: Health endpoint is `/api/health` only; `GET /health` is missing. | Expose both `GET /health` and `GET /api/health` reporting model readiness only. | Phase 2 |
| F-09 | Medium | `frontend/index.html:584,658,677,694`: Uses `alert()` for API errors and `innerHTML +=` for rendering results without DOM escaping. | Replace `alert()` with inline accessible error/loading/empty states and use `textContent` / safe DOM builders. | Phase 2 / 5 |
| F-10 | Medium | `models/*/metadata.json`: Trained with `sklearn 1.4.2`, runtime is `1.5.2` (`InconsistentVersionWarning`); metadata lacks SHA-256, feature order, acceptance status, and data provenance link. | Retrain/re-evaluate in Phase 4 with full metadata schema and artifact checksum verification on load. | Phase 4 |
| F-11 | Medium | `requirements.txt` pins drifted versions (`numpy==1.23.5`, `pandas==2.2.2`, `scikit-learn==1.4.2`, `pytest==7.1.2`) that do not match the working Python 3.11.9 environment. | Verify and pin working versions in Phase 6 / 10. | Phase 6 / 10 |
| F-12 | Medium | `README.md:121-122` still says `TBD (run python main.py train)` despite trained models and CSVs existing; `README.md:160` has stale path `cd D:\student-stress-burnout-predictor`. | Update `README.md` in Phase 6 and verify every command. | Phase 6 |

