# Student Stress and Burnout Predictor
### An Explainable ML System for Early Awareness

> ⚠️ **Disclaimer:** This tool is an educational wellbeing-support aid, **NOT** a
> medical or psychological diagnosis. It uses self-reported and survey data.
> All predictions should be interpreted with caution. If you are experiencing
> significant distress, please speak with a counsellor, mentor, or trusted person.

---

## 📋 Overview

A student wellbeing-support system that estimates:
1. **Stress Level** — `Low` / `Medium` / `High` (Kaggle benchmark dataset, `SVC`, status: **`ACCEPTED WITH LIMITATIONS`**)
2. **Burnout Risk** — `Low` / `Moderate` / `High` (Google Form survey, `DecisionTreeClassifier`, status: **`EXPLORATORY`**)

Both the **FastAPI** backend (`backend/main.py`) and **Streamlit** UI (`app/streamlit_app.py`) share a single prediction, validation, and SHA-256 metadata verification module (`src/predictor.py`). When `shap` is installed, predictions include local SHAP factor attributions; if `shap` is absent, predictions and rule-based recommendations still operate cleanly.

---

## ✨ Features

- **Shared prediction core (`src/predictor.py`):** Single source of truth for model loading, SHA-256 + feature-order validation, range checks (`src/validation.py`), and recommendations (`src/recommendations.py`).
- **Dual interfaces:** FastAPI REST API + static HTML/Tailwind frontend (`frontend/index.html`) AND Streamlit app (`app/streamlit_app.py`).
- **Honest model acceptance gates (`src/acceptance.py`):** Models are evaluated against pre-committed criteria (`reports/ACCEPTANCE_CRITERIA.md`) before serving.
- **Local-only privacy (`src/storage.py`, `PRIVACY.md`):** Assessments run without saving by default. Optional history uses a local unencrypted SQLite database with explicit opt-in consent, JSON/CSV export, and full deletion (`DELETE /api/user/data`).

---

## 🏗️ Architecture

```text
data/raw/*.csv ──▶ src/preprocessing.py ──▶ src/train.py ──▶ models/candidates/<target>/<timestamp>/
                                                                         │
                                                     acceptance gate + src/promote.py
                                                                         │
                                                                         ▼
                                              models/<target>/pipeline.joblib + metadata.json
                                                                     │
                                          ┌─────────────────────────┴─────────────────────────┐
                                          ▼                                                   ▼
                            backend/main.py (FastAPI)                         app/streamlit_app.py (Streamlit)
                                  │           │                                               │
                                  ▼           ▼                                               │
                        frontend/index.html   src/storage.py (local SQLite, opt-in)           │
                                  └───────────────────────▶ src/predictor.py ◀────────────────┘
```

---

## 📁 Project Structure

```text
student-stress-burnout-predictor/
├── app/
│   └── streamlit_app.py              # Streamlit UI (uses PredictorService)
├── backend/
│   └── main.py                       # FastAPI REST API + privacy/storage endpoints
├── data/
│   ├── DATASET_CARD.json             # Machine-readable provenance & feature verdicts
│   └── raw/
│       ├── StressLevelDataset.csv    # 1,100 rows x 21 cols (Kaggle, Apache 2.0)
│       └── burnout_survey.csv        # 90 rows x 26 cols (gitignored local survey)
├── frontend/
│   └── index.html                    # Static HTML/Tailwind UI (zero telemetry)
├── models/
│   ├── stress/                       # Active SVC pipeline.joblib + metadata.json + ACTIVE.json
│   ├── burnout/                      # Active DecisionTreeClassifier artifacts
│   ├── candidates/                   # Timestamped, unpromoted training outputs
│   └── archive/                      # Previous active versions for rollback
├── reports/
│   ├── ACCEPTANCE_CRITERIA.md        # Locked acceptance thresholds
│   ├── DATA_AUDIT.md                 # Dataset provenance & leakage audit
│   ├── ML_EVALUATION.md              # Cross-validation, holdout & confusion matrices
│   ├── artifact_checksums.txt        # SHA-256 baseline checksums
│   ├── figures/                      # Saved evaluation/SHAP plots
│   └── results/                      # Model comparison CSVs
├── scripts/
│   └── check_artifacts.ps1           # Pre-commit secret/DB/large-file check
├── src/
│   ├── acceptance.py                 # Acceptance gate & SHA-256 verification
│   ├── config.py                     # Canonical paths, feature lists, bounds
│   ├── explain.py                    # Optional SHAP explainer wrapper
│   ├── predictor.py                  # Shared PredictorService
│   ├── preprocessing.py              # Leakage-safe pipelines & CBI label derivation
│   ├── promote.py                    # Acceptance-gated promotion & rollback
│   ├── recommendations.py            # Rule-based wellbeing suggestions
│   ├── storage.py                    # Local-only SQLite opt-in persistence
│   ├── train.py                      # Model training & selection
│   └── validation.py                 # Strict input range/type/NaN validation
├── tests/                            # Automated pytest suite (132 unit/integration + Playwright E2E)
├── .env.example                      # Environment variable template
├── PRIVACY.md                        # Local privacy & data-handling notice
├── PROGRESS.md                       # Phase-by-phase execution log
├── main.py                           # CLI entry point
└── requirements.txt                  # Python dependencies
```

---

## 🚀 Verified Windows Setup

### Prerequisites
- Windows 10/11 with PowerShell
- **Requires Python 3.11** (`python --version`, exact minor version; `requirements.txt` pins `numpy==1.23.5` and `scikit-learn==1.4.2`, which do not support Python 3.12+)

### Installation & Configuration
```powershell
cd d:\Project\student-stress-burnout-predictor

# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment template (optional — defaults bind to 127.0.0.1)
Copy-Item .env.example .env
```

Environment variables (see `.env.example`):
- `CORS_ORIGINS`: Comma-separated allowed origins (never `*`). Defaults to localhost ports `8000`, `5500`, `8501`.
- `API_HOST`: Defaults to `127.0.0.1`. Non-local bind hosts are rejected unless `ALLOW_NON_LOCAL_BIND=true` (logs a warning).
- `API_PORT`: Defaults to `8000`.
- `WELLBEING_DB_PATH`: Optional override for local SQLite file (defaults to `data/local_wellbeing.sqlite3`).
- `RETENTION_DAYS`: Optional retention window in days (defaults to `365`; records with `age > retention_days` are hidden immediately and purged at startup).

### Running the Apps & Tests
```powershell
# Run full automated test suite (use python -m pytest if pytest.exe is blocked by AppLocker)
python -m pytest -v

# Start the FastAPI backend
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Open the HTML/Tailwind frontend in your browser:
#   frontend/index.html (or serve via local HTTP server on port 5500)

# Start the Streamlit app (in a separate terminal)
python -m streamlit run app/streamlit_app.py

# CLI pipeline commands
python main.py inspect_stress
python main.py train --target stress

# Candidate training writes only to models/candidates/<target>/<timestamp>/
# Promote a validated candidate explicitly:
python -m src.promote promote --target stress --candidate models/candidates/stress/<timestamp>

# Roll back to an archived version:
python -m src.rollback stress <version>
# Or via PowerShell helper:
powershell -ExecutionPolicy Bypass -File scripts/rollback_model.ps1 -Target stress -Version <version>

# Create a public release archive (allowlist-only; excludes survey data, SQLite DBs, .env, backups):
powershell -ExecutionPolicy Bypass -File scripts/make_public_archive.ps1
```

---

## 🔌 API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health`, `/api/health` | Model readiness status only |
| `GET` | `/api/metadata` | Saved model metadata, metrics, and input schemas |
| `POST` | `/api/predict/stress` | Predict stress level (`Low`/`Medium`/`High`) |
| `POST` | `/api/predict/burnout` | Predict burnout risk (`Low`/`Moderate`/`High`, `EXPLORATORY`) |
| `POST` | `/api/predict/all` | Run one or both independently (`200` success/partial, `503` all failed, `422` invalid) |
| `GET` | `/api/privacy` | Privacy notice and current opt-in consent state |
| `POST` | `/api/user/consent` | Record opt-in/opt-out consent (`{"consented": true}`) |
| `GET` | `/api/user/data` | List locally stored assessments and consent |
| `POST` | `/api/user/data` | Save assessment summary locally (requires consent; `403` otherwise) |
| `PATCH` | `/api/user/data/{id}` | Update optional note |
| `DELETE` | `/api/user/data/{id}` | Delete single record |
| `DELETE` | `/api/user/data` | Delete all stored assessments, consent records, and settings |
| `GET` | `/api/user/export?format=json\|csv` | Export local user data |

`/api/predict/all` returns a top-level `status` (`ok`, `partial`, or `error`). Requested targets appear as `stress` and/or `burnout`; each entry has a `status` plus either `result` or a structured `error` with `code`, `message`, and optional `details`. HTTP status is `200` for success or partial success, `503` when all requested models are unavailable, `422` for invalid/no-target input, and `500` for an unexpected prediction failure.

Example health check:
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
# {"status":"healthy","models_ready":{"stress":true,"burnout":true}}
```

---

## 📊 Model Status & Limitations

All metrics below come directly from `reports/results/*.csv`, `models/*/metadata.json`, and `reports/ML_EVALUATION.md`:

| Target | Saved Model | Status | CV Macro-F1 (Mean ± Std) | Holdout Acc | Holdout Macro-F1 | Key Limitation |
|---|---|---|---:|---:|---:|---|
| Stress (`n=1,100`) | `SVC` (`C=10, linear`) | **`ACCEPTED WITH LIMITATIONS`** | `0.9026 ± 0.0283` | `0.8455` | `0.8459` | Kaggle benchmark provenance/demographics are `UNKNOWN`; external validation needed |
| Burnout (`n=90`) | `DecisionTreeClassifier` (`max_depth=3`) | **`EXPLORATORY`** | `0.3240 ± 0.1060` | `0.2778` | `0.2794` | Fails `+0.10` macro-F1 gate over Dummy (`0.2051`) and `>= 0.50` per-class recall gate; `n < 200` |

**Known limitations:**
- **Burnout is exploratory only:** Non-CBI lifestyle features in the 90-row survey show near-zero correlation (`|r| <= 0.136`) with the CBI-derived label. Do not use burnout outputs for screening decisions.
- **Probabilities are not clinical certainty:** Model probability outputs are uncalibrated relative scores (`n_test=18` for burnout is too small for calibration).
- **SHAP optional in runtime:** If `shap` is not installed in the Python environment, `shap_available` is `false` and `top_factors` is `[]`, while predictions and recommendations remain active.
- **sklearn version note:** Saved `.joblib` models were pickled with `scikit-learn 1.4.2`. The runtime must match exactly; a mismatch fails closed with degraded health and no predictions (see [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md)).

---

## 🔒 Privacy, Security & Artifact Checks

- See [PRIVACY.md](PRIVACY.md) for the full privacy notice.
- Assessment answers and optional free-text notes are **never logged** and never transmitted externally.
- Saved local history resides in `data/local_wellbeing.sqlite3` (unencrypted at rest, excluded from git via `.gitignore`).
- Before committing changes, run the artifact safety check:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/check_artifacts.ps1
  ```

### Model Pointer (`ACTIVE.json`), Fail-Closed Loader & Trusted-Pickle Warning
- **Pointer schema (`docs/MODEL_POINTER.md`):** `models/<target>/ACTIVE.json` (`schema_version: 1`) points to relative `pipeline.joblib` and `metadata.json` paths inside `models/<target>/`, updated atomically via temp file + `os.replace`.
- **Fail-closed loader (`src/loader.py`):** Verifies pointer schema, no path traversal/symlinks escaping `models/<target>/`, required metadata keys, `version` match, `pipeline.joblib` + companion (`thresholds.joblib`, `feature_names.joblib`) SHA-256 digests, and exact `scikit-learn==1.4.2` runtime match before deserializing. Any failure raises `ModelNotReadyError` with no fallback predictions or stack traces.
- **Trusted-pickle warning:** `.joblib` files use Python `pickle` serialization, which can execute arbitrary code upon deserialization. Never load `.joblib` artifacts from untrusted sources, user uploads, or unverified paths.
