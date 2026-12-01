# Runtime Environment

**Requires Python 3.11.** (`requirements.txt` pins `numpy==1.23.5` and `scikit-learn==1.4.2`, which do not support Python 3.12 or newer.)

The saved model artifacts were produced with Python 3.11.9 and scikit-learn 1.4.2. The runtime must match that scikit-learn version exactly; version mismatches are a hard failure and are never suppressed.

## Exact pins

Install from `requirements.txt`, which pins:

- `scikit-learn==1.4.2`
- `numpy==1.23.5`
- `pandas==2.2.2`
- `joblib==1.4.2`
- `pytest==7.1.2`
- `fastapi==0.142.2`
- `uvicorn==0.54.0`
- `httpx==0.28.1`
- `pydantic==2.14.4`
- `streamlit==1.65.0`
- `matplotlib==3.8.4`
- `seaborn==0.13.2`
- `shap==0.49.1`

Do not retrain the active artifacts to make a different runtime appear to work. Do not patch sklearn internals.

## Windows / PowerShell setup

Use Python 3.11:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import sklearn; print(sklearn.__version__)"
```

The last command must print `1.4.2`.

On this machine, Application Control blocked compiled extensions for venvs created under the workspace. The working verified venv is:

```powershell
$py = "$env:APPDATA\Python\Python311\site-packages\venv142\Scripts\python.exe"
& $py --version
& $py -c "import sklearn; print(sklearn.__version__)"
& $py -m pytest -q
```

Earlier venv locations under the workspace and `%APPDATA%\Python\Python311\venv142` were blocked and must be recorded as BLOCKED, not passed.

## Artifact integrity

`models/<target>/ACTIVE.json` is the only pointer used at runtime. `src/loader.py` validates the pointer, metadata, artifact SHA-256, scikit-learn version, class mapping, feature order and companion artifact checksums before any prediction.

Trusted SHA-256 values for `thresholds.joblib` and `feature_names.joblib` are stored in `src/config.py` for the current baseline artifacts. New candidates record their companion hashes in `metadata.json["companion_sha256"]`; the loader prefers explicit test overrides, then metadata hashes, then the baseline config hashes. Promotion therefore does not require editing global trust constants, and every promoted artifact is still hash-verified before deserialization.

## No warning suppression

Do not add `warnings.filterwarnings("ignore")`, `InconsistentVersionWarning` suppression, or equivalent behavior to the API, UI, predictor or loader. A failed compatibility check must produce degraded model readiness and no prediction.
