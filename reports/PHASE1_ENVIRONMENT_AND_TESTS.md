# Phase 1 — Reproduce and Diagnose

## Environment facts (verified by commands run)

```text
python --version
Python 3.11.9

python -c "import sys, sklearn, pytest; print(sys.executable); print(sklearn.__version__); print(pytest.__version__)"
C:\Program Files\Python311\python.exe
1.5.2
9.1.1

where.exe python
C:\Program Files\Python311\python.exe
C:\Users\niran\AppData\Local\Microsoft\WindowsApps\python.exe

py -0p
 -V:3.13 *        C:\Users\niran\AppData\Local\Programs\Python\Python313\python.exe
 -V:3.11          C:\Program Files\Python311\python.exe
```

Therefore the context claims were: Python on PATH `3.11.9` (confirmed) and installed scikit-learn `1.5.2` (confirmed on PATH; `1.4.2` only after installing the pinned venv).

## Venv attempts

All installs used PyPI only and exact pins: `pandas==2.2.2`, `numpy==1.23.5`, `matplotlib==3.8.4`, `seaborn==0.13.2`, `scikit-learn==1.4.2`, `shap==0.49.1`, `streamlit==1.65.0`, `joblib==1.4.2`, `pytest==7.1.2`, `fastapi==0.142.2`, `uvicorn==0.54.0`, `httpx==0.28.1`.

1. `python -m venv .venv-s1` — install succeeded; `import sklearn` failed with `ImportError: DLL load failed while importing _openmp_helpers: An Application Control policy has blocked this file.` `python -m pytest -q` result: `1 error`, `13 warnings`, `108.86s` (collection blocked).
2. `%APPDATA%\Python\Python311\venv142` — install succeeded; first `sklearn.linear_model` import failed with blocked `_devicearray`. `python -m pytest -q` result: `1 error`, `13 warnings`, `101.99s` (collection blocked).
3. `%APPDATA%\Python\Python311\site-packages\venv142` — install succeeded. First manual import failed with blocked `_seq_dataset`; subsequent full test run and repeat import succeeded. This is the working pinned venv.

## Working pinned venv versions

```text
$py = "$env:APPDATA\Python\Python311\site-packages\venv142\Scripts\python.exe"
& $py --version
Python 3.11.9

& $py -c "import sys, sklearn, numpy, pandas, pytest; print('prefix=' + sys.prefix); print('sklearn=' + sklearn.__version__); print('numpy=' + numpy.__version__); print('pandas=' + pandas.__version__); print('pytest=' + pytest.__version__)"
prefix=C:\Users\niran\AppData\Roaming\Python\Python311\site-packages\venv142
sklearn=1.4.2
numpy=1.23.5
pandas=2.2.2
pytest=7.1.2
```

`pip freeze` in the working pinned venv:

```text
altair==6.3.0
annotated-doc==0.0.7
annotated-types==0.8.0
anyio==4.16.0
atomicwrites==1.4.1
attrs==26.1.0
certifi==2026.11.20
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
colorama==0.4.6
contourpy==1.3.2
cycler==0.12.1
fastapi==0.142.2
fonttools==4.69.1
h11==0.16.0
httpcore==1.0.9
httptools==0.9.0
httpx==0.28.1
idna==3.20
iniconfig==2.3.1
itsdangerous==2.2.0
Jinja2==3.1.6
joblib==1.4.2
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
kiwisolver==1.5.1
llvmlite==0.50.0
MarkupSafe==3.0.4
matplotlib==3.8.4
narwhals==2.29.0
numba==0.68.1
numpy==1.23.5
opentelemetry-api==1.45.2
packaging==26.4
pandas==2.2.2
pillow==12.3.0
pluggy==1.7.0
protobuf==7.36.2
py==1.11.0
pyarrow==25.0.1
pydantic==2.14.4
pydantic_core==2.50.5
pydeck==0.9.3
pyparsing==3.3.3
pytest==7.1.2
python-dateutil==4.0.0
python-multipart==0.0.34
pytz==2026.6
referencing==0.37.0
requests==2.34.2
rpds-py==2026.9.1
scikit-learn==1.4.2
scipy==1.15.3
seaborn==0.13.2
shap==0.49.1
slicer==0.0.8
starlette==1.10.0
streamlit==1.65.0
threadpoolctl==3.8.0
toml==0.10.2
tomli==2.5.0
tqdm==4.70.1
typing-inspection==0.4.5
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
uvicorn==0.54.0
watchdog==6.0.0
websockets==17.4
```

## Test runs (exact summary lines)

- `python -m pytest -q` (system Python 3.11.9 / sklearn 1.5.2): `80 passed, 40 warnings in 6.38s`. Warnings included `InconsistentVersionWarning` from loading 1.4.2 artifacts with 1.5.2.
- `& $py -m pytest -q` (pinned venv / sklearn 1.4.2): `80 passed, 16 warnings in 91.38s (0:01:31)`. Warnings were pyparsing/starlette deprecations only; no model-version warning.
- Failed venv attempts above: `1 error` at collection each, not individual test failures.
